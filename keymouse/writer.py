"""Turns taps into text, on a thread of its own: one tap, one key, at once.

Then it looks at the word. Slips are corrected when you finish it, likely words are offered above
the digits, and delete takes a correction back. It only ever changes what it typed itself in this
very word, or in the one before it when the key between the two was a letter that was missed: "se
en" is seven. In a password box, or when nobody can say whether it is one, it types and forgets.
"""

import logging
import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from os.path import commonprefix
from pathlib import Path

from keymouse import config, layout
from keymouse import contracts as c
from keymouse.scribe.aim import Aim
from keymouse.scribe.decoder import write_whole
from keymouse.scribe.speller import MEMORY, Guess, off_centre

log = logging.getLogger(__name__)

TICK_S = 0.1  # how often an idle writer with a word in mind looks at the focus
STOPS = ",.?!"
MAX_LEARNED = 500  # the newest ones
LEARNABLE = re.compile(r"[a-z]+(?:'[a-z]+)*")


@dataclass(frozen=True, slots=True)
class Before:
    """The word before this one, and the key that ended it."""

    typed: str  # as it was tapped
    at: list[tuple[float, float]]
    text: str  # as it stands in the text
    key: str  # a space or a stop
    key_at: tuple[float, float]

    @property
    def doubtful(self) -> bool:
        """The key may have been a letter."""
        return bool(self.typed) and off_centre(self.key, self.key_at)


class Writer:
    def __init__(
        self,
        cfg: config.Config,
        *,
        touch,
        guard,
        make_speller: Callable[[], object] | None,
        cue: Callable[[c.Cue], None],
        timed: Callable[[str, float], None] = lambda name, ms: None,
    ):
        """make_speller: slow, so it gets a thread. Until it is done, and with None, keys are just
        keys."""
        self._cfg, self._touch, self._guard = cfg.words, touch, guard
        self._make_speller, self._speller = make_speller, None
        self._cue, self._timed = cue, timed
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._epoch = 0  # bumped by reset(): older taps in the queue are void
        self._now = 0  # the epoch of the tap in hand
        self._shift = False
        self._focus = guard.focus_token
        self._shown = c.Words()
        self._shown_joined: str | None = None
        self._aim = Aim()
        self._follow: Callable[[], tuple[str, ...]] = tuple
        self._said_before: tuple[str, ...] = ()
        self._said: tuple[str, ...] = ()  # the last few words, "" where a sentence ended
        self._kept: set[str] = set()  # brought back by delete, but nothing to learn as a word
        self._fresh()
        self._thread = threading.Thread(target=self._run, name="writer", daemon=True)

    # -- called from other threads -----------------------------------------

    def start(self) -> None:
        self._thread.start()
        if self._make_speller and (self._cfg.suggest or self._cfg.correct):
            threading.Thread(target=self.load, name="speller", daemon=True).start()

    def close(self) -> None:
        self.reset()  # whatever is still queued shall not be typed
        self._inbox.put(None)
        if self._thread.is_alive():
            self._thread.join(2)

    def tap(self, tap: c.KeyTap) -> None:
        self._inbox.put((self._epoch, tap))

    def reset(self) -> None:
        """A click, sleep or kill: forget the word, and drop whatever is still queued."""
        self._epoch += 1
        self._inbox.put((self._epoch, None))

    def load(self) -> None:
        try:
            speller = self._make_speller()
            speller.learn(*learned())
            self._follow = getattr(speller, "follow", tuple)  # not every speller looks ahead
            self._speller = speller
        except Exception:
            log.exception("typing goes on without suggestions")

    # -- the thread --------------------------------------------------------

    def _run(self) -> None:
        while True:
            busy = self._word or self._undo or self._shown.options
            try:
                item = self._inbox.get(timeout=TICK_S if busy else None)
            except queue.Empty:
                item = ()
            if item is None:
                return
            try:
                self.step(item)
            except Exception:
                log.exception("writer")  # one bad tap must not end typing
                self._forget()

    def flush(self) -> None:
        """Handle what is queued. For those who do without the thread."""
        while not self._inbox.empty():
            if item := self._inbox.get():
                self.step(item)

    def step(self, item=()) -> None:
        """Handle one queue item, or just look around when there is none."""
        self._look_around()
        if not item:
            return
        epoch, tap = item
        if epoch != self._epoch:
            return
        self._now = epoch
        if tap is None:
            self._forget()
            self._say("")
            self._set_shift(False)
        else:
            self._key(tap)
            self._offer()

    # -- what is known about the text --------------------------------------

    def _fresh(self, sound: bool = True) -> None:
        """Nothing is known any more.

        sound: what comes next is the beginning of a word. If not, it is let be until a space.
        """
        self._word = ""  # as it stands in the text, and where each letter was tapped
        self._at: list[tuple[float, float]] = []
        self._sound = sound
        self._guess = None  # about this word, None: not looked at yet
        self._joined: str | None = None  # this word and the one before it, read as one
        self._before: Before | None = None
        self._undo: tuple[str, str] | None = None  # what a correction replaced, and by what
        self._own_space = False  # the space before us came with a word from the strip
        self._insisted: str | None = None  # brought back by delete, and not touched since
        self._meant: tuple[str, list] | None = None  # a word just finished, and its taps

    def _forget(self, sound: bool = True) -> None:
        self._fresh(sound)
        self._show(c.Words())

    def _look_around(self) -> None:
        """Someone moved the caret or used the real keyboard: our picture of the text is stale."""
        token = self._guard.focus_token
        moved, self._focus = token != self._focus, token
        if moved:
            self._forget()
            self._say("")
        elif (self._word or self._before or self._undo) and self._touch.foreign_input():
            self._forget(sound=not self._word)  # the rest of a word is no word

    # -- keys --------------------------------------------------------------

    def _key(self, tap: c.KeyTap) -> None:
        key, shift = tap.key, self._shift
        insisted, self._insisted = self._insisted, None
        meant, self._meant = self._meant, None
        if meant and key != layout.DELETE:
            self._aim.learn(*meant)
        self._set_shift(key == layout.SHIFT and not shift)
        if key in layout.SLOTS:
            ok = self._choose(list(layout.SLOTS).index(key))
        elif key == layout.SHIFT:
            ok = True
        elif key == layout.ENTER:
            ok = self._enter()
        elif key == layout.DELETE:
            ok = self._delete()
        else:
            char = layout.typed(key, shift)
            at = self._aim.correct(tap.at) if tap.at else layout.PAD[key]
            if key in layout.KEYS:
                ok = self._letter(char, at)
            elif char == " " or char in STOPS:
                ok = self._finish(char, at)
            elif self._sound and char.isdigit():  # maybe the letter below it was meant
                ok = self._letter(char, at)
            else:
                ok = self._other(char)
        if ok:
            self._cue(c.KeyTapped(key, (layout.PAD | layout.SLOTS)[key]))
        # Last, because it writes a file. One more delete, and it was a slip after all.
        if insisted and key != layout.DELETE:
            self._learn(insisted, corrected=True)

    def _set_shift(self, on: bool) -> None:
        if on != self._shift:
            self._shift = on
            self._cue(c.Shifted(on))

    def _letter(self, char: str, at: tuple[float, float]) -> bool:
        if not self._edit(0, char):
            return False
        self._undo = self._guess = None
        self._own_space = False
        # Typed first, asked then: a letter never waits for the answer.
        if self._sound and self._private(ask=not self._word):
            self._forget(sound=False)
            self._said = ()
        if self._sound:
            self._word += char
            self._at.append(at)
        return True

    def _other(self, char: str) -> bool:
        """A digit or a sign: part of something that is no word."""
        ok = self._edit(0, char)
        self._forget(sound=False)
        return ok

    def _finish(self, char: str, at: tuple[float, float]) -> bool:
        """A space or a stop ends the word, which is the moment to correct it."""
        if self._own_space:
            self._own_space = False
            if char == " ":  # it is there already
                self._before = None
                return True
            ok = self._edit(1, char)  # "word ," becomes "word,"
            self._forget(sound=False)
            self._say("")
            return ok
        before, word, taps = self._before, self._word, self._at
        new = self._correction()
        if new and self._private(ask=True):
            self._forget()
            self._said = ()
            word = new = ""
        joined = bool(new) and new == self._joined
        head = before.text + before.key if joined else ""
        if not self._replace(head + word, new or head + word, char):
            return False
        sure = new or (self._guess and self._guess.known and word)
        after_stop = before and before.key != " "
        self._forget(sound=char == " ")  # what follows a stop directly may be "py" or "com"
        if new:  # delete brings back what stood there, whatever had been made of it before
            self._undo = head + word + char, new + char
            self._cue(c.Corrected(head + word, new))
        if joined:
            word, taps = before.typed + before.key + word, [*before.at, before.key_at, *taps]
        if sure:
            self._meant = new or word, taps
        if word and not joined and not after_stop:
            self._before = Before(word, taps, new or word, char, at)
        elif joined:
            self._before = _as_it_stands(new, char)
        if self._before and self._before.doubtful:
            self._sound = True
        if word:
            self._said_before = self._said
            self._say(new or word, instead=joined)
        if char != " ":
            self._say("")
        return True

    def _enter(self) -> bool:
        ok = self._still_wanted() and self._touch.tap_key("enter")
        self._forget()
        self._say("")
        if not ok:
            self._complain()
        return ok

    def _delete(self) -> bool:
        if self._undo:
            (old, new), again = self._undo, self._before
            if not self._replace(new, old):
                return False
            self._forget(sound=old[-1] == " ")
            self._insisted = old[:-1]
            self._said = self._said_before
            self._say(old[:-1])
            if again and " " not in old[:-1]:
                self._before = _as_it_stands(old[:-1], old[-1])
            return True
        if not self._still_wanted() or not self._touch.backspace(1):
            self._complain()
            self._forget(sound=False)
            return False
        if self._word:
            self._word, self._at, self._guess = self._word[:-1], self._at[:-1], None
            if len(self._at) != len(self._word):  # an apostrophe is not tapped
                self._at = _centres(self._word)
        elif self._before and self._before.key == " ":  # back at the end of the word before
            before = self._before
            self._forget()
            self._said = self._said[:-1]
            self._word, self._at = before.text, before.at
            if before.text != before.typed:
                self._at = _centres(before.text)
        else:  # not our text
            self._forget(sound=False)
        return True

    def _choose(self, place: int) -> bool:
        """A word from the strip, with a space. Without a letter tapped it is the next word."""
        options = self._shown.options
        if place >= len(options) or not (self._word or self._after_space()):
            return False
        if self._private(ask=True):
            return False
        word, typed, taps = options[place], self._word, self._at
        old = typed
        joined = word == self._shown_joined and self._before is not None
        if joined:
            old = self._before.text + self._before.key + typed
        if not self._replace(old, word, " "):
            return False
        if word == typed:  # what you tapped, and you insist
            self._learn(word)
        self._fresh()  # the strip is cleared once it has shown the tap
        self._before, self._own_space = _as_it_stands(word, " "), True
        if typed and not joined:
            self._meant = word, taps
        self._say(word, instead=joined)
        return True

    # -- words -------------------------------------------------------------

    def _look(self):
        """What the speller makes of this word. None when there is nothing to go by."""
        if self._guess is None and self._speller and re.search("[A-Za-z]", self._word):
            t0 = time.perf_counter()
            self._guess, self._joined = self._read()
            self._timed("speller", (time.perf_counter() - t0) * 1e3)
        return self._guess

    def _read(self) -> tuple[Guess, str | None]:
        """About this word, and what it makes together with the one before it if that is a word."""
        before, word = self._before, self._word
        after_stop = before is not None and before.key != " "
        self._speller.before = self._said
        # What follows a stop directly is no word of its own: "main.py".
        guess = Guess() if after_stop else self._speller.guess(word, self._at)
        if before is None or not before.doubtful:
            return guess, None
        both = before.typed + before.key + word
        self._speller.before = self._said[:-1]
        joined = self._speller.guess(both, [*before.at, before.key_at, *self._at])
        best = joined.best
        kept = both in self._kept or before.text + before.key + word in self._kept
        if not best or joined.lead <= 0 or kept or best in (*guess.options, word):
            return guess, None
        words = self._is_word(before.typed) and self._is_word(word)
        if not words and joined.lead >= self._cfg.margin:
            return replace(joined, options=(word, best, *guess.options[1:2])), best
        if after_stop:
            return guess, None
        return replace(guess, options=(*guess.options[:2], best)), best  # an offer, no more

    def _is_word(self, word: str) -> bool:
        return self._speller.known(word) and (len(word) > 1 or word.lower() in "aiu")

    def _correction(self) -> str | None:
        guess = self._look() if self._cfg.correct else None
        if guess and guess.best and guess.best != self._word and guess.lead >= self._cfg.margin:
            return None if self._word in self._kept else guess.best
        return None

    def _offer(self) -> None:
        """Bring the strip up to date, unless another tap is waiting already."""
        idle = self._cfg.suggest and self._inbox.empty()
        if not self._word:
            return self._show(c.Words(self._coming() if idle and self._after_space() else ()))
        if not idle or not (guess := self._look()):
            return None
        new = self._correction()
        chosen = guess.options.index(new) if new in guess.options else None
        self._shown_joined = self._joined
        return self._show(c.Words(guess.options, chosen))

    def _after_space(self) -> bool:
        """After a word of ours and one space, where the next word begins."""
        return self._before is not None and self._before.key == " "

    def _coming(self) -> tuple[str, ...]:
        """What often comes next."""
        if self._speller:
            self._speller.before = self._said
        self._shown_joined = None
        return self._follow()

    def _say(self, text: str, instead: bool = False) -> None:
        """Keep the last few words in mind. instead: of the one before."""
        said = self._said[:-1] if instead else self._said
        self._said = (*said, *text.lower().split(" "))[-MEMORY:]

    def _show(self, words: c.Words) -> None:
        if words != self._shown:
            self._shown = words
            self._cue(words)

    def _learn(self, word: str, corrected: bool = False) -> None:
        if not LEARNABLE.fullmatch(word.lower()):
            self._kept.add(word)
        word = word.lower()
        if not self._cfg.learn or not self._speller or len(word) < 2:
            return
        if LEARNABLE.fullmatch(word) and (corrected or not self._speller.known(word)):
            self._speller.learn(word)
            remember(word)

    # -- shared ------------------------------------------------------------

    def _private(self, ask: bool) -> bool:
        """ask: do not trust the last poll. Asked twice: a busy app that answers late must not
        cost a word."""
        if not ask and not self._guard.private:
            return False
        return self._guard.refresh() and self._guard.refresh()

    def _replace(self, old: str, new: str, more: str = "") -> bool:
        """Change only what differs."""
        same = len(commonprefix((old, new)))
        return self._edit(len(old) - same, new[same:] + more)

    def _edit(self, backspaces: int, text: str) -> bool:
        """False means that nothing we could rely on was typed."""
        if self._still_wanted() and self._touch.edit(backspaces, text):
            return True
        self._complain()
        self._forget(sound=False)
        return False

    def _still_wanted(self) -> bool:
        """Has a click or the kill switch come in between?"""
        return self._now == self._epoch

    def _complain(self) -> None:
        if self._still_wanted() and self._touch.blocked:
            self._cue(c.Notice("Windows blocks typing into this window"))


def _as_it_stands(text: str, key: str) -> Before:
    """A word that nobody tapped like this, the last one if there are more, and a centred key."""
    word = text.rpartition(" ")[2]
    return Before(word, _centres(word), word, key, layout.PAD[layout.SPACE])


def _centres(word: str) -> list[tuple[float, float]]:
    """Where a word is tapped that nobody has tapped."""
    return [layout.PAD[k] for k in word.lower() if k in layout.PAD]


# -- words you taught it ------------------------------------------------------


def _path() -> Path:
    return config.HOME / "words.txt"


def learned() -> list[str]:
    """One word a line, oldest first. Whatever else is in the file is skipped."""
    try:
        lines = _path().read_text("utf-8", errors="replace").split("\n")
    except OSError:
        return []
    words = [w for line in lines if LEARNABLE.fullmatch(w := line.strip().lower())]
    return list(dict.fromkeys(words))[-MAX_LEARNED:]


def remember(word: str) -> None:
    words = [w for w in learned() if w != word] + [word]
    text = "\n".join(words[-MAX_LEARNED:]) + "\n"
    try:
        write_whole(_path(), lambda f: f.write(text.encode()))
    except OSError as e:
        log.warning("could not keep a learned word: %s", type(e).__name__)
