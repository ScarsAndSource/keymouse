"""Turns taps into text, on a thread of its own: one tap, one key, at once.

Then it looks at the word. Slips are corrected when you finish it, likely words are offered above
the digits, and delete takes a correction back. It only ever changes letters that it typed itself in
this very word. In a password box, or when nobody can say whether it is one, it types and forgets.
"""

import logging
import queue
import re
import threading
import time
from collections.abc import Callable
from os.path import commonprefix
from pathlib import Path

from keymouse import config, layout
from keymouse import contracts as c
from keymouse.scribe.decoder import write_whole

log = logging.getLogger(__name__)

TICK_S = 0.1  # how often an idle writer with a word in mind looks at the focus
STOPS = ",.?!"
MAX_LEARNED = 500  # the newest ones
LEARNABLE = re.compile(r"[a-z]+(?:'[a-z]+)*")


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
        self._last: tuple[str, list] | None = None  # the word before the one space before us
        self._undo: tuple[str, str] | None = None  # what a correction replaced, and by what
        self._own_space = False  # the space before us came with a word from the strip
        self._insisted: str | None = None  # brought back by delete, and not touched since

    def _forget(self, sound: bool = True) -> None:
        self._fresh(sound)
        self._show(c.Words())

    def _look_around(self) -> None:
        """Someone moved the caret or used the real keyboard: our picture of the text is stale."""
        token = self._guard.focus_token
        moved, self._focus = token != self._focus, token
        if moved:
            self._forget()
        elif (self._word or self._last or self._undo) and self._touch.foreign_input():
            self._forget(sound=not self._word)  # the rest of a word is no word

    # -- keys --------------------------------------------------------------

    def _key(self, tap: c.KeyTap) -> None:
        key, shift = tap.key, self._shift
        insisted, self._insisted = self._insisted, None
        if insisted and key != layout.DELETE:  # one more delete, and it was a slip after all
            self._learn(insisted)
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
            if key in layout.KEYS:
                ok = self._letter(char, tap.at or layout.KEYS[key])
            elif char == " " or char in STOPS:
                ok = self._finish(char)
            else:
                ok = self._other(char)
        if ok:
            self._cue(c.KeyTapped(key, (layout.PAD | layout.SLOTS)[key]))

    def _set_shift(self, on: bool) -> None:
        if on != self._shift:
            self._shift = on
            self._cue(c.Shifted(on))

    def _letter(self, char: str, at: tuple[float, float]) -> bool:
        if not self._edit(0, char):
            return False
        self._last = self._undo = self._guess = None
        self._own_space = False
        # Typed first, asked then: a letter never waits for the answer.
        if self._sound and self._private(ask=not self._word):
            self._forget(sound=False)
        if self._sound:
            self._word += char
            self._at.append(at)
        return True

    def _other(self, char: str) -> bool:
        """A digit or a sign: part of something that is no word."""
        ok = self._edit(0, char)
        self._forget(sound=False)
        return ok

    def _finish(self, char: str) -> bool:
        """A space or a stop ends the word, which is the moment to correct it."""
        if self._own_space:
            self._own_space = False
            if char == " ":  # it is there already
                self._last = None
                return True
            ok = self._edit(1, char)  # "word ," becomes "word,"
            self._forget(sound=False)
            return ok
        word, at = self._word, self._at
        new = self._correction()
        if new and self._private(ask=True):
            self._forget()
            word = new = ""
        if not self._replace(word, new or word, char):
            return False
        self._forget(sound=char == " ")  # what follows a stop directly may be "py" or "com"
        if new:
            self._undo = word + char, new + char
            self._cue(c.Corrected(word, new))
        if word and char == " ":
            self._last = (new, _centres(new)) if new else (word, at)
        return True

    def _enter(self) -> bool:
        ok = self._still_wanted() and self._touch.tap_key("enter")
        self._forget()
        if not ok:
            self._complain()
        return ok

    def _delete(self) -> bool:
        if self._undo:
            (old, new), last = self._undo, self._last
            if not self._replace(new, old):
                return False
            self._forget(sound=old[-1] == " ")
            self._insisted = old[:-1]
            if last:
                self._last = old[:-1], _centres(old[:-1])
            return True
        if not self._still_wanted() or not self._touch.backspace(1):
            self._complain()
            self._forget(sound=False)
            return False
        if self._word:
            self._word, self._at, self._guess = self._word[:-1], self._at[:-1], None
            if len(self._at) != len(self._word):  # an apostrophe is not tapped
                self._at = _centres(self._word)
        elif self._last:  # back at the end of the word before
            word, at = self._last
            self._forget()
            self._word, self._at = word, at
        else:  # not our text
            self._forget(sound=False)
        return True

    def _choose(self, place: int) -> bool:
        """A word from the strip, with a space."""
        options = self._shown.options
        if place >= len(options) or not self._word or self._private(ask=True):
            return False
        word, typed = options[place], self._word
        if not self._replace(typed, word, " "):
            return False
        if word == typed:  # what you tapped, and you insist
            self._learn(word)
        self._fresh()  # the strip is cleared once it has shown the tap
        self._last, self._own_space = (word, _centres(word)), True
        return True

    # -- words -------------------------------------------------------------

    def _look(self):
        """What the speller makes of this word. None when there is nothing to go by."""
        if self._guess is None and self._speller and self._word:
            t0 = time.perf_counter()
            self._guess = self._speller.guess(self._word, self._at)
            self._timed("speller", (time.perf_counter() - t0) * 1e3)
        return self._guess

    def _correction(self) -> str | None:
        guess = self._look() if self._cfg.correct else None
        if guess and guess.best and guess.best != self._word and guess.lead >= self._cfg.margin:
            return guess.best
        return None

    def _offer(self) -> None:
        """Bring the strip up to date, unless another tap is waiting already."""
        if not self._word:
            return self._show(c.Words())
        if not self._cfg.suggest or not self._inbox.empty() or not (guess := self._look()):
            return None
        new = self._correction()
        chosen = guess.options.index(new) if new in guess.options else None
        return self._show(c.Words(guess.options, chosen))

    def _show(self, words: c.Words) -> None:
        if words != self._shown:
            self._shown = words
            self._cue(words)

    def _learn(self, word: str) -> None:
        word = word.lower()
        if not self._cfg.learn or not self._speller or len(word) < 2:
            return
        if LEARNABLE.fullmatch(word) and not self._speller.known(word):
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


def _centres(word: str) -> list[tuple[float, float]]:
    """Where a word is tapped that nobody has tapped."""
    return [layout.KEYS[k] for k in word.lower() if k in layout.KEYS]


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
