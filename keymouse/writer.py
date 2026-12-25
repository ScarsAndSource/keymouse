"""Turns taps into text, on a thread of its own: one tap, one key, at once.

Then it looks at the word. Slips are corrected when you finish it, likely words are offered above
the digits, and delete takes a correction back. It only ever changes what it typed itself in this
very word, or in the one before it when the key between the two was a letter that was missed: "se
en" is seven. In a password box, or when nobody can say whether it is one, it types and forgets.

That is for a pointing finger. Two more ways to type give whole words instead of keys:

Open hands. Nothing goes into the text tap by tap: the word is composed above the keys, and what is
golden there goes in with a thumb, which is the space. The fingers type letters and nothing else: a
stop, Enter, delete and the strip are for a pointing finger, and the first two and a word from the
strip put the word in as well. A letter that a pointing finger taps meanwhile joins the word and is
certain. Delete takes the last tap back. Right after a word went in, delete takes it out of the text
again and back above the keys, to go on with it; delete once more, and it is gone.

Drawing. The word is typed with its space as soon as the line ends. Delete right after removes it.

After both the strip keeps the other words it could have been, and a tap on one replaces it, for as
long as nothing else is tapped. In a password box both do nothing at all.
"""

import logging
import math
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
from keymouse.habits import THUMBS, Habits
from keymouse.scribe.aim import Aim, HandAim
from keymouse.scribe.decoder import write_whole
from keymouse.scribe.speller import MEMORY, Guess, Tap, off_centre

log = logging.getLogger(__name__)

TICK_S = 0.1  # how often an idle writer with a word in mind looks at the focus
STOPS = ",.?!"
TWICE_S = 0.35  # a thumb that comes down again this soon has bounced
PRIVATE = "password box: point at the keys with one finger"
NO_LIST = "no words yet: point at the keys with one finger"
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


@dataclass(frozen=True, slots=True)
class Put:
    """A word that open hands or a drawn line have just put into the text."""

    text: str  # with the space or stop behind it
    options: tuple[str, ...]  # what else it could be, as the strip shows them
    taps: tuple[Tap, ...] = ()  # none: it was drawn
    stood: str = ""  # what stood there before
    capital: bool = False

    @property
    def word(self) -> str:
        return self.text[:-1]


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
        make_scribe: Callable[[], object] | None = None,
        habits: Habits | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        """make_speller: slow, so it gets a thread. Until it is done, and with None, keys are just
        keys. make_scribe: the same for the words you draw. habits: of the hands that type."""
        self._cfg, self._touch, self._guard = cfg.words, touch, guard
        self._whole_words = cfg.typing.all_fingers or cfg.typing.draw
        self._make_speller, self._speller = make_speller, None
        self._make_scribe, self._scribe = make_scribe, None
        self._habits, self._clock = habits or Habits(), clock
        self._cue, self._timed = cue, timed
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._epoch = 0  # bumped by reset(): older taps in the queue are void
        self._now = 0  # the epoch of the tap in hand
        self._shift = False
        self._focus = guard.focus_token
        self._shown = c.Words()
        self._shown_joined: str | None = None
        self._aim, self._hands = Aim(), HandAim(self._habits)
        self._composed = ""  # what the last cue said is being composed
        self._told: tuple | None = None  # the last complaint, and in which field
        self._thumb_s = -math.inf  # when a thumb last made a space
        self._follow: Callable[[], tuple[str, ...]] = tuple
        self._said_before: tuple[str, ...] = ()
        self._said: tuple[str, ...] = ()  # the last few words, "" where a sentence ended
        self._kept: set[str] = set()  # brought back by delete, but nothing to learn as a word
        self._fresh()
        self._thread = threading.Thread(target=self._run, name="writer", daemon=True)

    # -- called from other threads -----------------------------------------

    def start(self) -> None:
        self._thread.start()
        if self._make_speller and (self._cfg.suggest or self._cfg.correct or self._whole_words):
            threading.Thread(target=self.load, name="speller", daemon=True).start()

    def close(self) -> None:
        self.reset()  # whatever is still queued shall not be typed
        self._inbox.put(None)
        if self._thread.is_alive():
            self._thread.join(2)

    def tap(self, tap: c.KeyTap) -> None:
        self._inbox.put((self._epoch, tap, self._clock()))

    def stroke(self, stroke: c.StrokeDone) -> None:
        self._inbox.put((self._epoch, stroke, self._clock()))

    def reset(self) -> None:
        """A click, sleep or kill: forget the word, and drop whatever is still queued."""
        self._epoch += 1
        self._inbox.put((self._epoch, None, 0.0))

    def load(self) -> None:
        try:
            speller = self._make_speller()
            speller.learn(*learned())
            speller.habits, speller.reached = self._habits, self._hands.reached
            self._follow = getattr(speller, "follow", tuple)  # not every speller looks ahead
            self._speller = speller
        except Exception:
            log.exception("typing goes on without suggestions")
        try:
            if self._make_scribe:
                scribe = self._make_scribe()
                scribe.learn(*learned())
                self._scribe = scribe
        except Exception:
            log.exception("no words can be drawn")

    # -- the thread --------------------------------------------------------

    def _run(self) -> None:
        while True:
            busy = self._word or self._undo or self._taps or self._shown.options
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
        epoch, tap, at_s = item
        if epoch != self._epoch:
            return
        self._now = epoch
        if tap is None:
            self._forget()
            self._say("")
            self._set_shift(False)
        elif isinstance(tap, c.StrokeDone):
            self._draw(tap.stroke.points)
        else:
            self._key(tap, at_s)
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
        self._compose_nothing()
        self._put: Put | None = None  # nothing was tapped since
        self._tight = False  # a thumb ended a word: a stop goes in front of that space
        self._stopped = False  # a stop stands before us, without a space

    def _compose_nothing(self) -> None:
        self._taps: list[Tap] = []  # of the word that is being composed
        self._stood = ""  # the letters of it that a pointing finger has typed into the text
        self._capital = False
        self._reading: Guess | None = None  # what the taps make, None: not looked at yet
        self._taken_back = False  # it was in the text, and nothing was added since
        self._watched = False  # whether foreign input since it began can be told

    def _forget(self, sound: bool = True) -> None:
        self._fresh(sound)
        self._show(c.Words())
        self._say_composed("")

    def _look_around(self) -> None:
        """Someone moved the caret or used the real keyboard: our picture of the text is stale."""
        token = self._guard.focus_token
        moved, self._focus = token != self._focus, token
        if moved:
            self._forget()
            self._say("")
        elif (
            self._word or self._before or self._undo or self._put or self._watched
        ) and self._touch.foreign_input():
            self._forget(sound=not self._word)  # the rest of a word is no word

    # -- keys --------------------------------------------------------------

    def _key(self, tap: c.KeyTap, now_s: float = 0.0) -> None:
        open_hand = tap.finger is not None
        if open_hand and not self._welcome(thumb=tap.finger in THUMBS):
            return
        if self._taps and not open_hand and self._private(ask=False):
            self._forget()
        if tap.finger in THUMBS and not self._taps and now_s - self._thumb_s < TWICE_S:
            return
        key, shift = self._meaning(tap), self._shift
        put, self._put = self._put, None
        stopped, self._stopped = self._stopped, False
        if put and put.taps and key != layout.DELETE and key not in layout.SLOTS:
            self._hands.learn(put.word, put.taps)
            if self._speller:
                self._speller.habits = self._hands.habits
                self._speller.reached = self._hands.reached
        insisted, self._insisted = self._insisted, None
        meant, self._meant = self._meant, None
        if meant and key != layout.DELETE:
            self._aim.learn(*meant)
        self._set_shift(key == layout.SHIFT and not shift)
        learn = None
        if key is None or (self._taps and key != layout.SHIFT):
            ok, learn = self._compose(key, tap, shift)
        elif put and key == layout.DELETE:
            ok = self._take_out(put)
        elif put and key in layout.SLOTS:
            ok, learn = self._put_other(put, list(layout.SLOTS).index(key))
        elif key in layout.SLOTS:
            ok = self._choose(list(layout.SLOTS).index(key))
        elif key == layout.SHIFT:
            ok, self._stopped = True, stopped
        elif key == layout.ENTER:
            ok = self._enter()
        elif key == layout.DELETE:
            ok = self._delete()
        else:
            char = layout.typed(key, shift)
            at = self._aim.correct(tap.at) if tap.at and not open_hand else layout.PAD[key]
            if key in layout.KEYS:
                ok = self._letter(char, at)
            elif char == " " or char in STOPS:
                ok = self._finish(char, at)
            elif self._sound and char.isdigit():  # maybe the letter below it was meant
                ok = self._letter(char, at)
            else:
                ok = self._other(char)
        if ok and tap.finger in THUMBS:
            self._thumb_s = now_s
        if ok:
            centre = (layout.PAD | layout.SLOTS)[tap.key]
            self._cue(c.KeyTapped(tap.key, tap.at or centre if key is None else centre))
        # Last, because it writes a file. One more delete, and it was a slip after all.
        if insisted and key != layout.DELETE:
            self._learn(insisted, corrected=True)
        if learn:
            self._learn(learn)

    def _set_shift(self, on: bool) -> None:
        if on != self._shift:
            self._shift = on
            self._cue(c.Shifted(on))

    def _letter(self, char: str, at: tuple[float, float]) -> bool:
        if not self._edit(0, char):
            return False
        self._undo = self._guess = None
        self._own_space = self._tight = False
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
        if self._own_space or (self._tight and char != " "):
            self._own_space = False
            if char == " ":  # it is there already
                self._before = None
                return True
            ok = self._edit(1, char)  # "word ," becomes "word,"
            self._forget(sound=False)
            self._say("")
            self._stopped = ok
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
            self._stopped = True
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

    # -- open hands ----------------------------------------------------------

    def _welcome(self, thumb: bool = False) -> bool:
        """Whether whole words may be made up here."""
        if self._private(ask=not self._taps):
            self._refuse()
            return False
        if self._speller is None and not thumb:
            self._tell(NO_LIST)
            return False
        return True

    def _refuse(self) -> None:
        self._forget()
        self._said = ()
        self._tell(PRIVATE)

    def _meaning(self, tap: c.KeyTap) -> str | None:
        """The key that was meant, None for some letter of the word that open hands are typing.

        Their fingers type letters and nothing else. They miss by a row all the time, and from the
        letters that is all it takes to a stop, to delete, to Enter and nearly to the strip: taking
        those at their word broke one word in twelve. A pointing finger is there for them.
        """
        if tap.finger is None:
            return tap.key
        return layout.SPACE if tap.finger in THUMBS else None

    def _struck(self, tap: c.KeyTap) -> Tap:
        at = tap.at or (layout.PAD | layout.SLOTS)[tap.key]
        if tap.finger is None:
            return Tap(at, None, tap.key)
        return Tap(self._hands.correct(tap.finger, at), tap.finger)

    def _compose(self, key: str | None, tap: c.KeyTap, shift: bool) -> tuple[bool, str | None]:
        """A tap for the word that is being composed. Whether it did anything, and a word to
        learn."""
        if key is None or key in layout.KEYS:
            if not self._taps:
                self._begin()
            self._capital |= shift
            self._taps.append(self._struck(tap))
            self._reading, self._taken_back = None, False
            return True, None
        if key == layout.DELETE:
            return self._untap(), None
        if key in layout.SLOTS:
            place = list(layout.SLOTS).index(key)
            if place >= len(self._shown.options):
                return False, None
            word = self._shown.options[place]
            ok = self._put_in(" ", word)
            self._own_space = ok
            return ok, word
        if key == layout.ENTER:
            return self._put_in("") and self._enter(), None
        ok = self._put_in(layout.typed(key, shift))
        self._tight = ok and key == layout.SPACE
        return ok, None

    def _begin(self) -> None:
        """The first tap of a word. Letters that a pointing finger has just typed belong to it."""
        word, at = self._word, self._at
        # Whoever used the real mouse just before this says nothing about the text from now on.
        watched = not self._touch.foreign_input()
        if word and not (watched and word.isascii() and word.isalpha() and len(at) == len(word)):
            self._fresh(sound=False)
            word = ""
        self._compose_nothing()
        if word:
            self._taps = [Tap(p, None, k) for p, k in zip(at, word.lower(), strict=True)]
            self._stood, self._capital = word, word[0].isupper()
        self._word, self._at, self._guess, self._undo = "", [], None, None
        self._own_space = self._tight = False
        self._watched = watched

    def _untap(self) -> bool:
        """Delete: the last tap of the word, or all of it if it had been taken out of the text."""
        if self._taken_back:
            ok = self._replace(self._stood, "") if self._stood else True
            self._forget()
            return ok
        taps = self._taps[:-1]
        self._taps, self._reading = taps, None
        if len(taps) <= len(self._stood):  # what is left is in the text already
            word = self._stood
            self._compose_nothing()
            self._word, self._at = word, [tap.at for tap in taps]
        return True

    def _options(self) -> tuple[str, ...]:
        """The words that the taps may mean, best first."""
        if self._reading is None:
            t0 = time.perf_counter()
            self._speller.before = self._said
            self._reading = self._speller.compose(self._taps)
            self._timed("speller", (time.perf_counter() - t0) * 1e3)
        words = self._reading.options
        return tuple(w[0].upper() + w[1:] for w in words) if self._capital else words

    def _put_in(self, char: str, word: str | None = None) -> bool:
        """The composed word goes into the text, and char behind it."""
        options = self._options()
        if not options:
            self._forget()
            return False
        if self._private(ask=True):
            self._refuse()
            return False
        word = word or options[0]
        if word not in options:  # the strip was a tap behind
            options = (word, *options[:2])
        taps, stood, capital = tuple(self._taps), self._stood, self._capital
        if not self._replace(stood, word, char):
            return False
        self._ended(word, char)
        if char:
            self._put = Put(word + char, options, taps, stood, capital)
        return True

    def _ended(self, word: str, char: str) -> None:
        """A whole word was put into the text, and char behind it."""
        self._fresh(sound=char == " ")
        self._say_composed("")
        if char and char in " " + STOPS:
            self._before = _as_it_stands(word, char)
        self._said_before = self._said
        self._say(word)
        if char != " ":
            self._say("")
        self._stopped = bool(char) and char in STOPS

    def _take_out(self, put: Put) -> bool:
        """Delete, right after a word went in."""
        if not self._replace(put.text, put.stood):
            return False
        said = self._said_before
        self._forget()
        self._said = said
        if put.taps:
            self._taps, self._stood, self._capital = list(put.taps), put.stood, put.capital
            self._taken_back = self._watched = True
        return True

    def _put_other(self, put: Put, place: int) -> tuple[bool, str | None]:
        """Another word from the strip in place of the one that went in."""
        self._put = put
        if place >= len(put.options) or self._private(ask=True):
            return False, None
        word, char = put.options[place], put.text[-1]
        if word != put.word:
            tight, own = self._tight, self._own_space
            if not self._replace(put.text, word + char):
                return False, None
            self._said = self._said_before
            self._ended(word, char)
            self._tight, self._own_space = tight, own
            self._put = replace(put, text=word + char)
        return True, word

    # -- drawn words -----------------------------------------------------------

    def _draw(self, points) -> None:
        if not self._welcome(thumb=True):
            return
        if self._scribe is None:
            return self._tell(NO_LIST)
        shift, stopped = self._shift, self._stopped
        if self._taps:
            if not self._put_in(" "):
                return None
        elif self._word and not self._finish(" ", layout.PAD[layout.SPACE]):
            return None
        if self._speller:
            self._speller.before = self._said
        prior = getattr(self._speller, "prior", None)
        t0 = time.perf_counter()
        found = self._scribe.decode(points, k=5, prior=prior)
        self._timed("scribe", (time.perf_counter() - t0) * 1e3)
        if not found:
            self._offer()
            return self._cue(c.Notice("no word there"))
        self._set_shift(False)
        words = [x.word[0].upper() + x.word[1:] if shift else x.word for x in found]
        options = tuple(dict.fromkeys(words))[:3]
        word = options[0]
        if not self._edit(0, " " * stopped + word + " "):  # nobody draws the space after a stop
            return None
        self._ended(word, " ")
        self._own_space, self._put = True, Put(word + " ", options)
        self._show(c.Words(options, 0))
        self._cue(c.Drawn(word, points))
        return None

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
        if self._taps:
            if self._inbox.empty() and (options := self._options()):
                self._show(c.Words(options, 0))
                self._say_composed(options[0])
            return None
        self._say_composed("")
        if self._put:
            if self._speller and self._inbox.empty():
                self._speller.before = self._said
                self._speller.compose(())  # gets ready for the next word while there is time
            chosen = self._put.options.index(self._put.word)
            return self._show(c.Words(self._put.options, chosen))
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

    def _say_composed(self, word: str) -> None:
        if word != self._composed:
            self._composed = word
            self._cue(c.Composing(word))

    def _tell(self, text: str) -> None:
        """Once per field."""
        if self._told != (text, self._focus):
            self._told = text, self._focus
            self._cue(c.Notice(text))

    def _learn(self, word: str, corrected: bool = False) -> None:
        if not LEARNABLE.fullmatch(word.lower()):
            self._kept.add(word)
        word = word.lower()
        if not self._cfg.learn or not self._speller or len(word) < 2:
            return
        if LEARNABLE.fullmatch(word) and (corrected or not self._speller.known(word)):
            self._speller.learn(word)
            if self._scribe:
                self._scribe.learn(word)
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
