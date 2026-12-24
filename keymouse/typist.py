"""Turns finished sweeps into text: one thread, one queue, everything in order.

It owns what is known about the text (ledger), the word orbs and the suggestion.
Rule of the house: type first, then tell the halo about it.
"""

import logging
import queue
import threading
import time
from collections.abc import Callable

import numpy as np

from keymouse import contracts as c
from keymouse import layout
from keymouse.config import Config
from keymouse.oracle.policy import close_call

log = logging.getLogger(__name__)

TICK_S = 0.1  # how often an idle typist looks at the focus and the clock
BLINK_MS = 400  # keep the HUD out of screenshots


class Typist:
    def __init__(
        self,
        cfg: Config,
        *,
        touch,
        guard,
        ledger,
        make_scribe: Callable[[], object],  # slow to build, so it is built on our thread
        spellbook,
        cue: Callable[[c.Cue], None],
        blink: Callable[[int], None] = lambda ms: None,
        timed: Callable[[str, float], None] = lambda name, ms: None,
    ):
        self.cfg = cfg
        self.touch, self.guard, self.ledger, self.spellbook = touch, guard, ledger, spellbook
        self.oracle = None  # set by the app: oracle and typist need each other
        self._make_scribe, self._scribe = make_scribe, None
        self._cue, self._blink, self._timed = cue, blink, timed
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._epoch = 0  # bumped by reset(): older strokes in the queue are void
        self._rev = 0  # bumped by every change of the text: tags oracle questions
        self._orbs: tuple[str, ...] = ()
        self._orbs_seq = 0
        self._suggestion = ""
        self._held = ("", "")  # (word, next): what follows an orb not chosen yet
        self._idle_from: float | None = None  # when the text last changed, None once asked
        self._focus = guard.focus_token
        self._thread = threading.Thread(target=self._run, name="typist", daemon=True)

    # -- called from other threads -----------------------------------------

    def start(self):
        self._thread.start()

    def close(self):
        self._inbox.put(None)
        self._thread.join(2)

    def submit(self, event: c.StrokeDone | c.DeleteWord | c.Accept | c.Advice):
        self._inbox.put((self._epoch, event))

    def reset(self):
        """A click, sleep or kill: forget the text, and drop whatever is still queued."""
        self._epoch += 1
        self._inbox.put((self._epoch, None))

    # -- the thread --------------------------------------------------------

    def _run(self):
        self._scribe = self._make_scribe()
        while True:
            try:
                item = self._inbox.get(timeout=TICK_S)
            except queue.Empty:
                item = ()
            if item is None:
                return
            try:
                self.step(item)
            except Exception:
                log.exception("typist")  # one bad sweep must not end typing
                self._forget()

    def step(self, item=()):
        """Handle one queue item, or an idle tick when there is none."""
        self._watch_focus()
        if not item:
            return self._idle()
        epoch, event = item
        if epoch != self._epoch:
            return None
        match event:
            case None:
                self._forget()
            case c.StrokeDone(stroke):
                self._stroke(stroke.points)
            case c.DeleteWord():
                self._delete()
            case c.Accept():
                self._accept()
            case c.Advice():
                self._advice(event)

    def _watch_focus(self):
        """Someone moved the caret or used the real keyboard: our picture of the text is stale."""
        token = self.guard.focus_token
        moved, self._focus = token != self._focus, token
        if (self.ledger.text or self._orbs or self._suggestion) and (
            moved or self.touch.foreign_input()
        ):
            self._forget()

    def _forget(self):
        self.ledger.reset()
        self._changed()
        self._idle_from = None
        self._clear_orbs()

    # -- sweeps and taps ---------------------------------------------------

    def _stroke(self, points: np.ndarray):
        if len(points) == 0:
            return
        start, end = tuple(points[0]), tuple(points[-1])
        orb = layout.orb_at(start, len(self._orbs))
        if orb is not None:
            self._swap(orb)
        elif self._scribe.is_tap(points):
            if key := layout.key_at(end):
                self._key(key)
        elif self._private():
            self._cue(c.Notice("private field: tap letters only"))
        elif layout.key_at(start) == layout.STAR:
            self._spell(points)
        else:
            self._sweep(points)

    def _sweep(self, points: np.ndarray):
        t0 = time.perf_counter()
        found = self._scribe.decode(points, k=layout.MAX_ORBS)
        self._timed("decode", (time.perf_counter() - t0) * 1e3)
        if not found:
            return self._cue(c.Notice("no word there"))
        before = self.ledger.text
        if not self._perform(self.ledger.word(found[0].word)):
            return None
        self._orbs, self._orbs_seq = tuple(f.word for f in found), self._rev
        self._cue(c.WordResolved(self._rev, found[0].word, tuple(found), points))
        if self.oracle and close_call(found, self.cfg.oracle.margin):
            self.oracle.ask(self._rev, before, list(self._orbs))
        return None

    def _key(self, key: str):
        if key == layout.DELETE:
            return self._delete()
        at = {**layout.KEYS, **layout.SPECIALS}[key]
        if key == layout.STAR:
            return self._cue(c.KeyTapped(key, at))
        if self._private():
            # Typed, but never remembered: the ledger is what the oracle gets to see.
            if key == layout.ENTER:
                self.touch.tap_key("enter")
            else:
                self.touch.type_text(" " if key == layout.SPACE else key)
            return None
        if key == layout.ENTER:
            edit = self.ledger.enter()
        elif key == layout.SPACE:
            edit = self.ledger.space()
        elif key in layout.KEYS:
            edit = self.ledger.letter(key)
        else:
            edit = self.ledger.punct(key)
        if self._perform(edit):
            self._clear_orbs()
            self._cue(c.KeyTapped(key, at))
        return None

    def _delete(self):
        word = self.ledger.last_word
        edit = None if self._private() else self.ledger.delete_word()
        if edit is None:  # not our text: one careful backspace, not a guess at a word
            self.touch.backspace(1)
            self._cue(c.KeyTapped(layout.DELETE, layout.SPECIALS[layout.DELETE]))
        elif self._perform(edit):
            self._clear_orbs()
            self._cue(c.WordDeleted(word or ""))

    def _swap(self, orb: int):
        word = self._orbs[orb]
        if word == self.ledger.last_word or not self.ledger.can_swap or self._private():
            return
        hinted, following = self._held
        if self._perform(self.ledger.swap(word)):
            orbs = list(self._orbs)  # the halo trades their places, so must we
            orbs[0], orbs[orb] = orbs[orb], orbs[0]
            self._orbs = tuple(orbs)
            self._cue(c.WordSwapped(self._orbs_seq, word))
            if following and word == hinted:
                self._suggest(following)

    def _spell(self, points: np.ndarray):
        name = self.spellbook.match(points)
        self._cue(c.SpellCast(name, points))
        if name is None:
            return
        chord = self.cfg.spells[name]
        if "print_screen" in chord:
            self._blink(BLINK_MS)
            time.sleep(0.12)  # let the compositor show a frame without us
        self.touch.chord(chord)
        self._forget()  # undo or a dialog may have changed the text under us

    # -- the oracle --------------------------------------------------------

    def _idle(self):
        due = self._idle_from is not None and (
            time.monotonic() - self._idle_from >= self.cfg.oracle.idle_ms / 1000
        )
        if due:
            self._idle_from = None
            if self.oracle and self.ledger.text.strip() and not self._suggestion:
                self.oracle.ask(self._rev, self.ledger.text, [])

    def _advice(self, advice: c.Advice):
        if advice.seq != self._rev:
            return
        if advice.word and advice.word in self._orbs and advice.word != self.ledger.last_word:
            self._cue(c.OrbHint(self._orbs_seq, advice.word))
            self._held = (advice.word, advice.next)  # it continues that word, not the typed one
        elif advice.next:
            self._suggest(advice.next)

    def _suggest(self, text: str):
        self._suggestion = text
        self._idle_from = None
        self._cue(c.Suggested(text))

    def _accept(self):
        text = self._suggestion
        if text and not self._private() and self._perform(self.ledger.accept(text)):
            self._clear_orbs()
            self._cue(c.SuggestionAccepted(text))

    # -- shared ------------------------------------------------------------

    def _perform(self, edit) -> bool:
        """Send one ledger edit to Windows. False means nothing (reliable) was typed."""
        if edit is None:
            return False
        ok = True
        if edit.backspaces or edit.text:
            ok = self.touch.edit(edit.backspaces, edit.text)
        if ok and edit.key:
            ok = self.touch.tap_key(edit.key)
        if not ok:
            if self.touch.blocked:
                self._cue(c.Notice("Windows blocks typing into this window"))
            self._forget()
            return False
        self._changed()
        self._idle_from = time.monotonic()
        return True

    def _private(self) -> bool:
        """Asked twice: a busy app that answers late must not cost a word."""
        return self.guard.refresh() and self.guard.refresh()

    def _changed(self):
        """The text moved on: whatever the oracle is thinking about is void."""
        self._rev += 1
        self._held = ("", "")
        if self.oracle:
            self.oracle.cancel()
        if self._suggestion:
            self._suggestion = ""
            self._cue(c.Suggested(""))

    def _clear_orbs(self):
        if self._orbs:
            self._orbs = ()
            self._cue(c.OrbsCleared())
