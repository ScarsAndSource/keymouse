"""The window made of light: always on top, never in the way, never in focus.

Any thread may push hand frames and cues. Only the Qt thread draws, only while something moves,
and only the part of the screen that changed. Asleep and still means no paint events at all.
"""

import math
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QPainter
from PySide6.QtWidgets import QWidget

from keymouse import contracts as c
from keymouse import layout
from keymouse.config import Config
from keymouse.eyes.camera import now_ms
from keymouse.halo.card import Card
from keymouse.halo.effects import Bloom, Comet, Resolve, Sigil, Sparks
from keymouse.halo.hand import INDEX, Edge, Ghost, Outline, Pulse, Push, Ring, Second, Tips
from keymouse.halo.keys import Keyboard, Murmur, Orbs, Strip, Undo, Whisper
from keymouse.halo.scene import Scene
from keymouse.halo.sound import Chimes
from keymouse.halo.theme import AURUM, FROST, clamp
from keymouse.reflex.reach import pointing_box

GLIDE_MS = 70.0  # the hand travels instead of jumping when its anchor changes meaning


class Halo(QWidget):
    """push(), cue(), help(), blink() and screen_px are for any thread, the rest is Qt's."""

    _pushed = Signal()
    _cued = Signal(object)
    _helped = Signal(object)
    _blinked = Signal(int)

    def __init__(
        self,
        cfg: Config,
        clock: Callable[[], float] = now_ms,
        stage: tuple[int, int] | None = None,
    ):
        """stage: a fixed size in logical pixels, for drawing somewhere else than on a screen."""
        flags = Qt.WindowType
        super().__init__(
            None,
            flags.FramelessWindowHint
            | flags.WindowStaysOnTopHint
            | flags.Tool
            | flags.WindowTransparentForInput
            | flags.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._cfg, self._clock = cfg, clock
        self._reach = pointing_box(cfg)
        self._chimes = Chimes(cfg.halo)
        self._slot: c.HudFrame | None = None
        self._blind_until = -math.inf
        self._timer = QTimer(self, timerType=Qt.TimerType.PreciseTimer)
        self._timer.setInterval(max(1, round(1000 / cfg.halo.fps)))
        self._timer.timeout.connect(self._tick)
        self.screen_px = (0, 0)  # physical; replaced whole, so any thread may read it
        self._built_for = None

        queued = Qt.ConnectionType.QueuedConnection
        self._pushed.connect(self._take_frame, queued)
        self._cued.connect(self._take_cue, queued)
        self._helped.connect(self._take_help, queued)
        self._blinked.connect(self._take_blink, queued)
        self._screen = None
        if stage:
            self.resize(*stage)
            self._lay_out()
        else:
            app = QGuiApplication.instance()
            app.primaryScreenChanged.connect(self._watch_screen)
            self._watch_screen(app.primaryScreen())

    # -- from any thread ---------------------------------------------------

    def push(self, frame: c.HudFrame) -> None:
        self._slot = frame
        self._pushed.emit()

    def cue(self, cue: c.Cue) -> None:
        self._cued.emit(cue)

    def help(self, on: bool | None = None) -> None:
        """Show the card with all gestures, or put it away. None: whichever it is not now."""
        self._helped.emit(on)

    def blink(self, ms: int) -> None:
        """Vanish for a moment, so that a screenshot shows the desktop and not us."""
        self._blinked.emit(ms)

    # -- the screen --------------------------------------------------------

    def _watch_screen(self, screen) -> None:
        news = ("geometryChanged", "physicalDotsPerInchChanged", "logicalDotsPerInchChanged")
        if self._screen is not None:
            for name in news:
                getattr(self._screen, name).disconnect(self._fit_screen)
        self._screen = screen
        if screen is not None:
            for name in news:
                getattr(screen, name).connect(self._fit_screen)
            self._fit_screen()

    def _fit_screen(self, *_) -> None:
        self.setGeometry(self._screen.geometry())
        self._lay_out()

    def resizeEvent(self, event) -> None:
        self._lay_out()

    def _lay_out(self) -> None:
        """Build everything that depends on the screen. Whatever was in the air is gone."""
        dpr, w, h = built_for = self.devicePixelRatioF(), self.width(), self.height()
        if self._built_for == built_for:
            return
        self._built_for, self._dpr = built_for, dpr
        self.screen_px = round(w * dpr), round(h * dpr)
        self.board = layout.Board.for_screen(w, h, self._cfg.halo.keyboard_scale)
        camera = self._cfg.camera
        looks = self._cfg.halo.hand_px, camera.width / camera.height, dpr
        self._ghost = Ghost(*looks)
        self._ring = Ring(dpr)
        self._second = Second(*looks)
        self._push, self._edge = Push(), Edge((w, h), dpr)
        self._tips = Tips(dpr)
        self._missed = False  # no hand in the last camera frame
        self._keys = Keyboard(self.board, dpr)
        self._strip = Strip(self.board, dpr)
        self._undo: Undo | None = None
        self._card: Card | None = None
        self._comet, self._comet2 = Comet(self.board, dpr), Comet(self.board, dpr)  # a hand each
        self._whisper = Whisper(self.board, dpr)
        self._orbs: Orbs | None = None
        self._leaving: list[Orbs] = []
        self._murmur: Murmur | None = None
        self._passing: list = []
        self._mode = c.Mode.ASLEEP
        self._key: str | None = None
        self._next_top = False  # where the keyboard will hang when it comes next
        self._glide = 0.0
        self._scene = Scene(dpr)
        self._keys.bake()
        self.update()

    # -- hand frames -------------------------------------------------------

    def _take_frame(self) -> None:
        frame, self._slot = self._slot, None
        if frame is None:  # a newer frame already took this one's place
            return
        now = self._clock()
        changed = frame.mode is not self._mode
        if changed:
            self._change_mode(frame.mode, now)
        if frame.mode is c.Mode.TYPE:
            other = frame.other
            open_hand = other is not None and other.tips  # its fingertips say enough
            self._second.read(None if open_hand else other, self.board, now)
            self._tips.read((*frame.tips, *(other.tips if other else ())), self.board, now)
        # A single frame without the hand is a slip of the tracker, nothing to see.
        slip = frame.hand is None and frame.mode is not c.Mode.ASLEEP and not self._missed
        self._missed = frame.hand is None
        if changed or not slip:
            self._read(frame, now)
        self._run(now)

    def _change_mode(self, new: c.Mode, now: float) -> None:
        old, self._mode = self._mode, new
        self._glide = GLIDE_MS
        if new is c.Mode.TYPE:
            self._hang(self._next_top)
            self._next_top = False
            if self._murmur:  # it may hang where the keyboard comes
                self._murmur.at = self._quiet_place()
            if self._card:
                self._card.leave(now)
        self._keys.show(new is c.Mode.TYPE, self._ghost.palm(now), now)
        if old is c.Mode.TYPE:
            self._comet.spend()
            self._comet2.spend()
            self._keys.cool()
            self._second.leave(now)
            self._tips.leave(now)
            self._strip.compose(False)
            self._strip.say((), None, now)
            if self._undo:
                self._undo.leave(now)
        if old is c.Mode.TYPE or new is c.Mode.ASLEEP:
            self._clear_orbs(now)
            self._whisper.say("", now)
        if new is c.Mode.ASLEEP:
            self._ghost.fold(now)
            self._ring.show(0.0, now)
            self._chimes.play("sleep")
        elif old is c.Mode.ASLEEP:
            self._chimes.play("wake")
        elif new is c.Mode.TYPE:
            self._chimes.play("summon")

    def _read(self, f: c.HudFrame, now: float) -> None:
        ghost, ring = self._ghost, self._ring
        hand = f.hand if f.hand is not None and np.isfinite(f.hand).all() else None
        at = self._pointer(f, hand)
        typing, awake = f.mode is c.Mode.TYPE, f.mode is not c.Mode.ASLEEP
        assembling = f.hold is not None and f.hold[0] is c.Pose.PALM and not awake
        glide, self._glide = self._glide, 0.0
        self._push.set(f.push if f.scrolling else 0.0, now)
        self._edge.set(f.leaving if awake else None, now)

        ring.charge(f.hold if hand is not None else None, now)
        if awake and at is not None:
            ring.aim(at, now, glide)
            ring.squeeze(f.squeeze, f.down, AURUM if f.scrolling else FROST, now)
            ring.show(0.0 if hand is None else 0.45 if f.parked else 1.0, now)
        elif awake:
            ring.show(0.0, now)

        if hand is not None and at is not None and (awake or assembling):
            ghost.see(hand, at, f.squeeze, now, glide)
            # Asleep it only gets most of the way there: waking up snaps the rest into place.
            ghost.assemble(1.0 if awake else 0.08 + 0.72 * f.hold[1], now)
            ghost.show(0.9 if f.hold else 0.25 if f.parked else 0.7 if typing else 0.9, now)
        elif awake:
            ghost.show(0.0, now)
        else:
            ghost.assemble(0.0, now)

        self._key = f.key if typing else None
        if typing:
            self._keys.sweep(self._comet.feed(f.stroke, now), now)
            drawn = self._comet2.feed(f.other.stroke if f.other else None, now)
            self._keys.sweep(drawn, now)
            if self._orbs:
                self._orbs.approach(f.pen, now)

    def _pointer(self, f: c.HudFrame, hand) -> tuple[float, float] | None:
        """Where the tip of the index finger belongs, in logical pixels."""
        spot = None
        if f.mode is c.Mode.POINT and f.cursor is not None:
            spot = f.cursor[0] / self._dpr, f.cursor[1] / self._dpr
        elif f.mode is c.Mode.TYPE and f.pen is not None:
            spot = self.board.to_screen(f.pen)
        elif f.mode is c.Mode.TYPE:  # an open hand: its fingertips say enough
            pass
        elif hand is not None:  # nothing is pointed at yet: where the cursor would start
            x, y = hand[INDEX, :2]
            (left, right), (top, bottom) = self._reach.x, self._reach.y
            spot = (
                clamp((float(x) - left) / (right - left)) * self.width(),
                clamp((float(y) - top) / (bottom - top)) * self.height(),
            )
        return spot if spot is not None and all(map(math.isfinite, spot)) else None

    # -- cues --------------------------------------------------------------

    def _take_cue(self, cue: c.Cue) -> None:
        now = self._clock()
        if isinstance(cue, c.Notice):
            self._say(cue.text, now)
        elif self._mode is not c.Mode.ASLEEP:
            self._perform(cue, now)
        self._run(now)

    def _say(self, text: str, now: float) -> None:
        room, pitch = self.width() * 0.8, self.board.pitch
        self._murmur = Murmur(text, self._quiet_place(), room, pitch, self._dpr, now)

    def _quiet_place(self) -> tuple[float, float]:
        """Where a notice covers nothing of ours."""
        if self._mode is not c.Mode.TYPE:
            return self.width() / 2, self.height() * 0.88
        hangs_high = self.board != self._board_at(False)
        return self.board.to_screen((4.5, 4.6 if hangs_high else layout.REACH[1] - 0.45))

    def _perform(self, cue: c.Cue, now: float) -> None:
        dpr = self._dpr
        match cue:
            case c.WordResolved(seq, word, candidates, path):
                self._clear_orbs(now)
                words = [word, *(k.word for k in candidates if k.word != word)]
                self._orbs = Orbs(self.board, dpr, seq, words, now)
                self._comet.spend()
                self._keys.understood(word, now)
                if (trail := self._on_screen(path)) is not None:
                    letters = self._orbs.outline(Resolve.N)
                    self._passing.append(Resolve(trail, letters, dpr, now))
                self._chimes.play("word")
            case c.KeyTapped(key, at):
                self._comet.spend()
                self._keys.tap(key, now)
                self._strip.tap(key, now)
                if self._undo:
                    self._undo.tapped(now)
                self._passing.append(Bloom(self.board.to_screen(at), key, dpr, now))
                self._chimes.play("tap")
            case c.Words(options, chosen):
                self._strip.say(options, chosen, now)
            case c.Composing(word):
                self._strip.compose(bool(word))
            case c.Drawn(word, path):
                self._comet.spend()
                self._comet2.spend()
                self._keys.understood(word.lower(), now)
                if (trail := self._on_screen(path)) is not None:
                    letters = self._strip.outline(word, Resolve.N)
                    self._passing.append(Resolve(trail, letters, dpr, now))
                self._chimes.play("word")
            case c.Corrected(old, _):
                key = self._keys.lit(layout.DELETE)
                self._undo = Undo(self.board, self.width(), old, key, dpr, now)
            case c.WordDeleted(word):
                self._orbs, self._leaving = None, []
                if word:
                    letters = Orbs(self.board, dpr, 0, [word], now).outline(400)
                    self._passing.append(Sparks(letters, dpr, now))
                self._chimes.play("delete")
            case c.OrbHint(seq, word):
                if self._orbs and self._orbs.seq == seq:
                    self._orbs.hint(word, now)
            case c.WordSwapped(seq, word):
                self._comet.spend()
                if self._orbs and self._orbs.seq == seq:
                    self._orbs.swap(word, now)
                self._chimes.play("word")
            case c.OrbsCleared():
                self._clear_orbs(now)
            case c.Suggested(text):
                self._whisper.say(text, now)
            case c.SuggestionAccepted(text):
                self._whisper.accept(text, now)
                self._chimes.play("accept")
            case c.SpellCast(name, path):
                self._comet.spend()
                if (trail := self._on_screen(path)) is not None:
                    self._passing.append(Sigil(trail, name is not None, dpr, now))
                self._chimes.play("spell" if name else "delete")
            case c.Clicked(x, y, button):
                self._passing.append(Pulse(x / dpr, y / dpr, now))
                if button == "right":  # two rings, one after the other
                    self._passing.append(Pulse(x / dpr, y / dpr, now + 90))
                self._chimes.play("tap")
            case c.Shifted(on):
                self._keys.shift(on)
            case c.BoxFound():
                self._found(cue, now)

    def _found(self, box: c.BoxFound, now: float) -> None:
        """Show the text box, and keep the keyboard from hanging in front of it."""
        dpr = self._dpr
        left, top = box.left / dpr, box.top / dpr
        right, bottom = left + box.width / dpr, top + box.height / dpr
        self._passing.append(Outline(left, top, right, bottom, now))

        def hidden(high: bool) -> float:
            """How much of the box's height the keyboard would cover."""
            board = self._board_at(high)
            (_, first), (_, last) = (board.to_screen((0, layout.REACH[k])) for k in (1, 3))
            return max(0.0, min(bottom, last) - max(top, first))

        tall = bottom - top > self.height() * 0.45  # a whole page: no side is free
        high = hidden(True) < hidden(False) and not tall
        if self._mode is c.Mode.TYPE:
            self._hang(high)
        else:
            self._next_top = high

    def _board_at(self, top: bool) -> layout.Board:
        size, scale = (self.width(), self.height()), self._cfg.halo.keyboard_scale
        return layout.Board.for_screen(*size, scale, top)

    def _hang(self, top: bool) -> None:
        board = self._board_at(top)
        if board != self.board:
            self.board = self._comet.board = self._comet2.board = self._whisper.board = board
            self._keys.move(board)
            self._strip.move(board)

    def _on_screen(self, path: np.ndarray) -> np.ndarray | None:
        """A sweep in logical pixels, or None when there is nothing to draw."""
        path = np.asarray(path, float)
        if len(path) < 2 or not np.isfinite(path).all():
            return None
        return np.column_stack(self.board.to_screen(path[:, :2].T))

    def _clear_orbs(self, now: float) -> None:
        if self._orbs:
            self._orbs.leave(now)
            self._leaving.append(self._orbs)
            self._orbs = None

    def _take_help(self, on: bool | None) -> None:
        now = self._clock()
        if self._mode is c.Mode.TYPE:  # nothing may hang in front of the keys
            if on is not False:
                self._say("put the keyboard away to see the gestures", now)
        elif on is False or (on is None and self._card and not self._card.leaving(now)):
            if self._card:
                self._card.leave(now)
        else:
            size = self.width(), self.height()
            self._card = Card(self._cfg, size, self._dpr, now)
        self._run(now)

    def _take_blink(self, ms: int) -> None:
        now = self._clock()
        self._blind_until = now + ms
        self._run(now)

    # -- time --------------------------------------------------------------

    def draw_now(self, painter: QPainter) -> None:
        """The whole HUD at this moment of the clock, onto anything. For the demo and the tests."""
        self._tick()
        self._scene.paint(painter, QRect(0, 0, *self.screen_px))

    def _run(self, now: float) -> None:
        """Something happened: draw it at once, and keep time from here.

        Restarting the timer puts the extra draws half way between two camera frames.
        """
        self._tick()
        if self._moving(now):
            self._timer.start()

    def _tick(self) -> None:
        now = self._clock()
        scene = self._compose(now)
        dirty = scene.changed(self._scene)
        self._scene = scene
        if not dirty.isEmpty():
            d = self._dpr
            box = QRectF(dirty.x() / d, dirty.y() / d, dirty.width() / d, dirty.height() / d)
            self.update(box.toAlignedRect())
        if not self._moving(now):
            self._timer.stop()

    def _moving(self, now: float) -> bool:
        parts = [self._ghost, self._ring, self._second, self._keys, self._strip]
        parts += [self._comet, self._comet2, self._whisper, self._push, self._edge, self._tips]
        if self._orbs:
            parts.append(self._orbs)
        return (
            now < self._blind_until
            or bool(self._passing or self._leaving or self._murmur or self._undo or self._card)
            or any(part.moving(now) for part in parts)
        )

    def _compose(self, now: float) -> Scene:
        scene = Scene(self._dpr)
        self._passing = [e for e in self._passing if now < e.end]
        self._leaving = [o for o in self._leaving if not o.gone(now)]
        if self._murmur and now >= self._murmur.end:
            self._murmur = None
        if self._undo and now >= self._undo.end:
            self._undo = None
        if self._card and now >= self._card.end:
            self._card = None
        if now < self._blind_until:
            return scene
        palm = self._ghost.palm(now)
        typing = self._mode is c.Mode.TYPE
        pen = self._ring.at(now) if typing else None
        rings = [p for p in (pen, self._second.pen(now)) if typing and p is not None]
        rings += self._tips.pens(now) if typing else []
        on = {self._key, self._second.key, *self._tips.keys}
        gold = 0.5 * self._strip.gold(now)  # the space bar shines along with the word it will type
        if self._card:
            self._card.draw(scene, now)
        self._keys.follow(palm)
        self._keys.draw(scene, now, [self.board.to_keys(p) for p in rings], on, gold)
        self._strip.draw(scene, now, self._keys.out(now), on)
        if self._undo:
            self._undo.draw(scene, now)
        for orbs in (*self._leaving, self._orbs):
            if orbs:
                orbs.draw(scene, now)
        self._whisper.draw(scene, now)
        if self._murmur:
            self._murmur.draw(scene, now)
        self._second.draw(scene, now)
        self._ghost.draw(scene, now)
        self._comet.draw(scene, now, pen)
        self._comet2.draw(scene, now, self._second.pen(now))
        self._tips.draw(scene, now)
        for effect in self._passing:
            effect.draw(scene, now)
        self._ring.draw(scene, now, palm)
        self._push.draw(scene, now, self._ring.at(now))
        self._edge.draw(scene, now)
        return scene

    def paintEvent(self, event) -> None:
        d, r = self._dpr, event.rect()
        clip = QRectF(r.x() * d, r.y() * d, r.width() * d, r.height() * d).toAlignedRect()
        painter = QPainter(self)
        self._scene.paint(painter, clip)
        painter.end()
