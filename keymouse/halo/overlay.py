"""The window made of light: always on top, never in the way, never in focus.

Any thread may push hand frames and cues. Only the Qt thread draws, only while something moves,
and only the part of the screen that changed. Asleep and still means no paint events at all.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from keymouse import contracts as c
from keymouse import layout
from keymouse.config import Config
from keymouse.eyes.camera import now_ms
from keymouse.halo.effects import Bloom, Comet, Resolve, Sigil, Sparks
from keymouse.halo.hand import INDEX, Ghost, Outline, Pulse, Ring
from keymouse.halo.keys import Keyboard, Murmur, Orbs, Whisper
from keymouse.halo.sound import Chimes
from keymouse.halo.theme import AURUM, FROST, SCRIM, clamp

GLIDE_MS = 70.0  # the hand travels instead of jumping when its anchor changes meaning


class Mark(NamedTuple):
    """One thing on screen. Equal looks in the same place are the same light: no repaint."""

    x: float  # bounding box, device pixels
    y: float
    w: float
    h: float
    look: object  # a pixmap, or for pen work anything hashable that describes it
    alpha: float
    add: bool


class Scene:
    """One frame as a list of marks. Callers speak logical pixels."""

    def __init__(self, dpr: float):
        self.dpr = dpr
        self.marks: list[Mark] = []
        self._pen_work: dict[Mark, Callable[[QPainter], None]] = {}

    def sprite(self, pix: QPixmap, x, y, alpha=1.0, scale=1.0, add=False, snap=False) -> None:
        """Centred on (x, y). snap puts it exactly on the pixel grid, for text at rest."""
        if alpha < 0.004:
            return
        w, h = pix.width() * scale, pix.height() * scale
        left, top = x * self.dpr - w / 2, y * self.dpr - h / 2
        if snap or add:  # soft light does not need sub-pixel positions
            left, top = round(left), round(top)
        else:
            left, top = round(left * 8) / 8, round(top * 8) / 8
        self.marks.append(Mark(left, top, w, h, pix, round(min(alpha, 1.0), 3), add))

    def stamps(self, pixmaps: list[QPixmap], points: np.ndarray, alphas: np.ndarray) -> None:
        """Many soft lights at once, added on top of everything."""
        half = np.array([p.width() for p in pixmaps]) / 2  # lights are square
        corners = np.rint(points * self.dpr - half[:, None]).tolist()
        rows = zip(pixmaps, corners, np.round(alphas, 2).tolist(), half.tolist(), strict=True)
        self.marks += [Mark(x, y, h * 2, h * 2, p, a, True) for p, (x, y), a, h in rows if a > 0]

    def lines(self, ends, ink: QColor, width: float, alpha: float) -> None:
        """Separate thin lines, one row (x0, y0, x1, y1) each."""
        ends = np.round(np.asarray(ends, float).reshape(-1, 4) * self.dpr, 1)
        if alpha >= 0.004 and len(ends):
            self._pens(
                ends.reshape(-1, 2),
                ink,
                width,
                alpha,
                lambda p: p.drawLines([QLineF(*e) for e in ends.tolist()]),
            )

    def thread(self, points, ink: QColor, width: float, alpha: float) -> None:
        """One continuous thin line through (n, 2) points.

        Its ends are cut flat, so that pieces can meet. No shade: trails run over the scrim.
        """
        points = np.round(np.asarray(points, float) * self.dpr, 1)
        if alpha >= 0.004 and len(points) > 1:
            self._pens(
                points,
                ink,
                width,
                alpha,
                lambda p: p.drawPolyline(QPolygonF([QPointF(*q) for q in points.tolist()])),
                bare=True,
            )

    def arcs(self, x, y, radius, arcs, ink: QColor, width: float, alpha: float) -> None:
        """Pieces of one circle, each (start, span) in sixteenths of a degree."""
        if alpha < 0.004 or radius <= 0:
            return
        x, y, r = (round(float(v) * self.dpr, 1) for v in (x, y, radius))
        circle = QRectF(x - r, y - r, r * 2, r * 2)

        def draw(p: QPainter) -> None:
            for start, span in arcs:
                p.drawArc(circle, start, span)

        corners = np.array([(x - r, y - r), (x + r, y + r)])
        self._pens(corners, ink, width, alpha, draw, tuple(arcs))

    def _pens(self, points, ink: QColor, width: float, alpha: float, draw, more=(), bare=False):
        """Pen work: first a wider pass of shade so that it shows on white, then the light.

        points span the drawing; together with `more` they say everything draw() will do.
        """
        alpha, width = round(clamp(alpha), 3), round(width, 2)
        light, shade = (ink, alpha, width), (SCRIM, 0.33 * alpha, width + 3)
        passes = (light,) if bare else (shade, light)
        cap = Qt.PenCapStyle.FlatCap if bare else Qt.PenCapStyle.RoundCap

        def paint(p: QPainter) -> None:
            for color, a, w in passes:
                color = QColor(color)
                color.setAlphaF(a)
                solid, join = Qt.PenStyle.SolidLine, Qt.PenJoinStyle.RoundJoin
                p.setPen(QPen(color, w * self.dpr, solid, cap, join))
                draw(p)

        pad = (width + 4) * self.dpr
        (x0, y0), (x1, y1) = points.min(axis=0).tolist(), points.max(axis=0).tolist()
        box = x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
        look = points.tobytes(), more, ink.rgba(), width
        mark = Mark(*box, look, alpha, False)
        self.marks.append(mark)
        self._pen_work[mark] = paint

    def changed(self, before: "Scene") -> QRect:
        """The box around everything that differs, in device pixels."""
        box = set(before.marks) ^ set(self.marks)
        if not box:
            return QRect()
        left = math.floor(min(b[0] for b in box)) - 1
        top = math.floor(min(b[1] for b in box)) - 1
        right = math.ceil(max(b[0] + b[2] for b in box)) + 1
        bottom = math.ceil(max(b[1] + b[3] for b in box)) + 1
        return QRect(left, top, right - left, bottom - top)

    def paint(self, p: QPainter, clip: QRect) -> None:
        """Draw what touches clip (device pixels) with a painter fresh from Qt."""
        p.scale(1 / self.dpr, 1 / self.dpr)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        over = QPainter.CompositionMode.CompositionMode_SourceOver
        plus = QPainter.CompositionMode.CompositionMode_Plus
        x0, y0, x1, y1 = clip.left(), clip.top(), clip.right() + 1, clip.bottom() + 1
        adding = False
        for mark in self.marks:
            x, y, w, h, look, alpha, add = mark
            if x >= x1 or y >= y1 or x + w <= x0 or y + h <= y0:
                continue
            if add != adding:
                p.setCompositionMode(plus if add else over)
                adding = add
            pen_work = self._pen_work.get(mark) if type(look) is tuple else None
            p.setOpacity(1.0 if pen_work else alpha)
            if pen_work:
                pen_work(p)
            elif w == look.width():
                p.drawPixmap(QPointF(x, y), look)
            else:
                p.drawPixmap(QRectF(x, y, w, h), look, QRectF(look.rect()))


class Halo(QWidget):
    """push(), cue(), blink() and screen_px are for any thread; everything else belongs to Qt's."""

    _pushed = Signal()
    _cued = Signal(object)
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
        self._ghost = Ghost(self._cfg.halo.hand_px, camera.width / camera.height, dpr)
        self._ring = Ring(dpr)
        self._keys = Keyboard(self.board, dpr)
        self._comet = Comet(self.board, dpr)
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
        if frame.mode is not self._mode:
            self._change_mode(frame.mode, now)
        self._read(frame, now)
        self._run(now)

    def _change_mode(self, new: c.Mode, now: float) -> None:
        old, self._mode = self._mode, new
        self._glide = GLIDE_MS
        if new is c.Mode.TYPE:
            self._hang(self._next_top)
            self._next_top = False
        self._keys.show(new is c.Mode.TYPE, self._ghost.palm(now), now)
        if old is c.Mode.TYPE:
            self._comet.spend()
            self._keys.cool()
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
            if self._orbs:
                self._orbs.approach(f.pen, now)

    def _pointer(self, f: c.HudFrame, hand) -> tuple[float, float] | None:
        """Where the tip of the index finger belongs, in logical pixels."""
        spot = None
        if f.mode is c.Mode.POINT and f.cursor is not None:
            spot = f.cursor[0] / self._dpr, f.cursor[1] / self._dpr
        elif f.mode is c.Mode.TYPE and f.pen is not None:
            spot = self.board.to_screen(f.pen)
        elif hand is not None:  # nothing is pointed at yet: where the cursor would start
            x, y = hand[INDEX, :2]
            (left, right), (top, bottom) = self._cfg.reach.x, self._cfg.reach.y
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
        at = self.width() / 2, self.height() * 0.88
        if self._mode is c.Mode.TYPE:
            hangs_high = self.board != self._board_at(False)
            at = self.board.to_screen((4.5, 4.6 if hangs_high else layout.SUGGEST_ROW - 0.5))
        self._murmur = Murmur(text, at, self.width() * 0.8, self.board.pitch, self._dpr, now)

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
                self._passing.append(Bloom(self.board.to_screen(at), key, dpr, now))
                self._chimes.play("tap")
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
        _, usual = self._board_at(False).to_screen((0, -1.6))
        tall = bottom - top > self.height() * 0.45  # a whole page: no side is free
        high = bottom > usual and not tall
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
            self.board = self._comet.board = self._whisper.board = board
            self._keys.move(board)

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
        parts = [self._ghost, self._ring, self._keys, self._comet, self._whisper]
        if self._orbs:
            parts.append(self._orbs)
        return (
            now < self._blind_until
            or bool(self._passing or self._leaving or self._murmur)
            or any(part.moving(now) for part in parts)
        )

    def _compose(self, now: float) -> Scene:
        scene = Scene(self._dpr)
        self._passing = [e for e in self._passing if now < e.end]
        self._leaving = [o for o in self._leaving if not o.gone(now)]
        if self._murmur and now >= self._murmur.end:
            self._murmur = None
        if now < self._blind_until:
            return scene
        palm = self._ghost.palm(now)
        pen = self._ring.at(now) if self._mode is c.Mode.TYPE else None
        self._keys.follow(palm)
        self._keys.draw(scene, now, None if pen is None else self.board.to_keys(pen), self._key)
        for orbs in (*self._leaving, self._orbs):
            if orbs:
                orbs.draw(scene, now)
        self._whisper.draw(scene, now)
        if self._murmur:
            self._murmur.draw(scene, now)
        self._ghost.draw(scene, now)
        self._comet.draw(scene, now, pen)
        for effect in self._passing:
            effect.draw(scene, now)
        self._ring.draw(scene, now, palm)
        return scene

    def paintEvent(self, event) -> None:
        d, r = self._dpr, event.rect()
        clip = QRectF(r.x() * d, r.y() * d, r.width() * d, r.height() * d).toAlignedRect()
        painter = QPainter(self)
        self._scene.paint(painter, clip)
        painter.end()
