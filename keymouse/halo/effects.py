"""Moments that pass: the comet, the word it becomes, sparks, spells and blooms.

Each effect is a pure function of the clock. Nothing is stepped, so a dropped frame costs nothing
but that frame, and the same moment always looks the same.
"""

import math

import numpy as np
from PySide6.QtGui import QColor

from keymouse import layout
from keymouse.halo import theme
from keymouse.halo.theme import AURUM, EMBER, FROST, clamp, ease_out, mix, smooth

STAMP_PX = 6.0  # distance between two stamps along a trail
MAX_STAMPS = 160
PIECE = 60  # points of a smoothed trail drawn as one line

WARMTH = [mix(FROST, AURUM, i / 6) for i in range(7)]


def curve(points: np.ndarray, per_step: int = 6) -> np.ndarray:
    """Catmull-Rom through 30 fps samples, so that a fast sweep bends instead of cornering."""
    if len(points) < 3:
        return points
    p = np.concatenate([2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]])
    a, b, c, d = p[:-3, None], p[1:-2, None], p[2:-1, None], p[3:, None]
    t = (np.arange(per_step) / per_step)[None, :, None]
    q = 2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3
    return np.concatenate([q.reshape(-1, points.shape[1]) / 2, points[-1:]])


def along(points: np.ndarray, n: int) -> np.ndarray:
    """n rows evenly spaced by the arc length of the first two columns."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    at = np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, column) for column in points.T], axis=1)


def length(points: np.ndarray) -> float:
    return float(np.hypot(*np.diff(points[:, :2], axis=0).T).sum())


class Comet:
    """The sweep while it is being drawn: a hot head, a cooling body, a thread that remains."""

    COOL_MS = 210.0
    LINGER_MS = 260.0  # a finished sweep waits this long to be understood

    def __init__(self, board: layout.Board, dpr: float):
        self.board, self.dpr = board, dpr
        self._points: np.ndarray | None = None  # (n, 3): key space and time of arrival
        self._let_go: float | None = None
        self._spent = 0  # length of a sweep that was understood before we saw it end

    def feed(self, stroke: np.ndarray | None, now: float) -> np.ndarray:
        """Take the sweep so far; returns the part that is new, in key widths."""
        none = np.zeros((0, 2))
        if stroke is None or not len(stroke):
            self._spent = 0
            if self._points is not None and self._let_go is None:
                self._let_go = now
            return none
        known = 0 if self._points is None or self._let_go is not None else len(self._points)
        if len(stroke) < max(known, self._spent):  # a new sweep began between two frames
            known = self._spent = 0
        if self._spent:
            return none
        if known == 0:
            self._points, self._let_go = np.zeros((0, 3)), None
        # Older points may be thinned out upstream, so positions are always taken anew.
        times = np.concatenate([self._points[:, 2], np.full(len(stroke) - known, now)])
        self._points = np.column_stack([stroke[:, :2], times])
        fresh = stroke[max(0, known - 1) :, :2]
        return along(fresh, max(2, math.ceil(length(fresh) / 0.2))) if len(fresh) > 1 else fresh

    def spend(self) -> None:
        """Something else has taken over the light."""
        if self._points is not None and self._let_go is None:
            self._spent = len(self._points)
        self._points = None

    def moving(self, now: float) -> bool:
        if self._points is None or not len(self._points):
            return False
        if self._let_go is not None:
            return now - self._let_go < self.LINGER_MS
        return now - self._points[-1, 2] < self.COOL_MS * 5

    def draw(self, scene, now: float, pen) -> None:
        if self._points is None or not len(self._points):
            return
        fade = 1.0
        if self._let_go is not None:
            fade = 1 - (now - self._let_go) / self.LINGER_MS
            if fade <= 0:
                self._points = None
                return
        rows = self._points.copy()
        rows[:, 0], rows[:, 1] = self.board.to_screen(rows[:, :2].T)
        if pen is not None and self._let_go is None:
            rows = self._reel_in(rows, pen)
        line = curve(rows)
        # In pieces, so that far from the hand the thread neither changes nor gets repainted.
        for i in range(0, len(line) - 1, PIECE):
            scene.thread(line[i : i + PIECE + 1, :2], FROST, 1.8, 0.66 * fade)
        hot = line[-max(2, int((now - line[:, 2] < self.COOL_MS * 2.8).sum())) :]
        body = along(hot, int(clamp(length(hot) / STAMP_PX, 2, MAX_STAMPS)))
        heat = np.exp(-(now - body[:, 2]) / self.COOL_MS)
        lights = [
            theme.glow(FROST, r, self.dpr) for r in np.rint(5 + 16 * heat).astype(int).tolist()
        ]
        scene.stamps(lights, body[:, :2], fade * 0.68 * heat)
        # A hand that rests keeps a small head, so the pen never looks lost.
        head = fade * max(float(heat[-1]), 0.35)
        scene.sprite(theme.glow(FROST, 30, self.dpr), *line[-1, :2], head, add=True)

    @staticmethod
    def _reel_in(rows: np.ndarray, pen) -> np.ndarray:
        """End the trail in the ring, which may be drawn a few pixels behind the newest point."""
        gap = math.dist(pen, rows[-1, :2])
        behind = np.hypot(*(rows[:, :2] - rows[-1, :2]).T) > gap
        keep = len(rows) - int(np.argmax(behind[::-1])) if behind.any() else 0
        return np.concatenate([rows[:keep], [[*pen, rows[-1, 2]]]])


class Resolve:
    """The showpiece: the trail runs along its own path and lands as the letters of the word."""

    MS, GLOW_MS = 220.0, 260.0
    N = 230

    def __init__(self, path: np.ndarray, word: np.ndarray, dpr: float, now: float):
        """path and word: points on screen, word in writing order."""
        self._path = along(curve(path), self.N) if len(path) > 1 else np.repeat(path, self.N, 0)
        self._word = word
        across = np.linspace(word[:, 0].min(), word[:, 0].max(), self.N)
        self._ribbon = np.column_stack([across, np.full(self.N, np.median(word[:, 1]))])
        self.dpr, self._t0 = dpr, now
        self._s = np.linspace(0, 1, self.N)
        self.end = now + self.MS + self.GLOW_MS

    def draw(self, scene, now: float) -> None:
        age = now - self._t0
        u = clamp(age / self.MS)
        after = clamp((age - self.MS) / self.GLOW_MS)
        s = self._s
        # The beginning of the sweep leaves first: it is the first letter.
        k = smooth(u * 1.35 - 0.35 * s)
        run = np.clip(s + (1 - s) * 0.30 * smooth(u * 1.3), 0, 1) * (self.N - 1)
        i = np.minimum(run.astype(int), self.N - 2)
        f = (run - i)[:, None]
        on_path = self._path[i] * (1 - f) + self._path[i + 1] * f
        # It flies as one ribbon and unfolds into letters only on arrival.
        target = self._ribbon + (self._word - self._ribbon) * (k**4)[:, None]
        pts = on_path + (target - on_path) * k[:, None]
        radius = np.rint(9 - 5 * k).astype(int)
        alpha = (0.62 - 0.34 * k) * (1 - after) ** 2
        warm = np.rint(np.clip(0.8 * k + 0.6 * u, 0, 1) * 6).astype(int)
        looks = zip(warm.tolist(), radius.tolist(), strict=True)
        lights = [theme.glow(WARMTH[w], r, self.dpr) for w, r in looks]
        scene.stamps(lights, pts, alpha)


class Sparks:
    """A deleted word burns out: a few dozen embers, thrown off its letters."""

    MS = 620.0
    N = 44

    def __init__(self, word: np.ndarray, dpr: float, now: float):
        rng = np.random.default_rng(len(word))
        self._from = word[rng.integers(0, len(word), self.N)]
        middle = word.mean(axis=0)
        out = (self._from - middle) * (1.1, 3.0)
        self._speed = out + rng.normal(0, 70, (self.N, 2)) + (0, -70)
        self._life = rng.uniform(0.45, 1.0, self.N)
        self._size = rng.uniform(1.0, 1.9, self.N)
        self.dpr, self._t0 = dpr, now
        self.end = now + self.MS

    def draw(self, scene, now: float) -> None:
        t = (now - self._t0) / 1000
        drag = 5.0
        pts = self._from + self._speed * (1 - math.exp(-drag * t)) / drag + (0, 210 * t * t)
        left = np.clip(1 - t * 1000 / (self.MS * self._life), 0, 1)
        for (x, y), a, size in zip(pts.tolist(), left.tolist(), self._size.tolist(), strict=True):
            if a > 0:
                core = round(size * (0.5 + 0.5 * a) * 4) / 4
                scene.sprite(theme.star(EMBER, core, self.dpr), x, y, min(1.0, a * 1.6))
        if t < 0.12:
            for x, y in self._from[::2].tolist():
                glow = theme.glow(EMBER, 13, self.dpr)
                scene.sprite(glow, x, y, 0.5 * (1 - t / 0.12), add=True)


class Sigil:
    """A spell: the drawn path flares gold and rises away. Unknown, it crumbles to frost."""

    def __init__(self, path: np.ndarray, known: bool, dpr: float, now: float):
        self._line = along(curve(path), int(clamp(length(path) / STAMP_PX, 40, MAX_STAMPS)))
        rng = np.random.default_rng(len(self._line))
        self._drift = rng.normal(0, 1, self._line.shape)
        self._late = rng.uniform(0, 1, len(self._line))
        self._known, self.dpr, self._t0 = known, dpr, now
        self._ms = 820.0 if known else 560.0
        self.end = now + self._ms

    def draw(self, scene, now: float) -> None:
        u = (now - self._t0) / self._ms
        if self._known:
            self._flare(scene, u)
        else:
            self._crumble(scene, u)

    def _flare(self, scene, u: float) -> None:
        burn = clamp(u / 0.12) * (1 - float(smooth((u - 0.30) / 0.5)))
        away = smooth((u - 0.32 - 0.25 * self._late) / 0.43)
        pts = self._line + self._drift * (away * 16)[:, None] - (0, 1) * (away * 46)[:, None]
        if burn > 0:
            scene.thread(self._line, mix(AURUM, QColor("white"), 0.35), 2.4, burn)
        hot, small = theme.glow(AURUM, 15, self.dpr), theme.glow(AURUM, 5, self.dpr)
        flare = 1 + 0.6 * math.exp(-(((u - 0.12) / 0.08) ** 2))
        scene.stamps([hot] * len(pts), pts, 0.28 * burn * flare * (1 - away))
        scene.stamps([small] * len(pts), pts, clamp(u / 0.12) * (1 - away))

    def _crumble(self, scene, u: float) -> None:
        fall = np.clip((u - 0.35 * self._late) / 0.65, 0, 1)
        pts = self._line + self._drift * (fall * 7)[:, None] + (0, 1) * (fall**2 * 40)[:, None]
        for i in range(0, len(pts), 2):
            a = 1 - float(fall[i])
            if a > 0:
                star = theme.star(FROST, 1.0 + 0.5 * (i % 4 == 0), self.dpr)
                scene.sprite(star, *pts[i].tolist(), a * 0.85)


class Bloom:
    """A tapped key opens for a moment."""

    MS = 360.0

    def __init__(self, at: tuple[float, float], key: str, dpr: float, now: float):
        self._at, self.dpr, self._t0 = at, dpr, now
        self._ink = EMBER if key == layout.DELETE else AURUM
        self.end = now + self.MS

    def draw(self, scene, now: float) -> None:
        u = (now - self._t0) / self.MS
        fade = (1 - u) ** 2
        size = 0.55 + 0.45 * ease_out(u)
        scene.sprite(theme.glow(self._ink, 44, self.dpr), *self._at, fade * 0.8, size, add=True)
