"""What the light is made of: four colours, one typeface, motion curves and baked sprites.

White is you, gold is understanding, ember is letting go. Nothing here draws to the screen: glows
and letters are baked once into premultiplied sprites, sized in device pixels, so that a frame is
only stamping.

Every sprite that must survive a white window carries its own soft shade underneath. Colour never
exceeds alpha in a premultiplied sprite and a saturating add keeps it that way, so glows added
together stay clean over any background.
"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPixmap,
)

FROST = QColor("#EAF6FF")
AURUM = QColor("#FFB347")
EMBER = QColor("#FF5A3C")
SCRIM = QColor("#05060A")
SCRIM_MAX = 0.45
LINE_SCRIM = 0.62  # behind a single line of small text, which has to win over a full page

KEY, WORD, WHISPER = "Medium", "SemiBold", "LightItalic"


# -- motion -----------------------------------------------------------------


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def smooth(x):
    """Ease in and out; works on arrays."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ease_out(x: float) -> float:
    return 1 - (1 - clamp(x)) ** 3


def settle(x: float) -> float:
    """Ease out with a breath of overshoot. Played backwards it leans in before it leaves."""
    x = clamp(x) - 1
    return 1 + x * x * (1.9 * x + 0.9)


class Ramp:
    """A number on its way to another number. Can be turned around at any moment, never jumps."""

    def __init__(self, value: float = 0.0):
        self._from = self.goal = value
        self._t0 = self._ms = 0.0

    def to(self, goal: float, full_ms: float, now: float) -> None:
        """Head for goal at a pace of one unit per full_ms."""
        if goal != self.goal:
            self._from = self.at(now)
            self.goal, self._t0 = goal, now
            self._ms = full_ms * abs(goal - self._from)

    def at(self, now: float) -> float:
        if not self.moving(now):
            return self.goal
        return self._from + (self.goal - self._from) * max(0.0, now - self._t0) / self._ms

    def moving(self, now: float) -> bool:
        return now - self._t0 < self._ms


class Follow:
    """Where to draw a moving thing between two camera frames.

    One camera frame becomes as many even steps as there are draws until the next one, the first
    of them at once: two at 30 frames a second, four at 15. Fewer would stand still in between,
    which the eye sees as stutter. Extrapolating would be quicker, but it overshoots on every
    stop, and a ring that swings past the real cursor looks broken.
    """

    DRAW_MS, STEPS, REST = 1000 / 60, 4, 0.05

    def __init__(self):
        self.goal: np.ndarray | None = None
        self._off = np.zeros(1)
        self._t0 = 0.0
        self._every = 2 * self.DRAW_MS  # between two goals, on average
        self._ms = 1.0  # until the last step
        self._tau = 0.0  # > 0: on a slow glide

    def aim(self, goal, now: float, glide_ms: float = 0.0, steps: int = STEPS) -> None:
        """glide_ms > 0 travels there slowly: for a change of anchor, not for hand motion."""
        goal = np.asarray(goal, float)
        if self.goal is None:
            self._off = np.zeros_like(goal)
        else:
            left = self._left(now)
            gap = clamp(now - self._t0, self.DRAW_MS, self.STEPS * self.DRAW_MS)
            self._every += (gap - self._every) * 0.3
            if glide_ms:
                self._tau = glide_ms
            elif np.abs(left).max() < 2.0:
                self._tau = 0.0
            self._off = left + self.goal - goal
            if not self._tau:
                n = min(steps, max(1, round(self._every / self.DRAW_MS)))
                self._off *= 1 - 1 / n
                self._ms = max(1.0, (n - 1) * self.DRAW_MS)
        self.goal, self._t0 = goal, now

    def _left(self, now: float) -> np.ndarray:
        age = max(0.0, now - self._t0)
        return self._off * (math.exp(-age / self._tau) if self._tau else max(0, 1 - age / self._ms))

    def at(self, now: float) -> np.ndarray:
        left = self._left(now)
        return self.goal + left if np.abs(left).max() > self.REST else self.goal

    def moving(self, now: float) -> bool:
        return self.goal is not None and bool(np.abs(self._left(now)).max() > self.REST)


# -- type -------------------------------------------------------------------


@lru_cache(maxsize=1)
def _families() -> dict[str, str]:
    out = {}
    for style in (KEY, WORD, WHISPER):
        file = Path(__file__).with_name("fonts") / f"ChakraPetch-{style}.ttf"
        ident = QFontDatabase.addApplicationFont(str(file))
        if ident < 0:
            raise RuntimeError(f"cannot load {file.name}")
        out[style] = QFontDatabase.applicationFontFamilies(ident)[0]
    return out


@lru_cache(maxsize=64)
def font(style: str, px: float) -> QFont:
    f = QFont(_families()[style])
    weights = {KEY: QFont.Weight.Medium, WORD: QFont.Weight.DemiBold}
    f.setWeight(weights.get(style, QFont.Weight.Light))
    f.setItalic(style == WHISPER)
    f.setPixelSize(max(1, round(px)))
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


@lru_cache(maxsize=256)
def text_width(text: str, style: str, px: float) -> float:
    return QFontMetricsF(font(style, px)).horizontalAdvance(text)


@lru_cache(maxsize=256)
def text_path(text: str, style: str, px: float) -> QPainterPath:
    """Outlines, centred: x on the advance width, y on the middle of the small letters."""
    path = QPainterPath()
    metrics = QFontMetricsF(font(style, px))
    at = QPointF(-metrics.horizontalAdvance(text) / 2, metrics.xHeight() / 2)
    path.addText(at, font(style, px), text)
    return path


def outline(path: QPainterPath, n: int) -> np.ndarray:
    """n points spread evenly over the contours, in writing order."""
    contours = [
        np.array([(q.x(), q.y()) for q in poly]) for poly in path.toSubpathPolygons() if len(poly)
    ]
    if not contours:
        return np.zeros((n, 2))
    points = np.concatenate(contours)
    steps = np.hypot(*np.diff(points, axis=0).T)
    steps[np.cumsum([len(c) for c in contours])[:-1] - 1] = 0.0  # no light between two contours
    s = np.concatenate([[0.0], np.cumsum(steps)])
    at = np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, points[:, k]) for k in (0, 1)], axis=1)


# -- sprites ----------------------------------------------------------------


def baked(maxsize: int):
    """lru_cache for sprites whose first argument is a QColor, which cannot be a key itself."""

    def wrap(draw):
        inner = lru_cache(maxsize)(lambda rgba, *rest: draw(QColor.fromRgba(rgba), *rest))
        return lambda color, *rest: inner(color.rgba(), *rest)

    return wrap


def rgb(color: QColor) -> np.ndarray:
    return np.array([color.redF(), color.greenF(), color.blueF()], np.float32)


def mix(a: QColor, b: QColor, t: float) -> QColor:
    return QColor.fromRgbF(*(float(v) for v in rgb(a) * (1 - t) + rgb(b) * t))


def _over(top: QColor, alpha: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Premultiplied source-over on an (h, w, 4) float buffer, which is used up."""
    a = alpha[..., None]
    bottom *= 1 - a
    bottom += a * np.append(rgb(top), np.float32(1))
    return bottom


def _clear(shape: tuple[int, int]) -> np.ndarray:
    return np.zeros((*shape, 4), np.float32)


def to_pixmap(rgba: np.ndarray) -> QPixmap:
    """Premultiplied RGBA floats -> pixmap, one to one with the screen's pixels."""
    h, w = rgba.shape[:2]
    data = np.ascontiguousarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8))
    image = QImage(data.data, w, h, w * 4, QImage.Format.Format_RGBA8888_Premultiplied)
    return QPixmap.fromImage(image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied))


def _disc(radius: float, dpr: float) -> np.ndarray:
    """Distance from the centre in units of radius, on a square that just holds the disc."""
    n = max(1, math.ceil(radius * dpr)) * 2 + 1
    axis = (np.arange(n, dtype=np.float32) - (n - 1) / 2) / (radius * dpr)
    return np.hypot(*np.meshgrid(axis, axis))


@baked(512)
def glow(color: QColor, radius: int, dpr: float) -> QPixmap:
    """A soft ball of light, hot in the middle. Stamp it with add=True."""
    fall = np.clip(1 - _disc(radius, dpr), 0, 1)[..., None]
    a = fall**2.6 * 0.62
    tint = rgb(color) * (1 - fall**5) + fall**5
    return to_pixmap(np.concatenate([tint * a, a], axis=2))


@baked(64)
def star(color: QColor, core: float, dpr: float) -> QPixmap:
    """A pin-sharp point with a faint bloom, on a breath of shade that keeps it alive on white."""
    radius = core * 5.5
    r = _disc(radius, dpr) * radius
    shade = np.exp(-((r / (core * 2.0)) ** 2)) * 0.42
    bloom = np.clip(1 - r / radius, 0, 1) ** 3 * 0.34
    point = np.clip((core - r) * dpr + 0.5, 0, 1)
    out = _over(color, bloom, _over(SCRIM, shade, _clear(r.shape)))
    heat = 0.6 if color == FROST else 0.2  # colours stay themselves, only frost burns white
    return to_pixmap(_over(mix(color, QColor("white"), heat), point, out))


@lru_cache(maxsize=32)
def veil(half_w: int, half_h: int, dpr: float, strength: float = SCRIM_MAX) -> QPixmap:
    """The scrim behind one line of text: a flat middle melting out to nothing."""
    w, h = round(half_w * 2 * dpr), round(half_h * 2 * dpr)
    # Worked out small and enlarged: nothing in it is sharp, and a new word is waiting for it.
    x = np.linspace(-1, 1, max(3, w // 4), dtype=np.float32) * half_w
    y = np.linspace(-1, 1, max(3, h // 4), dtype=np.float32)
    end = min(half_h * 1.6, half_w)
    x = np.clip(np.abs(x) - (half_w - end), 0, None) / end
    a = smooth(1 - np.hypot(*np.meshgrid(x, y))).astype(np.float32) * strength
    stretch = Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
    return to_pixmap(_over(SCRIM, a, _clear(a.shape))).scaled(w, h, *stretch)


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    reach = max(1, math.ceil(sigma * 2.5))
    taps = np.exp(-0.5 * (np.arange(reach + 1, dtype=np.float32) / sigma) ** 2)
    taps /= taps[0] + 2 * taps[1:].sum()
    for _ in range(2):
        out = a * taps[0]
        for i in range(1, min(reach, a.shape[0] - 1) + 1):
            out[i:] += a[:-i] * taps[i]
            out[:-i] += a[i:] * taps[i]
        a = np.ascontiguousarray(out.T)
    return a


def bake(path: QPainterPath, color: QColor, dpr: float, bloom: float = 0.0) -> QPixmap:
    """A filled outline with tight shade under it and, optionally, light around it.

    The path's origin lands on the centre of the sprite.
    """
    box = path.boundingRect()
    margin = 14.0
    half_w = math.ceil((max(-box.left(), box.right()) + margin) * dpr)
    half_h = math.ceil((max(-box.top(), box.bottom()) + margin) * dpr)
    image = QImage(half_w * 2, half_h * 2, QImage.Format.Format_Alpha8)
    image.fill(0)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(half_w, half_h)
    p.scale(dpr, dpr)
    p.fillPath(path, QColor("white"))
    p.end()
    raw = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1)
    mask = raw[:, : image.width()].astype(np.float32) / 255

    out = _over(SCRIM, np.clip(_blur(mask, 2.6 * dpr) * 1.5, 0, 0.62), _clear(mask.shape))
    if bloom:
        out = _over(color, np.clip(_blur(mask, 4.5 * dpr) * bloom, 0, 0.8), out)
    return to_pixmap(_over(color, mask, out))


@baked(256)
def word(color: QColor, text: str, style: str, px: float, bloom: float, dpr: float) -> QPixmap:
    return bake(text_path(text, style, px), color, dpr, bloom)
