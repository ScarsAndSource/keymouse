"""One frame of light as a list of marks, so that only what changed needs painting."""

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF

from keymouse.halo.theme import SCRIM, clamp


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
        self._set: frozenset[Mark] | None = None  # the marks, once they are complete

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

    def points(self, pixmaps: list[QPixmap], points: np.ndarray, alphas) -> None:
        """Many small sprites at once, each centred on its point."""
        half = np.array([p.width() for p in pixmaps]) / 2  # they are square
        corners = (np.rint((points * self.dpr - half[:, None]) * 8) / 8).tolist()
        shown = np.round(np.minimum(alphas, 1.0), 3).tolist()
        rows = zip(pixmaps, corners, shown, (half * 2).tolist(), strict=True)
        self.marks += [Mark(x, y, d, d, p, a, False) for p, (x, y), a, d in rows if a >= 0.004]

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
        # Not round: Qt has a quick way for thin straight lines, but only with square ends.
        cap = Qt.PenCapStyle.FlatCap if bare else Qt.PenCapStyle.SquareCap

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
        """The box around everything that differs, in device pixels.

        One box even for two hands far apart: several were measured, and gain nothing.
        """
        box = before._all() ^ self._all()
        if not box:
            return QRect()
        left = math.floor(min(b[0] for b in box)) - 1
        top = math.floor(min(b[1] for b in box)) - 1
        right = math.ceil(max(b[0] + b[2] for b in box)) + 1
        bottom = math.ceil(max(b[1] + b[3] for b in box)) + 1
        return QRect(left, top, right - left, bottom - top)

    def _all(self) -> frozenset[Mark]:
        if self._set is None:
            self._set = frozenset(self.marks)
        return self._set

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
