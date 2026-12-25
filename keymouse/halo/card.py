"""The card that shows every gesture, each one drawn as the hand you will see."""

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap

from keymouse.config import Config
from keymouse.contracts import Pose
from keymouse.halo import theme
from keymouse.halo.hand import INDEX, constellation
from keymouse.halo.keys import fit
from keymouse.halo.scene import Scene
from keymouse.halo.theme import AURUM, FROST, SCRIM, smooth
from keymouse.tools import puppet

SIZE = 960.0, 436.0  # drawn at this size, then scaled to the screen
COLUMNS = 5
PALM = 33.0  # length of a drawn palm
DIM = 0.72  # brightness of the second line


def _tiles(cfg: Config) -> list[tuple[str, str, Pose, float, str]]:
    """What it does, how, and the drawing: a pose, how far the fingers are joined, an arrow."""
    keys = "dip the index finger: one exact key"
    hands = "open hands, all fingers" if cfg.typing.all_fingers else keys
    click = "dip the index finger" if cfg.tap.clicks else "join two fingers, let go"
    scroll = "hold two up or down" if cfg.scroll.style == "push" else "join two, move the hand"
    return [
        ("wake", "hold up an open palm", Pose.PALM, 0, ""),
        ("move", "point", Pose.POINT, 0, "ring"),
        ("click", click, Pose.POINT if cfg.tap.clicks else Pose.TWO, 1, "dip" * cfg.tap.clicks),
        ("right click", "join three fingers, let go", Pose.THREE, 1, ""),
        ("scroll", scroll, Pose.TWO, 1, "both"),
        ("rest", "curl the index finger", Pose.OTHER, 0, ""),
        ("keyboard", "hold, or swipe a palm up", Pose.SHAKA, 0, ""),
        ("type", hands, Pose.PALM if cfg.typing.all_fingers else Pose.POINT, 0, "dip"),
        ("find a text box", "hold a thumb up", Pose.THUMB_UP, 0, ""),
        ("sleep", "hold a fist", Pose.FIST, 0, ""),
    ]


class Card:
    """Comes when asked for, goes by itself, and is one picture in between."""

    IN_MS, STAY_MS, OUT_MS = 260.0, 12_000.0, 500.0

    def __init__(self, cfg: Config, screen: tuple[int, int], dpr: float, now: float):
        w, h = screen
        scale = min(w * 0.94 / SIZE[0], h * 0.62 / SIZE[1], 1.5)
        self._look = _picture(cfg, scale, dpr)
        self._at = w / 2, h * 0.45  # above the place where notices appear
        self._t0, self.end = now, now + self.STAY_MS

    def leave(self, now: float) -> None:
        self.end = min(self.end, now + self.OUT_MS)

    def leaving(self, now: float) -> bool:
        return self.end - now <= self.OUT_MS

    def draw(self, scene, now: float) -> None:
        seen = min((now - self._t0) / self.IN_MS, (self.end - now) / self.OUT_MS)
        scene.sprite(self._look, *self._at, float(smooth(seen)), snap=True)


def _hand(scene: Scene, at: tuple[float, float], pose: Pose, join: float, sign: str) -> None:
    """A small hand with its middle at `at`, and what it does: a ring, a dip or a way to move."""
    points = puppet.hand(pose, join=join).image[:, :2] * (1 / puppet.ASPECT, 1.0)
    points = points * PALM / 0.22  # the puppet's palm is 0.22 high
    points += np.array(at) - (points.min(axis=0) + points.max(axis=0)) / 2
    constellation(scene, points, 1.0, np.ones(21), size=0.6)
    x, y = points[INDEX].tolist()
    if sign == "ring":
        scene.arcs(x, y, 9, [(1000, 2400), (3880, 2400)], FROST, 1.3, 0.9)
    elif sign == "dip":
        _arrow(scene, x - 16, y - 2, y + 20)
    elif sign == "both":
        middle = float(points[:, 0].max()) + 16
        _arrow(scene, middle, at[1], at[1] - 22)
        _arrow(scene, middle, at[1], at[1] + 22)


def _arrow(scene: Scene, x: float, start: float, end: float) -> None:
    back = 5 if end < start else -5
    head = [(x, end, x - 4, end + back), (x, end, x + 4, end + back)]
    scene.lines([(x, start, x, end), *head], AURUM, 1.6, 0.95)


def _picture(cfg: Config, scale: float, dpr: float) -> QPixmap:
    unit = scale * dpr
    w, h = SIZE
    pix = QPixmap(round(w * unit), round(h * unit))
    pix.fill(Qt.GlobalColor.transparent)
    scene, texts = Scene(unit), []

    def write(text: str, x: float, y: float, style: str, px: float, ink: QColor, room: float):
        text, px = fit(text, style, px, room)
        texts.append((theme.text_path(text, style, px).translated(x, y), ink))

    dim = QColor(FROST)
    dim.setAlphaF(DIM)
    write("your hand", w / 2, 34, theme.WORD, 21, FROST, w)
    cell = (w - 40) / COLUMNS
    for i, (does, how, pose, join, sign) in enumerate(_tiles(cfg)):
        x, y = 20 + cell * (i % COLUMNS + 0.5), 60 + 170 * (i // COLUMNS)
        _hand(scene, (x, y + 52), pose, join, sign)
        write(does, x, y + 116, theme.WORD, 18, AURUM, cell - 12)
        write(how, x, y + 139, theme.KEY, 13.5, dim, cell - 12)
    stop = cfg.safety.kill_switch.replace("+", " + ")
    write(f"{stop} stops everything", w / 2, h - 24, theme.KEY, 13.5, dim, w)

    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.save()
    p.scale(unit, unit)
    paper = QColor(SCRIM)
    paper.setAlphaF(0.90)
    edge = QColor(FROST)
    edge.setAlphaF(0.16)
    p.setBrush(paper)
    p.setPen(QPen(edge, 1))
    p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 22, 22)
    for path, ink in texts:
        p.fillPath(path, ink)
    p.restore()
    p.scale(unit, unit)
    scene.paint(p, pix.rect())
    p.end()
    return pix
