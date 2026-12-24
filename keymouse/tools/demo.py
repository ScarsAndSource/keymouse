"""The show, without a camera: a synthetic hand plays KEYMOUSE from palm to fist.

    python -m keymouse.tools.demo                         watch it on your screen (Esc leaves)
    python -m keymouse.tools.demo --render docs/demo.gif  draw it into a file, plus hero.png

The hand is a puppet and the chat window is painted. Everything between them is the app itself:
the reflex reads the hand, the scribe reads the sweep, the halo draws. Nothing touches your mouse
or keyboard.
"""

import argparse
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from keymouse import config, layout
from keymouse import contracts as c
from keymouse.reflex.machine import Reflex
from keymouse.tools import puppet

STAGE = (1280, 720)  # logical pixels of a rendered show
GIF_WIDTH = 960
GIF_FRAME_MS = 30
HERO_MS = 6000  # the comet in the middle of the word
HAND_MS = 1000 / 30
SWEEP = "helo"  # one line through h, e, l and o; the double l needs nothing extra
SUGGESTION = "from thin air"
QUESTION = "so, does it work?"
CLOSING_MS = 120  # how long the puppet takes to change its grip


@dataclass(frozen=True)
class Beat:
    """One movement: get to `to` within `ms`, in this pose, with the fingers this far closed."""

    ms: float
    to: tuple[float, float]  # image coordinates
    pose: c.Pose = c.Pose.POINT
    pinch: float = 0.0


def script(cfg: config.Config, chat_at: tuple[float, float]) -> list[Beat]:
    """chat_at: where to click, as a fraction of the screen."""

    def screen(u, v):
        (x0, x1), (y0, y1) = cfg.reach.x, cfg.reach.y
        return x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    def key(name):
        left, top, right, bottom = layout.REACH
        x, y = {**layout.KEYS, **layout.SPECIALS}[name]
        return screen((x - left) / (right - left), (y - top) / (bottom - top))

    pose = c.Pose
    start, chat, rest = screen(0.62, 0.66), screen(*chat_at), screen(0.5, 0.5)
    first, *others = SWEEP
    return [
        Beat(950, start, pose.PALM),
        Beat(250, start),
        Beat(800, chat),
        Beat(250, chat),
        Beat(200, chat, pinch=1),
        Beat(250, chat),
        Beat(650, rest, pose.SHAKA),
        Beat(350, rest),
        Beat(600, key(first)),
        Beat(200, key(first)),
        Beat(220, key(first), pinch=1),
        *(Beat(430, key(k), pinch=1) for k in others),
        Beat(260, key(others[-1]), pinch=1),
        Beat(1700, key(others[-1])),
        Beat(650, key(others[-1]), pose.THUMB_UP),
        Beat(600, key(layout.ENTER)),
        Beat(200, key(layout.ENTER)),
        Beat(150, key(layout.ENTER), pinch=1),
        Beat(600, key(layout.ENTER)),
        Beat(850, key(layout.ENTER), pose.FIST),
    ]


def perform(beats: list[Beat], entry_ms: float = 500) -> Iterator[tuple[float, c.HandFrame | None]]:
    """The script as 30 camera frames a second, with an empty stage before and after."""
    t = 0.0
    while t < entry_ms:
        yield t, None
        t += HAND_MS
    at, pinch, begin = np.array(beats[0].to), 0.0, entry_ms
    for beat in beats:
        start, squeezed = at, pinch
        while t < begin + beat.ms:
            u = (t - begin) / beat.ms
            grip = min(1.0, (t - begin) / CLOSING_MS)
            at = start + (np.array(beat.to) - start) * u * u * (3 - 2 * u)
            pinch = squeezed + (beat.pinch - squeezed) * grip
            sway = 0.002 * np.array((np.sin(t / 310), np.sin(t / 430)))
            yield t, puppet.hand(beat.pose, tuple(at + sway), pinch, t_ms=round(t))
            t += HAND_MS
        at, pinch, begin = np.array(beat.to), beat.pinch, begin + beat.ms
    while t < begin + 1100:
        yield t, None
        t += HAND_MS


class Chat:
    """What the show types into."""

    def __init__(self):
        self.focused = False
        self.text = ""
        self.sent: list[str] = []

    def send(self):
        self.sent.append(self.text)
        self.text = ""


class Director:
    """Stands where the app would: reflex events go to the scribe, and come back as cues."""

    def __init__(self, cfg: config.Config, halo, chat: Chat):
        from keymouse.scribe.decoder import Scribe

        self._halo, self._chat = halo, chat
        self._reflex = Reflex(cfg, halo.screen_px)
        self._scribe = Scribe(cfg.scribe)
        self._suggest_at: float | None = None

    def frame(self, t: float, hand: c.HandFrame | None) -> None:
        events, hud = self._reflex.update(round(t), hand)
        self._halo.push(hud)
        for event in events:
            match event:
                case c.Press(button, x, y):
                    self._chat.focused = True
                    self._halo.cue(c.Clicked(x, y, button))
                case c.StrokeDone(stroke):
                    self._stroke(stroke, t)
                case c.Accept():
                    self._chat.text += " " + SUGGESTION
                    self._halo.cue(c.OrbsCleared())
                    self._halo.cue(c.SuggestionAccepted(SUGGESTION))
        if self._suggest_at is not None and t >= self._suggest_at:
            self._suggest_at = None
            self._halo.cue(c.Suggested(SUGGESTION))

    def _stroke(self, stroke: c.Stroke, t: float) -> None:
        if self._scribe.is_tap(stroke.points):
            key = layout.key_at(tuple(stroke.points[-1]))
            self._halo.cue(c.KeyTapped(key, {**layout.KEYS, **layout.SPECIALS}[key]))
            if key == layout.ENTER:
                self._chat.send()
        elif found := self._scribe.decode(stroke.points, k=layout.MAX_ORBS):
            self._chat.text = found[0].word
            self._halo.cue(c.WordResolved(stroke.seq, found[0].word, tuple(found), stroke.points))
            self._suggest_at = t + 700


# -- the stage ----------------------------------------------------------------


def chat_box(w: float, h: float) -> tuple[float, float, float, float]:
    """x, y, width, height of the chat window."""
    return w * 0.29, h * 0.055, w * 0.42, h * 0.245


def field_at() -> tuple[float, float]:
    """The middle of the text field, as a fraction of the screen."""
    x, y, w, h = chat_box(1, 1)
    return x + w * 0.42, y + h * 0.84


def paint_stage(p, w: int, h: int, chat: Chat, t: float) -> None:
    """A calm desktop with one chat window on it."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter

    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    sky = QLinearGradient(0, 0, w * 0.25, h)
    sky.setColorAt(0, QColor("#39465a"))
    sky.setColorAt(1, QColor("#1b222e"))
    p.fillRect(QRectF(0, 0, w, h), sky)

    x, y, bw, bh = chat_box(w, h)
    p.setPen(Qt.PenStyle.NoPen)
    for spread in range(20, 0, -2):
        p.setBrush(QColor(0, 0, 0, 7))
        p.drawRoundedRect(
            QRectF(x, y + 4, bw, bh).adjusted(-spread, -spread, spread, spread), 18, 18
        )
    p.setBrush(QColor("#f4f3f0"))
    p.drawRoundedRect(QRectF(x, y, bw, bh), 12, 12)

    unit = h / 720
    font = QFont("Segoe UI")
    font.setPixelSize(round(16 * unit))
    p.setFont(font)
    metrics = QFontMetricsF(font)
    pad, line = 18 * unit, 34 * unit

    def bubble(text: str, top: float, mine: bool) -> None:
        width = metrics.horizontalAdvance(text) + 28 * unit
        left = x + bw - pad - width if mine else x + pad
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2f6fdb") if mine else QColor("#e3e1dc"))
        p.drawRoundedRect(QRectF(left, top, width, line), line / 2, line / 2)
        p.setPen(QColor("#ffffff") if mine else QColor("#2a2a2c"))
        p.drawText(QRectF(left, top, width, line), Qt.AlignmentFlag.AlignCenter, text)

    bubble(QUESTION, y + 18 * unit, mine=False)
    for i, text in enumerate(chat.sent):
        bubble(text, y + (60 + 40 * i) * unit, mine=True)

    field = QRectF(x + pad, y + bh * 0.72, bw - 2 * pad, bh * 0.22)
    p.setPen(QColor("#2f6fdb") if chat.focused else QColor("#d0cdc6"))
    p.setBrush(QColor("#ffffff"))
    p.drawRoundedRect(field, 8, 8)
    inner = field.adjusted(12 * unit, 0, -12 * unit, 0)
    left_middle = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    p.setPen(QColor("#1d1d1f") if chat.text else QColor("#a09d96"))
    p.drawText(inner, left_middle, chat.text or ("" if chat.focused else "Message"))
    if chat.focused and t % 1000 < 560:
        caret = inner.left() + metrics.horizontalAdvance(chat.text) + 2
        middle = inner.center().y()
        p.fillRect(QRectF(caret, middle - 10 * unit, 1.5, 20 * unit), QColor("#1d1d1f"))


# -- two ways to watch --------------------------------------------------------


def frames(cfg: config.Config, every_ms: float) -> Iterator[tuple[float, object]]:
    """The show as (time, QImage) on a clock that only moves when we say so."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtGui import QFontDatabase, QImage, QPainter

    from keymouse.halo.overlay import Halo

    # Drawing off the screen, Qt does not look for the fonts of Windows by itself.
    QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "")) / "Fonts/segoeui.ttf"))
    now = [0.0]
    halo = Halo(cfg, clock=lambda: now[0], stage=STAGE)
    chat = Chat()
    director = Director(cfg, halo, chat)
    due = 0.0
    for t, hand in perform(script(cfg, field_at())):
        while due < t:
            now[0] = due
            image = QImage(*halo.screen_px, QImage.Format.Format_ARGB32_Premultiplied)
            image.setDevicePixelRatio(halo.devicePixelRatioF())
            p = QPainter(image)
            paint_stage(p, *STAGE, chat, due)
            p.resetTransform()
            halo.draw_now(p)
            p.end()
            yield due, image
            due += every_ms
        now[0] = t
        director.frame(t, hand)
        QCoreApplication.sendPostedEvents(halo)


def render(gif: Path) -> None:
    from PIL import Image

    cfg = config.load(config.DEFAULTS)
    cfg = replace(cfg, halo=replace(cfg.halo, sound=False))
    size = GIF_WIDTH, round(GIF_WIDTH * STAGE[1] / STAGE[0])
    shots = []
    gif.parent.mkdir(parents=True, exist_ok=True)
    for t, image in frames(cfg, GIF_FRAME_MS):
        rgb = image.convertToFormat(image.Format.Format_RGB888)
        raw = np.frombuffer(rgb.constBits(), np.uint8).reshape(rgb.height(), -1)
        full = Image.fromarray(raw[:, : rgb.width() * 3].reshape(rgb.height(), -1, 3).copy())
        shots.append(full.resize(size, Image.Resampling.LANCZOS))
        if abs(t - HERO_MS) < GIF_FRAME_MS / 2:
            full.save(gif.with_name("hero.png"), optimize=True)
    save_gif(shots, gif)
    print(f"{gif}: {len(shots) * GIF_FRAME_MS / 1000:.1f} s, {gif.stat().st_size / 1e6:.1f} MB")


def save_gif(shots: list, gif: Path) -> None:
    from PIL import Image

    # One palette for the whole show, taken from frames all along it: no flicker between frames.
    few = shots[:: max(1, len(shots) // 24)]
    sheet = Image.new("RGB", (few[0].width, few[0].height * len(few)))
    for i, shot in enumerate(few):
        sheet.paste(shot, (0, i * shot.height))
    common = sheet.quantize(256 - 60, method=Image.Quantize.MEDIANCUT).getpalette()
    palette = Image.new("P", (1, 1))
    palette.putpalette([*common[: 3 * (256 - 60)], *_glows()])
    flat = [s.quantize(palette=palette, dither=Image.Dither.NONE) for s in shots]
    flat[0].save(gif, save_all=True, append_images=flat[1:], duration=GIF_FRAME_MS, loop=0)


def _glows() -> list[int]:
    """60 colours from dusk through gold and ember to white: too few pixels to win a vote."""
    from PySide6.QtGui import QColor

    from keymouse.halo.theme import AURUM, EMBER, mix, rgb

    dusk, white = QColor("#151a24"), QColor("white")
    ramps = ((dusk, AURUM, 30), (AURUM, white, 12), (dusk, EMBER, 18))
    colors = [rgb(mix(a, b, (i + 1) / n)) for a, b, n in ramps for i in range(n)]
    return (np.array(colors) * 255).round().astype(int).ravel().tolist()


def watch() -> int:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QPainter
    from PySide6.QtWidgets import QApplication, QWidget

    from keymouse.eyes.camera import now_ms
    from keymouse.halo.overlay import Halo

    app = QApplication(sys.argv[:1])
    cfg = config.load()
    chat, began = Chat(), now_ms()

    class Stage(QWidget):
        def paintEvent(self, event):
            p = QPainter(self)
            paint_stage(p, self.width(), self.height(), chat, now_ms() - began)
            p.end()

        def keyPressEvent(self, event):
            if event.key() == Qt.Key.Key_Escape:
                app.quit()

    stage, halo = Stage(), Halo(cfg)
    director = Director(cfg, halo, chat)
    show = perform(script(cfg, field_at()), entry_ms=900)
    upcoming = [next(show)]

    def step():
        while upcoming[0][0] <= now_ms() - began:
            t, hand = upcoming[0]
            director.frame(began + t, hand)
            try:
                upcoming[0] = next(show)
            except StopIteration:
                return app.quit()
        return stage.update()

    timer = QTimer(timerType=Qt.TimerType.PreciseTimer, interval=8)
    timer.timeout.connect(step)
    stage.showFullScreen()
    halo.show()
    began = now_ms()
    timer.start()
    return app.exec()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--render", type=Path, metavar="GIF", help="draw into a file instead")
    args = parser.parse_args()
    if args.render is None:
        return watch()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = "1.5"  # drawn larger, then scaled down: crisp thin lines
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv[:1])
    render(args.render)
    app.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
