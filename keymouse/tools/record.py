"""Record real sweeps to measure and tune the word decoder with.

    python -m keymouse.tools.record --mouse [--count 50]     drag over the letters
    python -m keymouse.tools.record --air                    pinch and sweep in front of the webcam
    python -m keymouse.tools.record --mouse --spell circle   teach a spell your way of drawing it

Draw the word at the top. Backspace, a right click or a middle pinch takes the last one back.
Everything lands in ~/.keymouse/recordings, for score.py to read. The webcam picture is not saved,
and the real mouse is never touched.
"""

import argparse
import json
import math
import random
import sys
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from keymouse import config
from keymouse.config import Config
from keymouse.contracts import DeleteWord, HudFrame, Mode, StrokeDone
from keymouse.layout import KEYS, SPECIALS, STAR, Board, key_at
from keymouse.reflex.machine import Reflex
from keymouse.scribe.decoder import Scribe, letters_of, write_whole
from keymouse.scribe.spells import Spellbook

POOL = 1000  # prompts come from this many of the most common words
PROMPT_SEED = 7  # always the same order, so that recordings of different days compare


def prompts(scribe: Scribe) -> list[str]:
    """Common words in a fixed order: short, middling and long ones take turns."""
    common = sorted(range(len(scribe.words)), key=lambda i: -scribe.logf[i])
    by_length: list[list[str]] = [[], [], []]
    seen = set()
    for i in common:
        word, path = scribe.words[i], letters_of(scribe.words[i])
        # Of words that share a path only the first can come out on top. Single-key paths and
        # chat scraps ("th", "de") are nothing anyone would sweep.
        if path not in seen and len(word) >= 3:
            seen.add(path)
            by_length[(len(path) > 4) + (len(path) > 6)].append(word)
        if len(seen) == POOL:
            break
    rng = random.Random(PROMPT_SEED)
    for words in by_length:
        rng.shuffle(words)
    turns = min(map(len, by_length))
    return [words[i] for i in range(turns) for words in by_length]


class Session:
    """The words to draw and what was drawn so far, saved after every sweep."""

    def __init__(self, words: Sequence[str], source: str, scribe: Scribe, path: Path):
        self.words, self.source, self.scribe, self.path = words, source, scribe, path
        self.rows: list[dict] = []
        self.guesses: list[str] = []

    @property
    def done(self) -> bool:
        return len(self.rows) == len(self.words)

    @property
    def prompt(self) -> str:
        return "" if self.done else self.words[len(self.rows)]

    def add(self, points: np.ndarray) -> bool:
        """False when that was no sweep, or there is nothing left to record."""
        if self.done or self.scribe.is_tap(points):
            return False
        self.guesses = [c.word for c in self.scribe.decode(points)]
        self.rows.append(
            {
                "word": self.prompt,
                "points": np.round(points, 3).tolist(),
                "source": self.source,
                "timestamp": time.time(),
            }
        )
        self._save()
        return True

    def undo(self) -> None:
        self.rows.pop()
        self.guesses = []
        self._save()

    def _save(self) -> None:
        lines = "".join(json.dumps(row) + "\n" for row in self.rows)
        write_whole(self.path, lambda f: f.write(lines.encode()))


def recorded(folder: Path) -> int:
    """How many sweeps there are already: the next session goes on with fresh words."""
    return sum(len(f.read_text("utf-8").splitlines()) for f in folder.glob("*.jsonl"))


def air_frames(looks: Iterable, cfg: Config, screen: tuple[int, int]) -> Iterator[tuple]:
    """(events, HudFrame) per camera frame, from a reflex that never leaves the keyboard."""
    reflex = Reflex(cfg, screen)
    for look in looks:
        # Straight to typing, and back to it after a fist or a lost hand.
        reflex.mode = Mode.TYPE
        yield reflex.update(look.t_ms, look.hand)


class Recorder(QWidget):
    """The keyboard, a word to draw, and the light you draw it with."""

    seen = Signal(object)  # HudFrame, from the camera thread
    swept = Signal(object)  # points in key widths
    regretted = Signal()
    failed = Signal(str)

    def __init__(self, session: Session | None, spell: tuple[Spellbook, str] | None, air: bool):
        super().__init__()
        self.session, self.spell, self.air = session, spell, air
        self.note = ""
        self.trail: list[tuple[float, float]] = []
        self.pen: tuple[float, float] | None = None
        self.setWindowTitle("KEYMOUSE recorder")
        self.setStyleSheet("background: #05060A")
        self.resize(1000, 620)
        self.seen.connect(self._on_seen)
        self.swept.connect(self.finish)
        self.regretted.connect(self.undo)
        self.failed.connect(self._on_failed)

    @property
    def board(self) -> Board:
        pitch = min(self.width() / 11.5, self.height() / 7)
        return Board(self.width() / 2 - 4.5 * pitch, self.height() - 4 * pitch, pitch)

    # -- drawing done ------------------------------------------------------

    def finish(self, points: np.ndarray) -> None:
        self.trail = []
        if self.spell:
            self._learn(points)
        elif self.session.add(points):
            guesses = self.session.guesses
            self.note = "read as: " + "  ".join(guesses) if guesses else "read as nothing"
        else:
            self.note = "" if self.session.done else "too short, once more"
        self.update()

    def _learn(self, points: np.ndarray) -> None:
        book, name = self.spell
        if len(points) == 0 or key_at(tuple(points[0])) != STAR:
            self.note = "begin on the star"
            return
        try:
            book.record(name, points)
            self.note = f"learned {name}. Draw again to replace it, or close the window."
        except ValueError as e:
            self.note = str(e)

    def undo(self) -> None:
        if self.session and self.session.rows:
            self.session.undo()
            self.note = "took the last one back"
            self.update()

    # -- the mouse ---------------------------------------------------------

    def mousePressEvent(self, event):
        if self.air:
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.undo()
        elif event.button() == Qt.MouseButton.LeftButton:
            self.trail = [self._keys(event)]

    def mouseMoveEvent(self, event):
        if self.trail and not self.air:
            self.trail.append(self._keys(event))
            self.update()

    def mouseReleaseEvent(self, event):
        if self.trail and not self.air and event.button() == Qt.MouseButton.LeftButton:
            self.finish(np.array(self.trail))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Backspace:
            self.undo()
        elif event.key() == Qt.Key.Key_Escape:
            self.close()

    def _keys(self, event) -> tuple[float, float]:
        return self.board.to_keys((event.position().x(), event.position().y()))

    # -- the hand ----------------------------------------------------------

    def _on_seen(self, frame: HudFrame) -> None:
        self.pen = frame.pen
        self.trail = [] if frame.stroke is None else [tuple(p) for p in frame.stroke]
        self.update()

    def _on_failed(self, why: str) -> None:
        self.note = why
        self.update()

    # -- paint -------------------------------------------------------------

    def paintEvent(self, _):
        # Here and not above: the fonts need a running QApplication.
        from keymouse.halo.theme import AURUM, FROST, KEY, WHISPER, WORD, font

        board = self.board
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        def write(text, at, style, px, color, alpha=1.0):
            p.setOpacity(alpha)
            p.setFont(font(style, px))
            p.setPen(color)
            x, y = at
            p.drawText(QRectF(x - 600, y - 60, 1200, 120), Qt.AlignmentFlag.AlignCenter, text)

        for name, at in KEYS.items():
            write(name, board.to_screen(at), KEY, board.pitch * 0.42, FROST, 0.75)

        x, y = board.to_screen(SPECIALS[STAR])
        long, short = board.pitch * 0.24, board.pitch * 0.07
        spikes = [(long if i % 2 == 0 else short, i * math.pi / 4) for i in range(8)]
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(FROST)
        p.drawPolygon([QPointF(x + r * math.cos(a), y + r * math.sin(a)) for r, a in spikes])

        middle, unit = self.width() / 2, self.height() / 100
        write(self._headline(), (middle, unit * 13), WORD, board.pitch * 0.6, AURUM)
        write(self.note, (middle, unit * 24), WHISPER, board.pitch * 0.26, FROST, 0.8)
        write(self._footline(), (middle, unit * 95), KEY, board.pitch * 0.18, FROST, 0.5)

        p.setOpacity(1.0)
        if len(self.trail) > 1:
            p.setPen(QPen(FROST, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawPolyline([QPointF(*board.to_screen(q)) for q in self.trail])
        if self.pen:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(FROST)
            p.drawEllipse(QPointF(*board.to_screen(self.pen)), 6, 6)

    def _headline(self) -> str:
        if self.spell:
            return f"from the star, draw: {self.spell[1]}"
        return "done, thank you" if self.session.done else self.session.prompt

    def _footline(self) -> str:
        if self.spell:
            return "Esc closes"
        return f"{len(self.session.rows)} of {len(self.session.words)}    Backspace: take back"


def follow_hand(recorder: Recorder, cfg: Config, screen: tuple[int, int], stop: threading.Event):
    """The camera thread: hand in, signals out."""
    from keymouse.eyes.camera import Camera
    from keymouse.eyes.landmarker import watch

    camera = Camera(cfg.camera)
    try:
        for events, frame in air_frames(watch(camera, cfg, lambda: False, stop), cfg, screen):
            recorder.seen.emit(frame)
            for event in events:
                if isinstance(event, StrokeDone):
                    recorder.swept.emit(event.stroke.points)
                elif isinstance(event, DeleteWord):
                    recorder.regretted.emit()
    except Exception as e:  # shown in the window: a silent dead camera looks like a frozen one
        recorder.failed.emit(f"the camera stopped: {e}")
        raise
    finally:
        camera.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record sweeps for the word decoder.")
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--mouse", action="store_true", help="draw with the mouse")
    how.add_argument("--air", action="store_true", help="draw in the air")
    parser.add_argument("--count", type=int, default=50, help="how many words")
    parser.add_argument("--spell", metavar="NAME", help="record this spell instead of words")
    args = parser.parse_args(argv)

    cfg = config.load()
    if args.spell and args.spell not in cfg.spells:
        parser.error(f"no spell called {args.spell!r}; the config has {', '.join(cfg.spells)}")
    session = spell = None
    if args.spell:
        spell = Spellbook(cfg), args.spell
    else:
        source = "air" if args.air else "mouse"
        scribe = Scribe(cfg.scribe, config.HOME / "cache")
        folder = config.HOME / "recordings"
        words, start = prompts(scribe), recorded(folder)
        todo = [words[(start + i) % len(words)] for i in range(max(1, args.count))]
        name = f"{source}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        session = Session(todo, source, scribe, folder / name)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    recorder = Recorder(session, spell, args.air)
    recorder.show()
    stop = threading.Event()
    camera_thread = None
    if args.air:
        size, dpr = app.primaryScreen().size(), app.primaryScreen().devicePixelRatio()
        screen = round(size.width() * dpr), round(size.height() * dpr)
        camera_thread = threading.Thread(
            target=follow_hand, args=(recorder, cfg, screen, stop), name="air", daemon=True
        )
        camera_thread.start()
    app.exec()
    stop.set()
    if camera_thread:
        camera_thread.join(5)
    if session and session.rows:
        print(f"{len(session.rows)} sweeps saved to {session.path}")
        print("Score them with: python -m keymouse.tools.score")
    return 0


if __name__ == "__main__":
    sys.exit(main())
