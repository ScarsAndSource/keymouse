"""Two minutes in which KEYMOUSE learns how your ten fingers type.

    python -m keymouse.tools.practice

It shows short sentences. Type them in the air with open hands, as on a real keyboard, and do not
look back: slips are part of what it wants to see. Because it knows what you meant, it finds out
where each finger lands, how far it scatters, which finger types which letter and how deep your taps
are. Nothing is typed into Windows. The result goes to ~/.keymouse/hands.json. The hand points of
the session, with the sentences shown here, are kept beside it, never a picture.
"""

import argparse
import math
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from keymouse import config, habits, layout
from keymouse import contracts as c
from keymouse.habits import COLUMNS, THUMBS, Habit, Habits
from keymouse.scribe.decoder import write_whole

SENTENCES = (
    "the quick brown fox jumps over the lazy dog",
    "please bring my box of jazz music tonight",
    "we have five good reasons to be very happy",
    "kya kar raha hai yaar kal milte hai",
    "what time will you be back from work",
    "just type quickly and do not look back",
)
MISSED = EXTRA = 4.0  # what it costs when a letter has no tap, or a tap no letter
THUMB_FOR_LETTER = FINGER_FOR_SPACE = 6.0
TAUGHT, ASIDE, ELSEWHERE = 0.80, 0.08, 0.01  # share of the taught finger, its neighbours, others
FEW = 5  # taps: with as many of its own as this, a finger is believed half
MIN_TAPS = 40  # in the whole session
MIN_FOUND = 0.6  # share of the letters that must have a tap


@dataclass(frozen=True, slots=True)
class Tap:
    finger: int
    at: tuple[float, float]


@dataclass
class Take:
    """One sentence as it was typed: the frames, to be read again with other settings."""

    text: str
    frames: list = field(default_factory=list)  # (t_ms, hand, other)


# ---------------------------------------------------------------------------
# From taps and the sentence that was meant to habits. Pure.
# ---------------------------------------------------------------------------


def taught(letter: str) -> tuple[float, ...]:
    """How often each finger types this letter, for somebody who learned it and cheats a little."""
    own = next(f for f, letters in enumerate(COLUMNS) if letter in letters)
    row = [ELSEWHERE] * 10
    for f in range(10):
        if f in THUMBS:
            row[f] = 0.0
        elif f == own:
            row[f] = TAUGHT
        elif abs(f - own) == 1 or {f, own} == {3, 6}:  # the index fingers are neighbours too
            row[f] = ASIDE
    total = sum(row)
    return tuple(x / total for x in row)


def cost(tap: Tap, letter: str, ours: Habits) -> float:
    """How unlikely it is that this tap meant this letter."""
    if letter == " ":
        return 0.3 if tap.finger in THUMBS else FINGER_FOR_SPACE
    if tap.finger in THUMBS:
        return THUMB_FOR_LETTER
    habit, (x, y) = ours.fingers[tap.finger], layout.KEYS[letter]
    dx = (tap.at[0] - x - habit.off[0]) / habit.spread[0]
    dy = (tap.at[1] - y - habit.off[1]) / habit.spread[1]
    place = min(0.5 * (dx * dx + dy * dy), 8.0) + math.log(habit.spread[0] * habit.spread[1] + 1)
    share = max(ours.who.get(letter, taught(letter))[tap.finger], 0.003)
    return place - math.log(share)


def align(taps: list[Tap], text: str, ours: Habits) -> tuple[float, list[tuple[Tap, str]]]:
    """The likeliest pairing in order: its cost, and which tap meant which letter."""
    n, m = len(taps), len(text)
    best = np.full((n + 1, m + 1), np.inf)
    best[0] = np.arange(m + 1) * MISSED
    best[:, 0] = np.arange(n + 1) * EXTRA
    way = np.zeros((n + 1, m + 1), np.uint8)
    way[0], way[:, 0] = 2, 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            ways = (
                best[i - 1, j - 1] + cost(taps[i - 1], text[j - 1], ours),
                best[i - 1, j] + EXTRA,
                best[i, j - 1] + MISSED,
            )
            way[i, j] = k = int(np.argmin(ways))
            best[i, j] = ways[k]
    pairs, i, j = [], n, m
    while i or j:
        k = way[i, j]
        if k == 0:
            pairs.append((taps[i - 1], text[j - 1]))
        i, j = i - (k != 2), j - (k != 1)
    return float(best[n, m]), pairs[::-1]


def fit(typed: list[tuple[list[Tap], str]], start: Habits, rounds: int = 4) -> Habits:
    """Habits under which these taps mean these sentences best. The taps thresholds stay."""
    ours = start
    for _ in range(rounds):
        pairs = [p for taps, text in typed for p in align(taps, text, ours)[1] if p[1] != " "]
        fingers = []
        for f, before in enumerate(start.fingers):
            off = np.array([np.subtract(t.at, layout.KEYS[k]) for t, k in pairs if t.finger == f])
            fingers.append(_habit(off, before))
        counts = Counter((k, t.finger) for t, k in pairs)
        who = {}
        for letter in layout.KEYS:
            seen = np.array([counts[letter, f] for f in range(10)], float)
            if seen.sum():
                share = seen + FEW * np.array(taught(letter))
                who[letter] = tuple((share / share.sum()).round(4).tolist())
        ours = Habits(tuple(fingers), who, True)
    return ours


def _habit(off: np.ndarray, before: Habit) -> Habit:
    """Medians, because some taps are paired with the wrong letter. Few taps change little."""
    if len(off) < 2:
        return before
    trust = len(off) / (len(off) + FEW)
    middle = np.median(off, axis=0)
    around = 1.48 * np.median(np.abs(off - middle), axis=0)
    spread = np.sqrt(trust * around**2 + (1 - trust) * np.square(before.spread))
    return replace(
        before,
        off=tuple(np.clip(trust * middle, -habits.OFF, habits.OFF).round(3).tolist()),
        spread=tuple(np.clip(spread, 0.25, habits.SPREAD[1]).round(3).tolist()),
    )


def read(takes: list[Take], cfg: config.Config, ours: Habits) -> list[tuple[list[Tap], str]]:
    """What the app would have made of the recorded hands, with these habits."""
    from keymouse.reflex.machine import Reflex

    typed = []
    for take in takes:
        reflex = Reflex(cfg, (1600, 900), ours)
        reflex.keyboard(True, "practice")
        taps = []
        for t_ms, hand, other in take.frames:
            events, _ = reflex.update(t_ms, hand, other)
            if reflex.mode is not c.Mode.TYPE:  # a hold or a swipe that nobody meant
                reflex.keyboard(True, "practice")
            taps += [
                Tap(e.finger, e.at)
                for e in events
                if isinstance(e, c.KeyTap) and e.finger is not None and e.at
            ]
        typed.append((taps, take.text))
    return typed


def learn(takes: list[Take], cfg: config.Config, said=lambda text: None) -> tuple[Habits, dict]:
    """The best habits, and what to tell about them. Tap depths are found by trying."""

    def judge(ours: Habits) -> tuple[float, Habits, list]:
        typed = read(takes, cfg, ours)
        fitted = fit(typed, ours)
        return sum(align(taps, text, fitted)[0] for taps, text in typed), fitted, typed

    def pressed(ours: Habits, only: range | tuple, press: float) -> Habits:
        return replace(ours, fingers=tuple(
            replace(h, press=round(press, 3)) if f in only else h
            for f, h in enumerate(ours.fingers)))  # fmt: skip

    said("finding out how deep your taps are")
    best = judge(Habits())
    base = cfg.tap.press
    for scale in (0.6, 0.8, 1.25, 1.6, 2.0):
        trial = judge(pressed(Habits(), range(10), base * scale))
        best = min(best, trial, key=lambda b: b[0])
    # Then the weaker fingers and the thumbs by themselves.
    for group in ((0, 9), (1, 8), (4, 5)):
        now = best[1].fingers[group[0]].press or base
        for scale in (0.7, 1.4):
            trial = judge(pressed(best[1], group, now * scale))
            best = min(best, trial, key=lambda b: b[0] + (0 if b is best else 1.0))
    score, ours, typed = best
    letters = sum(len(text) for _, text in typed)
    taps = sum(len(t) for t, _ in typed)
    paired = sum(len(align(t, text, ours)[1]) for t, text in typed)
    return ours, {"letters": letters, "taps": taps, "found": paired / max(1, letters),
                  "extra": (taps - paired) / max(1, taps), "score": score}  # fmt: skip


def good_enough(report: dict) -> bool:
    return report["taps"] >= MIN_TAPS and report["found"] >= MIN_FOUND


def keep(takes: list[Take], folder: Path) -> Path:
    """The session as hand points, for finding out later what could be better."""
    gap = np.full((21, 3), np.nan, np.float32)
    rows = [(i, *frame) for i, take in enumerate(takes) for frame in take.frames]
    path = folder / f"practice-{time.strftime('%Y%m%d-%H%M%S')}.npz"
    arrays = {
        "sentence": np.array([r[0] for r in rows]),
        "t_ms": np.array([r[1] for r in rows]),
        "texts": np.array([take.text for take in takes]),
    }
    for name, column in (("", 2), ("other_", 3)):
        for which in ("image", "world"):
            points = [gap if r[column] is None else getattr(r[column], which) for r in rows]
            arrays[name + which] = np.stack(points)
    write_whole(path, lambda f: np.savez_compressed(f, **arrays))
    return path


# ---------------------------------------------------------------------------
# The session.
# ---------------------------------------------------------------------------

PAUSE_MS = 2500  # a rest this long after most of a sentence ends it
MOST = 0.6
GIVE_UP_MS = 45_000  # on one sentence


class Session:
    """Walks through the sentences on what the hands do. Pure: one frame at a time."""

    def __init__(self, sentences=SENTENCES):
        self.takes = [Take(text) for text in sentences]
        self.index = 0
        self.taps = 0  # in this sentence
        self._last_ms: int | None = None  # of the last tap, or of the beginning

    @property
    def take(self) -> Take | None:
        return self.takes[self.index] if self.index < len(self.takes) else None

    def feed(self, t_ms: int, hand, other, taps: int) -> None:
        """taps: how many the app has just seen with this frame."""
        take = self.take
        if take is None:
            return
        if self._last_ms is None or (not self.taps and hand is None and other is None):
            self._last_ms = t_ms
        take.frames.append((t_ms, hand, other))
        if taps:
            self.taps, self._last_ms = self.taps + taps, t_ms
        rested = t_ms - self._last_ms
        if (self.taps >= MOST * len(take.text) and rested > PAUSE_MS) or rested > GIVE_UP_MS:
            self.next()

    def next(self) -> None:
        self.index, self.taps, self._last_ms = self.index + 1, 0, None

    def again(self) -> None:
        if self.take:
            self.take.frames.clear()
            self.taps, self._last_ms = 0, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--forget", action="store_true", help="go back to ordinary hands")
    args = parser.parse_args(argv)
    if args.forget:
        habits.path().unlink(missing_ok=True)
        print("Forgotten. Your fingers are treated like anybody's again.")
        return 0
    cfg = config.load()
    session = _show(cfg)
    if session is None:
        print("Stopped. Nothing was changed.")
        return 1
    takes = [take for take in session.takes if take.frames]
    print("Working it out. This takes about half a minute.")
    ours, report = learn(takes, cfg, print)
    config.HOME.mkdir(parents=True, exist_ok=True)
    print(f"Kept the hand points in {keep(takes, config.HOME)}")
    found, extra = 100 * report["found"], 100 * report["extra"]
    print(f"{report['taps']} taps for {report['letters']} keys: "
          f"{found:.0f}% of the keys found, {extra:.0f}% of the taps too many.")  # fmt: skip
    if not good_enough(report):
        print("That is not enough to learn from, so nothing was changed. Keep both hands in view,")
        print("a little apart, and let one finger dip at a time.")
        return 1
    habits.save(ours)
    print(f"Saved to {habits.path()}")
    return 0


def _show(cfg: config.Config):
    """The window. Returns the finished Session, or None when it was left early."""
    from PySide6.QtCore import QRectF, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QPainter
    from PySide6.QtWidgets import QApplication, QWidget

    from keymouse.eyes.camera import Camera
    from keymouse.eyes.landmarker import watch
    from keymouse.halo.overlay import Halo
    from keymouse.reflex.machine import Reflex

    app = QApplication.instance() or QApplication(sys.argv[:1])
    session, stop, failed = Session(), threading.Event(), []
    halo = Halo(cfg)

    class Stage(QWidget):
        def paintEvent(self, event):
            p = QPainter(self)
            w, h = self.width(), self.height()
            p.fillRect(self.rect(), QColor("#151a24"))
            take = session.take
            lines = [
                (take.text if take else "thank you", h * 0.055, "#ffffff"),
                (f"{min(session.index + 1, len(session.takes))} of {len(session.takes)}:  open "
                 "both hands and type this with all fingers, thumb for space. Do not correct.",
                 h * 0.022, "#aab3c5"),
                ("space: next sentence     r: this one again     Esc: stop", h * 0.018, "#6d778c"),
            ]  # fmt: skip
            y = h * 0.02
            for text, size, ink in lines:
                font = QFont("Segoe UI")
                font.setPixelSize(max(10, round(size)))
                p.setFont(font)
                p.setPen(QColor(ink))
                p.drawText(QRectF(0, y, w, size * 1.5), Qt.AlignmentFlag.AlignCenter, text)
                y += size * 1.6
            p.end()

        def keyPressEvent(self, event):
            if event.key() == Qt.Key.Key_Escape:
                failed.append("left")
                app.quit()
            elif event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return):
                session.next()
            elif event.key() == Qt.Key.Key_R:
                session.again()

        def closeEvent(self, event):
            if session.take:
                failed.append("left")
            app.quit()

    def see():
        camera = Camera(cfg.camera)
        reflex = Reflex(cfg, halo.screen_px, habits.load())
        reflex.keyboard(True, "practice")
        try:
            for look in watch(camera, cfg, lambda: False, stop):
                events, hud = reflex.update(look.t_ms, look.hand, look.other)
                if reflex.mode is not c.Mode.TYPE:
                    reflex.keyboard(True, "practice")
                taps = [e for e in events if isinstance(e, c.KeyTap) and e.finger is not None]
                for tap in taps:
                    halo.cue(c.KeyTapped(tap.key, tap.at or layout.PAD[tap.key]))
                halo.push(hud)
                session.feed(look.t_ms, look.hand, look.other, len(taps))
                if session.take is None:
                    return
        except Exception as e:
            failed.append(repr(e))
        finally:
            camera.close()

    stage = Stage()
    stage.setWindowTitle("KEYMOUSE practice")
    stage.showFullScreen()
    halo.show()
    eyes = threading.Thread(target=see, name="vision", daemon=True)
    eyes.start()
    timer = QTimer()

    def tick():
        stage.update()
        if not eyes.is_alive():
            app.quit()

    timer.timeout.connect(tick)
    timer.start(100)
    app.exec()
    stop.set()
    eyes.join(8)
    halo.close()
    stage.close()
    if failed and failed[0] != "left":
        print(f"Something went wrong: {failed[0]}")
    return None if failed else session


if __name__ == "__main__":
    sys.exit(main())
