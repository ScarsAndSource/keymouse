"""Forty seconds that fit KEYMOUSE to your hand and your chair.

    python -m keymouse.tools.calibrate

You join two fingers, tap in the air, then trace the area you reach without effort. That gives the
thresholds for joining and tapping and the reach box, written to ~/.keymouse/config.toml.
Everything else in that file stays.
"""

import json
import os
import re
import shutil
import sys
import threading
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from keymouse import config
from keymouse.eyes.camera import Camera
from keymouse.eyes.landmarker import Look, watch
from keymouse.reflex import poses
from keymouse.reflex.reach import SIDE, SPAN, TOP, WRIST, lowest
from keymouse.tools.latency import AURUM, DIM, FROST, draw_hand, every_frame, show

# ---------------------------------------------------------------------------
# Numbers from samples. None means "not good enough to trust": keep the old value.
# ---------------------------------------------------------------------------

MIN_SAMPLES = 30  # a second of video
MIN_JOINS = 3
MIN_TAPS = 4
MIN_CONTRAST = 0.15  # apart minus joined, in palm lengths; less and noise alone would click
CLOSE_AT = 0.25  # share of the way from joined to apart
RELEASE_AT = 0.5

DIP = 0.06  # palm lengths: less than this is not a tap but a tremor
PRESS_AT = 0.45  # share of your lazier taps that has to be reached
PRESS = (0.1, 0.3)  # below this the camera was too slow to see your taps, or they were noise
MIN_SPAN = (0.45, SPAN)  # a smaller reach box makes the cursor twitchy and the keys tiny
MOVED = 0.1  # less travel than this on either axis and nothing was traced
SLOW_FPS = 25
EDGES = SIDE, (TOP, lowest())  # beyond this, parts of the hand leave the picture
NEAR = 0.32  # frame heights: with a longer palm the hand is too close to the camera


def fit_join(apart_gaps, joining_gaps) -> tuple[float, float] | None:
    """(close, release), placed between your joined fingers and your parted ones.

    apart_gaps come from two fingers held apart, joining_gaps from joining them several times.
    """
    apart = _clean(apart_gaps)
    joining = _clean(joining_gaps)
    if len(apart) < MIN_SAMPLES or len(joining) < MIN_SAMPLES:
        return None
    # A median of three kills single-frame glitches without rounding off quick joins.
    joining = np.median(np.lib.stride_tricks.sliding_window_view(joining, 3), axis=1)
    open_level = float(np.percentile(apart, 10))
    halfway = (open_level + float(joining.min())) / 2
    edges = np.flatnonzero(np.diff(np.r_[False, joining < halfway, False].astype(int)))
    starts, ends = edges[::2], edges[1::2]
    if len(starts) < MIN_JOINS:
        return None
    # Nearly the laziest join and the laziest parting: those have to register too, and a
    # parting that does not reach `release` would never click.
    depths = [joining[a:b].min() for a, b in zip(starts, ends, strict=True)]
    peaks = [joining[a:b].max() for a, b in zip(ends, starts[1:], strict=False)]
    closed = float(np.percentile(depths, 80))
    contrast = min(open_level, float(np.percentile(peaks, 20))) - closed
    if contrast < MIN_CONTRAST:
        return None
    return round(closed + CLOSE_AT * contrast, 3), round(closed + RELEASE_AT * contrast, 3)


def fit_tap(heights) -> float | None:
    """`press`, from the height of a fingertip that tapped several times."""
    heights = _clean(heights)
    if len(heights) < MIN_SAMPLES:
        return None
    rest = float(np.percentile(heights, 70))
    down = heights < rest - DIP
    edges = np.flatnonzero(np.diff(np.r_[False, down, False].astype(int)))
    depths = [rest - heights[a:b].min() for a, b in zip(edges[::2], edges[1::2], strict=True)]
    depths = [d for d in depths if d > 2 * DIP]
    if len(depths) < MIN_TAPS:
        return None
    press = PRESS_AT * float(np.percentile(depths, 25))
    return round(min(max(press, PRESS[0]), PRESS[1]), 3)


def fit_reach(points) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """(x, y) ranges of the camera frame, from pointer positions traced around the edge."""
    points = np.asarray(points, float).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < MIN_SAMPLES:
        return None
    low, high = np.percentile(points, [5, 95], axis=0)
    if (high - low < MOVED).any():
        return None
    x, y = (_range(*axis) for axis in zip(low, high, MIN_SPAN, EDGES, strict=True))
    return x, y


def _clean(values) -> np.ndarray:
    values = np.asarray(values, float).ravel()
    return values[np.isfinite(values)]


def _range(low: float, high: float, span: float, edge: tuple[float, float]) -> tuple[float, float]:
    """Inside edge and at least span wide, moved as little as possible."""
    low, high = np.clip((low, high), *edge)
    if high - low < span:
        middle = min(max((low + high) / 2, edge[0] + span / 2), edge[1] - span / 2)
        low, high = middle - span / 2, middle + span / 2
    return round(float(low), 3), round(float(high), 3)


# ---------------------------------------------------------------------------
# The user's config file.
# ---------------------------------------------------------------------------


def save(path: Path, changes: dict[str, dict]) -> None:
    """Merge changes into the user's config. The old file survives until the new one loads."""
    raw = tomllib.loads(path.read_text("utf-8")) if path.exists() else {}
    for section, values in changes.items():
        raw[section] = raw.get(section, {}) | values
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".new")
    try:
        draft.write_text(_toml(raw), "utf-8")
        config.load(draft)
        if tomllib.loads(draft.read_text("utf-8")) != raw:
            raise ValueError(f"{path} holds something calibration cannot write back")
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".bak"))  # comments live on in there
        os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def _toml(sections: dict[str, dict]) -> str:
    """Our settings are flat [sections] of plain values, so this is all the TOML we need."""
    blocks = []
    for section, values in sections.items():
        lines = [f"{_key(k)} = {_value(v)}" for k, v in values.items()]
        blocks.append("\n".join([f"[{_key(section)}]", *lines]) + "\n")
    return "\n".join(blocks)


def _key(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else _value(name)


def _value(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        # JSON strings are TOML strings, except that TOML wants DEL escaped too.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, list | tuple):
        return "[" + ", ".join(map(_value, value)) + "]"
    raise ValueError(f"cannot write {value!r} to the config")


# ---------------------------------------------------------------------------
# The guided session: pure, one Look at a time.
# ---------------------------------------------------------------------------

READ_MS = 2000  # time to read the instruction before samples count
NO_HAND_MS = 20_000


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    text: str
    record_ms: int


STEPS = (
    Step("apart", "Hold up index and middle finger, apart", 3000),
    Step("join", "Join them and part them, once a second", 8000),
    Step("tap", "Tap the air with your index finger, once a second", 8000),
    Step("reach", "Circle where your hand moves with ease, wrist in view", 12000),
)


@dataclass
class Session:
    """Walks through STEPS on time spent with a hand in view, and collects the samples."""

    aspect: float = 4 / 3  # of the camera picture
    samples: dict[str, list[float]] = field(
        default_factory=lambda: {"apart": [], "join": [], "tap": []}
    )
    points: list[tuple[float, float]] = field(default_factory=list)
    palms: list[float] = field(default_factory=list)
    leaving: bool = False  # the wrist is out of the picture, so this place does not count
    index: int = 0
    spent_ms: int = 0  # in this step
    missing_ms: int = 0  # since the hand was last seen
    _last_ms: int | None = None

    @property
    def step(self) -> Step | None:
        return STEPS[self.index] if self.index < len(STEPS) else None

    @property
    def gave_up(self) -> bool:
        return self.missing_ms > NO_HAND_MS

    @property
    def done(self) -> bool:
        return self.step is None or self.gave_up

    @property
    def progress(self) -> float:
        """0..1 through the recording part of this step, 0 while there is still reading to do."""
        return max(0.0, (self.spent_ms - READ_MS) / self.step.record_ms) if self.step else 1.0

    def feed(self, look: Look) -> None:
        if self.done:
            return
        passed = 0 if self._last_ms is None else look.t_ms - self._last_ms
        self._last_ms = look.t_ms
        if look.hand is None:
            self.missing_ms += passed
            return
        self.missing_ms = 0
        self.leaving = float(look.hand.image[0, 1]) > WRIST + 0.05
        self.spent_ms += passed
        if self.spent_ms < READ_MS:
            return
        p = poses.flat(look.hand.image, self.aspect)
        if self.step.name == "reach":
            if not self.leaving:
                self.points.append((p[8][0] / self.aspect, p[8][1]))
        else:
            self.palms.append(poses.size(p))
            tap = self.step.name == "tap"
            value = poses.lift(p, look.hand.world.tolist()) if tap else poses.gap(p)
            self.samples[self.step.name].append(value)
        if self.spent_ms >= READ_MS + self.step.record_ms:
            self.index += 1
            self.spent_ms = 0

    def result(self, cfg: config.Config) -> tuple[dict[str, dict], list[str]]:
        """(sections to save, lines to tell the user)."""
        changes: dict[str, dict] = {}
        lines = []
        if join := fit_join(self.samples["apart"], self.samples["join"]):
            changes["join"] = {"close": join[0], "release": join[1]}
            lines.append(f"join: close {join[0]:.2f}, release {join[1]:.2f}")
        else:
            lines.append(
                f"join: kept close {cfg.join.close:.2f}, release {cfg.join.release:.2f}. "
                f"I need to see the fingers meet {MIN_JOINS} times, and part clearly in between."
            )
        if press := fit_tap(self.samples["tap"]):
            changes["tap"] = {"press": press}
            lines.append(f"tap: press {press:.2f}")
        else:
            lines.append(
                f"tap: kept press {cfg.tap.press:.2f}. "
                f"I need {MIN_TAPS} clear taps of the index finger alone."
            )
        if reach := fit_reach(self.points):
            changes["reach"] = {"x": list(reach[0]), "y": list(reach[1])}
            lines.append(
                f"reach: x {reach[0][0]:.2f}-{reach[0][1]:.2f}, "
                f"y {reach[1][0]:.2f}-{reach[1][1]:.2f}"
            )
        else:
            (x0, x1), (y0, y1) = cfg.reach.x, cfg.reach.y
            lines.append(
                f"reach: kept x {x0:.2f}-{x1:.2f}, y {y0:.2f}-{y1:.2f}. "
                "Draw a big slow loop around the area you reach."
            )
        if self.palms and float(np.median(self.palms)) > NEAR:
            lines.append(
                "Your hand is very close to the camera. A little further away works better."
            )
        return changes, lines


def draw(canvas: np.ndarray, session: Session, look: Look) -> None:
    height, width = canvas.shape[:2]
    if look.hand:
        draw_hand(canvas, look.hand.image)
    trail = [(round(x * width), round(y * height)) for x, y in session.points]
    for a, b in zip(trail, trail[1:], strict=False):
        cv2.line(canvas, a, b, AURUM, 2, cv2.LINE_AA)
    if session.step is None:
        return
    text = session.step.text if look.hand else "Show me your hand"
    if look.hand and session.leaving:
        text = "Higher: your wrist has left the picture"
    cv2.putText(canvas, text, (20, 36), cv2.FONT_HERSHEY_DUPLEX, 0.6, FROST, 1, cv2.LINE_AA)
    count = f"{session.index + 1} of {len(STEPS)}"
    cv2.putText(canvas, count, (20, height - 28), cv2.FONT_HERSHEY_DUPLEX, 0.5, DIM, 1, cv2.LINE_AA)
    cv2.line(canvas, (20, height - 14), (width - 20, height - 14), DIM, 1)
    end = 20 + round(min(session.progress, 1.0) * (width - 40))
    cv2.line(canvas, (20, height - 14), (end, height - 14), AURUM, 3)


def main() -> int:
    path = config.HOME / "config.toml"
    cfg = config.load(path)
    camera = Camera(cfg.camera)
    never = lambda: False  # noqa: E731
    looks = watch(camera, every_frame(cfg), asleep=never, stop=threading.Event(), both=never)
    session = Session(cfg.camera.width / cfg.camera.height)
    times = []
    quit_early = False
    try:
        for look in looks:
            session.feed(look)
            times.append(look.t_ms)
            canvas = np.zeros((cfg.camera.height, cfg.camera.width, 3), np.uint8)
            draw(canvas, session, look)
            quit_early = not show("KEYMOUSE calibration", canvas)
            if session.done or quit_early:
                break
    finally:
        looks.close()
        camera.close()
        cv2.destroyAllWindows()
    if quit_early:
        print("Stopped. Nothing was changed.")
        return 1
    if session.gave_up:
        print("I saw no hand for a while, so nothing was changed. Check the camera and the light.")
        return 1
    changes, lines = session.result(cfg)
    if len(times) > 1 and (fps := 1000 / float(np.median(np.diff(times)))) < SLOW_FPS:
        lines.append(f"The camera gives only {fps:.0f} pictures a second. More light helps.")
    print("\n".join(lines))
    if not changes:
        return 1
    save(path, changes)
    print(f"Saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
