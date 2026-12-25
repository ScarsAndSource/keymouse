"""How your hands type: what the practice session found out about each finger.

Plain numbers in ~/.keymouse/hands.json, no text. Without that file, or with a broken one, everybody
gets the same sensible hands.
"""

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from keymouse import config
from keymouse.scribe.decoder import write_whole

log = logging.getLogger(__name__)

NAMES = ("left little", "left ring", "left middle", "left index", "left thumb",
         "right thumb", "right index", "right middle", "right ring", "right little")  # fmt: skip
THUMBS = (4, 5)
HOME_KEYS = ("a", "s", "d", "f", "space", "space", "j", "k", "l", "p")
# The letters each finger is taught to type. Many people cheat, so this is only a first guess.
COLUMNS = ("qaz", "wsx", "edc", "rfvtgb", "", "", "yhnujm", "ik", "ol", "p")

OFF, SPREAD, PRESS = 1.5, (0.15, 2.0), (0.05, 0.6)  # the limits of what is believed


@dataclass(frozen=True, slots=True)
class Habit:
    """One finger. Lengths in key widths, except press."""

    off: tuple[float, float] = (0.0, 0.0)  # from the key it means to where its taps land
    spread: tuple[float, float] = (0.55, 0.8)  # how much they scatter around that
    press: float | None = None  # palm lengths a tap of it dips at least, None: [tap] press


@dataclass(frozen=True, slots=True)
class Habits:
    fingers: tuple[Habit, ...] = field(default_factory=lambda: (Habit(),) * 10)
    # letter -> share of its taps that each finger made, for letters seen in practice
    who: dict[str, tuple[float, ...]] = field(default_factory=dict)
    practised: bool = False


def path() -> Path:
    return config.HOME / "hands.json"


def save(habits: Habits) -> None:
    text = json.dumps(asdict(habits), indent=1)
    write_whole(path(), lambda f: f.write(text.encode()))


def load() -> Habits:
    try:
        return _read(json.loads(path().read_text("utf-8")))
    except FileNotFoundError:
        return Habits()
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        log.warning("hands.json is unreadable, using ordinary hands: %s", type(e).__name__)
        return Habits()


def _read(raw: dict) -> Habits:
    fingers = tuple(
        Habit(
            tuple(_within(v, -OFF, OFF) for v in _pair(f["off"])),
            tuple(_within(v, *SPREAD) for v in _pair(f["spread"])),
            None if f["press"] is None else _within(f["press"], *PRESS),
        )
        for f in raw["fingers"]
    )
    who = {
        str(k): tuple(_within(v, 0.0, 1.0) for v in row)
        for k, row in raw["who"].items()
        if len(k) == 1 and len(row) == 10
    }
    if len(fingers) != 10:
        raise ValueError("ten fingers")
    return Habits(fingers, who, bool(raw["practised"]))


def _pair(values) -> tuple:
    a, b = values
    return a, b


def _within(value, low: float, high: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("not a number")
    return min(high, max(low, value))
