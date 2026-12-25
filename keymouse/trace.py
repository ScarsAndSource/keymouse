"""What the camera saw of your hands, as 21 points a frame, and what the app made of it.

Only with --trace, for finding out why a gesture misfired on a real hand. It holds no picture, and
it does not say which keys you typed. Someone who replays your fingers over the keyboard could work
that out, though, so treat the file like the text itself.

The file: t_ms, image and world, other_image and other_world (the second hand), latency_ms, mode,
pose and events, one row a frame, NaN for what was not there; settings (JSON) and screen (pixels),
once. Files from before the second hand lack everything that belongs to it, and the last two.
"""

import dataclasses
import json
import time
from collections import deque
from math import dist
from pathlib import Path

import numpy as np

from keymouse.config import Config
from keymouse.contracts import HudFrame, KeyTap, MoveTo

KEEP = 18_000  # frames: the last ten minutes
# What decides how a hand is read. Nothing personal: no words, no voice commands.
SECTIONS = ("reach", "pointer", "tap", "typing", "join", "scroll", "hold_ms", "swipe")


class Trace:
    def __init__(self, keep: int = KEEP, cfg: Config | None = None):
        self._rows: deque = deque(maxlen=keep)
        self._cfg = cfg
        self.screen: tuple[int, int] = (0, 0)  # physical pixels, set by whoever knows them

    def add(self, look, hud, events) -> None:
        said = [
            _tap(e, hud) if isinstance(e, KeyTap) else repr(e)
            for e in events
            if not isinstance(e, MoveTo)
        ]
        self._rows.append(
            (
                look.t_ms,
                look.hand,
                look.other,
                look.latency_ms,
                hud.mode.name,
                hud.pose.name,
                "; ".join(said),
            )
        )

    def save(self, folder: Path) -> Path | None:
        """One .npz file, or nothing when there was nothing to see."""
        rows = list(self._rows)
        if not rows:
            return None
        t, hands, others, latency, modes, poses, said = zip(*rows, strict=True)
        path = folder / f"trace-{time.strftime('%Y%m%d-%H%M%S')}.npz"
        np.savez_compressed(
            path,
            t_ms=np.array(t),
            image=_stack(hands, "image"),
            world=_stack(hands, "world"),
            other_image=_stack(others, "image"),
            other_world=_stack(others, "world"),
            latency_ms=np.array(latency, np.float32),
            mode=np.array(modes),
            pose=np.array(poses),
            events=np.array(said),
            settings=np.array(self._settings()),
            screen=np.array(self.screen),
        )
        return path

    def _settings(self) -> str:
        cfg = self._cfg
        return json.dumps({s: dataclasses.asdict(getattr(cfg, s)) for s in SECTIONS} if cfg else {})


def _stack(hands, which: str) -> np.ndarray:
    gap = np.full((21, 3), np.nan, np.float32)
    return np.stack([gap if h is None else getattr(h, which) for h in hands])


def _tap(tap: KeyTap, hud: HudFrame) -> str:
    """Which finger or which hand it was, but not which key."""
    if tap.finger is not None:
        return f"KeyTap finger {tap.finger}"
    other = hud.other
    if other is not None and other.pen is None:  # that hand is open
        return "KeyTap"
    if other is None:
        return "KeyTap"
    if hud.pen is None or (hud.key == tap.key) < (other.key == tap.key):
        return "KeyTap other"
    same = (hud.key == tap.key) == (other.key == tap.key)
    if same and tap.at and dist(tap.at, other.pen) < dist(tap.at, hud.pen):
        return "KeyTap other"
    return "KeyTap"
