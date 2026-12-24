"""What the camera saw of your hand, as 21 points a frame, and what the app made of it.

Only with --trace, for finding out why a gesture misfired on a real hand. It holds no picture, and
it does not say which keys you typed. Someone who replays your finger over the keyboard could work
that out, though, so treat the file like the text itself.
"""

import time
from collections import deque
from pathlib import Path

import numpy as np

from keymouse.contracts import KeyTap, MoveTo

KEEP = 18_000  # frames: the last ten minutes


class Trace:
    def __init__(self, keep: int = KEEP):
        self._rows: deque = deque(maxlen=keep)

    def add(self, look, hud, events) -> None:
        said = [
            "KeyTap" if isinstance(e, KeyTap) else repr(e)
            for e in events
            if not isinstance(e, MoveTo)
        ]
        points = None if look.hand is None else (look.hand.image, look.hand.world)
        self._rows.append((look.t_ms, points, hud.mode.name, hud.pose.name, "; ".join(said)))

    def save(self, folder: Path) -> Path | None:
        """One .npz file, or nothing when there was nothing to see."""
        rows = list(self._rows)
        if not rows:
            return None
        gap = np.full((21, 3), np.nan, np.float32)
        t, points, modes, poses, said = zip(*rows, strict=True)
        path = folder / f"trace-{time.strftime('%Y%m%d-%H%M%S')}.npz"
        np.savez_compressed(
            path,
            t_ms=np.array(t),
            image=np.stack([gap if p is None else p[0] for p in points]),
            world=np.stack([gap if p is None else p[1] for p in points]),
            mode=np.array(modes),
            pose=np.array(poses),
            events=np.array(said),
        )
        return path
