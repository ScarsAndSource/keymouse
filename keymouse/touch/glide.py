"""Moves the cursor smoothly from one camera frame to the next.

The camera has 30 positions a second and the screen shows 60 or more. Without this the cursor
hops. It never guesses ahead: it arrives at every point the hand really gave, a little later.
"""

import logging
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

STEP_S = 0.004  # screens show up to 144 pictures a second; at 8 ms every eighth had nothing new
FIRST_MS = 16  # the first move after a rest starts almost at once
REST_MS = 120  # nothing new for this long: the hand rested, so the next move is a first one


class Path:
    """Where the cursor is between two points. Pure: the caller brings the clock."""

    def __init__(self, longest_ms: float):
        self._longest = longest_ms
        self._from = self._to = None
        self._start = self._takes = 0.0

    def aim(self, to: tuple[float, float], now_ms: float) -> None:
        pause = now_ms - self._start
        self._from, self._to = self.at(now_ms) or to, to
        self._takes = min(self._longest, FIRST_MS if pause > REST_MS else pause)
        self._start = now_ms

    def at(self, now_ms: float) -> tuple[float, float] | None:
        if self._to is None or self.arrived(now_ms):
            return self._to
        u = (now_ms - self._start) / self._takes
        (x0, y0), (x1, y1) = self._from, self._to
        return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u

    def arrived(self, now_ms: float) -> bool:
        return now_ms - self._start >= self._takes


class Glide:
    """to() returns at once. After stop() has returned, no move of an earlier to() can follow."""

    def __init__(self, move: Callable[[float, float], object], longest_ms: float):
        self._move, self._longest = move, longest_ms
        self._path = Path(longest_ms)
        self._busy = False
        self._closed = False
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="glide", daemon=True)
        self._thread.start()

    def to(self, x: float, y: float) -> None:
        with self._changed:
            self._path.aim((x, y), time.perf_counter() * 1e3)
            self._busy = True
            self._changed.notify_all()

    def stop(self) -> None:
        """The cursor is about to be put somewhere else, or let go."""
        with self._changed:
            self._path, self._busy = Path(self._longest), False

    def close(self) -> None:
        self.stop()
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._thread.join(1)

    def _run(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._busy or self._closed)
                if self._closed:
                    return
                now = time.perf_counter() * 1e3
                self._busy = not self._path.arrived(now)
                try:
                    self._move(*self._path.at(now))
                except Exception:  # one refused move must not end all moving
                    log.exception("glide")
                    self._busy = False
            time.sleep(STEP_S)
