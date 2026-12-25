"""Drawing words: index and middle fingertip together draw a line through the letters.

Joining the fingers puts the pen down, parting them lifts it: apart, the hand moves to the first
letter of the next word. Some people's fingers touch whenever both are up, so touching alone means
nothing. It is a line once the pen has clearly left the place where it came down.
"""

from collections import deque
from math import dist, exp, isfinite
from statistics import median
from typing import NamedTuple

import numpy as np

from keymouse.config import Config
from keymouse.contracts import Stroke
from keymouse.reflex import poses
from keymouse.reflex.poses import Hand
from keymouse.reflex.scroll import Pair

LEAVES = 0.8  # key widths from where the pen came down: further than this and it is a line
QUICKEST_MS = 150  # a finger that flickers up while the hand travels is down again by then
SETTLES_MS = 2000  # that place follows a hand that drifts slower than about LEAVES in half of this
SHORTEST = 0.6  # key widths: what is left of a line after trimming must still be one
LONGEST_MS = 20_000  # nobody draws a word for so long
SLIP_MS = 250  # losing the hand for less than this is bridged by a straight line
WAITING_MS = 3000  # how much is remembered of a pen that is down and has not left
TWO = 0.25  # how much further out the two are than ring and little finger; an open hand has less
STEP = 0.12  # key widths: nearer points than this are only trembling
MOST = 200  # points
SPIKE = 1.5  # key widths there and back within one frame: the tracker slipped
# Joining and parting move the fingertips. Frames in which the fingers are not yet, or no longer,
# as they were during the line belong to that, for at most BEND_MS at either end.
LOOSE, BENT = 0.06, 0.12  # palm lengths between the tips; reach of the middle finger, see poses
BEND_MS = 250

Point = tuple[float, float]


class Sample(NamedTuple):
    t_ms: int
    at: Point
    gap: float
    middle: float  # how far the middle finger is out
    lead: float  # how much further the two are out than the other two


class Ink:
    """The pen of one hand. Pure: it knows frames and key widths, no screen and no words."""

    def __init__(self, cfg: Config):
        self._pair = Pair(cfg.join)
        self._joining = max(cfg.join.frames, Pair.UNSEEN_FRAMES)
        self._seq = 0
        self.reset()

    def reset(self) -> None:
        """Forget everything. A line that was being drawn is gone."""
        self._pair.reset()
        self._seen_ms: int | None = None
        self._before: deque[Sample] = deque(maxlen=self._joining)
        self._lift()

    def _lift(self) -> None:
        self._line: list[Sample] = []
        self._start: Point | None = None  # where the pen came down, None while it is up
        self._down_ms = 0
        self._drawing = False

    @property
    def drawing(self) -> bool:
        return self._drawing

    @property
    def points(self) -> np.ndarray | None:
        """The line so far, (n, 2) key widths. None unless one is being drawn."""
        return np.array(_thinned([s.at for s in self._line])) if self._drawing else None

    def update(self, t_ms: int, hand: Hand | None, pen: Point | None) -> Stroke | None:
        """pen: where the two fingertips are, key widths. Returns the line when it has ended.

        Call it in every frame, with None for a hand that is not there.
        """
        done = None
        if self._seen_ms is not None and t_ms - self._seen_ms > SLIP_MS:
            done = self._finish()
            self.reset()
        if hand is None or pen is None or not all(map(isfinite, pen)):
            return done
        self._seen_ms = t_ms
        now = _sample(t_ms, hand, pen)
        self._before.append(now)
        change = self._pair.update(t_ms, hand, now.gap)
        if change == "up":
            done = self._finish()
            self._lift()
        elif change == "down":
            self._line = [s for s in self._before if s.gap < now.gap + LOOSE]
            self._start, self._down_ms = now.at, self._line[0].t_ms
        elif self._start is not None:
            self._draw(now)
        return done

    def _draw(self, now: Sample) -> None:
        dt = now.t_ms - self._line[-1].t_ms
        self._line.append(now)
        if self._drawing:
            if now.t_ms - self._line[0].t_ms > LONGEST_MS:
                self._lift()  # until the fingers part and join again
            return
        while self._line[0].t_ms < now.t_ms - WAITING_MS:
            del self._line[0]
        if now.t_ms - self._down_ms < QUICKEST_MS:
            return
        if dist(now.at, self._start) > LEAVES and median(s.lead for s in self._line) > TWO:
            self._drawing = True
            # Before it left it may have waited: the line begins at the end of that.
            off = [dist(s.at, self._start) for s in self._line]
            near = min(off) + STEP
            del self._line[: max(i for i, d in enumerate(off) if d <= near)]
        else:
            share = 1 - exp(-dt / SETTLES_MS)
            (x, y), (sx, sy) = now.at, self._start
            self._start = sx + (x - sx) * share, sy + (y - sy) * share

    def _finish(self) -> Stroke | None:
        if not self._drawing:
            return None
        points = _thinned(_without_spikes([s.at for s in _trimmed(self._line)]))
        if max(dist(p, points[0]) for p in points) < SHORTEST:
            return None
        self._seq += 1
        return Stroke(self._seq, np.array(points))


def _sample(t_ms: int, hand: Hand, pen: Point) -> Sample:
    index, middle, ring, little = (poses.reach(hand.w, tip) for tip in (8, 12, 16, 20))
    lead = (index + middle - ring - little) / 2
    return Sample(t_ms, (float(pen[0]), float(pen[1])), poses.gap(hand.p), middle, lead)


def _trimmed(line: list[Sample]) -> list[Sample]:
    """Without the frames in which the fingers were still joining, or parting already."""
    gap, middle = median(s.gap for s in line), median(s.middle for s in line)

    def bent(s: Sample) -> bool:
        return s.gap > gap + LOOSE or abs(s.middle - middle) > BENT

    first, last = 0, len(line)
    while last > 2 and bent(line[last - 1]) and line[-1].t_ms - line[last - 1].t_ms < BEND_MS:
        last -= 1
    while first < last - 2 and bent(line[first]) and line[first].t_ms - line[0].t_ms < BEND_MS:
        first += 1
    return line[first:last]


def _without_spikes(points: list[Point]) -> list[Point]:
    inside = zip(points, points[1:], points[2:], strict=False)
    kept = [
        b
        for a, b, c in inside
        if min(dist(a, b), dist(b, c)) < SPIKE or dist(a, c) > min(dist(a, b), dist(b, c))
    ]
    return [points[0], *kept, *points[1:][-1:]]


def _thinned(points: list[Point]) -> list[Point]:
    """Only points that lead somewhere, and the last one."""
    step = STEP
    while True:
        kept = [points[0]]
        for p in points:
            if dist(p, kept[-1]) >= step:
                kept.append(p)
        if kept[-1] != points[-1]:
            kept.append(points[-1])
        if len(kept) <= MOST:
            return kept
        step *= 1.5
