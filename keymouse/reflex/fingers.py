"""Typing with all fingers of an open hand, as on a real keyboard.

Every finger has a dip detector of its own, and one stroke types once: fingers that go along with
the one that strikes are told apart by when and how deep they went, next to what is usual. Where a
finger aims is measured from its home key, wherever it hung when the hand was laid down.
"""

from collections import deque
from collections.abc import Sequence
from math import dist
from typing import NamedTuple

from keymouse import layout
from keymouse.config import Config
from keymouse.contracts import KeyTap, Tip
from keymouse.habits import HOME_KEYS, Habit
from keymouse.reflex import poses
from keymouse.reflex.filters import FingerTap, OneEuro
from keymouse.reflex.poses import Hand

THUMB, INDEX, MIDDLE, RING, LITTLE = range(5)  # their order in here; number() is for the outside
TIPS = (4, 8, 12, 16, 20)
KNUCKLES = (5, 9, 13, 17)
FOUR = range(INDEX, LITTLE + 1)

# A fingertip that hangs this far below its knuckle, or a little less, hardly gets lower in a tap.
# There it counts more and more how far the finger bends, one radian as so many palm lengths.
HANGS = -0.1, -0.5
BEND = 0.6
USUAL_MS = 1200  # what a finger does over about this time is its rest

# How deep the others go along when a finger strikes: thumb to little finger, a row each.
ALONG = (
    (1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.3, 0.2, 0.15),
    (0.0, 0.25, 1.0, 0.5, 0.3),
    (0.0, 0.2, 0.5, 1.0, 0.55),
    (0.0, 0.15, 0.3, 0.55, 1.0),
)
TOGETHER_MS = 35  # turning points this close are one stroke. Further apart they are two, unless ...
MORE = 0.2, 0.0  # ... the lesser one is hardly deeper than going along: this much, up to ...
ECHO_MS = 35, 110, 170  # ... these times apart. After the last one nothing goes along any more
EARLIER = 0.08 / 40  # begun a millisecond earlier: speaks as much for having led as this likeness
NOD = 0.5  # all four fingers went down, the least of them this much as deep as the deepest ...
SLOW_MS, WAVE_MS = 150, 130  # ... as one, or within this time if it was slow: the hand moved
THUMB_SHARE = 1.25  # of a finger's stroke at the same moment: a thumb goes along with the index
LOOK_MS = 60  # around the turning point of a stroke the depth of all fingers is read

LAID_MS = 300  # a hand this long calm lies on the home row
STILL = 0.12  # palm lengths it may move meanwhile
AIM_MS = 70  # over about this long the place of a finger is averaged
CLOSER = 0.8  # keys are nearer to each other than relaxed fingertips
SPACING = (0.2, 0.32)  # palm lengths from one key to the next
ROW = 0.21  # the same for a finger that stretches to another row
RESTS_MS = 400  # after so long without a stroke, a calm hand has drifted, and not moved
DRIFT_MS = 2500  # its home row follows it as slowly as this
ELSEWHERE = 1.2, 1500  # key widths off for this long: it lies on the home row there
FROM_TAPS = 0.05  # share of a tap's distance from its key that is believed to be drift
PEN_FILTER = (2.0, 0.02)  # in pixels, for the eye only

THUMB_ROOM = 1.2  # key widths a thumb may leave the middle of the space bar: it types nothing else

Point = tuple[float, float]
Raw = tuple[float, float, float]


class Frame(NamedTuple):
    t_ms: int
    raw: tuple[Raw, ...]  # where every finger is, see _raw()


class Dip(NamedTuple):
    """One finger went down and came back."""

    finger: int
    began: int
    low_ms: float  # its turning point, between the frames
    deep: float


def number(finger: int, left: bool) -> int:
    """0..9, left little finger to right little finger."""
    return 4 - finger if left else 5 + finger


class Strokes:
    """Which finger struck. Fed with the heights of all five."""

    def __init__(self, cfg: Config, habits: Sequence[Habit]):
        """habits: thumb to little finger."""
        self._taps = [FingerTap(cfg.tap, habit.press) for habit in habits]
        self._keep_ms = _memory(cfg)
        self.reset()

    def reset(self) -> None:
        for tap in self._taps:
            tap.reset()
        self._seen: deque[tuple[int, tuple[float, ...]]] = deque()
        self._open: list[Dip] = []  # waiting for the neighbours to turn as well
        self._led: deque[Dip] = deque(maxlen=6)

    def since(self, finger: int) -> int | None:
        """When the dip of this finger began, None when it is up."""
        return self._taps[finger].since

    @property
    def earliest(self) -> int | None:
        """When the first stroke began that is not decided yet."""
        going = [t.since for t in self._taps if t.since is not None]
        return min(going + [d.began for d in self._open], default=None)

    @property
    def squeeze(self) -> float:
        return max(tap.depth() for tap in self._taps)

    def update(self, t_ms: int, high: Sequence[float], out: Sequence[bool]) -> list[Dip]:
        """The strokes that are certain now. out: this finger is not curled up."""
        self._seen.append((t_ms, tuple(high)))
        while self._seen[0][0] < t_ms - self._keep_ms:
            self._seen.popleft()
        for f, tap in enumerate(self._taps):
            began = tap.update(t_ms, high[f], 0.0, out[f])
            if began is not None:
                self._open.append(Dip(f, began, self._turned(f, tap.low_ms), tap.deep))
        ready = [d for d in self._open if self._decided(t_ms, d)]
        if not ready:
            return []
        self._open = [d for d in self._open if d not in ready]
        rivals = ready + self._going(t_ms)
        struck = []
        for d in sorted(ready, key=lambda d: d.low_ms):
            if self._leads(d, rivals):
                struck.append(d)
                self._led.append(d)
                self._taps[d.finger].led(d.deep)
        return sorted(struck, key=lambda d: d.began)

    def _going(self, t_ms: int) -> list[Dip]:
        """Dips that have turned, or may be turning now, but are not back up yet.

        A finger that only goes along is often back before the one it went with.
        """
        dips = []
        for f, tap in enumerate(self._taps):
            if tap.since is not None:
                heights = [h[f] for t, h in self._seen if t >= tap.since]
                deep = heights[0] - min(heights)
                dips.append(Dip(f, tap.since, tap.low_ms, deep))
        return dips

    def _turned(self, f: int, low_ms: int) -> float:
        """The lowest point of the parabola through three frames."""
        i = next(i for i, (t, _) in enumerate(self._seen) if t == low_ms)
        if not 0 < i < len(self._seen) - 1:
            return low_ms
        (t0, a), (t1, b), (t2, c) = self._seen[i - 1], self._seen[i], self._seen[i + 1]
        a, b, c = a[f] - b[f], 0.0, c[f] - b[f]
        if a + c <= 0 or a < 0 or c < 0:
            return low_ms
        return t1 + (a - c) / (a + c) / 2 * min(t1 - t0, t2 - t1)

    def _decided(self, t_ms: int, dip: Dip) -> bool:
        """Not while another finger, going down now, may turn at the same moment."""
        if t_ms - dip.low_ms >= TOGETHER_MS:
            return True
        return not any(
            tap.since is not None and tap.low_ms == t_ms
            for f, tap in enumerate(self._taps)
            if f != dip.finger
        )

    def _drops(self, dip: Dip, look: float) -> list[float]:
        """How far each finger went down during this stroke."""
        look = max(look, min(abs(t - dip.low_ms) for t, _ in self._seen))
        before = [h for t, h in self._seen if dip.began <= t <= dip.low_ms + 1]
        around = [h for t, h in self._seen if abs(t - dip.low_ms) <= look]
        return [max(0.0, max(h[f] for h in before) - min(h[f] for h in around)) for f in range(5)]

    def _leads(self, dip: Dip, rivals: list[Dip]) -> bool:
        f = dip.finger
        drops = self._drops(dip, LOOK_MS / 2 if f == THUMB else LOOK_MS)
        slow = dip.low_ms - dip.began > SLOW_MS
        whole = self._drops(dip, WAVE_MS if slow else LOOK_MS)[INDEX:]
        if min(whole) >= NOD * (dip.deep if f == THUMB else max(whole)):
            return False
        near = {}
        for d in (*rivals, *self._led):
            if d.finger != f and abs(d.low_ms - dip.low_ms) < ECHO_MS[2]:
                near[d.finger] = d
        for g, other in near.items():
            apart, led = abs(other.low_ms - dip.low_ms), other in self._led
            if THUMB in (f, g):
                if apart < TOGETHER_MS and (led or _thumb_led(dip, other) != (f == THUMB)):
                    return False
            elif apart < TOGETHER_MS:
                if led or self._led_better(g, other, dip, drops):
                    return False
            elif dip.deep < other.deep * _echo(ALONG[g][f], apart):
                return False
        return f != THUMB or dip.deep >= THUMB_SHARE * max(drops[INDEX:])

    def _led_better(self, g: int, other: Dip, dip: Dip, drops: list[float]) -> bool:
        """Do the depths of all fingers look more as if g had struck?"""
        for_g = _alike(drops, ALONG[g]) + EARLIER * _within(dip.began - other.began, 60)
        return (for_g, -g) > (_alike(drops, ALONG[dip.finger]), -dip.finger)


def _memory(cfg: Config) -> int:
    """Everything about a stroke is still known when it is judged."""
    return cfg.tap.max_ms + FingerTap.FALL_MS + ECHO_MS[2]


def _thumb_led(a: Dip, b: Dip) -> bool:
    """One of these two at the same moment is the thumb's. Was it the one that struck?"""
    thumb, other = (a, b) if a.finger == THUMB else (b, a)
    return thumb.deep >= THUMB_SHARE * other.deep


def _echo(along: float, apart: float) -> float:
    """The share of a neighbour's depth that a stroke of its own must reach."""
    first, second, last = ECHO_MS
    if apart <= second:
        u = (apart - first) / (second - first)
        return along + MORE[0] + (MORE[1] - MORE[0]) * u
    return (along + MORE[1]) * (last - apart) / (last - second)


def _alike(a: Sequence[float], b: Sequence[float]) -> float:
    """The cosine between two sets of depths."""
    over = sum(x * x for x in a) * sum(x * x for x in b)
    return sum(x * y for x, y in zip(a, b, strict=True)) / over**0.5 if over > 0 else 0.0


def _within(x: float, limit: float) -> float:
    return min(limit, max(-limit, x))


class Fingers:
    """One open hand at the keyboard."""

    def __init__(self, cfg: Config, habits: Sequence[Habit], pitch: float):
        """habits: all ten. pitch: pixels per key width."""
        self._cfg, self._habits, self._pixels = cfg, tuple(habits), pitch
        self._be(left=False)

    def _be(self, left: bool) -> None:
        self.left = left
        self._strokes = Strokes(self._cfg, [self._habits[number(f, left)] for f in range(5)])
        self.reset()

    def reset(self) -> None:
        """The hand went away. How deep its fingers tap is still true."""
        self._strokes.reset()
        self._frames: deque[Frame] = deque()
        self._home: list[Raw] | None = None  # raw place of every home key
        self._pitch = 1.0  # frame heights per key width
        self._usual: list[list[float]] | None = None  # lift and bend of a finger at rest
        self._moved_ms: int | None = None  # last time the hand was not calm
        self._smooth = [(OneEuro(*PEN_FILTER), OneEuro(*PEN_FILTER)) for _ in range(5)]
        self._keys: list[str | None] = [None] * 5
        self._at: list[Point] = [self._key(f) for f in range(5)]
        self.tips: tuple[Tip, ...] = ()

    @property
    def squeeze(self) -> float:
        return self._strokes.squeeze

    def update(self, t_ms: int, hand: Hand, left: bool) -> list[tuple[int, KeyTap]]:
        """Strokes and when they began, in that order."""
        if left != self.left:
            self._be(left)
        w, p = hand.w, hand.p
        high = poses.thumb_height(p, w), *self._heights(t_ms, hand)
        out = True, *(poses.reaching(w, tip, tip - 3, 1.0) for tip in TIPS[1:])
        self._frames.append(Frame(t_ms, _raw(hand)))
        while self._frames[0].t_ms < t_ms - _memory(self._cfg):
            self._frames.popleft()
        struck = self._strokes.update(t_ms, high, out)
        if self._home is None and (struck or self._calm(t_ms, hand.size)):
            self._lay(hand, struck[0].began if struck else t_ms)
        elif self._home is not None:
            self._follow(t_ms, hand)
        taps = [(dip.began, self._tap(dip)) for dip in struck]
        self._show(t_ms)
        return taps

    def _heights(self, t_ms: int, hand: Hand) -> list[float]:
        """How high the four fingertips stand."""
        w, p = hand.w, hand.p
        lifts = [poses.lift(p, w, tip, tip - 3) for tip in TIPS[1:]]
        usual = self._usual
        if usual is None:
            usual = self._usual = [[h, 0.0] for h in lifts]
        dt = t_ms - self._frames[-1].t_ms if self._frames else 0
        share = min(1.0, dt / USUAL_MS)
        first, full = HANGS
        if min(u[0] for u in usual) > first:  # most hands: the bends need not be known
            for u, lifted in zip(usual, lifts, strict=True):
                u[0] += (lifted - u[0]) * share
            return lifts
        high = []
        for u, lifted, bent in zip(usual, lifts, poses.bends(w, self.left), strict=True):
            u[1] = u[1] or bent
            u[0] += (lifted - u[0]) * share
            u[1] += (bent - u[1]) * share
            hangs = min(1.0, max(0.0, (first - u[0]) / (first - full)))
            high.append(lifted - hangs * (lifted - u[0] + BEND * (bent - u[1])))
        return high

    # ------------------------------------------------------------------ where the keys are

    def _calm(self, t_ms: int, palm: float) -> bool:
        """Has the hand been still for a while?"""
        lately = [f.raw[INDEX] for f in self._frames if f.t_ms >= t_ms - LAID_MS]
        if self._frames[0].t_ms > t_ms - LAID_MS * 0.9:
            return False
        xs, ys = [r[0] for r in lately], [r[1] for r in lately]
        still = max(max(xs) - min(xs), max(ys) - min(ys)) < STILL * palm
        return still and self._strokes.earliest is None

    def _lay(self, hand: Hand, t_ms: int) -> None:
        """The fingertips are on the home row now, as they were just before t_ms."""
        frames = [f for f in self._frames if t_ms - LAID_MS / 2 <= f.t_ms <= t_ms]
        frames = frames or [self._frames[0]]
        self._home = [_middle([f.raw[i] for f in frames]) for i in range(5)]
        p, palm = hand.p, max(hand.size, 1e-3)
        apart = CLOSER * dist(p[8], p[20]) / 3 / palm
        self._pitch = min(SPACING[1], max(SPACING[0], apart)) * palm
        self._moved_ms = None
        self._smooth = [(OneEuro(*PEN_FILTER), OneEuro(*PEN_FILTER)) for _ in range(5)]

    def _off(self, f: int, raw: Raw) -> Point:
        """From the home key of a finger to where it is, in key widths."""
        x, y, stretched = (now - home for now, home in zip(raw, self._home[f], strict=True))
        return x / self._pitch, y / self._pitch - stretched / ROW

    def _key(self, f: int) -> Point:
        x, y = layout.PAD[HOME_KEYS[number(f, self.left)]]
        return (x + (-0.5 if self.left else 0.5), y) if f == THUMB else (x, y)

    def _place(self, f: int, off: Point) -> Point:
        x, y = self._key(f)
        if f == THUMB:
            middle = layout.PAD[layout.SPACE][0]
            return middle + _within(x + off[0] - middle, THUMB_ROOM), y
        left, top, right, bottom = layout.REACH
        return min(right, max(left, x + off[0])), min(bottom, max(top, y + off[1]))

    def _follow(self, t_ms: int, hand: Hand) -> None:
        """A resting hand drifts, and the home row goes along. One that has moved lies down anew."""
        since = t_ms - 100
        now, before = self._frames[-1], next(f for f in self._frames if f.t_ms >= since)
        dt = t_ms - self._frames[-2].t_ms if len(self._frames) > 1 else 0
        a, b = now.raw[INDEX], before.raw[INDEX]
        quick = dist(a[:2], b[:2]) > STILL / 2 * hand.size
        if self._moved_ms is None or quick or self._strokes.earliest is not None:
            self._moved_ms = t_ms
        if t_ms - self._moved_ms < RESTS_MS:
            return
        offs = [self._off(f, now.raw[f]) for f in FOUR]
        dx, dy = (_middle_of([o[i] for o in offs]) for i in (0, 1))
        far, long = ELSEWHERE
        if max(abs(dx), abs(dy)) > far:
            if t_ms - self._moved_ms > long:
                self._lay(hand, t_ms)
            return
        self._shift(dx, dy, min(1.0, dt / DRIFT_MS))

    def _shift(self, dx: float, dy: float, share: float) -> None:
        """Moves the home row by a share of this many key widths."""
        dx, dy = dx * share * self._pitch, dy * share * self._pitch
        self._home = [(x + dx, y + dy, stretched) for x, y, stretched in self._home]

    # --------------------------------------------------------------------------- taps, light

    def _tap(self, dip: Dip) -> KeyTap:
        f = dip.finger
        # Whoever types fast is still on the way to the key when the finger goes down. So its place
        # is read late, but how far it stretches early, because a dip shortens it.
        half = (dip.began + dip.low_ms) / 2
        early = self._during(f, dip.began - AIM_MS / 2, dip.began + 15)
        late = self._during(f, half - AIM_MS / 2, half + AIM_MS / 2)
        off = self._off(f, (late[0], late[1], early[2]))
        at = self._place(f, off)
        key = _key_near(at, self._keys[f])
        if f != THUMB:
            x, y = layout.PAD.get(key, at)
            dx, dy = at[0] - x, at[1] - y
            if max(abs(dx), abs(dy)) < 0.5:
                self._shift(dx, dy, FROM_TAPS)
        self._at[f], self._keys[f] = at, key
        return KeyTap(key, at, number(f, self.left))

    def _during(self, f: int, begin: float, end: float) -> Raw:
        rows = [r.raw[f] for r in self._frames if begin <= r.t_ms <= end]
        return _middle(rows or [min(self._frames, key=lambda r: abs(r.t_ms - begin)).raw[f]])

    def _show(self, t_ms: int) -> None:
        if self._home is None:
            self.tips = ()
            return
        raw, k, tips = self._frames[-1].raw, self._pixels, []
        for f in range(5):
            down = self._strokes.since(f) is not None
            if not down:  # a dip is no movement over the keys
                (x, y), (sx, sy) = self._place(f, self._off(f, raw[f])), self._smooth[f]
                self._at[f] = sx(t_ms, x * k) / k, sy(t_ms, y * k) / k
                if not _well_on(self._at[f], self._keys[f]):
                    self._keys[f] = layout.tap_at(self._at[f], self._keys[f])
            tips.append(Tip(self._at[f], self._keys[f], number(f, self.left), down))
        self.tips = tuple(tips)


def _raw(hand: Hand) -> tuple[Raw, ...]:
    """What tells for each finger where it is.

    Its tip sideways, the knuckles up and down, and how far it stretches out in front of the palm,
    which means the same for a hand that is upright and one that points at the camera.
    """
    w, p = hand.w, hand.p
    y = sum(p[i][1] for i in KNUCKLES) / 4
    (x0, y0, z0), (x1, y1, z1) = w[0], w[9]
    ux, uy, uz = x1 - x0, y1 - y0, z1 - z0
    long = ux * ux + uy * uy + uz * uz
    return tuple(
        (p[t][0], y, ((w[t][0] - x1) * ux + (w[t][1] - y1) * uy + (w[t][2] - z1) * uz) / long)
        for t in TIPS
    )


def _middle(rows: Sequence[Raw]) -> Raw:
    return tuple(sum(column) / len(rows) for column in zip(*rows, strict=True))


def _middle_of(values: list[float]) -> float:
    """The mean of the two in the middle of four."""
    return sum(sorted(values)[1:3]) / 2


def _well_on(at: Point, key: str | None) -> bool:
    """So near its middle that no other key can be meant. Saves looking at all of them."""
    return key in layout.PAD and dist(at, layout.PAD[key]) < 0.4


def _key_near(at: Point, lit: str | None) -> str:
    return layout.tap_at(at, lit) or min(layout.PAD, key=lambda k: dist(layout.PAD[k], at))
