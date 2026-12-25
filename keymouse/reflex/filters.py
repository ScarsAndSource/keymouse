"""Smoothing, debouncing and slack: small pieces of state, each fed one frame at a time."""

from collections import deque
from math import dist, hypot, inf, pi

from keymouse.config import SwipeCfg, TapCfg


class OneEuro:
    """Casiez, Roussel and Vogel 2012: heavy smoothing at rest, little lag when moving fast."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self._min_cutoff, self._beta, self._d_cutoff = min_cutoff, beta, d_cutoff
        self._t_ms: int | None = None
        self._x = self._dx = 0.0

    def __call__(self, t_ms: int, x: float) -> float:
        if self._t_ms is None:
            self._t_ms, self._x = t_ms, x
            return x
        dt = (t_ms - self._t_ms) / 1000
        if dt <= 0:
            return self._x
        self._t_ms = t_ms
        self._dx += _alpha(self._d_cutoff, dt) * ((x - self._x) / dt - self._dx)
        cutoff = self._min_cutoff + self._beta * abs(self._dx)
        self._x += _alpha(cutoff, dt) * (x - self._x)
        return self._x


def _alpha(cutoff: float, dt: float) -> float:
    return 1 / (1 + 1 / (2 * pi * cutoff * dt))


class Tap:
    """Finds one short dip and return in the height of a fingertip.

    A dip is measured from the last peak, not from a resting height: whoever types fast starts the
    next dip before the finger is fully back up. It counts at the turning point, as soon as the
    finger is clearly on its way up again. A finger that only goes down (to reach a lower key, or
    into a fist) types nothing.
    """

    BORN_MS = 150  # a hand that has just come into the picture is not believed for this long
    SLOW_MS = 45  # a camera this slow may catch only one frame of a quick tap
    ALONE = 0.7  # other fingers dipping this much along mean that the whole hand nodded
    FALL_MS = 230  # a dip is measured from the highest point of this long: slower is sinking
    LATELY_MS = 100  # lower than this long ago: still going down
    DOWN = 0.75  # of the way down is down: some people rest there for a moment
    BACK = 0.07  # palm lengths it must come back at least: less is noise
    AREA_MS = 65  # depth times time, in units of `press`: tells a tap from noise at any frame rate
    SPIKE = 0.03  # palm lengths: a peak only one frame has seen counts this much less
    SHARE = 0.5  # of your lazier taps lately that must be reached
    PRIOR = 4  # taps that [tap] press counts for, until there are real ones
    RECENT = 12  # taps
    PRESS = (0.12, 0.2)
    EDGE = 0.04  # palm lengths: where a dip begins, whatever the threshold
    UNMISTAKABLE = 0.25  # palm lengths: a dip this deep needs only ...
    QUICK = 0.6  # ... this share of the usual way back, when the finger came down
    SWIFT_MS = 150  # within this time
    SHALLOW = 0.18  # palm lengths: hands at rest heave this much, but slowly. A dip like that ...
    STEEP = 0.75  # ... needs this share of its depth within LATELY_MS

    def __init__(self, cfg: TapCfg):
        self._cfg = cfg
        self._depths: deque[float] = deque([cfg.press / self.SHARE] * self.PRIOR, self.RECENT)
        self._learn()
        self.reset()

    def _learn(self) -> None:
        """`press` follows how deep this finger has been tapping lately."""
        lazy = sorted(self._depths)[len(self._depths) // 4]
        self.press = min(self.PRESS[1], max(self.PRESS[0], self.SHARE * lazy))

    def _tapped(self, deep: float) -> None:
        self._depths.append(deep)
        self._learn()

    def reset(self) -> None:
        self._seen: deque[tuple[int, float, float, float, bool]] = deque()  # see update()
        self._believe_ms: int | None = None
        self._last_ms: int | None = None  # the lowest point of the last tap
        self._rest = 0.0
        self.since: int | None = None  # when the dip in progress began
        self.low_ms: int | None = None  # the lowest point of this dip, or of the last one

    def depth(self) -> float:
        """0..1 of what a tap needs, for the light."""
        if not self._seen:
            return 0.0
        return min(1.0, max(0.0, (self._rest - self._seen[-1][1]) / self.press))

    def update(
        self, t_ms: int, height: float, other: float, ready: bool, third: float | None = None
    ) -> int | None:
        """Returns the time the dip began once a tap is complete.

        height, other, third: of the tapping finger and of one or two others, which stay behind
        when it taps. ready: the finger is out.
        """
        if not self._seen:
            self._believe_ms = t_ms + self.BORN_MS
        frame_ms = t_ms - self._seen[-1][0] if self._seen else 0
        self._seen.append((t_ms, height, other, other if third is None else third, ready))
        if self.since is None:
            while self._seen[0][0] < t_ms - self.FALL_MS:
                self._seen.popleft()
            self._rest = self._peak()
            if t_ms >= self._believe_ms:
                self._look_for_a_start()
            return None
        dip = [s for s in self._seen if s[0] >= self.since]
        low = min(dip, key=lambda s: s[1])
        deep = self._rest - low[1]
        if low[0] == t_ms and t_ms - self.since > self.FALL_MS + frame_ms and self._sinks(dip):
            return None
        self.low_ms = low[0]
        plain = deep > self.UNMISTAKABLE and low[0] - self.since <= self.SWIFT_MS
        back = self._cfg.rebound * (self.QUICK if plain else 1)
        if t_ms - self.since > self._cfg.max_ms:
            self._restart(low[0])
        elif ready and height >= low[1] + max(back * deep, self.BACK):
            began = self.since
            tapped = self._is_tap(dip, low, deep, frame_ms)
            self._restart(low[0])
            if tapped:
                self._last_ms = low[0]
                self._tapped(deep)
                return began
        return None

    def _sinks(self, dip: list) -> bool:
        """The finger still goes down after so long: it was sinking, and may be tapping by now."""
        before = (s[1] for s in dip if s[0] <= dip[-1][0] - self.LATELY_MS)
        if dip[-1][1] > min(before) - self.EDGE:
            return False
        while self._seen[0][0] < dip[-1][0] - self.FALL_MS:
            self._seen.popleft()
        self.since, self._rest = None, self._peak()
        self._look_for_a_start()
        return True

    def _is_tap(self, dip: list, low: tuple, deep: float, frame_ms: int) -> bool:
        if self._last_ms is not None and low[0] - self._last_ms < self._cfg.gap_ms:
            return False
        rest, first = self._rest, dip[0]
        lowered = sum(rest - s[1] > self.press / 3 for s in dip)
        if lowered < 2 and frame_ms <= self.SLOW_MS:  # one frame alone is a glitch
            return False
        own = first[1] - low[1]
        if all(first[i] - min(s[i] for s in dip) > self.ALONE * own for i in (2, 3)):
            return False  # the whole hand nodded
        down_ms = next(s[0] for s in dip if rest - s[1] >= self.DOWN * deep)
        if down_ms - first[0] > self.FALL_MS + frame_ms:
            return False  # it sank
        if (
            frame_ms <= self.SLOW_MS
            and deep < self.SHALLOW
            and self._steepest() < self.STEEP * deep
        ):
            return False  # a resting hand that heaves
        area = sum(
            (rest - b[1]) * min(b[0] - a[0], 100) for a, b in zip(dip, dip[1:], strict=False)
        )
        return area >= self.press * self.AREA_MS

    def _steepest(self) -> float:
        """How far the finger went down within LATELY_MS at most."""
        far = self.LATELY_MS + self.SLOW_MS // 2  # frames do not come on the dot
        seen = [s[:2] for s in self._seen]
        return max(
            h - low for i, (t, h) in enumerate(seen) for at, low in seen[i:] if at - t <= far
        )

    def _peak(self) -> float:
        heights = [s[1] for s in self._seen]
        twice = max((min(a, b) for a, b in zip(heights, heights[1:], strict=False)), default=-inf)
        return max(twice, max(heights) - self.SPIKE)

    def _look_for_a_start(self) -> None:
        if self._rest - self._seen[-1][1] < self.press:
            return
        edge = self._rest - self.EDGE
        first = next((s for s in reversed(self._seen) if s[1] >= edge), None)
        if first is not None and first[4]:
            self.since, self.low_ms = first[0], self._seen[-1][0]

    def _restart(self, t_ms: int) -> None:
        """The next dip is measured from what comes after t_ms."""
        self.since = None
        while len(self._seen) > 1 and self._seen[0][0] < t_ms:
            self._seen.popleft()
        self._rest = self._peak()


class FingerTap(Tap):
    """The same for one of the fingers of an open hand.

    It cannot know alone whether it tapped or went along with its neighbour. So it does not learn
    from a dip before somebody says that it `led`. A `press` that was found out in practice stays.
    """

    def __init__(self, cfg: TapCfg, press: float | None = None):
        self._fixed = press
        self.deep = 0.0  # of the last dip
        super().__init__(cfg)

    def _learn(self) -> None:
        super()._learn()
        if self._fixed is not None:
            self.press = self._fixed

    def _tapped(self, deep: float) -> None:
        self.deep = deep

    def led(self, deep: float) -> None:
        super()._tapped(deep)


class Swipe:
    """An open palm that was still for a moment and then moved up or down, quickly and straight."""

    STILL_MS = 150
    STILL = 0.2  # palm lengths
    SLIPS = 2  # frames in which a fast palm may look like something else

    def __init__(self, cfg: SwipeCfg):
        self._cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._seen: deque[tuple[int, float, float]] = deque()
        self._began: int | None = None
        self._armed = False
        self._slips = 0

    def update(self, t_ms: int, at: tuple[float, float] | None) -> str | None:
        """at: the palm in palm lengths, None when the hand is not an open palm."""
        if at is None:
            self._slips += 1
            if self._slips > self.SLIPS:
                self.reset()
            return None
        self._slips = 0
        if self._began is None:
            self._began = t_ms
        self._seen.append((t_ms, *at))
        while self._seen[0][0] < t_ms - self._cfg.max_ms:
            self._seen.popleft()
        lately = [(x, y) for t, x, y in self._seen if t >= t_ms - self.STILL_MS]
        rested = t_ms - self._began >= self.STILL_MS
        if rested and max(dist(q, at) for q in lately) < self.STILL:
            self._armed = True
        if not self._armed:
            return None
        for _, x, y in self._seen:
            dx, dy = at[0] - x, at[1] - y
            if abs(dy) >= self._cfg.travel and abs(dx) < 0.5 * abs(dy):
                self.reset()
                return "down" if dy > 0 else "up"
        return None


class Leash:
    """Follows a point at a distance. Jitter shorter than the slack never moves it."""

    def __init__(self, slack: float, at: tuple[float, float]):
        self._slack, self.at = slack, at

    def pull(self, to: tuple[float, float]) -> tuple[float, float]:
        """How far the leash was dragged by this step."""
        d = dist(to, self.at)
        if d <= self._slack:
            return 0.0, 0.0
        k = 1 - self._slack / d
        step = (to[0] - self.at[0]) * k, (to[1] - self.at[1]) * k
        self.at = self.at[0] + step[0], self.at[1] + step[1]
        return step


class Grip:
    """Takes the cursor where it is, then lets hand and cursor re-align as they travel."""

    SLACK_PX = 4.0  # tremor is not travel: a resting hand must not make the cursor creep

    def __init__(self, cursor: tuple[float, float], hand: tuple[float, float], travel_px: float):
        self._offset = cursor[0] - hand[0], cursor[1] - hand[1]
        self._left = self._travel_px = max(travel_px, 1.0)
        self._leash = Leash(self.SLACK_PX, hand)

    def follow(self, hand: tuple[float, float]) -> tuple[float, float]:
        self._left = max(0.0, self._left - hypot(*self._leash.pull(hand)))
        k = self._left / self._travel_px
        return hand[0] + self._offset[0] * k, hand[1] + self._offset[1] * k


class Hold:
    """Charges while a pose is held. Forgives brief misreads.

    A pose that has had its effect must be gone for a while before it counts again: a hand that
    relaxes flickers between poses, and must not undo what it has just done.
    """

    SLIP_MS = 130  # a misread this short is forgiven: one frame at 15 fps, 3 at 30
    REST_MS = 350
    MAX_STEP_MS = 250  # a stalled camera must not complete a hold on two frames

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._pose = self._spent = None
        self._ms = self._away = self._rest = 0

    def spend(self) -> None:
        """Whatever is held now has had its effect."""
        if self._pose is not None:
            self._spent, self._rest = self._pose, self.REST_MS
        self._ms = 0

    def update(self, dt_ms: int, pose, limits: dict) -> object | None:
        """`pose` is None when nothing holdable is seen. Returns the pose that just fired."""
        step = min(dt_ms, self.MAX_STEP_MS)
        if self._spent is not None:
            self._rest = self.REST_MS if pose is self._spent else self._rest - step
            if self._rest <= 0:
                self._spent = None
        self._away = 0 if pose is self._pose else self._away + step
        if self._away and (self._pose is None or self._away > self.SLIP_MS):
            self._pose, self._ms, self._away = pose, 0, 0
            return None
        self._ms += step
        limit = limits.get(self._pose)
        if self._away or self._pose is self._spent or limit is None or self._ms < limit:
            return None
        self.spend()
        return self._pose

    def progress(self, limits: dict) -> tuple | None:
        limit = limits.get(self._pose)
        if self._pose is self._spent or not limit or not self._ms:
            return None
        return self._pose, min(1.0, self._ms / limit)
