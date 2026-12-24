"""Smoothing, debouncing and slack: small pieces of state, each fed one frame at a time."""

from collections import deque
from math import dist, hypot, pi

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


class Switch:
    """Two fingertips together or apart, with hysteresis and a debounce of `frames` frames.

    It closes only after it has been seen open, so a hand that enters the picture with its fingers
    together, or one that was lost for a moment, never does anything by itself.
    """

    def __init__(self, close: float, release: float, frames: int):
        self._close, self._release, self._frames = close, release, max(1, frames)
        self.reset()

    def reset(self) -> None:
        self.down = False
        self.run = 0  # consecutive frames arguing for a change
        self._seen_open = False

    def update(self, gap: float, ready: bool) -> str | None:
        """Returns "down", "up" or None. ready: both fingers are out, so the gap means something."""
        if self.down:
            changing = gap > self._release or not ready
        else:
            self._seen_open = self._seen_open or gap > self._release
            changing = ready and self._seen_open and gap < self._close
        self.run = self.run + 1 if changing else 0
        if self.run < self._frames:
            return None
        self.down, self.run = not self.down, 0
        self._seen_open = not self.down
        return "down" if self.down else "up"


class Tap:
    """Finds one short dip and return in the height of a fingertip.

    It reports on the way back up, so a finger that only goes down (to reach a lower key, or into a
    fist) types nothing. It tells you when the dip began, because that is where you were aiming.
    """

    REST_MS = 300  # the height before a tap is what the finger mostly had for this long
    SLOW_MS = 45  # a camera this slow may catch only one frame of a quick tap
    ALONE = 0.7  # another finger dipping this much along means that the whole hand nodded

    def __init__(self, cfg: TapCfg):
        self._cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._seen: deque[tuple[int, float, float, bool]] = deque()  # see update()
        self._quiet_until: int | None = None
        self._end()

    def _end(self) -> None:
        self.since: int | None = None  # when the dip in progress began
        self._rest = self._low = 0.0
        self._other_rest = self._other_low = 0.0
        self._deep = 0  # frames that were clearly down

    def depth(self) -> float:
        """0..1 of what a tap needs, for the light."""
        if not self._seen:
            return 0.0
        rest = self._rest if self.since is not None else self._usual()
        return min(1.0, max(0.0, (rest - self._seen[-1][1]) / self._cfg.press))

    def update(self, t_ms: int, height: float, other: float, ready: bool) -> int | None:
        """Returns the time the dip began once a tap is complete.

        height and other: of the tapping finger and of its neighbour. ready: the finger is out.
        """
        self._before_ms = self._seen[-1][0] if self._seen else t_ms
        self._seen.append((t_ms, height, other, ready))
        while self._seen[0][0] < t_ms - self.REST_MS:
            self._seen.popleft()
        if self.since is None:
            if self._quiet_until is None or t_ms >= self._quiet_until:
                self._look_for_a_start()
            return None
        self._low, self._other_low = min(self._low, height), min(self._other_low, other)
        dip = self._rest - self._low
        self._deep += self._rest - height > self._cfg.press / 3
        if t_ms - self.since > self._cfg.max_ms:
            self._restart()
        elif height >= self._low + self._cfg.rebound * dip:
            began, deep = self.since, self._deep
            nodded = self._other_rest - self._other_low > self.ALONE * dip
            self._restart()
            slow = t_ms - self._before_ms > self.SLOW_MS
            if (deep >= 2 or slow) and not nodded:  # one frame alone is a tracking glitch
                self._quiet_until = t_ms + self._cfg.gap_ms
                return began
        return None

    def _usual(self) -> float:
        """Not the highest: with noise that is a height the finger never had."""
        heights = sorted(h for _, h, _, _ in self._seen)
        return heights[len(heights) * 3 // 4]

    def _look_for_a_start(self) -> None:
        rest = self._usual()
        now = self._seen[-1][1]
        if rest - now < self._cfg.press:
            return
        edge = rest - self._cfg.press / 2
        began, _, other, ready = next(s for s in reversed(self._seen) if s[1] > edge)
        if not ready:
            return
        self.since, self._other_rest = began, other
        self._rest, self._low, self._other_low = rest, now, self._seen[-1][2]
        low = rest - self._cfg.press / 3
        self._deep = sum(t > began - 70 and h < low for t, h, _, _ in self._seen)

    def _restart(self) -> None:
        self._end()
        while len(self._seen) > 1:
            self._seen.popleft()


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
    """Charges while a pose is held. Forgives brief misreads and fires once until the pose ends."""

    SLIPS = 2  # frames
    MAX_STEP_MS = 250  # a stalled camera must not complete a hold on two frames

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._pose = None
        self._ms = self._slips = 0
        self._spent = False

    def spend(self) -> None:
        """Whatever is held now has had its effect: it must end before it counts again."""
        self._spent = True

    def update(self, dt_ms: int, pose, limits: dict) -> object | None:
        """`pose` is None when nothing holdable is seen. Returns the pose that just fired."""
        if pose is self._pose:
            self._slips = 0
        elif self._slips < self.SLIPS and self._pose is not None:
            self._slips += 1
        else:
            self._pose, self._spent = pose, False
            self._ms = self._slips = 0
            return None
        self._ms += min(dt_ms, self.MAX_STEP_MS)
        limit = limits.get(self._pose)
        if self._spent or self._slips or limit is None or self._ms < limit:
            return None
        self._spent = True
        return self._pose

    def progress(self, limits: dict) -> tuple | None:
        limit = limits.get(self._pose)
        if self._spent or not limit or not self._ms:
            return None
        return self._pose, min(1.0, self._ms / limit)
