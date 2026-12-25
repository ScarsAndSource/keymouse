"""Two raised fingertips held together: when they meet and part, and what scrolls meanwhile.

Fingertips are followed, not the palm: many people scroll by bending the fingers. `at` is their
middle in frame heights with y growing downwards, `unit` the palm length, and what comes back is
wheel notches as if the page went with the fingers: positive when they go down.
"""

from collections import deque
from math import copysign, exp

from keymouse.config import Join, ScrollCfg
from keymouse.contracts import Pose
from keymouse.reflex import poses
from keymouse.reflex.filters import Leash, OneEuro
from keymouse.reflex.poses import Hand

JOINABLE = {Pose.TWO, Pose.THREE}
TIPS_FILTER = (2.5, 8.0)  # One Euro in frame heights


class Pair:
    """Index and middle fingertip together or apart, with hysteresis and a debounce.

    Some people's raised fingers touch all the time. So they also count as joined when nobody has
    seen them apart, as when the hand comes into the picture like that: that scrolls, but it is
    never the beginning of a click.
    """

    UNSEEN_FRAMES = 3  # needed when they were not seen apart before
    RAISE_MS = 500  # no longer ago than this the middle finger was still curled
    PALM_MS = 130  # the other fingers flicker; an open palm for longer than this is meant

    def __init__(self, cfg: Join):
        self._cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.down = False
        self.run = 0  # consecutive frames arguing for a change
        self.met = False  # seen apart before they joined: letting go may be a click
        self.raised = False  # one finger was up, and the other came up beside it
        self._apart = False
        self._curled_ms: int | None = None
        self._parted_ms = 0
        self._not_palm_ms: int | None = None

    def update(self, t_ms: int, hand: Hand, gap: float) -> str | None:
        """Returns "down", "up" or None."""
        w = hand.w
        if hand.pose is not Pose.PALM or self._not_palm_ms is None:
            self._not_palm_ms = t_ms
        palm = t_ms - self._not_palm_ms > self.PALM_MS
        if self.down:
            changing = palm or gap > self._cfg.release or not poses.hooked(w)
            needed = self._cfg.frames
        else:
            if gap > self._cfg.release and poses.reaching(w):
                self._apart = True
                if not poses.out(w, 12):
                    self._curled_ms = t_ms
            both = poses.out(w, 8) and poses.out(w, 12)
            changing = both and hand.pose in JOINABLE and gap < self._cfg.close
            needed = self._cfg.frames if self._apart else max(self._cfg.frames, self.UNSEEN_FRAMES)
        self.run = self.run + 1 if changing else 0
        if self.run < needed:
            return None
        self.down, self.run = not self.down, 0
        if self.down:
            self.met, self._apart = self._apart, False
            curled = self._curled_ms
            again = self.raised and t_ms - self._parted_ms < self.RAISE_MS
            self.raised = again or curled is not None and t_ms - curled < self.RAISE_MS
            return "down"
        self._parted_ms = t_ms
        return "up"

    def spend(self) -> None:
        """They have to be seen apart again before letting go is another click."""
        self._apart = self.met = False


class Calm:
    """Have the fingers arrived? They have when they were slow for `for_ms`."""

    SLOW = 0.35  # palm lengths a second

    def __init__(self, unit: float, for_ms: int):
        self.for_ms, self._unit = for_ms, unit
        self._seen: deque[tuple[int, float]] = deque()

    def __call__(self, t_ms: int, at: float) -> bool:
        self._seen.append((t_ms, at))
        while len(self._seen) > 2 and self._seen[1][0] <= t_ms - self.for_ms:
            self._seen.popleft()
        then, before = self._seen[0]
        took = t_ms - then
        return took >= self.for_ms and abs(at - before) / self._unit / took * 1000 < self.SLOW


CALM_MS = 100  # fingers that move are calm after this long ...
ARRIVING_MS = 250  # ... and a hand that has just come up after this long


class Push:
    """The start is where the fingers were when they had met. Off it the page runs, like a car.

    How far is how fast. Only fingers that move on purpose leave the start: it follows a slow drift,
    and after a push that shot a little over it on the way back, it is where they come to rest.
    """

    MET_WAIT_MS = 150  # the start waits for calm fingers, but not for longer than this ...
    ARRIVED_WAIT_MS = 700  # ... or this
    CURVE = 1.5  # above 1: gentle near the start
    INSIDE = 0.6  # of the dead zone: back in here is back at the start
    NEARLY = 0.4  # of the way out: calm fingers that have come back this far are back as well,
    NEAR = 0.3  # if it is not further than this, in palm lengths
    BEYOND = 0.35  # palm lengths past the start: no longer overshot but turned around
    DRIFT_MS = 1500
    RAMP_MS = 80  # until most of a change of speed is there
    MAX_STEP_MS = 100  # a stalled camera must not turn into one big jump

    def __init__(self, cfg: ScrollCfg, unit: float, t_ms: int, at: float, met: bool, raised: bool):
        """met: the fingers have just met. Otherwise they came into the picture together.

        raised: one of them has just come up, so their middle still moves without being moved.
        """
        self._cfg, self._unit = cfg, unit
        self._start = self.at = at
        self._met_at = at if met and not raised else None
        self._wait_until = t_ms + (self.MET_WAIT_MS if met else self.ARRIVED_WAIT_MS)
        self._calm = Calm(unit, CALM_MS if met else ARRIVING_MS)
        self._calm(t_ms, at)
        self._state = "settling"  # then "resting", "running", "returning"
        self._off_frames = 0
        self._side = 0.0  # +1: the fingers are above the start
        self._rate = 0.0  # notches a second
        self._t_ms = t_ms
        self.ever = False  # it has scrolled
        self.push = 0.0  # -1..1 for the light, up is positive

    @property
    def running(self) -> bool:
        return self._state == "running"

    def update(self, t_ms: int, at: float) -> float:
        dt = min(t_ms - self._t_ms, self.MAX_STEP_MS)
        self._t_ms, self.at = t_ms, at
        calm = self._calm(t_ms, at)
        dead = self._cfg.dead
        off = (self._start - at) / self._unit
        if self._state == "settling":
            self._start = at
            if not calm and t_ms >= self._wait_until and self._met_at is not None:
                self._start = self._met_at  # they met and went off at once: that was the push
            if calm or t_ms >= self._wait_until:
                self._state, self._calm.for_ms = "resting", CALM_MS
        elif self._state == "resting":
            self._off_frames = self._off_frames + 1 if abs(off) > dead else 0
            if self._off_frames >= 2:
                self._run(off)
            elif not self._off_frames:
                self._start += (at - self._start) * (1 - exp(-dt / self.DRIFT_MS))
        elif self._state == "returning":
            if off * self._side > dead or abs(off) > self.BEYOND:
                self._run(off)
            elif calm:
                self._start, self._state, self._off_frames = at, "resting", 0
        else:
            self._furthest = max(self._furthest, abs(off))
            nearly = abs(off) < min(self.NEAR, self.NEARLY * self._furthest)
            if off * self._side < self.INSIDE * dead or (nearly and calm):
                self._state, self._rate, self.push = "returning", 0.0, 0.0
                if nearly and calm:
                    self._start, self._state, self._off_frames = at, "resting", 0
        if not self.running:
            return 0.0
        far = min(1.0, max(0.0, abs(off) - dead) / (1 - dead)) if dead < 1 else 1.0
        self._rate += (self._cfg.speed * far**self.CURVE - self._rate) * (
            1 - exp(-dt / self.RAMP_MS)
        )
        self.push = copysign(far, self._side)
        return -self._side * self._rate * dt / 1000

    def _run(self, off: float) -> None:
        self._state, self._side, self.ever = "running", copysign(1.0, off), True
        self._furthest = abs(off)


class Drag:
    """The page sticks to the fingers, one to one."""

    SLACK = 0.02  # palm lengths
    push = 0.0

    def __init__(self, cfg: ScrollCfg, move: float, unit: float, at: float, met: bool):
        """move: how far the fingers must go before it is a scroll. met: see Push."""
        self._cfg, self._move, self._unit = cfg, move, unit
        self._start = self.at = at
        self._leash: Leash | None = None
        self._arriving = None if met else Calm(unit, ARRIVING_MS)

    @property
    def running(self) -> bool:
        return self._leash is not None

    @property
    def ever(self) -> bool:
        return self.running

    def update(self, t_ms: int, at: float) -> float:
        self.at = at
        if self._arriving:
            self._start = at
            if self._arriving(t_ms, at):
                self._arriving = None
        elif self._leash is None:
            if abs(at - self._start) >= self._move * self._unit:
                self._leash = Leash(self.SLACK * self._unit, (0.0, at))
        else:
            return self._leash.pull((0.0, at))[1] / self._unit * self._cfg.notches_per_palm
        return 0.0


class Tips:
    """The middle of the two fingertips, up and down, without its noise."""

    def __init__(self):
        self._y = OneEuro(*TIPS_FILTER)

    def __call__(self, t_ms: int, p) -> float:
        return self._y(t_ms, (p[8][1] + p[12][1]) / 2)
