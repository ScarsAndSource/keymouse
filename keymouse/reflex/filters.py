"""Smoothing, debouncing and slack: small pieces of state, each fed one frame at a time."""

from math import dist, hypot, pi

from keymouse.config import Pinch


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
    """One pinch, with hysteresis and a debounce of `frames` consecutive frames.

    It closes only after it has been seen open, so a hand that enters the picture already pinched,
    or a drag that lost the hand for a moment, never presses anything by itself.
    """

    def __init__(self, cfg: Pinch):
        self._cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.down = False
        self.run = 0  # consecutive frames arguing for a change
        self._seen_open = False

    def update(self, ratio: float, reaching: bool, allowed: bool = True) -> str | None:
        """Returns "down", "up" or None. A finger that is not reaching is curled into the palm."""
        is_open = ratio > self._cfg.release
        if self.down:
            changing = is_open or not reaching
        else:
            # Curled in next to the thumb is a fist. Opening it passes near a pinch as well.
            self._seen_open = is_open or (self._seen_open and reaching)
            changing = allowed and reaching and self._seen_open and ratio < self._cfg.close
        self.run = self.run + 1 if changing else 0
        if self.run < max(1, self._cfg.frames):
            return None
        self.down, self.run = not self.down, 0
        return "down" if self.down else "up"


class Leash:
    """Follows a point at a distance. Jitter shorter than the slack never moves it."""

    def __init__(self, slack: float, at: tuple[float, float]):
        self._slack, self._at = slack, at

    def pull(self, to: tuple[float, float]) -> tuple[float, float]:
        """How far the leash was dragged by this step."""
        d = dist(to, self._at)
        if d <= self._slack:
            return 0.0, 0.0
        k = 1 - self._slack / d
        step = (to[0] - self._at[0]) * k, (to[1] - self._at[1]) * k
        self._at = self._at[0] + step[0], self._at[1] + step[1]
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
