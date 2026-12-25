"""The cursor on its way after a fingertip, and the dip of that finger that is a click."""

from collections import deque
from math import dist, exp

from keymouse.config import Pointer as PointerCfg
from keymouse.config import TapCfg
from keymouse.contracts import MoveTo, Pose
from keymouse.reflex import poses
from keymouse.reflex.filters import Grip, Leash, OneEuro, Tap
from keymouse.reflex.poses import Hand

POINTING = {Pose.POINT, Pose.TWO, Pose.THREE}
MEMORY_MS = 700


class Pointer:
    """The cursor. It follows, or it holds still and later goes on from where it is."""

    CATCH_UP_MS = 100

    def __init__(self, cfg: PointerCfg, screen: tuple[int, int]):
        self._cfg, self._screen = cfg, screen
        self.at: tuple[float, float] | None = None
        self._told: tuple[int, int] | None = None  # last pixel sent in an event
        self.reset()

    def reset(self) -> None:
        """Forget the hand. The cursor stays where it is."""
        self._trail: deque[tuple[int, tuple[float, float]]] = deque()
        self.let_go()

    def forget(self) -> None:
        """The real mouse may move it from now on."""
        self.at = self._told = None
        self.reset()

    def let_go(self) -> None:
        """Afterwards start from where the finger is then, not from where it was."""
        self._grip: Grip | None = None
        self._rest: Leash | None = None
        self._late: tuple[float, float] | None = None
        self.hold()

    def hold(self) -> None:
        """Stand still for a moment, and then be under the finger again as if nothing had been."""
        self._x, self._y = (OneEuro(self._cfg.min_cutoff, self._cfg.beta) for _ in range(2))
        self._held = True

    def follow(self, t_ms: int, hand: tuple[float, float]) -> list[MoveTo]:
        """hand: the pixel the finger points at."""
        hand = self._x(t_ms, hand[0]), self._y(t_ms, hand[1])
        if self.at is None:
            self.at = self._on_screen(hand)
        if self._grip is None:
            self._grip = Grip(self.at, hand, self._cfg.clutch_px)
            self._rest = Leash(self._cfg.steady_px, self.at)
        elif self._held:  # glide to it, do not leap
            to = self._grip.follow(hand)
            self._late = self.at[0] - to[0], self.at[1] - to[1]
            self._late_ms = t_ms
        self._held = False
        x, y = self._grip.follow(hand)
        if self._late is not None:
            k = exp(-(t_ms - self._late_ms) / self.CATCH_UP_MS)
            x, y = x + self._late[0] * k, y + self._late[1] * k
            if k < 0.02:
                self._late = None
        self._rest.pull((x, y))
        return self.move(self._rest.at)

    def move(self, at: tuple[float, float]) -> list[MoveTo]:
        self.at = self._on_screen(at)
        pixel = round(self.at[0]), round(self.at[1])
        if pixel == self._told:
            return []
        self._told = pixel
        return [MoveTo(*self.at)]

    def remember(self, t_ms: int) -> None:
        if self.at is not None:
            self._trail.append((t_ms, self.at))
        while self._trail and self._trail[0][0] < t_ms - MEMORY_MS:
            self._trail.popleft()

    def back_to(self, t_ms: int) -> list[MoveTo]:
        """Where the cursor was then."""
        before = [at for t, at in self._trail if t <= t_ms]
        at = before[-1] if before else self._trail[0][1] if self._trail else None
        return self.move(at) if at is not None else []

    def _on_screen(self, p: tuple[float, float]) -> tuple[float, float]:
        w, h = self._screen
        return min(w - 1.0, max(0.0, p[0])), min(h - 1.0, max(0.0, p[1]))


class Dip:
    """The index finger dips and comes back: a click. Tap finds dips, this one says which count.

    A finger that points also goes down and up. So a click falls quickly, comes from a finger that
    was not on its way up, and leaves the rest of the hand where it is. From the moment the finger
    falls quickly the cursor must stand still, whatever it turns out to have been.
    """

    FALL, FALL_MS = 0.1, 100  # palm lengths within ms: quicker than a finger that points
    SAME_MS = 150  # Tap and we agree on when it began, or it was something else
    TOP = 0.04  # palm lengths below the highest point the dip begins
    DOWN_MS = 330  # still not on the way back: it went to point down there
    LONG_MS = 600
    HOME = 0.06  # palm lengths: this near to where it began it is back
    REST_MS = 250  # after a click the finger has this long to get there
    OTHERS = 0.25  # palm lengths the middle finger may move at least ...
    SHARE = 0.7  # ... or this share of the dip
    DEEP = 0.17  # palm lengths a click takes at least; a key takes less, for keys sit still
    CARRIED = 0.35  # palm lengths the whole hand may move, and never further than the finger
    RISING_MS = 200
    RISING = 0.79  # share of the dip

    def __init__(self, cfg: TapCfg):
        self._tap = Tap(cfg)
        self.reset()

    def reset(self) -> None:
        self._tap.reset()
        # time, height of the index and of the middle finger, knuckle, pointing
        self._seen: deque[tuple[int, float, float, tuple[float, float], bool]] = deque()
        self._stop()
        self._clicked_ms: int | None = None

    def _stop(self) -> None:
        self.since: int | None = None  # the finger falls since then, and the cursor stands still
        self._top = self._low = 0.0
        self._home_by: int | None = None  # it was a click, and the finger is going home

    @property
    def depth(self) -> float:
        return self._tap.depth() if self.since is not None and self._home_by is None else 0.0

    def update(self, t_ms: int, hand: Hand, lift: float, ready: bool) -> bool:
        """Is this the frame that completes a click? It belongs to where the cursor was at since."""
        mid = poses.lift(hand.p, hand.w, 12, 9)
        self._seen.append((t_ms, lift, mid, hand.p[5], ready))
        while self._seen[0][0] < t_ms - MEMORY_MS:
            self._seen.popleft()
        if self.since is None:
            self._look_for_a_fall(t_ms, lift, ready)
        began = self._tap.update(t_ms, lift, mid, ready)
        if self.since is None:
            return False
        self._low = min(self._low, lift)
        if began is not None and self._home_by is None and self._counts(began, hand.size):
            self._clicked_ms, self._home_by = t_ms, t_ms + self.REST_MS
            return True
        home = lift > self._top - self.HOME
        if self._home_by is not None:
            if home or t_ms >= self._home_by:
                self._stop()
            return False
        took = t_ms - self.since
        back = lift - self._low > 0.3 * (self._top - self._low)
        if home or took > self.LONG_MS or (took > self.DOWN_MS and not back):
            self._stop()
        return False

    def _look_for_a_fall(self, t_ms: int, lift: float, ready: bool) -> None:
        lately = [s for s in self._seen if s[0] >= t_ms - self.FALL_MS]
        if len(lately) < 3:  # a slow camera
            lately = list(self._seen)[-3:]
        top = max(s[1] for s in lately)
        if not ready or top - lift < self.FALL:
            return
        self.since = next(s[0] for s in reversed(lately) if s[1] >= top - self.TOP)
        self._top, self._low = top, lift

    def _counts(self, began: int, size: float) -> bool:
        if abs(began - self.since) > self.SAME_MS:
            return False
        top = max(s[1] for s in self._seen if s[0] >= min(began, self.since))
        deep = top - self._low
        if deep < self.DEEP:
            return False
        during = [s for s in self._seen if s[0] >= self.since - self.FALL_MS]
        mids = [s[2] for s in during]
        if max(mids) - min(mids) > max(self.OTHERS, self.SHARE * deep):
            return False  # another finger came or went, or the whole hand nodded
        here = during[0][3]
        if max(dist(s[3], here) for s in during) > min(self.CARRIED, deep) * size:
            return False
        if sum(not s[4] for s in during) > 1:
            return False
        if self._clicked_ms is not None and self.since - self._clicked_ms < self.RISING_MS:
            return True  # the finger comes from the click before
        before = [s[1] for s in self._seen if self.since - self.RISING_MS <= s[0] <= self.since]
        return top - min(before) < self.RISING * deep
