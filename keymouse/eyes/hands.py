"""Which hand is which, from one frame to the next.

A landmarker that follows a hand from frame to frame knows it better than anything else. A hand it
has just found is recognised by where a palm was a moment ago; its left and right flicker, so that
label only stretches how far a hand may have jumped.
"""

from dataclasses import dataclass
from math import dist

from keymouse.contracts import HandFrame

# The hand in charge may be gone this long before another one takes over. It rides out a dropout
# (up to six frames at 15 fps) and still feels prompt when somebody really changes hands.
GRACE_MS = 400

# In palm lengths, between palm centres:
SAME = 0.4  # two finds nearer than this are one hand; real palms cannot be
LEAP = 0.4  # how far a hand may turn up from where it was, plus one for every LEAP_MS since
LEAP_MS = 150
LEAP_MAX = 1.0  # all of this counts double when the label agrees
STRANGER = 0.5  # what a different left or right label counts for when two hands are matched
FOLLOWED = 1.2  # no followed hand gets further in a frame: the model has slipped onto another one


@dataclass(frozen=True, slots=True)
class Seen:
    """One hand as the model reports it."""

    frame: HandFrame
    side: str = ""  # "Left" or "Right", often wrong
    after: HandFrame | None = None  # the hand of the frame before that this one was followed from


@dataclass(frozen=True, slots=True)
class _Spot:
    seen: Seen
    at: tuple[float, float]  # palm centre in frame heights
    palm: float
    t_ms: int

    def far(self, old: "_Spot") -> float:
        return dist(self.at, old.at) / max(self.palm, old.palm, 1e-6)

    def follows(self, old: "_Spot") -> bool:
        return self.seen.after is old.seen.frame and self.far(old) <= FOLLOWED

    def cost(self, old: "_Spot") -> float:
        if self.follows(old):
            return 0.0
        return self.far(old) + STRANGER * (self.seen.side != old.seen.side)

    def could_be(self, old: "_Spot") -> bool:
        reach = min(LEAP + (self.t_ms - old.t_ms) / LEAP_MS, LEAP_MAX)
        reach *= 2 if self.seen.side == old.seen.side else 1
        return self.follows(old) or self.far(old) <= reach


def _spot(seen: Seen, t_ms: int, aspect: float) -> _Spot:
    p = [(x * aspect, y) for x, y, _ in seen.frame.image.tolist()]
    palm = [p[i] for i in (0, 5, 9, 13, 17)]
    centre = (sum(x for x, _ in palm) / 5, sum(y for _, y in palm) / 5)
    return _Spot(seen, centre, max(dist(p[0], p[9]), dist(p[5], p[17])), t_ms)


def apart(a: Seen, b: Seen, aspect: float) -> float:
    """Between two palms, in palm lengths."""
    return _spot(a, 0, aspect).far(_spot(b, 0, aspect))


class Hands:
    def __init__(self):
        self._hand: _Spot | None = None  # where each was last seen
        self._other: _Spot | None = None
        self.tracking = False  # the hand in charge was there in the last frame
        self.unsure = False  # it was not, but another one was

    def sort(
        self, seen: list[Seen], t_ms: int, aspect: float
    ) -> tuple[HandFrame | None, HandFrame | None]:
        """The hand in charge and the other one. Either may be missing."""
        self._expire(t_ms)
        spots = self._distinct(seen, t_ms, aspect)
        hand, other = self._match(spots)
        self.tracking = hand is not None
        self.unsure = hand is None and other is not None
        self._hand = hand or self._hand
        self._other = other or self._other
        return hand and hand.seen.frame, other and other.seen.frame

    def _expire(self, t_ms: int) -> None:
        if self._other and t_ms - self._other.t_ms > GRACE_MS:
            self._other = None
        if self._hand and t_ms - self._hand.t_ms > GRACE_MS:
            self._hand, self._other = self._other, None

    def _distinct(self, seen: list[Seen], t_ms: int, aspect: float) -> list[_Spot]:
        """Without doubles, likeliest first: nearest to the hand in charge, or else the largest."""
        spots = [_spot(s, t_ms, aspect) for s in seen]
        old = self._hand
        spots.sort(key=lambda s: s.cost(old) if old else -s.palm)
        out: list[_Spot] = []
        for spot in spots:
            if all(spot.far(kept) >= SAME for kept in out):
                out.append(spot)
        return out[:2]

    def _match(self, spots: list[_Spot]) -> tuple[_Spot | None, _Spot | None]:
        first, second = (*spots, None, None)[:2]
        hand, other = self._hand, self._other
        if first is None or hand is None:
            return first, second
        if other and second:
            if first.cost(hand) + second.cost(other) > second.cost(hand) + first.cost(other):
                first, second = second, first
        elif other and first.cost(other) < first.cost(hand):
            return None, first
        if first.could_be(hand):
            return first, second
        return None, second if other and second else first
