"""What the hand is doing, from its landmarks.

`w` is the 21 world points: an array, or the same thing as nested lists, which is faster. Poses use
distances only, so they work at any angle and size. `p` is the 21 image points with both axes in
frame heights, see flat(). Lengths come out in palm lengths.
"""

from math import dist, inf
from typing import NamedTuple

import numpy as np

from keymouse.contracts import HandFrame, Pose

STRETCH = 1.15  # a finger is out when its tip is this much further from the wrist than its joint
FORWARD = 0.5  # what a fingertip coming towards the camera adds to a dip, next to going down
THUMB_ABOVE = 0.2  # palm lengths by which a raised thumb tops the rest of the hand

PALM = (0, 5, 9, 13, 17)  # wrist and knuckles: what the fingers cannot move
PALM_M = (0.01, 1.0)  # a palm length outside this is not a hand

_TABLE = {  # thumb, index, middle, ring, little
    (1, 1, 1, 1, 1): Pose.PALM,
    (0, 0, 0, 0, 0): Pose.FIST,
    (1, 0, 0, 0, 1): Pose.SHAKA,
    (1, 0, 0, 0, 0): Pose.THUMB_UP,
    (0, 1, 1, 0, 0): Pose.TWO,
    (1, 1, 1, 0, 0): Pose.TWO,
    (0, 1, 1, 1, 0): Pose.THREE,
    (1, 1, 1, 1, 0): Pose.THREE,
}


class Hand(NamedTuple):
    """One hand in one frame, read once for everybody."""

    frame: HandFrame
    w: list  # world points as nested lists: much faster than numpy here
    p: list[tuple[float, float]]  # see flat()
    pose: Pose
    palm: tuple[float, float]  # its middle, in frame heights
    size: float


def read(hand: HandFrame | None, aspect: float) -> Hand | None:
    """None unless it is a real hand."""
    if hand is None or not (np.isfinite(hand.world).all() and np.isfinite(hand.image).all()):
        return None
    w = hand.world.tolist()
    if not PALM_M[0] < dist(w[0], w[9]) < PALM_M[1] or np.ptp(hand.image[:, :2]) <= 0.01:
        return None
    p = flat(hand.image, aspect)
    shown = pose(w)
    if shown is Pose.THUMB_UP and not thumb_is_up(p):
        shown = Pose.OTHER
    palm = sum(p[i][0] for i in PALM) / 5, sum(p[i][1] for i in PALM) / 5
    return Hand(hand, w, p, shown, palm, size(p))


def flat(image, aspect: float) -> list[tuple[float, float]]:
    """Image points in frame heights, so that a length means the same in every direction."""
    return [(x * aspect, y) for x, y, _ in image.tolist()]


def size(p) -> float:
    """Palm length. Knuckle width stands in when the palm is tilted away from the camera."""
    return max(dist(p[0], p[9]), 1.2 * dist(p[5], p[17]))


def gap(p) -> float:
    """Between the tips of index and middle finger."""
    palm = size(p)
    return dist(p[8], p[12]) / palm if palm > 0 else inf


def lift(p, w, tip: int = 8, knuckle: int = 5) -> float:
    """How high a fingertip stands over its own knuckle. A tap is a short dip of this.

    Measured from the knuckle, so moving the whole hand changes nothing. With the hand upright a
    tapping finger comes towards the camera more than it goes down, so depth counts as well.
    """
    palm, deep = size(p), dist(w[0], w[9])
    if palm <= 0 or deep <= 0:
        return 0.0
    return (p[knuckle][1] - p[tip][1]) / palm - FORWARD * (w[knuckle][2] - w[tip][2]) / deep


def reaching(w, tip: int = 8, knuckle: int = 5, stretch: float = STRETCH) -> bool:
    """Is the finger out in front of its knuckle, straight or bent? In a fist it is not."""
    return dist(w[tip], w[0]) > stretch * dist(w[knuckle], w[0])


def out(w, tip: int) -> bool:
    """Is the finger straight?"""
    return dist(w[tip], w[0]) > STRETCH * dist(w[tip - 2], w[0])


def reach(w, tip: int) -> float:
    """How far a fingertip is from the wrist, next to its knuckle: 0.7 in a fist, 1.8 straight."""
    knuckle = dist(w[tip - 3], w[0])
    return dist(w[tip], w[0]) / knuckle if knuckle > 0 else 0.0


def hooked(w) -> bool:
    """Are index and middle finger still out, however far they are bent? In a fist they are not."""
    index, middle = reach(w, 8), reach(w, 12)
    if index > 1.0 and middle > 1.0:
        return True
    two, rest = (index + middle) / 2, (reach(w, 16) + reach(w, 20)) / 2
    if abs(index - middle) > 0.45:  # one of them went down
        return False
    return two > 0.87 and two > rest + 0.15


def clenched(w) -> bool:
    """A fist that is made on purpose. The curled hand of a resting typist reads as one too."""
    return sum(reach(w, tip) for tip in (8, 12, 16, 20)) / 4 < 0.98


def wide_open(w) -> bool:
    """All four fingers quite straight: a palm that is shown, not the relaxed hand of a typist."""
    return all(dist(w[tip], w[0]) > 1.27 * dist(w[tip - 2], w[0]) for tip in (8, 12, 16, 20))


def pose(w) -> Pose:
    thumb = dist(w[4], w[17]) > 1.1 * dist(w[3], w[17])
    # A relaxed pointing finger is bent. It points all the same.
    index = out(w, 8) or reaching(w)
    others = (out(w, 12), out(w, 16), out(w, 20))
    return _TABLE.get((thumb, index, *others), Pose.POINT if index else Pose.OTHER)


def thumb_is_up(p) -> bool:
    """The thumb tops everything else. Tells a thumbs up from a fist with a loose thumb."""
    return p[4][1] < min(y for i, (_, y) in enumerate(p) if i not in (3, 4)) - THUMB_ABOVE * size(p)
