"""What the hand is doing, from world landmarks. Distances only, so it works at any angle and size.

`w` is the 21 world points: an array, or the same thing as nested lists, which is faster.
"""

from math import dist, inf

from keymouse.contracts import Pose

STRETCH = 1.15  # a finger is out when its tip is this much further from the wrist than its joint
NEAR = 0.6  # pinch ratio below which thumb and finger are visibly on their way to each other

_TABLE = {  # thumb, index, middle, ring, little
    (1, 1, 1, 1, 1): Pose.PALM,
    (0, 0, 0, 0, 0): Pose.FIST,
    (1, 0, 0, 0, 1): Pose.SHAKA,
    (1, 0, 0, 0, 0): Pose.THUMB_UP,
    (0, 1, 1, 0, 0): Pose.TWO,
    (1, 1, 1, 0, 0): Pose.TWO,
}


def pinch_ratio(w, tip: int = 8) -> float:
    """Thumb tip to finger tip, in palm lengths."""
    palm = dist(w[0], w[9])
    return dist(w[4], w[tip]) / palm if palm > 0 else inf


def reaching(w, tip: int = 8, knuckle: int = 5, stretch: float = STRETCH) -> bool:
    """Is the finger out in front of its knuckle? In a fist it is not, however close the thumb."""
    return dist(w[tip], w[0]) > stretch * dist(w[knuckle], w[0])


def pose(w) -> Pose:
    thumb = dist(w[4], w[17]) > 1.1 * dist(w[3], w[17])
    index, *others = (dist(w[t], w[0]) > STRETCH * dist(w[t - 2], w[0]) for t in (8, 12, 16, 20))
    if not index and reaching(w):
        # Half bent: on its way to the thumb, or to a fist. Neither is a fist yet.
        return Pose.POINT if pinch_ratio(w) < NEAR else Pose.OTHER
    return _TABLE.get((thumb, index, *others), Pose.POINT if index else Pose.OTHER)
