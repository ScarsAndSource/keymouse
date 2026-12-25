"""A synthetic hand, right or left, upright, palm to the camera: the webcam's stand-in for tests.

Built in palm lengths (wrist to middle knuckle = 1) with y up and z away from the camera, by bending
real joint chains, then converted to the image and world points the landmarker would report.
"""

from math import cos, exp, radians, sin

import numpy as np

from keymouse.contracts import HandFrame, Pose

PALM_M = 0.09  # wrist to middle knuckle, metres
ASPECT = 480 / 640  # image x is a fraction of a wider side than image y

WRIST = (0.0, 0.0, 0.0)
THUMB_ROOT = np.array((-0.28, 0.20, -0.08))
# finger: first landmark, knuckle, lean in the palm plane (degrees), bone lengths
FINGERS = [
    (5, (-0.25, 0.96, 0.0), -6, (0.42, 0.25, 0.20)),
    (9, (0.0, 1.0, 0.0), 0, (0.46, 0.29, 0.20)),
    (13, (0.22, 0.94, 0.02), 6, (0.43, 0.27, 0.20)),
    (17, (0.42, 0.82, 0.05), 14, (0.33, 0.20, 0.18)),
]
# flexion at the three joints, degrees
STRAIGHT, CURLED = np.array((4, 6, 4)), np.array((80, 100, 55))
TAPPING = np.array((32, 12, 4))  # what a tap adds to the index finger
BENT = np.array((22, 38, 20))  # a relaxed typist's fingers, next to STRAIGHT
THUMB_TAP = np.array((0.14, -0.10, -0.42))  # how far its tip goes: in, down and to the palm side
KEY = 0.21  # palm lengths from one key to the next, for a finger that reaches out
ALONG = (1.0, 0.6, 0.4)  # how much of `drag` reaches middle, ring and little finger
# lean of index, middle and ring finger: standing apart, and joined
APART, JOINED = {5: -14.0, 9: 3.0, 13: 14.0}, {5: -6.0, 9: -9.7, 13: -11.5}
JOINING = {Pose.TWO: (5, 9), Pose.THREE: (5, 9, 13)}

# thumb knuckle, joint, tip
OUT = np.array(((-0.52, 0.42, -0.08), (-0.74, 0.60, -0.10), (-1.00, 0.74, -0.10)))
UP = np.array(((-0.42, 0.46, -0.10), (-0.64, 0.72, -0.12), (-0.86, 0.94, -0.12)))
RELAXED = np.array(((-0.46, 0.46, -0.12), (-0.58, 0.74, -0.20), (-0.56, 0.98, -0.28)))
TUCKED = np.array(((-0.42, 0.46, -0.20), (-0.36, 0.66, -0.42), (-0.10, 0.72, -0.50)))

POSES = {  # thumb, then which of index, middle, ring, little are up
    Pose.OTHER: (OUT, (0, 1, 1, 1)),  # the clutch: index curled, the rest relaxed
    Pose.POINT: (RELAXED, (1, 0, 0, 0)),
    Pose.TWO: (RELAXED, (1, 1, 0, 0)),
    Pose.THREE: (RELAXED, (1, 1, 1, 0)),
    Pose.PALM: (OUT, (1, 1, 1, 1)),
    Pose.FIST: (TUCKED, (0, 0, 0, 0)),
    Pose.SHAKA: (OUT, (0, 0, 0, 1)),
    Pose.THUMB_UP: (UP, (0, 0, 0, 0)),
}


def _finger(knuckle, lean, bones, flex) -> np.ndarray:
    """Knuckle and the three points after it."""
    along = np.array((sin(radians(lean)), cos(radians(lean)), 0.0))
    toward_camera = np.array((0.0, 0.0, -1.0))
    points = [np.array(knuckle, float)]
    for bone, angle in zip(bones, np.radians(np.cumsum(flex)), strict=True):
        points.append(points[-1] + bone * (cos(angle) * along + sin(angle) * toward_camera))
    return np.array(points)


def hand(
    pose: Pose = Pose.POINT,
    at: tuple[float, float] = (0.5, 0.45),
    join: float = 0.0,
    tap: float = 0.0,
    t_ms: int = 0,
    size: float = 0.22,
    pitch: float = 0.0,
    jitter: float = 0.0,
    seed: int | None = None,
    left: bool = False,
    drag: float | tuple[float, float, float] = 0.0,
    into: Pose | None = None,
    turn: float = 0.0,
    tremor: np.ndarray | None = None,
    strokes: tuple[float, ...] | None = None,
    along: float = 0.0,
    bend: float = 0.0,
    aim: tuple[tuple[float, float], ...] | None = None,
    roll: float = 0.0,
) -> HandFrame:
    """`at`: where the tip of a straight, untapping index finger lands, whatever the pose.

    So the palm stays put when the pose changes, and joining or tapping moves the fingertip a
    little, as in real life.

    join: 0 apart .. 1 touching, for Pose.TWO and THREE. tap: 0 up .. 1 down. size: the palm length
    as a fraction of the frame height. pitch: degrees the hand leans towards the camera. jitter: the
    landmark noise (std, in palm lengths). left: the other hand, a mirror image. drag: the share of
    a tap that the middle finger goes along with, about 0.1 to 0.5 on a real hand, more on an open
    one; the ring and the little finger follow it less. Three numbers set all three fingers.
    strokes: how far each finger has gone down to tap, thumb to little finger, besides `tap`. along:
    the share of a stroke that the next finger goes along with; the one after that, its square.
    bend: 1 is a typist's relaxed fingers. aim: key widths each fingertip, thumb to little finger,
    reaches to the outside of the hand and forward. roll: degrees the hand turns in the picture,
    its wrist going outwards. pitch 80 is a level hand, fingers at the camera.
    into, turn: 0 is still `pose`, 1 is the pose it is changing into. tremor: see Tremor.
    """
    points = _joints(pose, join, tap, drag, into, turn, _spread(strokes, along), bend, aim)
    still = _joints(Pose.POINT, 0.0, 0.0)
    if roll:
        c, s = cos(radians(roll)), sin(radians(roll))
        points = points @ np.array(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)))
    if pose is Pose.THUMB_UP:  # the fist lies on its side
        x, y = points[:, 0].copy(), points[:, 1].copy()
        points[:, 0], points[:, 1] = y, -x
    if left:
        points[:, 0] *= -1
        still[:, 0] *= -1
    lean = np.array(
        ((1, 0, 0), (0, cos(radians(pitch)), sin(radians(pitch))),
         (0, -sin(radians(pitch)), cos(radians(pitch))))
    )  # fmt: skip
    points, still = points @ lean.T, still @ lean.T
    points[:, 1] *= -1  # both landmark sets have y growing downwards
    still[:, 1] *= -1
    world = (points - points[[0, 5, 9, 13, 17]].mean(axis=0)) * PALM_M
    scale = np.array((size * ASPECT, size, size * ASPECT))
    image = points * scale
    image[:, :2] += np.asarray(at) - (still[8] * scale)[:2]
    if jitter:
        rng = np.random.default_rng(seed)
        world += rng.normal(0, jitter * PALM_M, world.shape)
        image += rng.normal(0, jitter * size, image.shape) * (ASPECT, 1.0, ASPECT)
    if tremor is not None:
        world += tremor * PALM_M
        image += tremor * scale
    return HandFrame(t_ms, image.astype(np.float32), world.astype(np.float32))


class Tremor:
    """Landmark noise as it really comes: off in one frame, still a little off in the next.

    Every landmark wanders by itself, `std` palm lengths far, and forgets within about `memory_ms`.
    """

    def __init__(self, std: float = 0.012, memory_ms: float = 40.0, seed: int = 0):
        self._std, self._memory_ms = std, memory_ms
        self._rng = np.random.default_rng(seed)
        self._off = self._rng.normal(0, std, (21, 3))
        self._t_ms: float | None = None

    def at(self, t_ms: float) -> np.ndarray:
        """For hand(tremor=...). Ask in the order of time."""
        if self._t_ms is not None:
            keep = exp(-max(0.0, t_ms - self._t_ms) / self._memory_ms)
            fresh = self._rng.normal(0, self._std, (21, 3))
            self._off = keep * self._off + (1 - keep * keep) ** 0.5 * fresh
        self._t_ms = t_ms
        return self._off


def _spread(strokes, along: float) -> list[float]:
    """What the strokes of all fingers do to each of them."""
    if strokes is None:
        return [0.0] * 5
    four = strokes[1:]
    went = [max(s * along ** abs(f - g) for g, s in enumerate(four)) for f in range(4)]
    return [strokes[0], *went] if along else list(strokes)


def _joints(
    pose: Pose,
    join: float,
    tap: float,
    drag=0.0,
    into: Pose | None = None,
    turn: float = 0.0,
    strokes: list[float] | None = None,
    bend: float = 0.0,
    aim=None,
) -> np.ndarray:
    """All 21 points in palm lengths, wrist at the origin."""
    thumb, up = POSES[pose]
    if into is not None:
        there, up_there = POSES[into]
        thumb = thumb + turn * (there - thumb)
        up = [a + turn * (b - a) for a, b in zip(up, up_there, strict=True)]
    drags = drag if isinstance(drag, tuple) else [drag * share for share in ALONG]
    points = np.zeros((21, 3))
    points[0], points[1] = WRIST, THUMB_ROOT
    strokes, out = strokes or [0.0] * 5, STRAIGHT + bend * (BENT - STRAIGHT)
    for i, (first, knuckle, lean, bones) in enumerate(FINGERS):
        share = (1.0, *drags)[i] * tap + strokes[i + 1]
        flex = CURLED + up[i] * (out - CURLED)
        if first in JOINING.get(pose, ()):
            lean = APART[first] + join * (JOINED[first] - APART[first])
        if aim is not None:
            lean, flex = _reaching(lean, bones, flex, *aim[i + 1])
        points[first : first + 4] = _finger(knuckle, lean, bones, flex + share * TAPPING)
    points[2:5] = thumb + strokes[0] * np.outer((0.2, 0.6, 1.0), THUMB_TAP)
    return points


def _reaching(lean, bones, flex, side: float, forward: float):
    """Lean and stretch a finger until its tip is this many keys from where it was."""
    long = sum(b * cos(a) for b, a in zip(bones, np.radians(np.cumsum(flex)), strict=True))
    goal, best = long + forward * KEY, flex
    for more in np.linspace(-0.8, 1.6, 25):  # of its bend: less stretches it, more draws it in
        bent = flex * (1 + more)
        got = sum(b * cos(a) for b, a in zip(bones, np.radians(np.cumsum(bent)), strict=True))
        if abs(got - goal) < abs(long - goal):
            long, best = got, bent
    return lean + np.degrees(np.arctan2(side * KEY, long)), best
