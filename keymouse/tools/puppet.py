"""A synthetic right hand, upright, palm to the camera: the webcam's stand-in for tests.

Built in palm lengths (wrist to middle knuckle = 1) with y up and z away from the camera, by bending
real joint chains, then converted to the image and world points the landmarker would report.
"""

from math import cos, radians, sin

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
TO_THUMB = {5: np.array((48, 52, 25)), 9: np.array((55, 52, 25))}

# thumb knuckle, joint, tip
OUT = np.array(((-0.52, 0.42, -0.08), (-0.74, 0.60, -0.10), (-1.00, 0.74, -0.10)))
UP = np.array(((-0.42, 0.46, -0.10), (-0.64, 0.72, -0.12), (-0.86, 0.94, -0.12)))
RELAXED = np.array(((-0.46, 0.46, -0.12), (-0.58, 0.74, -0.20), (-0.56, 0.98, -0.28)))
TUCKED = np.array(((-0.42, 0.46, -0.20), (-0.36, 0.66, -0.42), (-0.10, 0.72, -0.50)))

POSES = {  # thumb, then which of index, middle, ring, little are up
    Pose.OTHER: (OUT, (0, 1, 1, 1)),  # the clutch: index curled, the rest relaxed
    Pose.POINT: (RELAXED, (1, 0, 0, 0)),
    Pose.TWO: (RELAXED, (1, 1, 0, 0)),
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


def _thumb_touching(tip: np.ndarray) -> np.ndarray:
    pad = tip + (-0.06, -0.08, 0.0)  # pads touch, landmarks sit a finger's thickness apart
    bow = np.array((-0.08, 0.0, 0.0))
    reach = pad - THUMB_ROOT
    return np.array((THUMB_ROOT + 0.44 * reach + bow, THUMB_ROOT + 0.76 * reach + bow, pad))


def hand(
    pose: Pose = Pose.POINT,
    at: tuple[float, float] = (0.5, 0.45),
    pinch: float = 0.0,
    pinch2: float = 0.0,
    t_ms: int = 0,
    size: float = 0.22,
    jitter: float = 0.0,
    seed: int | None = None,
) -> HandFrame:
    """`at`: where the thumb-tip/index-tip midpoint of the open hand lands, whatever the pose.

    Closing a pinch leaves the palm where it is, so the midpoint sags a little, as in real life.

    pinch and pinch2 (0 open .. 1 touching) bring index and middle to the thumb, `size` is the palm
    length as a fraction of the frame height, `jitter` the landmark noise (std, in palm lengths).
    """
    points = _joints(pose, pinch, pinch2)
    still = _joints(pose, 0.0, 0.0)
    points[:, 1] *= -1  # both landmark sets have y growing downwards
    still[:, 1] *= -1
    world = (points - points[[0, 5, 9, 13, 17]].mean(axis=0)) * PALM_M
    scale = np.array((size * ASPECT, size, size * ASPECT))
    image = points * scale
    image[:, :2] += np.asarray(at) - ((still[4] + still[8]) / 2 * scale)[:2]
    if jitter:
        rng = np.random.default_rng(seed)
        world += rng.normal(0, jitter * PALM_M, world.shape)
        image += rng.normal(0, jitter * size, image.shape) * (ASPECT, 1.0, ASPECT)
    return HandFrame(t_ms, image.astype(np.float32), world.astype(np.float32))


def _joints(pose: Pose, pinch: float, pinch2: float) -> np.ndarray:
    """All 21 points in palm lengths, wrist at the origin."""
    thumb, up = POSES[pose]
    points = np.zeros((21, 3))
    points[0], points[1] = WRIST, THUMB_ROOT
    closing = {5: pinch, 9: pinch2}
    for (first, knuckle, lean, bones), is_up in zip(FINGERS, up, strict=True):
        flex = STRAIGHT if is_up else CURLED
        if u := closing.get(first, 0.0):
            touching = _finger(knuckle, lean, bones, TO_THUMB[first])[3]
            thumb = thumb + u * (_thumb_touching(touching) - thumb)
            flex = flex + u * (TO_THUMB[first] - flex)
        points[first : first + 4] = _finger(knuckle, lean, bones, flex)
    points[2:5] = thumb
    return points
