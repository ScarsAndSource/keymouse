import math

import numpy as np

from keymouse.contracts import Pose
from keymouse.reflex import poses
from keymouse.tools import puppet

ASPECT = 1 / puppet.ASPECT


def flat(h):
    return poses.flat(h.image, ASPECT)


def test_a_relaxed_bent_index_still_points():
    for tap in np.linspace(0, 1, 21):
        assert poses.pose(puppet.hand(tap=float(tap)).world) is Pose.POINT
    assert not poses.reaching(puppet.hand(Pose.FIST).world)


def test_rotation_and_size_do_not_matter():
    a = 0.6
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    for pose in Pose:
        assert poses.pose(puppet.hand(pose).world @ turn.T * 1.4) is pose


def test_lengths_do_not_depend_on_the_distance_to_the_camera():
    near, far = (puppet.hand(Pose.TWO, size=s) for s in (0.35, 0.12))
    assert abs(poses.gap(flat(near)) - poses.gap(flat(far))) < 0.01
    assert abs(poses.lift(flat(near), near.world) - poses.lift(flat(far), far.world)) < 0.01


def test_a_thumbs_up_tops_the_hand_and_a_loose_fist_does_not():
    assert poses.thumb_is_up(flat(puppet.hand(Pose.THUMB_UP)))
    assert not poses.thumb_is_up(flat(puppet.hand(Pose.FIST)))
    down = puppet.hand(Pose.THUMB_UP)
    down.image[:, 1] = 1 - down.image[:, 1]
    assert not poses.thumb_is_up(flat(down))


def test_lists_and_arrays_read_the_same_and_zeros_do_not_crash():
    w = puppet.hand(Pose.TWO).world
    assert poses.pose(w.tolist()) is poses.pose(w)
    zero = np.zeros((21, 3))
    assert poses.gap(zero[:, :2]) == math.inf and poses.lift(zero[:, :2], zero) == 0.0
    assert not poses.reaching(zero)
    poses.pose(zero)
