import math

import numpy as np

from keymouse.contracts import Pose
from keymouse.reflex import poses
from keymouse.tools import puppet


def test_a_fist_is_near_a_pinch_but_does_not_reach():
    fist, pinch = puppet.hand(Pose.FIST).world, puppet.hand(pinch=1.0).world
    assert poses.pinch_ratio(fist) < 0.4  # which is why the ratio alone is not enough
    assert not poses.reaching(fist)
    assert poses.reaching(pinch)
    assert poses.reaching(puppet.hand(pinch2=1.0).world, 12, 9)


def test_a_bent_index_is_never_a_fist():
    for pinch in np.linspace(0, 1, 21):
        assert poses.pose(puppet.hand(pinch=float(pinch)).world) is Pose.POINT
        assert poses.pose(puppet.hand(pinch2=float(pinch)).world) is Pose.POINT


def test_rotation_and_size_do_not_matter():
    a = 0.6
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    for pose in Pose:
        assert poses.pose(puppet.hand(pose).world @ turn.T * 1.4) is pose


def test_lists_and_arrays_read_the_same_and_zeros_do_not_crash():
    w = puppet.hand(Pose.TWO).world
    assert poses.pose(w.tolist()) is poses.pose(w)
    zero = np.zeros((21, 3))
    assert poses.pinch_ratio(zero) == math.inf
    assert not poses.reaching(zero)
    poses.pose(zero)
