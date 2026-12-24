import numpy as np
import pytest

from keymouse.contracts import Pose
from keymouse.reflex import poses
from keymouse.tools import puppet


@pytest.mark.parametrize("pose", list(Pose))
def test_every_pose_reads_as_itself_even_with_jitter(pose):
    assert poses.pose(puppet.hand(pose).world) is pose
    for seed in range(50):
        assert poses.pose(puppet.hand(pose, jitter=0.02, seed=seed).world) is pose


@pytest.mark.parametrize("pose", list(Pose))
def test_the_open_pinch_point_lands_where_asked_and_the_palm_stays_there(pose):
    h = puppet.hand(pose, at=(0.3, 0.7))
    assert (h.image[4, :2] + h.image[8, :2]) / 2 == pytest.approx((0.3, 0.7), abs=1e-6)
    for pinch in (0.6, 1.0):
        closing = puppet.hand(pose, at=(0.3, 0.7), pinch=pinch)
        palm = [0, 5, 9, 13, 17]
        assert closing.image[palm] == pytest.approx(h.image[palm], abs=1e-6)
    assert h.image.shape == h.world.shape == (21, 3)
    assert h.image.dtype == h.world.dtype == np.float32


@pytest.mark.parametrize(("arg", "tip"), [("pinch", 8), ("pinch2", 12)])
def test_pinching_closes_the_ratio_steadily(arg, tip):
    ratios = [poses.pinch_ratio(puppet.hand(**{arg: u}).world, tip) for u in np.linspace(0, 1, 11)]
    assert ratios[0] > 0.6
    assert ratios[-1] == pytest.approx(0.1, abs=0.03)
    assert ratios == sorted(ratios, reverse=True)


def test_a_middle_pinch_leaves_the_index_alone():
    assert poses.pinch_ratio(puppet.hand(pinch2=1.0).world, 8) > 0.6


def test_it_is_a_right_hand_in_a_mirrored_picture():
    h = puppet.hand(Pose.PALM)
    assert h.image[4, 0] < h.image[20, 0]  # thumb on the left
    assert h.image[12, 1] < h.image[0, 1]  # fingers up
    assert np.linalg.norm(h.world[0] - h.world[9]) == pytest.approx(puppet.PALM_M, rel=1e-4)


def test_jitter_is_repeatable():
    a, b, c = (puppet.hand(jitter=0.02, seed=s).image for s in (1, 1, 2))
    assert (a == b).all() and (a != c).any()
