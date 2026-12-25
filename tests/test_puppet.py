import numpy as np
import pytest

from keymouse.contracts import Pose
from keymouse.reflex import poses
from keymouse.tools import puppet

ASPECT = 1 / puppet.ASPECT


def flat(h):
    return poses.flat(h.image, ASPECT)


@pytest.mark.parametrize("pitch", [0, 30, 60])
@pytest.mark.parametrize("pose", list(Pose))
def test_every_pose_reads_as_itself_even_with_jitter(pose, pitch):
    assert poses.pose(puppet.hand(pose, pitch=pitch).world) is pose
    for seed in range(50):
        assert poses.pose(puppet.hand(pose, pitch=pitch, jitter=0.02, seed=seed).world) is pose


@pytest.mark.parametrize("pose", list(Pose))
def test_the_fingertip_lands_where_asked_and_the_palm_stays_there(pose):
    h = puppet.hand(Pose.POINT, at=(0.3, 0.7))
    assert h.image[8, :2] == pytest.approx((0.3, 0.7), abs=1e-6)
    palm = [0, 5, 9, 13, 17]
    for other in (dict(join=1.0), dict(tap=1.0)):
        moved = puppet.hand(Pose.TWO, at=(0.3, 0.7), **other)
        assert moved.image[palm] == pytest.approx(h.image[palm], abs=1e-6)
    h = puppet.hand(pose)
    assert h.image.shape == h.world.shape == (21, 3)
    assert h.image.dtype == h.world.dtype == np.float32


def test_joining_closes_the_gap_steadily():
    gaps = [poses.gap(flat(puppet.hand(Pose.TWO, join=u))) for u in np.linspace(0, 1, 11)]
    assert gaps[0] > 0.45 and gaps[-1] == pytest.approx(0.2, abs=0.03)
    assert gaps == sorted(gaps, reverse=True)


@pytest.mark.parametrize("pitch", [0, 25, 50, 70])
def test_a_tap_lowers_the_fingertip_however_the_hand_is_held(pitch):
    def lift(tap):
        h = puppet.hand(tap=tap, pitch=pitch)
        return poses.lift(flat(h), h.world)

    heights = [lift(u) for u in np.linspace(0, 1, 6)]
    assert heights == sorted(heights, reverse=True)
    assert heights[0] - heights[-1] > 0.4


def test_it_is_a_right_hand_in_a_mirrored_picture():
    h = puppet.hand(Pose.PALM)
    assert h.image[4, 0] < h.image[20, 0]  # thumb on the left
    assert h.image[12, 1] < h.image[0, 1]  # fingers up
    assert np.linalg.norm(h.world[0] - h.world[9]) == pytest.approx(puppet.PALM_M, rel=1e-4)


def test_jitter_is_repeatable():
    a, b, c = (puppet.hand(jitter=0.02, seed=s).image for s in (1, 1, 2))
    assert (a == b).all() and (a != c).any()


def test_a_pose_turns_into_another_one_and_the_palm_stays():
    a, b = puppet.hand(Pose.PALM), puppet.hand(Pose.FIST)
    assert puppet.hand(Pose.PALM, into=Pose.FIST).image == pytest.approx(a.image, abs=1e-6)
    assert puppet.hand(Pose.PALM, into=Pose.FIST, turn=1).image == pytest.approx(b.image, abs=1e-6)


def test_the_other_fingers_go_along_less_and_less():
    up, down = (flat(puppet.hand(Pose.PALM, tap=u, drag=0.5)) for u in (0, 1))
    sinks = [down[tip][1] - up[tip][1] for tip in (8, 12, 16, 20)]
    assert sinks == sorted(sinks, reverse=True) and sinks[-1] > 0


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("pitch", [0, 45, 80])
def test_each_finger_taps_by_itself_and_takes_its_neighbours_along(pitch, left):
    def bends(**how):
        w = puppet.hand(Pose.PALM, pitch=pitch, left=left, bend=0.7, **how).world.tolist()
        return np.array(poses.bends(w, left))

    for finger in range(4):
        strokes = [0.0] * 5
        strokes[finger + 1] = 1.0
        went = bends(strokes=tuple(strokes)) - bends()
        assert went[finger] > 0.5 and np.delete(went, finger) == pytest.approx(0, abs=1e-3)
        along = bends(strokes=tuple(strokes), along=0.5) - bends()
        for other in range(4):
            share = 0.5 ** abs(other - finger)
            assert along[other] == pytest.approx(share * went[finger], abs=0.05)


def test_a_thumb_taps_under_the_hand():
    def height(**how):
        h = puppet.hand(Pose.PALM, **how)
        return poses.thumb_height(flat(h), h.world)

    for how in (dict(), dict(pitch=70), dict(left=True, pitch=40)):
        assert height(**how) - height(strokes=(1.0, 0, 0, 0, 0), **how) > 0.2
        assert height(strokes=(0, 1.0, 0, 0, 0), **how) == pytest.approx(height(**how))


def test_a_finger_reaches_for_other_keys_and_a_hand_turns():
    aim = ((0, 0), (0, 0), (1.0, 0), (0, 0), (0, 0))
    a, b = (flat(puppet.hand(Pose.PALM, **how)) for how in ({}, dict(aim=aim)))
    assert b[12][0] - a[12][0] == pytest.approx(puppet.KEY * 0.22, rel=0.1)
    assert b[8] == pytest.approx(a[8])
    a, b = (flat(puppet.hand(Pose.PALM, bend=1.0, aim=((0, 0), (0, y), *[(0, 0)] * 3)))
            for y in (0, 1.0))  # fmt: skip
    assert b[8][1] < a[8][1] - 0.02 and b[12] == pytest.approx(a[12])
    for left in (False, True):  # the wrist goes outwards
        p = flat(puppet.hand(Pose.PALM, roll=30, left=left))
        assert (p[0][0] > p[9][0]) != left


def test_tremor_is_slow_noise_of_the_right_size():
    tremor = puppet.Tremor(0.012, memory_ms=40, seed=3)
    off = np.array([tremor.at(t).ravel() for t in range(0, 20_000, 33)])
    assert off.std() == pytest.approx(0.012, rel=0.05)
    after = (off[1:] * off[:-1]).mean() / off.var()
    assert after == pytest.approx(np.exp(-33 / 40), abs=0.05)
