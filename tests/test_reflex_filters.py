import random
from statistics import pstdev

import pytest

from keymouse.config import Pinch
from keymouse.contracts import Pose
from keymouse.reflex.filters import Grip, Hold, Leash, OneEuro, Switch


def test_one_euro_is_calm_at_rest_and_quick_in_motion():
    rng = random.Random(1)
    noise = [500 + rng.gauss(0, 5) for _ in range(300)]
    f = OneEuro(1.0, 0.007)
    rest = [f(i * 33, x) for i, x in enumerate(noise)][60:]
    assert pstdev(rest) < 0.5 * pstdev(noise)

    f = OneEuro(1.0, 0.007)
    for i in range(30):  # 1500 px/s
        out = f(i * 33, i * 50.0)
    assert 29 * 50 - out < 40


def test_one_euro_survives_repeated_and_backward_timestamps():
    f = OneEuro(1.0, 0.007)
    assert f(100, 1.0) == 1.0
    assert f(100, 9.0) == 1.0
    assert f(50, 9.0) == 1.0


def switch(frames=2):
    return Switch(Pinch(close=0.25, release=0.40, frames=frames))


def feed(s, *ratios, reaching=True):
    return [s.update(r, reaching) for r in ratios]


def test_switch_needs_consecutive_frames_and_has_hysteresis():
    s = switch()
    assert feed(s, 0.8, 0.2, 0.3, 0.2, 0.2) == [None] * 4 + ["down"]
    assert feed(s, 0.35, 0.39, 0.5, 0.3, 0.5, 0.5) == [None] * 5 + ["up"]


def test_switch_never_closes_without_having_been_open():
    s = switch()
    assert feed(s, *[0.1] * 5) == [None] * 5
    assert feed(s, 0.8, 0.1, 0.1) == [None, None, "down"]


def test_switch_lets_go_of_a_finger_that_curls_in():
    s = switch(frames=1)
    assert feed(s, 0.8, 0.1) == [None, "down"]
    assert feed(s, 0.1, reaching=False) == ["up"]


def test_an_opening_fist_is_not_a_pinch_but_an_unfolding_finger_is():
    s = switch(frames=1)
    feed(s, 0.8)
    feed(s, 0.3, reaching=False)  # a fist: curled in, next to the thumb
    assert feed(s, 0.1) == [None]
    feed(s, 0.6, reaching=False)  # curled in, thumb elsewhere
    assert feed(s, 0.1) == ["down"]


def test_leash_ignores_jitter_and_keeps_the_rest():
    leash = Leash(6, (0, 0))
    assert leash.pull((5, 0)) == (0, 0)
    assert leash.pull((10, 0)) == pytest.approx((4, 0))
    assert leash.pull((5, 0)) == (0, 0)


def test_grip_starts_without_a_jump_and_realigns_with_travel_only():
    grip = Grip(cursor=(700, 300), hand=(400, 300), travel_px=240)
    assert grip.follow((400, 300)) == (700, 300)
    for i in range(1000):
        x, _ = grip.follow((400 + (-1) ** i, 300))
    assert abs(x - 700) < 2  # trembling is not travel
    for i in range(300):
        p = grip.follow((400 + i, 300))
    assert p == pytest.approx((699, 300))


LIMITS = {Pose.FIST: 600}


def fires(hold, poses, dt=100):
    return [i for i, p in enumerate(poses) if hold.update(dt, p, LIMITS) is Pose.FIST]


def test_hold_fires_once_forgives_slips_and_needs_an_end():
    f, o = Pose.FIST, None
    assert fires(Hold(), [f] * 20) == [6]
    assert fires(Hold(), [f, f, f, o, o, f, f, f, f]) == [6]
    assert fires(Hold(), [f, f, f, o, o, o, f, f, f, f]) == []
    assert fires(Hold(), [f] * 10 + [o] * 2 + [f] * 10) == [6]
    assert fires(Hold(), [f] * 10 + [o] * 3 + [f] * 10) == [6, 19]


def test_hold_never_completes_on_a_misread_or_across_a_stall():
    f = Pose.FIST
    assert fires(Hold(), [f] * 6 + [None, f]) == [7]
    assert fires(Hold(), [f, f], dt=5000) == []


def test_hold_progress():
    h = Hold()
    assert h.progress(LIMITS) is None
    for _ in range(4):
        h.update(100, Pose.FIST, LIMITS)
    assert h.progress(LIMITS) == (Pose.FIST, pytest.approx(0.5))
    h.spend()
    assert h.progress(LIMITS) is None
