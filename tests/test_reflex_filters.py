import math
import random
from statistics import pstdev

import pytest

from keymouse.config import SwipeCfg, TapCfg
from keymouse.contracts import Pose
from keymouse.reflex.filters import Grip, Hold, Leash, OneEuro, Swipe, Switch, Tap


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
    return Switch(close=0.25, release=0.40, frames=frames)


def feed(s, *gaps, ready=True):
    return [s.update(g, ready) for g in gaps]


def test_switch_needs_consecutive_frames_and_has_hysteresis():
    s = switch()
    assert feed(s, 0.8, 0.2, 0.3, 0.2, 0.2) == [None] * 4 + ["down"]
    assert feed(s, 0.35, 0.39, 0.5, 0.3, 0.5, 0.5) == [None] * 5 + ["up"]


def test_switch_never_closes_without_having_been_open():
    s = switch()
    assert feed(s, *[0.1] * 5) == [None] * 5
    assert feed(s, 0.8, 0.1, 0.1) == [None, None, "down"]


def test_switch_lets_go_of_a_finger_that_curls_in_and_wants_it_open_again():
    s = switch(frames=1)
    assert feed(s, 0.8, 0.1) == [None, "down"]
    assert feed(s, 0.1, ready=False) == ["up"]
    assert feed(s, 0.8, 0.1) == [None, "down"]


# --------------------------------------------------------------------------------- taps

TAP = TapCfg(press=0.15, rebound=0.4, max_ms=450, gap_ms=100)


def taps(heights, other=0.3, dt=33, ready=True, tap=None):
    """(frame it was reported in, frame the dip began) for each tap."""
    tap, out = tap or Tap(TAP), []
    others = other if isinstance(other, list) else [other] * len(heights)
    for i, (h, o) in enumerate(zip(heights, others, strict=True)):
        began = tap.update(i * dt, h, o, ready)
        if began is not None:
            out.append((i, began // dt))
    return out


REST, DIP = [0.7] * 12, [0.6, 0.4, 0.3, 0.45, 0.65]


def test_a_dip_and_return_is_one_tap_and_knows_when_it_began():
    [(at, began)] = taps(REST + DIP + REST)
    assert began in (11, 12) and at in (15, 16)


def test_two_quick_taps_are_two():
    assert len(taps(REST + DIP + [0.7] * 3 + DIP + REST)) == 2


def test_going_down_and_staying_is_no_tap_and_neither_is_coming_back_later():
    assert taps(REST + [0.6, 0.4, 0.3] + [0.3] * 20 + [0.5] + REST) == []


def test_a_glitch_of_one_frame_is_no_tap_unless_the_camera_is_that_slow():
    assert taps(REST + [0.2] + REST) == []
    assert len(taps(REST + [0.2] + REST, dt=66)) == 1


def test_a_nod_of_the_whole_hand_is_no_tap():
    assert taps(REST + DIP + REST, other=REST + DIP + REST) == []
    half = [0.7 - (0.7 - h) / 2 for h in REST + DIP + REST]  # neighbours always follow a little
    assert len(taps(REST + DIP + REST, other=half)) == 1


def test_a_curled_finger_cannot_tap():
    assert taps(REST + DIP + REST, ready=False) == []


def test_trembling_never_taps():
    rng = random.Random(3)
    assert taps([0.7 + rng.gauss(0, 0.02) for _ in range(20_000)]) == []


# ------------------------------------------------------------------------------- swipes


def swipes(path, dt=33):
    s = Swipe(SwipeCfg(travel=1.0, max_ms=500))
    return [w for i, at in enumerate(path) if (w := s.update(i * dt, at))]


STILL = [(2.0, 3.0)] * 8


def line(x, y, n):
    return [(2 + x * i / n, 3 + y * i / n) for i in range(1, n + 1)]


def test_a_quick_straight_palm_swipe_counts_once():
    assert swipes(STILL + line(0, -1.6, 8) + [(2, 1.4)] * 20) == ["up"]
    assert swipes(STILL + line(0.2, 1.6, 8)) == ["down"]


def test_what_is_not_a_swipe():
    assert swipes(STILL + line(0, -1.6, 60)) == []  # slow
    assert swipes(STILL + line(-1.6, -1.6, 8)) == []  # diagonal
    assert swipes(line(0, -3, 12)) == []  # a hand that comes into the picture, never still
    assert swipes([*STILL, None, None, None, *line(0, -1.6, 8)]) == []  # no palm in between


def test_a_blurred_frame_does_not_end_a_swipe():
    way = line(0, -1.6, 8)
    way[3] = way[4] = None
    assert swipes(STILL + way) == ["up"]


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
    assert fires(Hold(), [f, f, f, o, f, f, f, f]) == [6]
    assert fires(Hold(), [f, f, f, o, o, f, f, f, f]) == []
    assert fires(Hold(), [f] * 10 + [o] * 3 + [f] * 10) == [6]
    assert fires(Hold(), [f] * 10 + [o] * 4 + [f] * 10) == [6, 20]


def test_hold_forgives_the_same_time_at_any_frame_rate():
    f, o = Pose.FIST, None
    for dt, slips in ((33, 3), (64, 2)):
        assert fires(Hold(), [f] * 5 + [o] * slips + [f] * 20, dt)
        first = fires(Hold(), [f] * 5 + [o] * slips + [f] * 20, dt)[0]
        assert first == math.ceil(600 / dt), dt


def test_a_relaxing_hand_does_not_undo_what_it_did():
    f, o = Pose.FIST, None
    assert fires(Hold(), [f] * 20 + ([o] * 8 + [f] * 25) * 5, 33) == [19]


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
