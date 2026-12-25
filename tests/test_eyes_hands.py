import numpy as np
import pytest

from keymouse.contracts import HandFrame
from keymouse.eyes.hands import GRACE_MS, Hands, Seen

ASPECT = 4 / 3
PALM = 0.3  # frame heights


def hand(x, y=0.5, side="Left", palm=PALM):
    """All points in the palm's centre but wrist and middle knuckle. x in frame heights."""
    points = np.zeros((21, 3), np.float32)
    points[:, :2] = (x / ASPECT, y)
    points[0, 1], points[9, 1] = y + palm / 2, y - palm / 2
    return Seen(HandFrame(0, points, points), side)


def xs(result):
    return tuple(None if h is None else round(float(h.image[5, 0]) * ASPECT, 2) for h in result)


def sort(hands, t_ms, *seen):
    return xs(hands.sort(list(seen), t_ms, ASPECT))


def test_the_order_and_the_labels_do_not_matter():
    hands = Hands()
    assert sort(hands, 0, hand(0.3)) == (0.3, None)
    for i in range(1, 20):
        a, b = hand(0.3, side="LR"[i % 2]), hand(0.9, side="RL"[i // 2 % 2])
        assert sort(hands, 33 * i, *((a, b) if i % 3 else (b, a))) == (0.3, 0.9)


def test_the_larger_hand_starts():
    assert sort(Hands(), 0, hand(0.3, palm=0.2), hand(0.9)) == (0.9, 0.3)


def test_hands_that_approach_and_part_keep_their_roles():
    hands = Hands()
    sort(hands, 0, hand(0.32))
    for i in range(41):
        half = 0.08 + abs(20 - i) * 0.01
        seen = sort(hands, 33 * (i + 1), hand(0.6 + half), hand(0.6 - half))
        assert seen == pytest.approx((0.6 - half, 0.6 + half), abs=0.006)


def test_one_hand_seen_twice_is_one_hand():
    hands = Hands()
    assert sort(hands, 0, hand(0.6), hand(0.6 + 0.3 * PALM, side="Right")) == (0.6, None)
    assert sort(hands, 33, hand(0.69), hand(0.61)) == (0.61, None)  # the likelier one stays
    assert sort(hands, 66, hand(0.61), hand(0.61 + 0.9 * PALM)) == (0.61, 0.88)


@pytest.mark.parametrize("step_ms", [33, 64])
def test_the_other_hand_is_promoted_only_after_the_grace_period(step_ms):
    hands = Hands()
    sort(hands, 0, hand(0.3), hand(0.9))
    for t in range(step_ms, 2 * GRACE_MS, step_ms):
        assert sort(hands, t, hand(0.9)) == ((None, 0.9) if t <= GRACE_MS else (0.9, None))
        assert hands.unsure == (t <= GRACE_MS)
        assert hands.tracking == (t > GRACE_MS)
    assert sort(hands, t + step_ms, hand(0.3), hand(0.9)) == (0.9, 0.3)


def test_a_hand_that_comes_back_in_time_is_in_charge_again():
    hands = Hands()
    sort(hands, 0, hand(0.3), hand(0.9))
    assert sort(hands, 300, hand(0.9)) == (None, 0.9)
    assert sort(hands, 333, hand(0.9), hand(0.4)) == (0.4, 0.9)


def test_the_next_hand_after_an_empty_picture_is_in_charge():
    hands = Hands()
    sort(hands, 0, hand(0.3))
    assert sort(hands, GRACE_MS + 1) == (None, None)
    assert not hands.unsure
    assert sort(hands, GRACE_MS + 33, hand(1.1, side="Right")) == (1.1, None)


def test_a_fast_hand_is_still_the_same_hand():
    for side, jump in (("Left", 1.2), ("Right", 0.6)):  # palm lengths in one frame
        hands = Hands()
        sort(hands, 0, hand(0.3))
        assert sort(hands, 33, hand(0.3 + jump * PALM, side=side))[0] is not None


def test_a_neighbour_with_the_same_label_does_not_take_over_at_once():
    hands = Hands()
    sort(hands, 0, hand(0.3))
    assert sort(hands, 66, hand(0.3 + 2.1 * PALM)) == (None, 0.93)


def test_a_stranger_on_the_far_side_is_not():
    hands = Hands()
    sort(hands, 0, hand(0.3))
    assert sort(hands, 33, hand(1.1, side="Right")) == (None, 1.1)
    assert hands.unsure
    assert not hands.holds([hand(1.1, side="Right")], 66, ASPECT)
    assert hands.holds([hand(1.1), hand(0.35)], 66, ASPECT)


def test_around_leaves_room_to_move():
    hands = Hands()
    assert hands.around(ASPECT) is None
    sort(hands, 0, hand(0.6))
    left, top, right, bottom = hands.around(ASPECT)
    assert left < 0.6 / ASPECT < right
    assert top < 0.35 and bottom > 0.65
