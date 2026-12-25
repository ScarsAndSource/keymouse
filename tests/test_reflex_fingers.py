"""Typing with all fingers, and drawing: the ways in which a hand writes, fed by puppets."""

from dataclasses import replace

import numpy as np
import pytest

from keymouse import config, layout
from keymouse.contracts import KeyTap, Mode, Pose, StrokeDone
from keymouse.habits import HOME_KEYS, Habits
from keymouse.reflex import poses
from keymouse.reflex.keyboard import Keyboard
from keymouse.reflex.machine import Reflex
from keymouse.tools import puppet

CFG = config.load(config.Path("no such file"))
PITCH = layout.Board.for_screen(1600, 900, CFG.halo.keyboard_scale).pitch
FRAME = 33
RIGHT, LEFT = 0, 1
NONE = (0.0,) * 5


def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def dip(ms, low, down=110, up=130):
    return ease((ms - low + down) / down) if ms <= low else 1 - ease((ms - low) / up)


class Desk:
    """Two open hands in front of the camera. Fingers are numbered as in KeyTap."""

    def __init__(self, noise=0.01, dt=FRAME, cfg=CFG, habits=None, **hand):
        self.k = Keyboard(cfg, PITCH, habits)
        self.t, self.dt = 1000, dt
        self.hand = dict(pose=Pose.PALM, size=0.22, bend=0.6, pitch=30) | hand
        self.tremor = [puppet.Tremor(noise, seed=s) for s in (1, 2)]
        self.wrote = []

    def frame(self, *hands):
        """Each: None, or what else puppet.hand() takes. The first is the right hand."""
        seen = [None, None]
        for i, how in enumerate(hands):
            if how is not None:
                how = dict(at=(0.32 if i else 0.68, 0.42), left=i == LEFT) | self.hand | how
                shown = puppet.hand(t_ms=self.t, tremor=self.tremor[i].at(self.t), **how)
                seen[i] = poses.read(shown, 1 / puppet.ASPECT)
        wrote, *self.writers = self.k.update(self.t, *seen)
        self.wrote += wrote
        self.t += self.dt
        return wrote

    def play(self, track, ms):
        """track: ms since now -> the hands."""
        begin = self.t
        while self.t < begin + ms:
            self.frame(*track(self.t - begin))

    def rest(self, ms=600, hands=(RIGHT, LEFT), **how):
        self.play(lambda _: [how if h in hands else None for h in (RIGHT, LEFT)], ms)

    def type(self, strokes, hands=(RIGHT, LEFT), **how):
        """strokes: (low point in ms, finger, depth)."""

        def track(ms):
            down = [0.0] * 10
            for low, finger, depth in strokes:
                down[finger] = max(down[finger], depth * dip(ms, low))
            sides = tuple(down[5:]), tuple(down[4::-1])
            return [dict(strokes=sides[h]) | how if h in hands else None for h in (RIGHT, LEFT)]

        self.play(track, max(s[0] for s in strokes) + 500)

    @property
    def fingers(self):
        return [tap.finger for tap in self.wrote if isinstance(tap, KeyTap)]

    @property
    def keys(self):
        return [tap.key for tap in self.wrote if isinstance(tap, KeyTap)]

    @property
    def tips(self):
        return {tip.finger: tip for w in self.writers if w for tip in w.tips}


ALL = [6, 3, 7, 2, 5, 8, 1, 9, 0, 4]


@pytest.mark.parametrize("pitch", [0, 40, 75])
def test_every_finger_types_its_home_key_however_the_hands_are_held(pitch):
    desk = Desk(pitch=pitch)
    desk.rest()
    desk.type([(300 + 300 * i, f, 0.8) for i, f in enumerate(ALL)])
    assert desk.fingers == ALL
    assert desk.keys == [HOME_KEYS[f] for f in ALL]


@pytest.mark.parametrize("along", [0.3, 0.5])
def test_fingers_that_go_along_type_nothing(along):
    desk = Desk(along=along)
    desk.rest()
    desk.type([(300 + 280 * i, f, 0.9) for i, f in enumerate(ALL * 2)])
    assert desk.fingers == ALL * 2


def test_quick_strokes_of_neighbours_are_two():
    desk = Desk(along=0.25)
    desk.rest()
    pairs = [(6, 7), (7, 6), (3, 2), (2, 3), (7, 8), (2, 1)]
    desk.type([(300 + 500 * i + 110 * n, f, 0.9) for i, p in enumerate(pairs) for n, f in
               enumerate(p)])  # fmt: skip
    assert desk.fingers == [f for pair in pairs for f in pair]


def test_strokes_of_two_hands_at_nearly_the_same_time_both_count_in_their_order():
    desk = Desk(along=0.2)
    desk.rest()
    pairs = [(6, 3), (2, 7), (8, 3), (3, 8)]
    desk.type([(300 + 400 * i + 45 * n, f, 0.9) for i, p in enumerate(pairs) for n, f in
               enumerate(p)])  # fmt: skip
    assert desk.fingers == [f for pair in pairs for f in pair]


def test_a_slow_camera_and_a_hand_alone():
    desk = Desk(dt=65)
    desk.rest(hands=(RIGHT,))
    desk.type([(300 + 350 * i, f, 0.9) for i, f in enumerate((6, 7, 5, 8, 9))], hands=(RIGHT,))
    assert desk.fingers == [6, 7, 5, 8, 9]
    desk = Desk()
    desk.rest(hands=(LEFT,))
    desk.type([(300 + 350 * i, f, 0.9) for i, f in enumerate((3, 2, 4, 1, 0))], hands=(LEFT,))
    assert desk.keys == ["f", "d", "space", "s", "a"]


def test_a_thumb_that_goes_with_the_index_finger_is_no_space():
    desk = Desk()
    desk.rest()
    desk.play(lambda ms: [dict(strokes=(0.5 * d, d, 0, 0, 0)) if h == RIGHT else {}
                          for h in (RIGHT, LEFT) for d in [0.8 * dip(ms, 300)]], 900)  # fmt: skip
    assert desk.fingers == [6]


# --------------------------------------------------------------------------- what types nothing


@pytest.mark.parametrize(
    "move",
    [
        lambda ms: dict(strokes=[0.8 * dip(ms, 300)] * 5),  # a nod
        lambda ms: dict(strokes=[0.6 * dip(ms % 900, 400, 350, 350)] * 5),
        lambda ms: dict(at=(0.68 - 0.3 * ease(ms / 250), 0.42 + 0.15 * ease(ms / 250))),
        lambda ms: dict(pitch=30 + 30 * np.sin(ms / 300)),
        lambda ms: dict(into=Pose.FIST, turn=ease(ms / 250)),
        lambda ms: dict(strokes=(0, 0.8 * ease(ms / 120), 0, 0, 0)),  # goes down, and stays
        lambda ms: dict(at=(0.68, 0.42 + ms / 1500)) if ms < 500 else None,
    ],
    ids=["nod", "wave", "journey", "tilt", "fist", "sink", "leave"],
)
def test_other_movements_type_nothing(move):
    desk = Desk()
    desk.rest()
    desk.play(lambda ms: (move(ms), {}), 1800)
    assert desk.wrote == []


def test_resting_hands_that_come_and_go_type_nothing():
    desk = Desk(noise=0.013)
    for _ in range(4):
        desk.play(lambda ms: [dict(at=(x, 0.42 + 0.4 * (1 - ease(ms / 300)))) for x in (0.68, 0.3)],
                  300)  # fmt: skip
        desk.rest(2500)
        desk.rest(400, hands=())
    assert desk.wrote == []


# ---------------------------------------------------------------------------- where the keys are


def test_all_fingertips_lie_on_the_home_row_whatever_the_hand_looks_like():
    for hand in (dict(size=0.16, pitch=70), dict(size=0.3, pitch=10, roll=30, bend=0.0)):
        desk = Desk(**hand)
        desk.rest()
        assert len(desk.tips) == 10
        for finger, tip in desk.tips.items():
            assert tip.key == HOME_KEYS[finger] and not tip.down
            assert abs(tip.at[0] - layout.PAD[tip.key][0]) < 0.7


def reaching(finger, side, forward):
    return dict(aim=[(side, forward) if f == finger else (0.0, 0.0) for f in range(5)])


def test_a_finger_that_stretches_reaches_the_other_rows():
    desk = Desk(noise=0.004)
    desk.rest()
    for f, how in ((1, reaching(1, 0, 1)), (2, reaching(2, 0, 1))):
        desk.rest(300, **how)
        still = [0.0] * 5
        down = [still[:f] + [0.8 * dip(ms, 300)] + still[f + 1 :] for ms in range(0, 700, FRAME)]
        for strokes in down:
            desk.frame(how | dict(strokes=tuple(strokes)), {})
        assert desk.fingers[-1] == 5 + f and desk.wrote[-1].at[1] < 0.6
    assert len(desk.wrote) == 2


def test_the_whole_hand_moves_over_the_keys():
    desk = Desk(noise=0.004)
    desk.rest(hands=(RIGHT,))
    before = desk.tips[6].at
    desk.rest(300, hands=(RIGHT,), at=(0.68 - 0.1, 0.42))
    x, y = np.subtract(desk.tips[6].at, before)
    assert -3.5 < x < -1.5 and abs(y) < 0.2


def test_slow_drift_does_not_add_up():
    desk = Desk()
    desk.rest()
    desk.play(
        lambda ms: (dict(at=(0.68 + 0.12 * ms / 20_000, 0.42 + 0.1 * ms / 20_000)), {}), 20_000
    )
    assert [desk.tips[f].key for f in (5, 6, 7, 8, 9)] == list(HOME_KEYS[5:])
    assert desk.wrote == []


def test_the_keys_stay_while_one_finger_aims():
    desk = Desk(noise=0.004)
    desk.rest()
    desk.rest(300, **reaching(1, -1, 0))
    aimed = desk.tips[6].at
    desk.rest(1000, **reaching(1, -1, 0))
    assert np.hypot(*np.subtract(desk.tips[6].at, aimed)) < 0.15


@pytest.mark.parametrize("away", [0, 500])
def test_a_hand_that_settles_elsewhere_or_comes_back_lies_on_the_home_row(away):
    desk = Desk()
    desk.rest()
    if away:
        desk.rest(away, hands=())
    desk.rest(500 if away else 2600, at=(0.5, 0.55))
    assert [desk.tips[f].key for f in (6, 7, 8, 9)] == list("jklp")


# --------------------------------------------------------------------- which way, and which hand


def test_the_shape_of_the_hand_decides_and_flicker_does_not():
    desk = Desk()
    desk.rest(hands=(RIGHT,))
    [mine] = [w for w in desk.writers if w]
    assert mine.open and mine.pen is None and len(mine.tips) == 5
    desk.frame(dict(pose=Pose.POINT, bend=0.0))
    desk.rest(500, hands=(RIGHT,))
    assert mine.open
    desk.rest(500, hands=(RIGHT,), pose=Pose.POINT, bend=0.0)
    assert not mine.open and mine.pen is not None and mine.tips == ()
    desk.frame({})
    desk.rest(100, hands=(RIGHT,), pose=Pose.POINT, bend=0.0)
    assert not mine.open
    desk.rest(500, hands=(RIGHT,))
    assert mine.open and desk.wrote == []


def test_all_fingers_can_be_switched_off():
    desk = Desk(cfg=replace(CFG, typing=replace(CFG.typing, all_fingers=False)))
    desk.rest()
    desk.type([(300, 7, 0.8), (700, 6, 0.8)])
    assert desk.fingers == [None] and desk.tips == {}


def test_the_order_in_the_list_says_nothing_about_which_hand_it_is():
    desk = Desk()
    swapped = dict(at=(0.32, 0.42), left=True), dict(at=(0.68, 0.42), left=False)
    desk.play(lambda ms: swapped, 600)
    desk.play(lambda ms: (swapped[0] | dict(strokes=(0, 0.8 * dip(ms, 300), 0, 0, 0)), swapped[1]),
              800)  # fmt: skip
    assert desk.fingers == [3]


def test_a_finger_can_have_a_threshold_of_its_own():
    fingers = list(Habits().fingers)
    fingers[7] = replace(fingers[7], press=0.6)
    strokes = [(300, 6, 0.6), (700, 7, 0.6), (1100, 8, 0.6)]
    for habits, typed in ((None, [6, 7, 8]), (Habits(tuple(fingers)), [6, 8])):
        desk = Desk(habits=habits)
        desk.rest()
        desk.type(strokes)
        assert desk.fingers == typed


# ------------------------------------------------------------------------------------- drawing


def draw(desk):
    def track(ms):
        join = ease((ms - 300) / 100) * (1 - ease((ms - 1500) / 100))
        at = 0.4 + 0.25 * ease((ms - 600) / 700), 0.4
        return [dict(pose=Pose.TWO, bend=0.0, join=join, at=at)]

    desk.play(track, 2200)


def test_two_fingers_together_draw_and_type_nothing():
    desk = Desk(noise=0.005)
    draw(desk)
    [done] = desk.wrote
    assert isinstance(done, StrokeDone)
    points = done.stroke.points
    assert points[-1][0] - points[0][0] > 3 and np.ptp(points[:, 1]) < 0.8


def test_drawing_can_be_switched_off():
    desk = Desk(cfg=replace(CFG, typing=replace(CFG.typing, draw=False)))
    draw(desk)
    assert desk.wrote == []


# --------------------------------------------------------------------------- through the machine


def test_the_light_knows_all_fingertips_and_the_keyboard_stays():
    reflex = Reflex(CFG, (1600, 900), Habits())
    reflex.keyboard(True, "voice")
    tapped = []
    for i in range(400):
        ms = 33 * i
        low = [0.8 * dip(ms % 800, 300 + 200 * n) for n in range(2)]
        right = puppet.hand(Pose.PALM, at=(0.68, 0.42), pitch=60, strokes=(0, low[0], 0, 0, 0))
        left = puppet.hand(Pose.PALM, at=(0.32, 0.42), pitch=60, left=True,
                           strokes=(0, 0, low[1], 0, 0))  # fmt: skip
        events, hud = reflex.update(1000 + ms, right, left)
        tapped += [e.finger for e in events]
        assert reflex.mode is Mode.TYPE and hud.leaving is None and hud.hold is None
    assert tapped[:6] == [6, 2] * 3 and len(tapped) > 28
    assert hud.pen is None and hud.key is None and hud.other.pen is None
    assert [t.finger for t in hud.tips] == [5, 6, 7, 8, 9]
    assert [t.finger for t in hud.other.tips] == [4, 3, 2, 1, 0]
