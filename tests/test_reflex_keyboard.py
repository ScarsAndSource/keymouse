"""Typing: two writers over the keyboard, fed by puppets that behave like people."""

from dataclasses import replace

import numpy as np
import pytest

from keymouse import config, layout
from keymouse.contracts import KeyTap, Pose, Stroke, StrokeDone
from keymouse.reflex import poses
from keymouse.reflex.keyboard import Keyboard
from keymouse.reflex.reach import PALM, keyboard_box
from keymouse.tools import puppet

CFG = config.load(config.Path("no such file"))
INDEX_ONLY = replace(CFG, typing=replace(CFG.typing, all_fingers=False))
PITCH = layout.Board.for_screen(1600, 900, CFG.halo.keyboard_scale).pitch
FRAME = 33
TURN = 0.66  # halfway from pointing to an open hand: the pose is read anew in every frame


def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


class Desk:
    """One or two hands over a keyboard. A hand is given by its pen, in key widths."""

    def __init__(self, pose=Pose.POINT, size=PALM, noise=0.012, dt=FRAME, cfg=CFG, **hand):
        self.k = Keyboard(cfg, PITCH)
        self.t, self.dt = 1000, dt
        self.hand = dict(pose=pose, size=size, **hand)
        self.tremor = [puppet.Tremor(noise, seed=s) for s in (1, 2)]
        self.taps, self.lit = [], []

    def image_at(self, p):
        left, top, right, bottom = layout.REACH
        (x0, x1), (y0, y1) = self.k.box.x, self.k.box.y
        u, v = (p[0] - left) / (right - left), (p[1] - top) / (bottom - top)
        return x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    def show(self, *pens, **both):
        """One frame. Each pen: None, a point, or a point and what else puppet.hand() takes."""
        seen = [None, None]
        for i, pen in enumerate(pens):
            if pen is None:
                continue
            at, how = pen if isinstance(pen[1], dict) else (pen, {})
            how = dict(left=i == 1, tremor=self.tremor[i].at(self.t)) | self.hand | both | how
            shown = puppet.hand(at=self.image_at(at), t_ms=self.t, **how)
            seen[i] = poses.read(shown, 1 / puppet.ASPECT)
        taps, *self.writers = self.k.update(self.t, *seen)
        self.taps += [(self.t, tap) for tap in taps]
        self.lit.append([w.key for w in self.writers if w])
        self.t += self.dt
        return taps

    def rest(self, *pens, ms=500, **both):
        for _ in range(round(ms / self.dt)):
            self.show(*pens, **both)

    def play(self, *tracks, ms):
        """Each track: a function from ms since now to a pen."""
        begin = self.t
        while self.t < begin + ms:
            self.show(*(track(self.t - begin) for track in tracks))

    @property
    def keys(self):
        return [tap.key for _, tap in self.taps]


def typist(keys, gap, depth=0.7, back=1.0, late=0.0, start=400):
    """Taps every `gap` ms. back: how far the finger comes up in between. late: the share of the
    way down during which the hand is still travelling."""
    lows = [start + gap * i for i in range(len(keys))]
    down, up = min(110, 0.5 * gap), min(130, 0.5 * gap)
    at = [np.array(layout.PAD[k], float) for k in keys]

    def track(ms):
        i = next((i for i, low in enumerate(lows) if ms < low), None)
        after = lows[-1] if i is None else lows[i - 1] if i else None
        falling = 0.0 if i is None else ease((ms - lows[i] + down) / down)
        rising = 0.0 if after is None else 1 - ease((ms - after) / up)
        between = 0.0 if i in (0, None) else 1 - back
        tap = depth * max(falling, rising, between)
        if i in (0, None):
            return at[0 if i == 0 else -1], dict(tap=tap)
        go, there = after + 0.1 * gap, lows[i] - (1 - late) * down
        return at[i - 1] + (at[i] - at[i - 1]) * ease((ms - go) / (there - go)), dict(tap=tap)

    return track, lows[-1] + 500


def type_out(keys, desk=None, **how):
    desk = desk or Desk()
    desk.rest(layout.PAD[keys[0]])
    track, ms = typist(keys, **how)
    desk.play(track, ms=ms)
    return desk


WORDS = "thequickbrownfox"


@pytest.mark.parametrize("pose, drag", [(Pose.POINT, 0.2), (Pose.PALM, 0.5), (Pose.THREE, 0.4)])
def test_a_finger_types_whatever_the_others_do(pose, drag):
    assert type_out(WORDS, Desk(pose, drag=drag, cfg=INDEX_ONLY), gap=450).keys == list(WORDS)


def test_the_pose_may_flicker_while_typing():
    desk = Desk(into=Pose.PALM)
    desk.rest(layout.PAD["g"], turn=TURN)
    track, ms = typist("ghghgh", gap=400)
    begin, seen = desk.t, set()
    while desk.t < begin + ms:  # fingers half out: read as another pose in every other frame
        at, how = track(desk.t - begin)
        desk.show((at, how | {"turn": TURN}))
        seen.add(desk.writers[0]._hand.pose)
    assert len(seen) > 1
    assert desk.keys == list("ghghgh")


@pytest.mark.parametrize("pose", [Pose.POINT, Pose.PALM])
def test_quick_taps_with_a_travelling_hand_and_a_finger_that_never_comes_all_the_way_up(pose):
    desk = type_out(WORDS, Desk(pose, drag=0.3, cfg=INDEX_ONLY), gap=250, back=0.65, late=0.5)
    assert desk.keys == list(WORDS)


def test_five_taps_a_second_keep_up():
    assert type_out("jkjkjkjkjkjk", gap=200, back=0.7).keys == list("jkjkjkjkjkjk")


def test_a_slow_camera_still_reads_an_ordinary_typist():
    assert type_out(WORDS, Desk(dt=65), gap=450).keys == list(WORDS)


@pytest.mark.parametrize("gap", [700, 1100])
def test_a_slow_and_careful_tap(gap):
    desk = Desk()
    desk.rest(layout.PAD["g"])
    at = layout.PAD["g"]
    desk.play(lambda t: (at, dict(tap=0.6 * ease(t / 180) * ease((380 - t) / 180))), ms=gap)
    assert desk.keys == ["g"]


def test_a_tap_is_known_at_the_turning_point():
    desk = Desk(noise=0.004)
    desk.rest(layout.PAD["g"])
    begin = desk.t
    track, ms = typist("g", gap=450, start=330)
    desk.play(track, ms=ms)
    [(t, _)] = desk.taps
    assert 0 < t - begin - 330 <= 70


def test_what_is_lit_is_what_is_typed():
    desk = type_out(WORDS, gap=300, back=0.8, late=0.4)
    frames = {t: i for i, t in enumerate(range(1000, desk.t, FRAME))}
    assert len(desk.taps) == len(WORDS)
    for t, tap in desk.taps:
        assert desk.lit[frames[t]] == desk.lit[frames[t] - 1] == [tap.key]


def test_the_place_of_a_tap_is_where_the_hand_arrived():
    desk = type_out("fj", Desk(noise=0.004), gap=300, late=0.8)
    for (_, tap), key in zip(desk.taps, "fj", strict=True):
        assert tap.key == key and np.hypot(*np.subtract(tap.at, layout.PAD[key])) < 0.2


# --------------------------------------------------------------------------- what types nothing

G = layout.PAD["g"]
NODS = dict(drag=(1.0, 0.95, 0.9), pose=Pose.PALM)


@pytest.mark.parametrize(
    "move",
    [
        lambda t: (G, dict(tap=0.7 * ease(t / 120) * ease((260 - t) / 120)) | NODS),
        lambda t: (G, dict(tap=0.7 * ease(t / 400))),  # the finger sinks, and stays
        lambda t: (G, dict(tap=0.7 * ease(t / 100))),
        lambda t: (G, dict(into=Pose.FIST, turn=ease(t / 200))),
        lambda t: (G, dict(into=Pose.FIST, turn=ease(t / 200), pose=Pose.PALM)),
        lambda t: (G, dict(into=Pose.THUMB_UP, turn=ease(t / 200))),
        lambda t: (G, dict(into=Pose.SHAKA, turn=ease(t / 200))),
        lambda t: ((G[0], G[1] - 4 * ease(t / 250)), {}),  # swipes and journeys
        lambda t: ((G[0] + 4 * ease(t / 200), G[1]), dict(pose=Pose.PALM)),
        lambda t: None if t > 200 else ((G[0], G[1] + t / 40), dict(tap=t / 300)),  # it leaves
    ],
    ids=[
        "nod",
        "sink",
        "sink fast",
        "fist",
        "palm to fist",
        "thumb",
        "shaka",
        "swipe",
        "far",
        "leave",
    ],
)
@pytest.mark.parametrize("cfg", [CFG, INDEX_ONLY], ids=["all fingers", "index"])
def test_other_movements_type_nothing(move, cfg):
    for noise in (0.0, 0.012):
        desk = Desk(noise=noise, cfg=cfg)
        desk.rest(G)
        desk.play(move, ms=1200)
        assert desk.keys == [], noise


def test_a_hand_that_comes_into_the_picture_types_nothing():
    desk = Desk()
    desk.rest(None, ms=300)
    desk.play(
        lambda t: ((G[0], 5 - 4 * ease(t / 200)), dict(tap=0.8 - 0.8 * ease(t / 150))), ms=900
    )
    assert desk.keys == []


def test_a_relaxed_hand_types_nothing_for_a_long_time():
    desk = Desk(Pose.PALM, noise=0.014)
    slow = lambda t: 0.35 + 0.3 * np.sin(t / 900)  # noqa: E731
    desk.play(lambda t: ((G[0], G[1] + 0.3 * np.sin(t / 700)), dict(tap=slow(t))), ms=20_000)
    assert desk.keys == []


# ------------------------------------------------------------------------------------ two hands


def test_two_hands_take_turns_quickly_and_the_order_is_kept():
    desk = Desk()
    desk.rest(layout.PAD["j"], layout.PAD["f"])
    right, ms = typist("jkjljk", gap=300)
    left, _ = typist("fdfsfd", gap=300, start=550)
    desk.play(right, left, ms=ms + 200)
    assert "".join(desk.keys) == "jfkdjflsjfkd"


def test_both_at_once_are_two_taps():
    desk = Desk()
    desk.rest(layout.PAD["j"], layout.PAD["f"])
    desk.play(typist("jj", gap=400)[0], typist("ff", gap=400)[0], ms=1300)
    assert sorted(desk.keys) == ["f", "f", "j", "j"]


def test_a_resting_hand_types_nothing_while_the_other_one_types():
    desk = Desk()
    f = layout.PAD["f"]
    desk.rest(layout.PAD["j"], f)
    track, ms = typist("jkjljkjljkjl", gap=280, back=0.8)
    sinks = lambda t: (f, dict(tap=0.8 * ease(t / 2500), pose=Pose.PALM))  # noqa: E731
    desk.play(track, sinks, ms=ms)
    assert "".join(desk.keys) == "jkjljkjljkjl"


# ---------------------------------------------------------------------- the keyboard fits the hand


def same_box(a, b):
    return a.x == pytest.approx(b.x, abs=0.01) and a.y == pytest.approx(b.y, abs=0.01)


def test_the_keyboard_is_fitted_to_the_palm_and_then_stays():
    desk = Desk(size=0.32, noise=0.0)
    assert desk.k.box == keyboard_box(CFG)
    desk.rest(G, ms=400)
    fitted = desk.k.box
    assert same_box(fitted, keyboard_box(CFG, 0.32)) and fitted != keyboard_box(CFG)
    desk.rest(G, size=0.22, ms=3000)
    assert desk.k.box is fitted
    desk.rest(None, ms=800)
    desk.rest(G, size=0.22, ms=600)
    assert desk.k.box is fitted
    desk.rest(None, ms=1800)
    assert desk.k.box is fitted  # nobody is there to be fitted to
    desk.rest(G, size=0.22, ms=600)
    assert same_box(desk.k.box, keyboard_box(CFG, 0.22))
    desk.k.reset()
    desk.rest(G, size=0.32, ms=600)
    assert same_box(desk.k.box, fitted)


def test_the_larger_hand_decides_and_a_small_difference_does_not_matter():
    desk = Desk(noise=0.0)
    j, f = (layout.PAD["j"], dict(size=0.24)), (layout.PAD["f"], dict(size=0.33))
    desk.rest(j, f)
    assert same_box(desk.k.box, keyboard_box(CFG, 0.33))
    desk = Desk(noise=0.0)
    before = desk.k.box
    desk.rest((G, dict(size=1.05 * PALM)))
    assert desk.k.box is before


def test_nothing_is_typed_before_the_keyboard_has_its_place():
    desk = Desk(size=0.32)
    begin = desk.t
    desk.play(lambda t: (G, dict(tap=0.7 * ease(t / 80) * ease((160 - t) / 80))), ms=190)
    assert desk.keys == [] and desk.t - begin < 250


def test_a_fist_is_not_measured():
    desk = Desk(noise=0.0)
    desk.rest(G, pose=Pose.FIST, size=0.35)
    assert desk.k.box == keyboard_box(CFG)


def drawing_beside_a_typist(typed_ms):
    """One hand draws a line; the other one tapped that long before it ended, or never."""
    keyboard = Keyboard(CFG, 80.0)
    one, two = keyboard._writers
    line = StrokeDone(Stroke(7, np.array([(0.0, 1.0), (3.0, 1.0)])))
    if typed_ms is not None:
        assert keyboard._meant(1000, [(two, [(900, KeyTap("j"))])])
    return keyboard._meant(1000 + (typed_ms or 5000), [(one, [(1200, line)]), (two, [])])


def test_a_resting_hand_draws_nothing_while_the_other_one_types():
    assert drawing_beside_a_typist(400) == []
    [(_, drawn)] = drawing_beside_a_typist(None)
    assert drawn.stroke.seq == 1 and len(drawn.stroke.points) == 2
    assert len(drawing_beside_a_typist(4000)) == 1


def test_a_hand_that_taps_draws_only_clear_lines():
    for reach, taps_before_ms, kept in (
        (1.0, 500, 0),
        (2.0, 500, 1),
        (1.0, 6000, 1),
        (1.0, None, 1),
    ):
        keyboard = Keyboard(CFG, 80.0)
        one = keyboard._writers[0]
        if taps_before_ms:
            keyboard._meant(10_000 - taps_before_ms, [(one, [(0, KeyTap("j"))])])
        line = StrokeDone(Stroke(1, np.array([(0.0, 1.0), (reach, 1.0)])))
        assert len(keyboard._meant(10_000, [(one, [(9_000, line)])])) == kept
