import dataclasses
import math
import time

import numpy as np
import pytest

from keymouse import config, layout
from keymouse.contracts import (
    Click,
    FindBox,
    HandFrame,
    KeyTap,
    Mode,
    ModeChanged,
    MoveTo,
    Pose,
    Scroll,
)
from keymouse.reflex import poses
from keymouse.reflex.machine import Reflex
from keymouse.reflex.reach import keyboard_box, pointing_box
from keymouse.tools import puppet

CFG = config.load(config.Path("no such file"))
W, H = SCREEN = (1600, 900)
FRAME = 33


BOX = pointing_box(CFG)


def image_at(x, y, box=BOX):
    """Where the index fingertip must be in the image to aim at a screen pixel."""
    (x0, x1), (y0, y1) = box.x, box.y
    return x0 + x / W * (x1 - x0), y0 + y / H * (y1 - y0)


def image_at_key(p, size=0.22, pitch=0.0):
    """The keyboard is fitted to the palm, so it depends on the hand that types."""
    left, top, right, bottom = layout.REACH
    x, y = (p[0] - left) / (right - left) * W, (p[1] - top) / (bottom - top) * H
    palm = poses.size(poses.flat(puppet.hand(size=size, pitch=pitch).image, 1 / puppet.ASPECT))
    return image_at(x, y, keyboard_box(CFG, palm))


class Rig:
    """Drives a Reflex the way the vision thread does and keeps everything it says."""

    def __init__(self, mode=Mode.POINT, cfg=CFG, jitter=0.0, pitch=0.0):
        self.r = Reflex(cfg, SCREEN)
        self.t = 1000
        self.jitter, self.pitch = jitter, pitch
        self.rng = np.random.default_rng(1)
        self.events, self.hud = [], None
        self.at = image_at(800, 450)
        if mode is Mode.POINT:
            self.r.wake("remote")
        elif mode is Mode.TYPE:
            self.r.keyboard(True, "voice")
        assert self.r.mode is mode

    def feed(self, hand, dt=FRAME):
        self.t += dt
        events, self.hud = self.r.update(self.t, hand)
        self.events += events
        return events

    def show(self, pose=Pose.POINT, n=1, at=None, dt=FRAME, **hand):
        self.at = at or self.at
        out = []
        for _ in range(n):
            noise = dict(jitter=self.jitter, pitch=self.pitch, seed=int(self.rng.integers(1 << 30)))
            out += self.feed(puppet.hand(pose, self.at, t_ms=self.t, **noise | hand), dt)
        return out

    def aim(self, x, y, n=1, pose=Pose.POINT, **hand):
        return self.show(pose, n=n, at=image_at(x, y), **hand)

    def lose(self, n=1, dt=FRAME):
        out = []
        for _ in range(n):
            out += self.feed(None, dt)
        return out

    # -- gestures

    def join(self, n=4, back=True, way=3, by=(0, 0), pose=Pose.TWO):
        """Close two fingers, hold them for n frames while the hand moves `by` pixels, part them."""
        out = []
        (x, y), (dx, dy) = self.at, np.subtract(image_at(*by), image_at(0, 0))
        for u in np.linspace(0, 1, way + 1)[1:]:
            out += self.show(pose, join=float(u))
        for u in np.linspace(0, 1, n):
            out += self.show(pose, at=(x + dx * u, y + dy * u), join=1.0)
        if back:
            for u in np.linspace(1, 0, way + 1)[1:]:
                out += self.show(pose, join=float(u))
            out += self.show(pose, n=4)
        return out

    def tap(self, key=None, ms=165, depth=0.8):
        """Hover and dip the index finger once."""
        at = image_at_key(layout.PAD[key], pitch=self.pitch) if key else self.at
        out = self.show(at=at, n=14) if key else []
        n = round(ms / FRAME)
        for i in range(1, n + 1):
            out += self.show(tap=depth * math.sin(math.pi * i / (n + 1)) ** 2)
        return out + self.show(n=4)


def only(events, *kinds):
    return [e for e in events if isinstance(e, kinds)]


def typed(events):
    """The keys, when nothing else happened."""
    assert all(isinstance(e, KeyTap) for e in deeds(events))
    return [e.key for e in deeds(events)]


def deeds(events):
    """Everything but the cursor moving."""
    return [e for e in events if not isinstance(e, MoveTo)]


# ------------------------------------------------------------------ waking, sleeping, holds


def test_asleep_says_nothing_until_a_held_palm():
    rig = Rig(Mode.ASLEEP)
    for pose in (Pose.POINT, Pose.TWO, Pose.FIST, Pose.SHAKA, Pose.THUMB_UP):
        assert rig.show(pose, n=30) == []
    assert rig.join() == [] and rig.tap() == []
    assert rig.show(Pose.PALM, n=10) == []
    assert rig.hud.hand is not None and rig.hud.cursor is None
    assert rig.hud.hold[0] is Pose.PALM and 0.3 < rig.hud.hold[1] < 0.7
    assert rig.show(Pose.PALM, n=30) == [ModeChanged(Mode.ASLEEP, Mode.POINT, "palm")]


def test_a_palm_waved_past_the_camera_does_not_wake():
    rig = Rig(Mode.ASLEEP)
    for _ in range(5):
        assert rig.show(Pose.PALM, n=12) + rig.show(Pose.POINT, n=4) == []


def test_waking_works_at_the_idle_frame_rate():
    rig = Rig(Mode.ASLEEP)
    assert only(rig.show(Pose.PALM, n=8, dt=100), ModeChanged)


def test_fist_sleeps_and_shaka_toggles_once_per_hold():
    rig = Rig()
    assert rig.show(Pose.SHAKA, n=60) == [ModeChanged(Mode.POINT, Mode.TYPE, "shaka")]
    rig.show(Pose.POINT, n=12)
    assert only(rig.show(Pose.SHAKA, n=60), ModeChanged)[0].new is Mode.POINT
    assert rig.show(Pose.FIST, n=60) == [ModeChanged(Mode.POINT, Mode.ASLEEP, "fist")]


@pytest.mark.parametrize("mode", [Mode.POINT, Mode.TYPE])
def test_thumbs_up_asks_for_a_text_box_once(mode):
    rig = Rig(mode)
    rig.show(n=20)
    cursor = rig.hud.cursor
    assert deeds(rig.show(Pose.THUMB_UP, n=60)) == [FindBox(cursor)]


def test_thumbs_down_asks_for_nothing():
    rig = Rig()
    for _ in range(40):
        h = puppet.hand(Pose.THUMB_UP)
        rig.feed(HandFrame(0, h.image * (1, -1, 1) + (0, 1, 0), h.world * (1, -1, 1)))
    assert rig.events == []


def test_kill_switch_with_an_open_palm_in_view_stays_asleep():
    rig = Rig()
    rig.show(Pose.PALM, n=30)
    assert rig.r.sleep("kill") == [ModeChanged(Mode.POINT, Mode.ASLEEP, "kill")]
    assert rig.show(Pose.PALM, n=60) == []
    rig.show(Pose.POINT, n=12)
    assert only(rig.show(Pose.PALM, n=30), ModeChanged)


def test_orders_from_outside():
    r = Reflex(CFG, SCREEN)
    assert r.sleep("kill") == [] and r.keyboard(False, "voice") == []
    assert r.keyboard(True, "voice") == [ModeChanged(Mode.ASLEEP, Mode.TYPE, "voice")]
    assert r.keyboard(True, "voice") == [] and r.wake("remote") == []
    assert r.keyboard(False, "voice") == [ModeChanged(Mode.TYPE, Mode.POINT, "voice")]


def swipe(rig, dy, n=8):
    x, y = rig.at
    out = rig.show(Pose.PALM, n=10)
    for u in np.linspace(0, 1, n):
        out += rig.show(Pose.PALM, at=(x, y + dy * u))
    return out


def test_a_palm_swipe_up_brings_the_keyboard_and_down_puts_it_away():
    rig = Rig()
    rig.at = (0.5, 0.6)
    assert swipe(rig, -0.35) == [ModeChanged(Mode.POINT, Mode.TYPE, "swipe")]
    assert swipe(rig, -0.1) == []
    down = swipe(rig, 0.35) + rig.show(Pose.PALM, n=4)
    assert down == [ModeChanged(Mode.TYPE, Mode.POINT, "swipe")]
    assert swipe(rig, 0.3) + rig.show(Pose.PALM, n=4) == []


def test_hands_that_are_taken_away_leave_the_keyboard_there():
    rig = Rig(Mode.TYPE)
    rig.at = (0.5, 0.4)
    assert swipe(rig, 0.35) + rig.lose(20) == []  # no swipe: it went down and out of the picture
    rig.at = (0.5, 0.4)
    assert rig.show(Pose.PALM, n=20) == [] and rig.r.mode is Mode.TYPE


def test_two_open_hands_may_move_as_they_like_over_the_keys():
    rig = Rig(Mode.TYPE)
    for i in range(60):
        y = 0.35 + 0.35 * min(1.0, max(0.0, (i - 30) / 8))
        hands = (puppet.hand(Pose.PALM, at=(x, y), left=x < 0.5) for x in (0.7, 0.3))
        events, _ = rig.r.update(rig.t + FRAME * i, *hands)
        assert events == [] and rig.r.mode is Mode.TYPE


# --------------------------------------------------------------------------------- pointer


def test_the_reach_box_covers_the_screen_and_the_cursor_never_leaves_it():
    rig = Rig()
    rig.aim(W / 4, H / 4, n=60)
    assert rig.hud.cursor == pytest.approx((W / 4, H / 4), abs=9)
    for corner, pixel in {(0, 0): (0, 0), (1, 1): (W - 1, H - 1)}.items():
        for u in np.linspace(0, 1, 20):
            rig.show(at=tuple(np.add(rig.at, u * np.subtract(corner, rig.at))))
        rig.show(n=60)
        assert rig.hud.cursor == pixel
    assert only(rig.events, MoveTo)[-1] == MoveTo(W - 1, H - 1)


def test_the_cursor_is_the_index_fingertip_and_the_thumb_does_not_matter():
    rig = Rig()
    rig.aim(800, 450, n=40)
    before = rig.hud.cursor
    for i in range(60):
        h = puppet.hand(at=image_at(800, 450))
        h.image[2:5, 0] += 0.05 * np.sin(i / 8)
        h.world[2:5, 0] += 0.02 * np.sin(i / 8)
        rig.feed(h)
    assert rig.hud.cursor == before


@pytest.mark.parametrize(("reach", "limit"), [((0.2, 0.8), 3), ((0.377, 0.72), 6)])
def test_a_resting_hand_does_not_make_the_cursor_wander(reach, limit):
    """The first version wandered over 130 px here, on the reach box of its first user."""
    cfg = dataclasses.replace(CFG, reach=config.Reach(reach, (0.3, 0.77)))
    rig, seen = Rig(cfg=cfg, jitter=0.01), []
    for _ in range(900):
        rig.show(at=(0.5, 0.5))
        seen.append(rig.hud.cursor)
    assert np.ptp(np.array(seen[60:]), axis=0).max() <= limit


def test_a_tracking_glitch_does_not_throw_the_cursor():
    rig = Rig()
    rig.aim(400, 400, n=30)
    before = rig.hud.cursor
    for _ in range(5):
        assert rig.aim(1500, 850) == []
        rig.aim(400, 400, n=4)
    assert math.dist(rig.hud.cursor, before) < 2
    rig.aim(1500, 850, n=40)  # but a hand that stays there is believed
    assert rig.hud.hand is not None


@pytest.mark.parametrize("pose", [Pose.PALM, Pose.FIST, Pose.SHAKA, Pose.THUMB_UP, Pose.OTHER])
def test_other_poses_do_not_move_the_cursor(pose):
    rig = Rig()
    rig.aim(400, 400, n=30)
    before = rig.hud.cursor
    for x in range(400, 900, 50):
        assert only(rig.show(pose, at=image_at(x, 400)), MoveTo) == []
    assert rig.hud.cursor == before and rig.hud.parked


def test_clutch_parks_then_resumes_without_a_jump_and_realigns():
    rig = Rig()
    rig.aim(1200, 400, n=60)
    parked_at = rig.hud.cursor
    assert not rig.hud.parked
    rig.show(Pose.OTHER, at=image_at(600, 600), n=20)
    assert rig.hud.parked and rig.hud.cursor == parked_at
    rig.aim(600, 600, n=20)
    assert not rig.hud.parked
    assert math.dist(rig.hud.cursor, parked_at) < 3
    steps = [rig.hud.cursor]
    for i in range(30):
        rig.aim(600 + 10 * i, 600)
        steps.append(rig.hud.cursor)
    assert max(math.dist(a, b) for a, b in zip(steps, steps[1:], strict=False)) < 50
    rig.aim(890, 600, n=60)
    assert rig.hud.cursor == pytest.approx((890, 600), abs=12)


@pytest.mark.parametrize("frames", [2, 5, 9])
def test_folding_the_index_finger_in_and_out_leaves_the_cursor_where_it_was(frames):
    rig = Rig()
    rig.aim(800, 300, n=40)
    where = rig.hud.cursor
    a, b = (puppet.hand(p, image_at(800, 300)) for p in (Pose.POINT, Pose.FIST))
    way = np.linspace(0, 1, frames + 1)
    for u in [*way, 1, 1, 1, *way[::-1], *[0] * 20]:
        rig.feed(HandFrame(0, a.image * (1 - u) + b.image * u, a.world * (1 - u) + b.world * u))
    assert math.dist(rig.hud.cursor, where) < 60


def test_a_lost_hand_comes_back_without_a_jump():
    rig = Rig()
    rig.aim(400, 400, n=30)
    before = rig.hud.cursor
    rig.lose(5)
    rig.aim(1000, 700)
    assert rig.hud.cursor == before


# ------------------------------------------------------------------------- click and scroll


@pytest.mark.parametrize("way", [1, 3, 6])
@pytest.mark.parametrize("start", [Pose.TWO, Pose.POINT])
def test_joining_and_letting_go_clicks_once_where_the_cursor_was(start, way):
    rig = Rig()
    rig.aim(700, 500, pose=start, n=40)
    where = rig.hud.cursor
    if start is Pose.TWO:
        events = rig.join(way=way)
    else:  # the middle finger comes up beside the index, and goes down again
        events = rig.show(Pose.TWO, n=5, join=1.0) + rig.show(n=6)
    assert [type(e) for e in deeds(events)] == [Click]
    [click] = only(events, Click)
    assert math.dist((click.x, click.y), where) < 5
    rig.show(start, n=10)
    assert math.dist(rig.hud.cursor, where) < 12


@pytest.mark.parametrize("pitch", [0, 25, 50])
@pytest.mark.parametrize("way", [1, 3, 6])
@pytest.mark.parametrize("start", [Pose.THREE, Pose.POINT])
def test_three_fingers_joined_and_let_go_is_one_right_click(start, way, pitch):
    rig = Rig(jitter=0.01, pitch=pitch)
    rig.aim(700, 500, pose=start, n=40)
    where = rig.hud.cursor
    if start is Pose.THREE:
        events = rig.join(way=way, pose=Pose.THREE)
    else:
        events = rig.show(Pose.THREE, n=5, join=1.0) + rig.show(n=6)
    [click] = deeds(events)
    assert isinstance(click, Click) and click.button == "right"
    assert math.dist((click.x, click.y), where) < 10


@pytest.mark.parametrize(
    ("frames", "button"),
    [("2333332", "right"), ("3332", "right"), ("2232222", "left"), ("2223", "left")],
)
def test_a_frame_or_two_of_misread_ring_finger_do_not_change_the_button(frames, button):
    rig = Rig()
    rig.aim(700, 500, pose=Pose.TWO, n=20)
    for f in frames:
        rig.show({"2": Pose.TWO, "3": Pose.THREE}[f], join=1.0)
    rig.show(Pose.TWO, n=6)
    assert [e.button for e in deeds(rig.events)] == [button]


def test_three_joined_fingers_that_move_never_click():
    rig = Rig()
    rig.aim(700, 450, pose=Pose.THREE, n=20)
    assert only(rig.join(n=20, by=(0, 300), pose=Pose.THREE), Click) == []


def test_the_cursor_is_pinned_while_joined():
    rig = Rig()
    rig.aim(700, 500, pose=Pose.TWO, n=40)
    where = rig.hud.cursor
    rig.join(n=20, by=(0, 300), back=False)
    assert rig.hud.down and rig.hud.scrolling and math.dist(rig.hud.cursor, where) < 5


def scroll_cfg(**changes):
    return dataclasses.replace(CFG, scroll=dataclasses.replace(CFG.scroll, **changes))


DRAG = scroll_cfg(style="drag")


@pytest.mark.parametrize("dy", [-300, 300])
def test_dragging_scrolls_one_to_one_and_never_clicks(dy):
    rig = Rig(cfg=DRAG)
    rig.aim(700, 450, pose=Pose.TWO, n=40)
    events = rig.join(n=20, by=(0, dy))
    scrolls = only(events, Scroll)
    assert scrolls and only(events, Click) == []
    assert all((e.notches > 0) == (dy > 0) for e in scrolls)  # the page follows the hand
    palms = abs(dy) / H * (pointing_box(CFG).y[1] - pointing_box(CFG).y[0]) / 0.22 - CFG.join.move
    total = abs(sum(e.notches for e in scrolls))
    assert total == pytest.approx(palms * CFG.scroll.notches_per_palm, rel=0.35)


def test_scrolling_can_be_turned_around():
    for style in ("push", "drag"):
        rig = Rig(cfg=scroll_cfg(style=style, natural=False))
        rig.aim(700, 300, pose=Pose.TWO, n=20)
        scrolls = only(rig.join(n=20, by=(0, 300)), Scroll)
        way = 1 if style == "push" else -1
        assert scrolls and all(e.notches * way > 0 for e in scrolls)


def test_a_scroll_that_comes_back_to_where_it_began_is_still_no_click():
    rig = Rig()
    rig.aim(700, 450, pose=Pose.TWO, n=20)
    rig.join(n=12, by=(0, 300), back=False)
    rig.join(n=12, by=(0, -300))
    assert only(rig.events, Click) == [] and only(rig.events, Scroll)


def test_moving_sideways_while_joined_is_neither():
    rig = Rig()
    rig.aim(500, 450, pose=Pose.TWO, n=20)
    assert deeds(rig.join(n=20, by=(400, 0))) == []


def test_two_fingers_apart_only_point():
    rig = Rig()
    rig.aim(400, 300, pose=Pose.TWO, n=20)
    for i in range(40):
        rig.aim(400 + 10 * i, 300 + 5 * i, pose=Pose.TWO)
    assert deeds(rig.events) == [] and rig.hud.cursor[0] > 700


def test_fingers_joined_for_long_mean_nothing():
    rig = Rig()
    rig.aim(500, 450, pose=Pose.TWO, n=20)
    assert deeds(rig.join(n=40)) == []


def test_a_double_click_lands_on_the_same_pixel():
    rig = Rig(jitter=0.01)
    rig.aim(500, 500, pose=Pose.TWO, n=40)
    for _ in range(2):
        rig.join(n=2, way=2, back=False)
        rig.show(Pose.TWO, n=4)
    first, second = only(rig.events, Click)
    assert first == second


def test_an_open_palm_with_its_fingers_together_does_not_click():
    rig = Rig()
    together = puppet.hand(Pose.PALM)
    shift = together.image[8, 0] - together.image[12, 0]
    together.image[9:13, 0] += 0.6 * shift
    for _ in range(3):
        rig.show(Pose.PALM, n=5)
        for _ in range(6):
            rig.feed(together)
    assert deeds(rig.events) == []


def test_a_hand_that_arrives_joined_does_nothing():
    rig = Rig()
    assert deeds(rig.show(Pose.TWO, n=20, join=1.0) + rig.show(Pose.TWO, n=5)) == []


@pytest.mark.parametrize("mode", [Mode.POINT, Mode.TYPE])
@pytest.mark.parametrize("start", [p for p in Pose if p is not Pose.FIST])
@pytest.mark.parametrize("frames", [3, 6, 10, 16])
def test_making_and_opening_a_fist_does_nothing(start, frames, mode):
    rig = Rig(mode)
    ready, fist = puppet.hand(start), puppet.hand(Pose.FIST)
    path = [*[0.0] * 6, *np.linspace(0, 1, frames), *[1.0] * 15]
    for u in [*path, *path[::-1]]:
        k = u * u * (3 - 2 * u)
        rig.feed(
            HandFrame(
                rig.t,
                (1 - k) * ready.image + k * fist.image,
                (1 - k) * ready.world + k * fist.world,
            )
        )
    assert only(rig.events, Click, Scroll, KeyTap) == []


def test_closing_a_fist_while_joined_does_not_click_and_then_sleeps():
    rig = Rig()
    rig.aim(500, 500, pose=Pose.TWO, n=20)
    rig.join(back=False)
    assert [type(e) for e in deeds(rig.show(Pose.FIST, n=40))] == [ModeChanged]


def test_losing_the_hand_while_joined_does_not_click():
    rig = Rig()
    rig.aim(500, 500, pose=Pose.TWO, n=20)
    rig.join(back=False)
    assert rig.lose(5) == []
    assert deeds(rig.show(Pose.TWO, n=5, join=1.0) + rig.show(Pose.TWO, n=5)) == []
    assert len(only(rig.join(), Click)) == 1


def test_one_missing_frame_does_not_end_a_join():
    rig = Rig()
    rig.aim(500, 500, pose=Pose.TWO, n=20)
    rig.join(back=False)
    rig.lose(1)
    assert [type(e) for e in deeds(rig.show(Pose.TWO, n=6))] == [Click]


# ------------------------------------------------------------------------- a dip is a click


def dip(rig, ms=230, depth=0.8, dt=FRAME, pose=Pose.POINT, **hand):
    n = round(ms / dt)
    out = []
    for i in range(1, n + 1):
        out += rig.show(pose, dt=dt, tap=depth * math.sin(math.pi * i / (n + 1)) ** 2, **hand)
    return out


@pytest.mark.parametrize("dt", [33, 66])
@pytest.mark.parametrize("ms", [200, 330])
@pytest.mark.parametrize("pitch", [0, 25, 50])
@pytest.mark.parametrize("pose", [Pose.POINT, Pose.TWO])
def test_a_dip_clicks_once_where_the_cursor_was(dt, ms, pitch, pose):
    rig = Rig(jitter=0.01, pitch=pitch)
    rig.aim(700, 400, pose=pose, n=30, dt=dt)
    where = rig.hud.cursor
    events = dip(rig, ms, dt=dt, pose=pose, drag=0.2) + rig.show(pose, n=10, dt=dt)
    [click] = deeds(events)
    assert isinstance(click, Click) and math.dist((click.x, click.y), where) < 5
    assert math.dist(rig.hud.cursor, where) < 12


def test_two_quick_dips_are_a_double_click_on_one_pixel():
    rig = Rig(jitter=0.01)
    rig.aim(700, 400, n=30)
    first, second = deeds(dip(rig) + rig.show(n=1) + dip(rig) + rig.show(n=8))
    assert first == second and isinstance(first, Click)


def test_dips_click_only_if_they_are_told_to():
    rig = Rig(cfg=dataclasses.replace(CFG, tap=dataclasses.replace(CFG.tap, clicks=False)))
    rig.aim(700, 400, n=30)
    assert deeds(dip(rig) + rig.show(n=8)) == []


def test_the_cursor_and_the_light_during_a_dip():
    rig = Rig()
    rig.aim(700, 400, n=30)
    where = rig.hud.cursor
    for u in (0.3, 0.7, 0.9):
        rig.show(tap=u)
    assert rig.hud.down and not rig.hud.parked and rig.hud.squeeze == 1.0
    assert math.dist(rig.hud.cursor, where) < 2
    rig.show(n=8)
    assert not rig.hud.down and not rig.hud.parked and rig.hud.squeeze == 0.0


def test_a_finger_that_goes_down_and_stays_there_points_there():
    rig = Rig()
    rig.aim(700, 300, n=30)
    before = rig.hud.cursor
    for u in np.linspace(0, 0.8, 5):
        rig.show(tap=float(u))
    assert deeds(rig.show(tap=0.8, n=30)) == [] and not rig.hud.down and not rig.hud.parked
    assert rig.hud.cursor[1] > before[1] + 60


@pytest.mark.parametrize("ms", [150, 300])
def test_moving_the_whole_hand_down_and_up_is_no_click(ms):
    rig = Rig()
    rig.aim(700, 300, n=30)
    x, y = rig.at
    for u in np.linspace(0, 1, round(2 * ms / FRAME)):
        rig.show(at=(x, y + 0.12 * math.sin(math.pi * u)), tap=0.2 * math.sin(math.pi * u))
    rig.show(at=(x, y), n=8)
    assert deeds(rig.events) == []


@pytest.mark.parametrize("hold", [18, 40])
@pytest.mark.parametrize("frames", [2, 4, 7])
def test_a_finger_raised_beside_the_other_and_lowered_again_is_no_click(frames, hold):
    """Enough people's two raised fingers touch by themselves. They only looked around."""
    rig = Rig(jitter=0.01)
    rig.aim(700, 400, n=20)
    way = [float(u) for u in np.linspace(0, 1, frames + 1)]
    for u in [*way, *[1.0] * hold, *way[::-1], *[0.0] * 10]:
        rig.show(into=Pose.TWO, turn=u, join=1.0)
    assert deeds(rig.events) == []


# --------------------------------------------------------------------------------- pushing


def push(rig, palms, n, dt=FRAME, **hand):
    """Holds the joined fingers that far above where they were."""
    x, y = rig.at
    return rig.show(Pose.TWO, n=n, at=(x, y - palms * 0.22), dt=dt, join=1.0, **hand)


def notches(events):
    return sum(e.notches for e in only(events, Scroll))


def joined(cfg=CFG, dt=FRAME, **how):
    rig = Rig(cfg=cfg, **how)
    rig.aim(700, 450, pose=Pose.TWO, n=20, dt=dt)
    rig.show(Pose.TWO, n=20, dt=dt, join=1.0)
    rig.events.clear()
    return rig


@pytest.mark.parametrize("way", [-1, 1])
def test_a_push_runs_while_it_is_held_and_stops_at_the_start(way):
    rig = joined()
    home = rig.at
    push(rig, 0.6 * way, 10)
    assert rig.hud.scrolling and 0.3 < rig.hud.push * way < 0.8
    held = rig.show(Pose.TWO, n=30, join=1.0)
    assert len(only(held, Scroll)) == 30  # every frame
    assert all(e.notches * way > 0 for e in only(held, Scroll))  # held down: down the list
    rig.show(Pose.TWO, n=3, at=home, join=1.0)
    assert not rig.hud.scrolling and rig.hud.push == 0.0
    assert only(rig.show(Pose.TWO, n=30, join=1.0), Scroll) == []
    assert only(rig.show(Pose.TWO, n=10), Click) == []


def test_further_is_faster_and_the_start_is_gentle():
    speeds = []
    for palms in (0.2, 0.4, 0.7, 1.0):
        rig = joined()
        push(rig, palms, 15)
        speeds.append(notches(rig.show(Pose.TWO, n=30, join=1.0)) / (30 * FRAME / 1000))
    assert speeds == sorted(speeds) and 0 < speeds[0] < 2
    assert speeds[-1] == pytest.approx(CFG.scroll.speed, rel=0.1)


def test_a_push_is_as_fast_at_any_frame_rate():
    totals = []
    for dt in (16, 33, 66):
        rig = joined(dt=dt)
        push(rig, 0.6, round(400 / dt), dt)
        totals.append(notches(rig.show(Pose.TWO, n=round(2000 / dt), dt=dt, join=1.0)))
    assert totals == pytest.approx([totals[0]] * 3, rel=0.05)


@pytest.mark.parametrize("dt", [33, 66])
def test_joining_and_going_off_at_once_is_lively(dt):
    """The start is where the fingers met, not where they were once it was sure that they had."""
    rig = Rig()
    rig.aim(700, 200, pose=Pose.TWO, n=20, dt=dt)
    x, y = rig.at
    for u in (0.33, 0.66, 1.0):
        rig.show(Pose.TWO, join=u, dt=dt)
    for u in np.linspace(0, 1, round(660 / dt)):
        rig.show(Pose.TWO, at=(x, y + 0.27 * float(u)), join=1.0, dt=dt)
    assert 4 < -notches(rig.events) < 9


def test_bending_the_two_fingers_pushes_too():
    rig = joined()
    events = [
        e
        for u in (0.3, 0.7, *[1.0] * 20)
        for e in rig.show(Pose.TWO, join=1.0, tap=1.6 * u, drag=1.0)
    ]
    assert notches(events) < -1 and rig.hud.push < 0


@pytest.mark.parametrize("dt", [33, 66])
def test_fingers_that_rest_where_they_met_never_scroll(dt):
    rig = joined(jitter=0.02, dt=dt)
    x, y = rig.at
    for i in range(round(60_000 / dt)):  # and sink slowly, as arms do
        rig.show(Pose.TWO, at=(x, y + 0.1 * i * dt / 60_000), dt=dt, join=1.0)
    assert only(rig.events, Scroll) == []


def test_shooting_over_the_start_on_the_way_back_does_not_turn_the_page_around():
    rig = joined()
    x, y = rig.at
    push(rig, 0.8, 12)
    for palms in (0.5, 0.2, -0.05, -0.2, -0.22):
        rig.show(Pose.TWO, at=(x, y - palms * 0.22), join=1.0)
    rig.show(Pose.TWO, n=60, join=1.0)
    assert all(e.notches > 0 for e in only(rig.events, Scroll)) and not rig.hud.scrolling


@pytest.mark.parametrize("arrive", ["hand", "finger"])
def test_fingers_that_come_up_together_scroll_and_never_click(arrive):
    rig = Rig()
    if arrive == "finger":
        rig.aim(700, 450, n=20)
    else:
        rig.at = image_at(700, 450)
        rig.lose(10)
    assert only(rig.show(Pose.TWO, n=25, join=1.0), Scroll, Click) == []
    assert notches(push(rig, 0.5, 20)) > 1
    rig.show(n=10)
    assert only(rig.events, Click) == [] and not rig.hud.scrolling
    before = rig.hud.cursor
    rig.show(at=(rig.at[0] + 0.1, rig.at[1]), n=20)
    assert rig.hud.cursor[0] > before[0] + 50  # and it points again


def test_flickering_poses_and_a_missing_frame_do_not_stop_a_push():
    rig = joined()
    push(rig, 0.6, 12)
    for wrong in (Pose.PALM, Pose.THREE, None, Pose.POINT, Pose.FIST):
        if wrong is None:
            rig.lose()
        else:
            rig.show(wrong)
        rig.show(Pose.TWO, n=3, join=1.0)
        assert rig.hud.scrolling
    assert only(rig.events, Click) == []


def test_losing_the_hand_or_the_mode_stops_a_push_at_once():
    rig = joined()
    push(rig, 0.6, 12)
    assert rig.lose(10) == [] and not rig.hud.scrolling and rig.hud.push == 0.0
    rig = joined()
    push(rig, 0.6, 12)
    rig.r.keyboard(True, "voice")
    assert only(rig.show(Pose.TWO, n=10, join=1.0), Scroll) == [] and not rig.hud.scrolling


def test_an_open_palm_with_all_fingers_together_does_not_scroll():
    rig = Rig()
    together = puppet.hand(Pose.PALM)
    shift = together.image[8, 0] - together.image[12, 0]
    for i in range(60):
        moved = HandFrame(0, together.image.copy(), together.world)
        moved.image[9:13, 0] += 0.6 * shift
        moved.image[:, 1] += 0.1 * math.sin(i / 5)
        rig.feed(moved)
    assert only(rig.events, Scroll, Click) == []


# --------------------------------------------------------------- leaving, and hands that type


@pytest.mark.parametrize("mode", list(Mode))
@pytest.mark.parametrize(
    ("side", "at"),
    [("bottom", (0.5, 0.75)), ("left", (0.02, 0.4)), ("right", (0.98, 0.4)), ("top", (0.5, 0.02))],
)
def test_the_hand_is_said_to_leave_before_it_is_lost(mode, side, at):
    rig = Rig(mode)
    rig.show(at=(0.5, 0.4), n=3)
    assert rig.hud.leaving is None
    rig.show(at=at, n=3)
    assert rig.hud.leaving == (None if mode is Mode.ASLEEP else side)
    rig.show(at=tuple(np.add(at, np.sign(np.subtract((0.5, 0.4), at)) * 0.01)))
    assert rig.hud.leaving == (None if mode is Mode.ASLEEP else side)  # it does not flicker
    rig.show(at=(0.5, 0.4), n=8)
    assert rig.hud.leaving is None
    rig.show(at=at, n=8)
    rig.lose()
    assert rig.hud.leaving is None


def test_typing_with_an_open_hand_never_hides_the_keyboard():
    rng = np.random.default_rng(3)
    rig = Rig(Mode.TYPE)
    space = layout.SPECIALS[layout.SPACE][:2]
    for i in range(40):
        a = np.array(rig.at)
        key = space if i % 2 else layout.PAD[list("qwertyuiop")[i // 2 % 10]]
        b = np.array(image_at_key(key))
        for u in np.linspace(0, 1, int(rng.integers(5, 9)))[1:]:
            rig.show(Pose.PALM, at=tuple(a + (b - a) * u))
        rig.show(Pose.PALM, n=5)
        dip(rig, 165, pose=Pose.PALM, drag=0.3)
    assert only(rig.events, ModeChanged) == [] and len(only(rig.events, KeyTap)) > 30


def test_the_loosely_curled_hand_of_a_resting_typist_does_not_sleep():
    rig = Rig(Mode.TYPE)
    rig.show(n=5)
    loose = puppet.hand(Pose.FIST)
    for tip in (8, 12, 16, 20):
        loose.world[tip] += 0.35 * (loose.world[tip] - loose.world[0])
    assert poses.pose(loose.world) is Pose.FIST and not poses.clenched(loose.world)
    for _ in range(60):
        assert rig.feed(loose) == []


# -------------------------------------------------------------------------------- keyboard


def test_every_key_types_itself_once():
    rig = Rig(Mode.TYPE)
    for key in layout.PAD:
        assert typed(rig.tap(key)) == [key]


@pytest.mark.parametrize("ms", [100, 165, 330])
@pytest.mark.parametrize("depth", [0.5, 1.0])
@pytest.mark.parametrize("pitch", [0, 25, 50])
def test_taps_of_every_kind(ms, depth, pitch):
    rig = Rig(Mode.TYPE, jitter=0.01, pitch=pitch)
    word = "hello7," * 2
    for key in word:
        rig.tap(key, ms, depth)
    assert [e.key for e in only(rig.events, KeyTap)] == list(word)


def test_the_lit_key_is_the_one_that_gets_typed_while_the_finger_dips():
    rig = Rig(Mode.TYPE)
    rig.show(at=image_at_key(layout.PAD["g"]), n=20)
    pen = rig.hud.pen
    assert rig.hud.key == "g"
    lit = set()
    for u in (0.3, 0.7, 1.0, 1.0):
        rig.show(tap=u)
        lit.add(rig.hud.key)
    assert lit == {"g"} and rig.hud.down and rig.hud.pen == pytest.approx(pen, abs=0.3)


def test_a_double_letter_is_two_taps():
    rig = Rig(Mode.TYPE, jitter=0.01)
    rig.show(at=image_at_key(layout.PAD["l"]), n=14)
    assert typed(rig.tap() + rig.tap()) == ["l", "l"]


def test_only_the_index_finger_types():
    rig = Rig(Mode.TYPE)
    rig.show(Pose.TWO, n=14)
    for _ in range(3):
        assert only(rig.join() + rig.show(Pose.TWO, n=5), KeyTap, Click, Scroll) == []
    for _ in range(3):  # nor does a quick look at the keys below, nor moving the whole hand
        for y in (0.45, 0.5, 0.55, 0.5, 0.45):
            rig.show(at=(0.5, y))
    assert only(rig.events, KeyTap, Click, Scroll, MoveTo) == []


def test_the_mouse_stays_still_while_typing():
    rig = Rig(Mode.TYPE)
    for key in "hello":
        rig.tap(key)
    assert only(rig.events, MoveTo) == []


def test_a_tap_beside_the_keyboard_types_nothing():
    rig = Rig(Mode.TYPE)
    rig.show(at=image_at_key(layout.REACH[:2]), n=20)
    assert rig.hud.key is None and only(rig.tap(), KeyTap) == []


# ------------------------------------------------------------------------------- lost hands


def test_no_hand_for_long_enough_falls_asleep():
    rig = Rig()
    rig.show(n=5)
    rig.events.clear()
    assert rig.lose(CFG.hold_ms.lost // FRAME) == []
    assert rig.lose(2) == [ModeChanged(Mode.POINT, Mode.ASLEEP, "lost")]
    assert rig.lose(200) == []
    rig.show(Pose.PALM, n=30)
    assert rig.r.mode is Mode.POINT


def broken_hands():
    good = puppet.hand()
    nan, inf = good.world.copy(), good.world.copy()
    nan[8] = np.nan
    inf[4] = np.inf
    yield HandFrame(0, good.image, nan)
    yield HandFrame(0, good.image, inf)
    yield HandFrame(0, np.full((21, 3), np.nan, np.float32), good.world)
    yield HandFrame(0, good.image, np.zeros((21, 3), np.float32))
    yield HandFrame(0, np.zeros((21, 3), np.float32), np.zeros((21, 3), np.float32))
    yield HandFrame(0, np.full((21, 3), 0.5, np.float32), good.world)
    yield HandFrame(0, good.image, np.ones((21, 3), np.float32))


@pytest.mark.parametrize("hand", list(broken_hands()))
@pytest.mark.parametrize("mode", list(Mode))
def test_broken_landmarks_count_as_no_hand(mode, hand):
    rig = Rig(mode)
    rig.show(n=5)
    rig.events.clear()
    for _ in range(10):
        assert rig.feed(hand) == []
    assert rig.hud.hand is None


# ----------------------------------------------------------------------------- the big ones


@pytest.mark.parametrize("seed", range(4))
def test_whatever_the_hand_does_events_fit_the_mode(seed):
    rng = np.random.default_rng(seed)
    r = Reflex(CFG, SCREEN)
    t, mode = 0, Mode.ASLEEP
    seen, buttons = {}, set()
    broken = list(broken_hands())
    at = np.array([0.5, 0.45])
    kinds = ["pose", "join", "tap", "lost", "broken", "control", "shaka"]
    while t < 300_000:  # about 6000 frames
        pose = Pose(int(rng.integers(1, len(Pose) + 1)))
        kind = rng.choice(kinds, p=[0.15, 0.25, 0.25, 0.08, 0.04, 0.08, 0.15])
        for _ in range(int(rng.integers(1, 30))):
            t += int(rng.choice([0, 5, 33, 33, 33, 60, 200]))
            at = np.clip(at + rng.normal(0, 0.03, 2), -0.3, 1.3)
            seed_ = int(rng.integers(1 << 30))
            hud = None
            if kind == "lost":
                events, hud = r.update(t, None)
            elif kind == "broken":
                events, hud = r.update(t, broken[seed_ % len(broken)])
            elif kind == "control":
                order, *said = [(r.sleep, "kill"), (r.wake, "x"), (r.keyboard, True, "voice")][
                    seed_ % 3
                ]
                events = order(*said)
            else:
                shown = {
                    "pose": pose,
                    "shaka": Pose.SHAKA,
                    "join": [Pose.TWO, Pose.THREE][seed_ % 2],
                }.get(kind, Pose.POINT)
                how = {"join": float(rng.choice([0, 0.5, 1, 1])), "tap": float(rng.choice([0, 1]))}
                how = {kind: how[kind]} if kind in how else {}
                jitter = float(rng.choice([0.0, 0.02, 0.1]))
                hand = puppet.hand(shown, tuple(at), t_ms=t, jitter=jitter, seed=seed_, **how)
                other = [None, hand, broken[seed_ % len(broken)]][seed_ % 3]
                if seed_ % 4 == 0:
                    there = tuple(np.clip(at + (0.4, 0), -0.3, 1.3))
                    other = puppet.hand(at=there, t_ms=t, left=True, tap=float(rng.choice([0, 1])))
                events, hud = r.update(t, hand, other)
            for e in events:
                seen[type(e)] = seen.get(type(e), 0) + 1
                if isinstance(e, ModeChanged):
                    assert e.old is mode
                    mode = e.new
                elif isinstance(e, MoveTo | Click):
                    buttons.add(getattr(e, "button", None))
                    assert mode is Mode.POINT and 0 <= e.x <= W - 1 and 0 <= e.y <= H - 1
                elif isinstance(e, Scroll):
                    assert mode is Mode.POINT and math.isfinite(e.notches)
                elif isinstance(e, KeyTap):
                    assert mode is Mode.TYPE and e.key in {**layout.PAD, **layout.SLOTS}
                else:
                    assert mode is not Mode.ASLEEP
            assert mode is r.mode
            if hud and hud.pen:
                left, top, right, bottom = layout.REACH
                x, y = hud.pen
                assert left - 1e-9 <= x <= right + 1e-9 and top - 1e-9 <= y <= bottom + 1e-9
    assert all(seen.get(k, 0) for k in (Click, Scroll, KeyTap, ModeChanged, MoveTo)), seen
    assert {None, "left"} <= buttons <= {None, "left", "right"}


@pytest.mark.parametrize("mode", [Mode.POINT, Mode.TYPE])
def test_a_simulated_minute_of_idle_wandering_does_nothing(mode):
    """With real transitions between poses, a wandering hand and a finger that never quite rests."""
    rng = np.random.default_rng(7)
    rig = Rig(mode)
    at, speed = np.array(image_at(800, 450)), np.zeros(2)
    before, pose, k = Pose.POINT, Pose.POINT, 1.0
    for i in range(1818):
        if i % 45 == 0:
            before, k = pose, 0.0
            pose = [Pose.POINT, Pose.OTHER, Pose.TWO, Pose.PALM, Pose.THREE][rng.integers(5)]
        k = min(1.0, k + 0.2)
        speed = 0.9 * speed + rng.normal(0, 0.0025, 2)
        at = np.clip(at + speed, 0.25, 0.75)
        tap = 0.12 + 0.1 * math.sin(i / 17)
        a, b = (
            puppet.hand(p, tuple(at), tap=tap, jitter=0.012, seed=int(rng.integers(1 << 30)))
            for p in (before, pose)
        )
        rig.feed(HandFrame(0, a.image * (1 - k) + b.image * k, a.world * (1 - k) + b.world * k))
    assert deeds(rig.events) == []
    assert mode is Mode.TYPE or len(only(rig.events, MoveTo)) > 200


@pytest.mark.parametrize("style", [Pose.POINT, Pose.TWO])
def test_simulated_clicks_hit_small_targets(style):
    """20 targets of 40 px, with landmark noise and an eye that corrects the aim."""
    rng = np.random.default_rng(5)
    rig = Rig(jitter=0.01)
    hits, pos = 0, np.array([800.0, 450.0])
    for _ in range(20):
        target = rng.uniform((150, 150), (1450, 750))
        for u in np.linspace(0, 1, 12):
            rig.aim(*(pos + (target - pos) * u), pose=style)
        pos = target
        for _ in range(3):  # the eye closes the loop
            pos = pos + (target - rig.hud.cursor) * 0.9
            rig.aim(*pos, pose=style, n=10)
        rig.events.clear()
        if style is Pose.TWO:
            rig.join(way=int(rng.integers(2, 6)))
        else:
            rig.show(Pose.TWO, n=5, join=1.0)
            rig.show(n=6)
        hits += [abs(e.x - target[0]) <= 20 and abs(e.y - target[1]) <= 20
                 for e in deeds(rig.events) if isinstance(e, Click)] == [True]  # fmt: skip
    assert hits >= 18


def test_update_is_far_below_a_millisecond():
    hands = [puppet.hand(Pose.TWO, join=(i % 60) / 59, jitter=0.01, seed=i) for i in range(300)]
    for mode in (Mode.POINT, Mode.TYPE):
        rig, took = Rig(mode), []
        for i in range(1500):
            start = time.perf_counter()
            rig.r.update(rig.t + 33 * i, hands[i % 300])
            took.append(time.perf_counter() - start)
        assert np.median(took) < 0.0005


def test_thresholds_come_from_config():
    slow = dataclasses.replace(CFG, hold_ms=dataclasses.replace(CFG.hold_ms, keyboard=1500))
    rig = Rig(cfg=slow)
    assert rig.show(Pose.SHAKA, n=40) == []
    assert only(rig.show(Pose.SHAKA, n=10), ModeChanged)


# ------------------------------------------------------------ two hands


class Pair:
    """A right and a left hand over the keyboard. `swap` hands them over in the other order."""

    def __init__(self, cfg=CFG):
        self.r, self.t, self.hud = Reflex(cfg, SCREEN), 1000, None
        self.r.keyboard(True, "voice")
        self.keys = {"right": layout.PAD["j"], "left": layout.PAD["f"]}

    def show(self, n=1, swap=False, lost=(), **taps):
        out = []
        for _ in range(n):
            self.t += FRAME
            hands = [
                None
                if side in lost
                else puppet.hand(
                    at=image_at_key(self.keys[side], size=0.18),
                    tap=taps.get(side, 0.0),
                    left=side == "left",
                    size=0.18,
                    t_ms=self.t,
                )
                for side in ("right", "left")
            ]
            events, self.hud = self.r.update(self.t, *(hands[::-1] if swap else hands))
            out += events
        return out

    def rest(self, n=14, **how):
        return self.show(n, **how)


DIP = (0.3, 0.8, 0.8, 0.3, 0, 0)


def test_either_hand_types():
    pair = Pair()
    assert pair.rest() == []
    assert pair.hud.key == "j" and pair.hud.other.key == "f"
    out = [e for u in DIP for e in pair.show(left=u)]
    assert typed(out) == ["f"]
    pair.rest()
    assert typed([e for u in DIP for e in pair.show(right=u)]) == ["j"]


def test_overlapping_taps_come_out_in_the_order_they_began():
    pair = Pair()
    pair.rest()
    a, b = (*DIP, 0, 0), (0, *DIP, 0)
    for first, second, want in (("left", "right", ["f", "j"]), ("right", "left", ["j", "f"])):
        out = []
        for u, v in zip(a, b, strict=True):
            out += pair.show(**{first: u, second: v})
        assert typed(out) == want
        pair.rest()


def test_hands_that_trade_places_in_the_list_type_nothing_and_lose_nothing():
    pair = Pair()
    pair.rest()
    out = []
    for i, u in enumerate(DIP * 2):
        out += pair.show(swap=i % 3 == 0, left=u)
    assert typed(out) == ["f", "f"]
    assert only([e for i in range(60) for e in pair.show(swap=i % 2 == 0)], KeyTap) == []


def test_one_hand_coming_and_going_does_not_disturb_the_other():
    pair = Pair()
    pair.rest()
    out = []
    for i, u in enumerate(DIP):
        out += pair.show(right=u, lost=("left",) if i % 2 else ())
    assert typed(out) == ["j"]
    assert pair.show(20, lost=("left",)) == [] and pair.hud.other is None
    assert pair.rest() == [] and pair.hud.other.key == "f"


def test_the_second_hand_only_types():
    for mode in (Mode.POINT, Mode.ASLEEP):
        rig = Rig(mode)
        for _ in range(60):
            rig.t += FRAME
            other = puppet.hand(Pose.FIST, (0.2, 0.5), left=True, t_ms=rig.t)
            events, hud = rig.r.update(rig.t, puppet.hand(at=(0.6, 0.5), t_ms=rig.t), other)
            assert deeds(events) == [] and hud.other is None
        assert rig.r.mode is mode


def test_a_second_hand_can_be_switched_off():
    pair = Pair(dataclasses.replace(CFG, typing=dataclasses.replace(CFG.typing, two_hands=False)))
    pair.rest()
    assert [e for u in DIP for e in pair.show(left=u)] == [] and pair.hud.other is None


def test_one_hand_seen_twice_types_once():
    rig = Rig(Mode.TYPE)
    rig.at = image_at_key(layout.PAD["g"])
    out = []
    for u in (*[0] * 14, *DIP):
        rig.t += FRAME
        hand = puppet.hand(at=rig.at, tap=u, t_ms=rig.t)
        out += rig.r.update(rig.t, hand, hand)[0]
    assert typed(out) == ["g"]


def test_a_tap_says_where_it_was_aimed():
    rig = Rig(Mode.TYPE)
    x, y = layout.PAD["g"]
    rig.show(at=image_at_key((x + 0.3, y - 0.2)), n=20)
    (tap,) = only(rig.tap(), KeyTap)
    assert tap.key == "g" and tap.at == pytest.approx((x + 0.3, y - 0.2), abs=0.05)
