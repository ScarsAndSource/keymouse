import dataclasses
import math
import time

import numpy as np
import pytest

from keymouse import config, layout
from keymouse.contracts import (
    Accept,
    DeleteWord,
    HandFrame,
    Mode,
    ModeChanged,
    MoveTo,
    Pose,
    Press,
    Release,
    ReleaseAll,
    Scroll,
    StrokeDone,
)
from keymouse.reflex.machine import Reflex
from keymouse.tools import puppet

CFG = config.load(config.Path("no such file"))
W, H = SCREEN = (1600, 900)
FRAME = 33


def image_at(x, y):
    """Where the pinch point must be in the image to aim at a screen pixel."""
    (x0, x1), (y0, y1) = CFG.reach.x, CFG.reach.y
    return x0 + x / W * (x1 - x0), y0 + y / H * (y1 - y0)


def image_at_key(x, y):
    left, top, right, bottom = layout.REACH
    return image_at((x - left) / (right - left) * W, (y - top) / (bottom - top) * H)


class Rig:
    """Drives a Reflex the way the vision thread does and keeps everything it says."""

    def __init__(self, mode=Mode.POINT, cfg=CFG):
        self.r = Reflex(cfg, SCREEN)
        self.t = 1000
        self.events, self.hud = [], None
        self.at = image_at(800, 450)
        if mode is not Mode.ASLEEP:
            self.r.wake("remote")
        if mode is Mode.TYPE:
            self.show(Pose.SHAKA, n=20)
            self.show(Pose.POINT, n=5)
        assert self.r.mode is mode
        self.events = []

    def feed(self, hand, dt=FRAME):
        self.t += dt
        events, self.hud = self.r.update(self.t, hand)
        self.events += events
        return events

    def show(self, pose=Pose.POINT, n=1, at=None, dt=FRAME, **hand):
        self.at = at or self.at
        out = []
        for _ in range(n):
            out += self.feed(puppet.hand(pose, self.at, t_ms=self.t, **hand), dt)
        return out

    def aim(self, x, y, n=1, **hand):
        return self.show(n=n, at=image_at(x, y), **hand)

    def glide(self, a, b, n, **hand):
        out = []
        for u in np.linspace(0, 1, n):
            out += self.aim(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, **hand)
        return out

    def lose(self, n=1, dt=FRAME):
        out = []
        for _ in range(n):
            out += self.feed(None, dt)
        return out


def only(events, *kinds):
    return [e for e in events if isinstance(e, kinds)]


# ------------------------------------------------------------------ waking, sleeping, holds


def test_asleep_says_nothing_until_a_held_palm():
    rig = Rig(Mode.ASLEEP)
    for pose in (Pose.POINT, Pose.TWO, Pose.FIST, Pose.SHAKA, Pose.THUMB_UP):
        assert rig.show(pose, n=30) == []
    assert rig.show(pinch=1.0, n=10) == []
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
    rig.show(Pose.POINT, n=5)
    assert only(rig.show(Pose.SHAKA, n=60), ModeChanged)[0].new is Mode.POINT
    assert rig.show(Pose.FIST, n=60) == [ModeChanged(Mode.POINT, Mode.ASLEEP, "fist")]


def test_thumbs_up_accepts_in_type_only():
    rig = Rig()
    assert rig.show(Pose.THUMB_UP, n=60) == []
    rig = Rig(Mode.TYPE)
    assert rig.show(Pose.THUMB_UP, n=60) == [Accept()]


def test_thumbs_down_accepts_nothing():
    rig = Rig(Mode.TYPE)
    for _ in range(40):
        h = puppet.hand(Pose.THUMB_UP)
        rig.feed(HandFrame(0, h.image * (1, -1, 1) + (0, 1, 0), h.world * (1, -1, 1)))
    assert rig.events == []


def test_kill_switch_with_an_open_palm_in_view_stays_asleep():
    rig = Rig()
    rig.show(Pose.PALM, n=30)
    assert rig.r.sleep("kill") == [ModeChanged(Mode.POINT, Mode.ASLEEP, "kill")]
    assert rig.show(Pose.PALM, n=60) == []
    rig.show(Pose.POINT, n=5)
    assert only(rig.show(Pose.PALM, n=30), ModeChanged)


def test_sleep_and_wake_do_nothing_when_already_there():
    assert Rig(Mode.ASLEEP).r.sleep("kill") == []
    assert Rig(Mode.TYPE).r.wake("remote") == []


# --------------------------------------------------------------------------------- pointer


def test_the_reach_box_covers_the_screen_and_the_cursor_never_leaves_it():
    rig = Rig()
    rig.aim(W / 4, H / 4, n=60)
    assert rig.hud.cursor == pytest.approx((W / 4, H / 4), abs=2)
    for corner, pixel in {(0, 0): (0, 0), (1, 1): (W - 1, H - 1)}.items():
        rig.show(at=corner, n=90)
        assert rig.hud.cursor == pixel
    assert only(rig.events, MoveTo)[-1] == MoveTo(W - 1, H - 1)


@pytest.mark.parametrize("pose", [Pose.PALM, Pose.FIST, Pose.SHAKA, Pose.THUMB_UP, Pose.TWO])
def test_other_poses_do_not_move_the_cursor(pose):
    rig = Rig()
    rig.aim(400, 400, n=30)
    before = rig.hud.cursor
    for x in range(400, 900, 50):
        assert only(rig.show(pose, at=image_at(x, 400)), MoveTo) == []
    assert rig.hud.cursor == before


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
    assert rig.hud.cursor == pytest.approx((890, 600), abs=3)


def test_a_lost_hand_comes_back_without_a_jump():
    rig = Rig()
    rig.aim(400, 400, n=30)
    before = rig.hud.cursor
    rig.lose(5)
    rig.aim(1000, 700)
    assert rig.hud.cursor == before


# --------------------------------------------------------------------------------- clicks


def test_click_lands_where_the_cursor_was_before_the_pinch():
    rig = Rig()
    rig.glide((300, 300), (900, 600), 25)
    trail = {}
    for i in range(6):
        rig.aim(900 + 8 * i, 600)
        trail[rig.t] = rig.hud.cursor
    rig.aim(948, 600, pinch=1.0)
    down = rig.aim(948, 600, pinch=1.0)
    then = rig.t - CFG.pointer.rewind_ms
    xs, ys = zip(*trail.values(), strict=True)
    want = np.interp(then, list(trail), xs), np.interp(then, list(trail), ys)
    [press] = only(down, Press)
    assert press.button == "left"
    assert (press.x, press.y) == pytest.approx(want)
    assert rig.hud.cursor == (press.x, press.y) and rig.hud.pinch_down

    held = rig.aim(955, 605, n=5, pinch=1.0)
    assert held == []
    up = rig.aim(955, 605, n=2)
    assert only(up, Release) == [Release("left", press.x, press.y)]
    rig.aim(955, 605)
    assert math.dist(rig.hud.cursor, (press.x, press.y)) < 5


def test_short_history_and_a_stalled_camera_still_give_a_sane_press():
    rig = Rig()
    rig.aim(500, 500)
    rig.aim(500, 500, n=2, pinch=1.0, dt=5)
    [press] = only(rig.events, Press)
    assert (press.x, press.y) == pytest.approx((500, 500), abs=1)

    rig = Rig()
    rig.aim(500, 500, dt=33)
    rig.aim(700, 500, dt=400)
    rig.aim(700, 500, n=2, dt=400, pinch=1.0)
    [press] = only(rig.events, Press)
    assert 500 <= press.x <= 700 and press.y == pytest.approx(500, abs=1)


def test_a_drag_starts_smoothly_after_drag_px_and_ends_with_the_pinch():
    rig = Rig()
    rig.aim(500, 500, n=40)
    rig.aim(500, 500, n=4, pinch=1.0)
    [press] = only(rig.events, Press)
    seen = [rig.hud.cursor]
    for i in range(40):
        rig.aim(500 + 10 * i, 500, pinch=1.0)
        seen.append(rig.hud.cursor)
    steps = [b[0] - a[0] for a, b in zip(seen, seen[1:], strict=False)]
    assert steps[0] == steps[1] == 0  # still a click
    assert min(steps) >= 0 and max(steps) < 20
    assert seen[-1][0] > 800
    last = rig.hud.cursor
    up = rig.aim(890, 500, n=2)
    [release] = only(up, Release)
    assert (release.x, release.y) == pytest.approx(last, abs=1)
    assert press.button == release.button == "left"


def test_loose_pinches_can_drag():
    rig = Rig()
    rig.aim(500, 500, n=40)
    rig.aim(500, 500, n=4, pinch=1.0)
    rig.aim(500, 500, n=4, pinch=0.8)  # ratio 0.30, between close and release
    rig.glide((500, 500), (900, 500), 40, pinch=0.8)
    assert only(rig.events, Release) == [] and rig.hud.cursor[0] > 700


def test_right_click_is_whole_and_happens_once():
    rig = Rig()
    rig.aim(500, 500, n=40)
    where = rig.hud.cursor
    events = rig.aim(500, 500, n=30, pinch2=1.0)
    assert [type(e) for e in only(events, Press, Release)] == [Press, Release]
    press = only(events, Press)[0]
    assert press.button == "right" and (press.x, press.y) == pytest.approx(where, abs=1)
    rig.aim(500, 500, n=5)
    assert len(only(rig.aim(500, 500, n=5, pinch2=1.0), Press)) == 1


@pytest.mark.parametrize(("near", "far", "button"), [(8, 12, "left"), (12, 8, "right")])
def test_when_both_pinches_close_the_smaller_ratio_wins_and_the_other_waits(near, far, button):
    def bunched(closest, other):
        h = puppet.hand(at=image_at(500, 500), pinch=1.0)
        h.world[closest] = h.world[4] + (0.004, 0, 0)
        h.world[other] = h.world[4] + (0.012, 0, 0)
        return h

    rig = Rig()
    rig.aim(500, 500, n=10)
    for _ in range(5):
        rig.feed(bunched(near, far))
    for _ in range(10):  # the balance tips, but nobody opened
        rig.feed(bunched(far, near))
    assert [e.button for e in only(rig.events, Press)] == [button]


def test_double_click_lands_on_the_same_pixel():
    rig = Rig()
    rig.aim(500, 500, n=40)
    rig.aim(500, 500, n=3, pinch=1.0)
    rig.aim(508, 506, n=3)
    rig.aim(510, 508, n=3, pinch=1.0)
    first, second = only(rig.events, Press)
    assert first == second


def test_a_hand_that_arrives_pinched_does_not_click():
    rig = Rig()
    assert only(rig.aim(500, 500, n=20, pinch=1.0), Press) == []


@pytest.mark.parametrize("start", [Pose.POINT, Pose.PALM, Pose.TWO, Pose.SHAKA, Pose.OTHER])
@pytest.mark.parametrize("frames", [3, 6, 10, 16])
def test_making_and_opening_a_fist_never_clicks(start, frames):
    rig = Rig()
    ready = puppet.hand(start, pinch=0.5 if start is Pose.POINT else 0.0)
    fist = puppet.hand(Pose.FIST)
    path = [*[0.0] * 6, *np.linspace(0, 1, frames), *[1.0] * 5]
    for u in [*path, *path[::-1]]:
        k = u * u * (3 - 2 * u)
        rig.feed(
            HandFrame(
                rig.t,
                (1 - k) * ready.image + k * fist.image,
                (1 - k) * ready.world + k * fist.world,
            )
        )
    assert only(rig.events, Press) == []


def test_closing_a_fist_mid_drag_lets_go_and_then_sleeps():
    rig = Rig()
    rig.aim(500, 500, n=10)
    rig.aim(500, 500, n=5, pinch=1.0)
    events = rig.show(Pose.FIST, n=40)
    assert [type(e) for e in events] == [Release, ModeChanged]


def test_no_hold_charges_during_a_pinch():
    rig = Rig()
    rig.aim(500, 500, n=10)
    rig.aim(500, 500, n=60, pinch=1.0)
    assert rig.hud.hold is None and rig.r.mode is Mode.POINT


# ------------------------------------------------------------------------------- scrolling


def test_two_fingers_scroll_and_leave_the_cursor_alone():
    rig = Rig()
    rig.aim(800, 600, n=40)
    where = rig.hud.cursor
    rig.show(Pose.TWO, n=5)
    for y in range(600, 299, -10):
        rig.show(Pose.TWO, at=image_at(800, y))
    rig.show(Pose.TWO, n=40)
    scrolls = only(rig.events, Scroll)
    assert all(e.notches > 0 for e in scrolls)
    want = (300 - CFG.scroll.dead_px) / H * CFG.scroll.notches_per_screen
    assert sum(e.notches for e in scrolls) == pytest.approx(want, rel=0.05)
    assert rig.hud.cursor == where
    rig.show(Pose.POINT, n=3)
    assert math.dist(rig.hud.cursor, where) < 3


def test_resting_two_fingers_do_not_scroll():
    rig = Rig()
    for i in range(300):
        rig.show(Pose.TWO, jitter=0.01, seed=i)
    assert abs(sum(e.notches for e in only(rig.events, Scroll))) < 0.2


def test_one_misread_frame_neither_scrolls_nor_moves():
    rig = Rig()
    rig.show(Pose.TWO, n=20)
    before = rig.hud.cursor
    assert rig.show(Pose.POINT) == [] and rig.hud.pose is Pose.TWO
    rig.show(Pose.TWO)
    assert rig.hud.cursor == before


# -------------------------------------------------------------------------------- keyboard


def sweep(rig, keys, frames=8):
    """Hover, pinch, visit the keys, open."""
    rig.show(at=image_at_key(*keys[0]), n=30)
    rig.show(n=5, pinch=1.0)
    for a, b in zip(keys, keys[1:], strict=False):
        for u in np.linspace(0, 1, frames):
            p = a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
            rig.show(at=image_at_key(*p), pinch=1.0)
    rig.show(n=25, pinch=1.0)
    return rig.show(n=4)


def test_a_sweep_comes_out_in_key_units_and_the_mouse_stays_still():
    rig = Rig(Mode.TYPE)
    keys = [layout.KEYS[c] for c in "helo"]
    [done] = sweep(rig, keys)
    points = done.stroke.points
    assert points.shape[1] == 2 and np.isfinite(points).all()
    assert points[0] == pytest.approx(keys[0], abs=0.1)
    assert points[-1] == pytest.approx(keys[-1], abs=0.1)
    assert rig.hud.pen == pytest.approx(keys[-1], abs=0.1)
    [again] = sweep(rig, keys[::-1])
    assert again.stroke.seq > done.stroke.seq
    assert only(rig.events, MoveTo, Press, Release, Scroll) == []


def test_the_stroke_has_the_first_pinched_point_and_not_the_opening_ones():
    rig = Rig(Mode.TYPE)
    rig.show(at=image_at_key(2, 1), n=60)
    pens = []
    for x in (2.0, 2.5, 3.0, 3.5):
        rig.show(at=image_at_key(x, 1), pinch=1.0)
        pens.append(rig.hud.pen)
    assert rig.hud.stroke == pytest.approx(np.array(pens))
    rig.show(at=image_at_key(6, 1))
    [done] = only(rig.show(at=image_at_key(8, 1)), StrokeDone)
    assert done.stroke.points == pytest.approx(np.array(pens))
    assert rig.hud.stroke is None


def test_a_tap_is_a_short_stroke():
    rig = Rig(Mode.TYPE)
    rig.show(at=image_at_key(*layout.KEYS["g"]), n=40)
    rig.show(n=3, pinch=1.0)
    [done] = only(rig.show(n=3), StrokeDone)
    assert len(done.stroke.points) == 3
    assert layout.key_at(tuple(done.stroke.points[0])) == "g"


def test_middle_pinch_deletes_one_word():
    rig = Rig(Mode.TYPE)
    assert rig.show(n=40, pinch2=1.0) == [DeleteWord()]
    rig.show(n=4)
    assert rig.show(n=4, pinch2=1.0) == [DeleteWord()]


@pytest.mark.parametrize(("lost", "strokes"), [(1, 1), (2, 1), (5, 0)])
def test_a_sweep_survives_a_blink_but_not_a_disappearance(lost, strokes):
    rig = Rig(Mode.TYPE)
    rig.show(n=10)
    rig.show(n=5, pinch=1.0)
    rig.lose(lost)
    assert (rig.hud.stroke is not None) is bool(strokes)
    rig.show(n=5, pinch=1.0)
    rig.show(n=5)
    assert len(rig.events) == strokes


def test_a_sweep_does_not_bridge_a_stall_with_a_lost_hand():
    rig = Rig(Mode.TYPE)
    rig.show(n=10)
    rig.show(n=5, pinch=1.0)
    rig.lose(1)
    rig.show(pinch=1.0, dt=400)
    rig.show(n=5)
    assert rig.events == []


def test_leaving_the_keyboard_drops_the_sweep():
    rig = Rig(Mode.TYPE)
    rig.show(n=10)
    rig.show(n=5, pinch=1.0)
    assert rig.r.sleep("kill") == [ModeChanged(Mode.TYPE, Mode.ASLEEP, "kill")]
    assert rig.show(n=5) == [] and rig.hud.stroke is None


# ------------------------------------------------------------------------------- lost hands


def test_losing_the_hand_mid_drag_releases_at_once_and_returning_does_not_press():
    rig = Rig()
    rig.aim(500, 500, n=10)
    rig.aim(500, 500, n=5, pinch=1.0)
    assert rig.lose() == [ReleaseAll()]
    assert rig.lose(3) == []
    assert only(rig.aim(500, 500, n=20, pinch=1.0), Press) == []
    rig.aim(500, 500, n=3)
    assert len(only(rig.aim(500, 500, n=3, pinch=1.0), Press)) == 1


def test_no_hand_for_long_enough_falls_asleep():
    rig = Rig()
    rig.show(n=5)
    assert rig.lose(CFG.hold_ms.lost // FRAME) == []
    assert rig.lose(2) == [ModeChanged(Mode.POINT, Mode.ASLEEP, "lost")]
    assert rig.lose(200) == []
    rig.show(Pose.PALM, n=30)
    assert rig.r.mode is Mode.POINT


def test_kill_switch_mid_drag_releases():
    rig = Rig()
    rig.aim(500, 500, n=10)
    rig.aim(500, 500, n=5, pinch=1.0)
    assert [type(e) for e in rig.r.sleep("kill")] == [ReleaseAll, ModeChanged]
    assert rig.aim(500, 500, n=10, pinch=1.0) == []


def broken_hands():
    good = puppet.hand(pinch=1.0)
    nan, inf = good.world.copy(), good.world.copy()
    nan[8] = np.nan
    inf[4] = np.inf
    yield HandFrame(0, good.image, nan)
    yield HandFrame(0, good.image, inf)
    yield HandFrame(0, np.full((21, 3), np.nan, np.float32), good.world)
    yield HandFrame(0, good.image, np.zeros((21, 3), np.float32))
    yield HandFrame(0, np.zeros((21, 3), np.float32), np.zeros((21, 3), np.float32))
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


PLOT = [0.15, 0.40, 0.10, 0.08, 0.04, 0.08, 0.15]


@pytest.mark.parametrize("seed", range(4))
def test_buttons_always_balance_whatever_the_hand_does(seed):
    rng = np.random.default_rng(seed)
    r = Reflex(CFG, SCREEN)
    t, mode, down = 0, Mode.ASLEEP, None
    presses = strokes = modes = 0
    broken = list(broken_hands())
    at = np.array([0.5, 0.45])
    while t < 300_000:  # about 6000 frames
        pose = Pose(int(rng.integers(1, len(Pose) + 1)))
        kind = rng.choice(["pose", "pinch", "both", "lost", "broken", "control", "shaka"], p=PLOT)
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
                events = r.sleep("kill") if seed_ % 2 else r.wake("remote")
            else:
                pinch = 0.0 if kind in ("pose", "shaka") else rng.choice([0.0, 0.7, 0.85, 1.0, 1.0])
                pinch2 = rng.choice([0.0, 0.9, 1.0]) if kind == "both" else 0.0
                shown = {"pose": pose, "shaka": Pose.SHAKA}.get(kind, Pose.POINT)
                jitter = float(rng.choice([0.0, 0.02, 0.1]))
                hand = puppet.hand(shown, at, pinch, pinch2, t, jitter=jitter, seed=seed_)
                events, hud = r.update(t, hand)
            for e in events:
                if isinstance(e, Press):
                    assert down is None and mode is Mode.POINT
                    down, presses = e.button, presses + 1
                elif isinstance(e, Release):
                    assert down == e.button
                    down = None
                elif isinstance(e, ReleaseAll):
                    assert down is not None
                    down = None
                elif isinstance(e, ModeChanged):
                    assert down is None and e.old is mode
                    mode, modes = e.new, modes + 1
                elif isinstance(e, MoveTo | Scroll):
                    assert mode is Mode.POINT
                elif isinstance(e, StrokeDone):
                    assert mode is Mode.TYPE and len(e.stroke.points)
                    assert np.isfinite(e.stroke.points).all()
                    strokes += 1
                if isinstance(e, MoveTo | Press | Release):
                    assert 0 <= e.x <= W - 1 and 0 <= e.y <= H - 1
                if isinstance(e, Scroll):
                    assert math.isfinite(e.notches)
            assert mode is r.mode
            if hud and hud.pen:
                left, top, right, bottom = layout.REACH
                x, y = hud.pen
                assert left - 1e-9 <= x <= right + 1e-9 and top - 1e-9 <= y <= bottom + 1e-9
    r.update(t + 1, None)
    assert presses > 20 and strokes > 3 and modes > 20  # the test did exercise the machine


def test_simulated_minute_of_idle_wandering_never_clicks():
    rng = np.random.default_rng(7)
    rig = Rig()
    at, pinch, pose = np.array([0.5, 0.45]), 0.2, Pose.POINT
    for i in range(1800):
        if i % 40 == 0:
            pose = [Pose.POINT, Pose.POINT, Pose.OTHER, Pose.TWO, Pose.PALM][rng.integers(5)]
        at = np.clip(at + rng.normal(0, 0.006, 2), 0.1, 0.9)
        pinch = float(np.clip(pinch + rng.normal(0, 0.04), 0, 0.6))  # down to a ratio near 0.5
        rig.show(pose, at=tuple(at), pinch=pinch, jitter=0.02, seed=int(rng.integers(1 << 30)))
    assert only(rig.events, Press) == []
    assert len(only(rig.events, MoveTo)) > 300


@pytest.mark.parametrize("open_gap", [0.0, 0.35])  # wide open, relaxed
@pytest.mark.parametrize("closing", [4, 8])  # frames: a quick pinch, a slow one
def test_simulated_pinches_hit_small_targets(open_gap, closing):
    """20 targets of 40 px, with landmark noise and an eye that corrects the aim."""
    rng = np.random.default_rng(closing)
    rig = Rig()

    def frame(aim, pinch=open_gap):
        dt, seed = int(rng.integers(28, 40)), int(rng.integers(1 << 30))
        rig.show(at=image_at(*aim), pinch=pinch, dt=dt, jitter=0.01, seed=seed)

    hits, pos = 0, np.array([800.0, 450.0])
    close = np.linspace(open_gap, 1, closing + 1)[1:]
    for _ in range(20):
        target = rng.uniform((150, 150), (1450, 750))
        for u in np.linspace(0, 1, 12):
            frame(pos + (target - pos) * u)
        for _ in range(15):
            frame(target)
        pos = target + (target - rig.hud.cursor)  # the eye closes the loop
        for _ in range(12):
            frame(pos)
        rig.events.clear()
        for pinch in (*close, 1.0, 1.0, 1.0, *close[::-1], open_gap, open_gap, open_gap):
            frame(pos, float(pinch))
        clicks = only(rig.events, Press, Release)
        hits += [type(e) for e in clicks] == [Press, Release] and all(
            abs(e.x - target[0]) <= 20 and abs(e.y - target[1]) <= 20 for e in clicks
        )
    assert hits >= 18


@pytest.mark.parametrize("closing", [4, 8, 12])
def test_a_sweep_starts_on_the_key_it_was_aimed_at_however_slow_the_pinch(closing):
    rig = Rig(Mode.TYPE)
    rig.show(at=image_at_key(5.5, 1.0), n=20)
    for pinch in [*np.linspace(0, 1, closing + 1)[1:], *[1.0] * 6, *np.linspace(1, 0, 5)]:
        rig.show(at=image_at_key(5.5, 1.0), pinch=float(pinch))
    (done,) = only(rig.events, StrokeDone)
    assert np.abs(done.stroke.points - (5.5, 1.0)).max() < 0.2


def test_update_is_far_below_a_millisecond():
    hands = [puppet.hand(pinch=(i % 60) / 59, jitter=0.01, seed=i) for i in range(300)]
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
