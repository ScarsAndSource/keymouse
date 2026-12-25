"""The whole line without Windows or a webcam: puppet hand in, text and clicks out."""

import math
import threading

import numpy as np
import pytest
from fakes import FakeGuard, FakeSpeller, FakeTouch

from keymouse import contracts as c
from keymouse import layout
from keymouse.app import Pilot
from keymouse.eyes.landmarker import Look
from keymouse.reflex import poses
from keymouse.reflex.reach import keyboard_box, pointing_box
from keymouse.timing import Timings
from keymouse.tools import puppet
from keymouse.writer import Writer

SCREEN = (1600, 900)
PALM = poses.size(poses.flat(puppet.hand().image, 1 / puppet.ASPECT))


class FakeHalo:
    screen_px = SCREEN

    def __init__(self):
        self.frames, self.cues = [], []
        self.push, self.cue = self.frames.append, self.cues.append


class FakeFinder:
    def __init__(self):
        self.asked, self.cancelled = [], 0

    def find(self, near):
        self.asked.append(near)

    def cancel(self):
        self.cancelled += 1


class Rig:
    def __init__(self, cfg, **how):
        self.cfg, self.halo, self.touch = cfg, FakeHalo(), FakeTouch()
        self.touch.armed = False
        self.guard, self.speller = FakeGuard(), FakeSpeller()
        self.writer = Writer(
            cfg,
            touch=self.touch,
            guard=self.guard,
            make_speller=lambda: self.speller,
            cue=self.halo.cue,
        )
        self.writer.load()
        self.pilot = Pilot(
            cfg,
            writer=self.writer,
            touch=self.touch,
            halo=self.halo,
            timings=Timings(),
            looks=lambda *a: iter(()),
            **how,
        )
        self.pilot.finder = FakeFinder()
        self.t = 1000

    def show(self, seconds=0.0, frames=1, **hand):
        """Hold one hand for a while. hand=None fields: see puppet.hand."""
        for _ in range(max(frames, round(seconds * 30))):
            self.t += 33
            hf = puppet.hand(t_ms=self.t, **hand) if hand else None
            self.pilot.see(Look(self.t, hf, 20.0))
            self.writer.flush()

    def reach(self, u, v):
        """0..1 of the reach box -> image coordinates."""
        box = pointing_box(self.cfg)
        (x0, x1), (y0, y1) = box.x, box.y
        return x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    def key(self, p):
        left, top, right, bottom = layout.REACH
        box = keyboard_box(self.cfg, PALM)
        (x0, x1), (y0, y1) = box.x, box.y
        u, v = (p[0] - left) / (right - left), (p[1] - top) / (bottom - top)
        return x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    def wake(self):
        self.show(0.9, pose=c.Pose.PALM)
        assert self.pilot.reflex.mode is c.Mode.POINT and self.touch.armed

    def keyboard(self):
        self.wake()
        self.show(0.7, pose=c.Pose.SHAKA)
        assert self.pilot.reflex.mode is c.Mode.TYPE

    def tap(self, *keys):
        for k in keys:
            at = self.key({**layout.PAD, **layout.SLOTS}[k])
            self.show(frames=14, at=at)
            for u in (0.3, 0.8, 0.8, 0.3):
                self.show(at=at, tap=u)
            self.show(frames=4, at=at)

    def join(self, at, to=None, frames=5, pose=c.Pose.TWO):
        """Fingers meet, perhaps travel, and part."""
        two = dict(pose=pose)
        for u in (0.0, 0.4, 0.8):
            self.show(at=at, join=u, **two)
        for u in np.linspace(0, 1, frames):
            self.show(at=tuple(np.add(at, u * np.subtract(to or at, at))), join=1.0, **two)
        self.show(frames=6, at=to or at, **two)

    def said(self, kind):
        return [x for x in self.halo.cues if isinstance(x, kind)]


@pytest.fixture
def rig(cfg):
    return Rig(cfg)


def test_asleep_does_nothing(rig):
    rig.show(0.5, at=rig.reach(0.5, 0.5))
    rig.join(rig.reach(0.5, 0.5))
    rig.tap("a")
    assert rig.touch.log == [] and rig.touch.box == "" and not rig.touch.armed


def test_wake_point_and_click(rig):
    rig.wake()
    rig.show(1.0, at=rig.reach(0.25, 0.75))
    assert rig.touch.at == pytest.approx((400, 675), abs=12)
    rig.join(rig.reach(0.25, 0.75))
    (down, up) = rig.touch.log
    assert down[:2] == ("press", "left") and up[:2] == ("release", "left")
    assert down[2:] == up[2:] == pytest.approx((400, 675), abs=60)
    assert len(rig.said(c.Clicked)) == 1


def test_three_fingers_press_the_right_button(rig):
    rig.wake()
    rig.join(rig.reach(0.5, 0.5), pose=c.Pose.THREE)
    assert [x[:2] for x in rig.touch.log] == [("press", "right"), ("release", "right")]
    assert [x.button for x in rig.said(c.Clicked)] == ["right"]


def test_scrolling_never_clicks(rig):
    rig.wake()
    rig.join(rig.reach(0.5, 0.2), rig.reach(0.5, 0.8), frames=20)
    assert {x[0] for x in rig.touch.log} == {"scroll"}
    assert sum(x[1] for x in rig.touch.log) < -3  # held down: down the list


def test_tapping_types_exactly_what_was_tapped(rig):
    rig.keyboard()
    at_rest = rig.touch.at
    rig.tap(*"hello", layout.SPACE, *"42", layout.DELETE, layout.COMMA)
    assert rig.touch.box == "hello 4,"
    assert len(rig.said(c.KeyTapped)) == 10
    rig.tap(layout.ENTER)
    assert rig.touch.sent == ["hello 4,"]
    assert rig.touch.at == at_rest, "typing must leave the mouse alone"
    assert not [x for x in rig.touch.log if x[0] == "press"]
    rig.show(1.2, pose=c.Pose.FIST)
    assert rig.pilot.reflex.mode is c.Mode.ASLEEP and not rig.touch.armed


def test_shift_is_for_one_character(rig):
    rig.keyboard()
    rig.tap(layout.SHIFT, "h", "i", layout.SHIFT, "2", layout.SHIFT, layout.SHIFT, "k")
    assert rig.touch.box == "Hi@k"
    assert [s.on for s in rig.said(c.Shifted)] == [True, False] * 3


def test_a_slip_is_corrected_and_delete_takes_it_back(rig):
    rig.keyboard()
    rig.tap(*"teh", layout.SPACE)
    assert rig.touch.box == "the " and rig.said(c.Corrected) == [c.Corrected("teh", "the")]
    rig.tap(layout.DELETE)
    assert rig.touch.box == "teh "


def test_a_word_from_the_strip(rig):
    rig.keyboard()
    rig.tap(*"th", "slot3")
    assert rig.touch.box == "then "


def test_leaving_the_keyboard_forgets_the_word(rig):
    rig.keyboard()
    rig.tap(*"te")
    rig.show(0.7, pose=c.Pose.SHAKA)
    assert rig.pilot.reflex.mode is c.Mode.POINT and rig.said(c.Words)[-1] == c.Words()


def test_a_second_hand_is_only_wanted_at_the_keyboard(rig):
    assert not rig.pilot.typing()
    rig.wake()
    assert not rig.pilot.typing()
    rig.show(0.7, pose=c.Pose.SHAKA)
    assert rig.pilot.typing()


def test_the_glide_stops_before_a_click_and_on_a_kill(cfg):
    class Glide:
        def __init__(self):
            self.log = []

        def to(self, x, y):
            self.log.append("to")

        def stop(self):
            self.log.append("stop")

    glide = Glide()
    rig = Rig(cfg, glide=glide)
    rig.wake()
    rig.show(0.5, at=rig.reach(0.5, 0.5))
    assert set(glide.log) == {"to"} and rig.touch.at is None
    press, seen = rig.touch.press, []
    rig.touch.press = lambda *a: seen.append(glide.log[-1]) or press(*a)
    rig.join(rig.reach(0.5, 0.5))
    assert seen == ["stop"]
    rig.pilot.kill()
    assert glide.log[-1] == "stop"


def test_a_blocked_window_is_mentioned(rig):
    rig.keyboard()
    rig.touch.blocked = True
    rig.tap("a")
    assert rig.said(c.Notice) and not rig.said(c.KeyTapped)


def test_steps_switch_things_on_one_by_one(cfg):
    did = {}
    for step in (1, 2, 3):
        rig = Rig(cfg, step=step)
        rig.wake()
        rig.join(rig.reach(0.5, 0.5))
        rig.show(0.7, pose=c.Pose.SHAKA)
        rig.tap("a")
        did[step] = (bool(rig.touch.at), rig.touch.box, len(rig.said(c.Clicked)))
    assert did == {1: (True, "", 0), 2: (True, "a", 0), 3: (True, "a", 1)}


def test_thumbs_up_looks_for_a_text_box_and_the_answer_opens_the_keyboard(rig):
    rig.wake()
    rig.show(0.8, at=rig.reach(0.5, 0.5))
    rig.show(0.8, pose=c.Pose.THUMB_UP)
    assert len(rig.pilot.finder.asked) == 1 and rig.pilot.reflex.mode is c.Mode.POINT
    rig.pilot.command("show", "box")
    rig.show()
    assert rig.pilot.reflex.mode is c.Mode.TYPE


def test_voice_brings_the_keyboard_even_from_sleep(rig):
    rig.pilot.command("show", "voice")
    rig.show()
    assert rig.pilot.reflex.mode is c.Mode.TYPE and rig.touch.armed
    rig.pilot.command("hide", "voice")
    rig.show()
    assert rig.pilot.reflex.mode is c.Mode.POINT


def test_kill_switch_wins_and_a_palm_brings_it_back(rig):
    rig.wake()
    rig.pilot.command("show", "box")  # said before the kill, so void after it
    rig.pilot.kill()
    assert not rig.touch.armed and rig.pilot.finder.cancelled
    rig.join(rig.reach(0.4, 0.4))
    assert rig.touch.log == [] and rig.pilot.reflex.mode is c.Mode.ASLEEP
    rig.show(0.3, at=rig.reach(0.4, 0.4))
    rig.wake()


def test_remote_can_wake_and_sleep(rig):
    rig.pilot.command("wake")
    rig.show()
    assert rig.pilot.reflex.mode is c.Mode.POINT and rig.touch.armed
    rig.pilot.command("sleep")
    rig.show()
    assert rig.pilot.reflex.mode is c.Mode.ASLEEP and not rig.touch.armed


def test_new_resolution_restarts_reflex_asleep(rig):
    rig.wake()
    rig.halo.screen_px = (1920, 1080)
    rig.show()
    assert rig.pilot.reflex.mode is c.Mode.ASLEEP and not rig.touch.armed
    rig.wake()
    rig.show(1.0, at=rig.reach(0.5, 0.5))
    assert rig.touch.at == pytest.approx((960, 540), abs=12)


def test_a_dark_camera_is_mentioned_once(rig):
    for _ in range(60):
        rig.t += 250
        rig.pilot.see(Look(rig.t, None, math.nan))
    assert len([x for x in rig.halo.cues if isinstance(x, c.Notice)]) == 1


def test_a_crash_in_vision_lets_go_and_reports(rig):
    crashed = threading.Event()

    def looks(*_):
        yield Look(1, None, 20.0)
        raise RuntimeError("boom")

    rig.pilot._looks, rig.pilot._on_crash = looks, crashed.set
    rig.touch.armed = True
    rig.touch.held.add("left")
    rig.pilot.start()
    assert crashed.wait(2)
    rig.pilot.close()
    assert rig.touch.held == set() and not rig.touch.armed
