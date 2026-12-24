"""The whole line without Windows or a webcam: puppet hand in, text and clicks out."""

import math
import threading

import numpy as np
import pytest
from fakes import FakeGuard, FakeOracle, FakeSpellbook, FakeTouch

from keymouse import contracts as c
from keymouse import layout
from keymouse.app import Pilot
from keymouse.eyes.landmarker import Look
from keymouse.scribe.decoder import Scribe
from keymouse.scribe.ledger import Ledger
from keymouse.timing import Timings
from keymouse.tools import puppet
from keymouse.typist import Typist

SCREEN = (1600, 900)


class FakeHalo:
    screen_px = SCREEN

    def __init__(self):
        self.frames, self.cues = [], []
        self.push, self.cue = self.frames.append, self.cues.append


@pytest.fixture(scope="module")
def scribe():
    from keymouse import config

    return Scribe(config.load(config.Path("none")).scribe)


class Rig:
    def __init__(self, cfg, scribe):
        self.cfg, self.halo, self.touch = cfg, FakeHalo(), FakeTouch()
        self.touch.armed = False
        self.typist = Typist(
            cfg,
            touch=self.touch,
            guard=FakeGuard(),
            ledger=Ledger(),
            make_scribe=lambda: scribe,
            spellbook=FakeSpellbook(),
            cue=self.halo.cue,
        )
        self.typist._scribe = scribe
        self.typist.oracle = FakeOracle()
        self.pilot = Pilot(
            cfg,
            touch=self.touch,
            halo=self.halo,
            typist=self.typist,
            timings=Timings(),
            looks=lambda *a: iter(()),
        )
        self.t = 1000

    def show(self, seconds=0.0, frames=1, **hand):
        """Hold one hand for a while. hand=None fields: see puppet.hand."""
        for _ in range(max(frames, round(seconds * 30))):
            self.t += 33
            hf = puppet.hand(t_ms=self.t, **hand) if hand else None
            self.pilot.see(Look(self.t, hf, 20.0))
            while not self.typist._inbox.empty():
                self.typist.step(self.typist._inbox.get())

    def reach(self, u, v):
        """0..1 of the reach box -> image coordinates."""
        (x0, x1), (y0, y1) = self.cfg.reach.x, self.cfg.reach.y
        return x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    def key(self, p):
        left, top, right, bottom = layout.REACH
        return self.reach((p[0] - left) / (right - left), (p[1] - top) / (bottom - top))

    def wake(self):
        self.show(0.9, pose=c.Pose.PALM)
        assert self.pilot.reflex.mode is c.Mode.POINT and self.touch.armed

    def keyboard(self):
        self.wake()
        self.show(0.7, pose=c.Pose.SHAKA)
        assert self.pilot.reflex.mode is c.Mode.TYPE

    def sweep(self, keys):
        """Pinch on the first key, travel through the rest, let go."""
        spots = [np.array(k if isinstance(k, tuple) else layout.KEYS[k]) for k in keys]
        self.show(frames=12, at=self.key(spots[0]))
        self.show(frames=5, at=self.key(spots[0]), pinch=1.0)
        for a, b in zip(spots, spots[1:], strict=False):
            for f in np.linspace(0, 1, 8)[1:]:
                self.show(at=self.key(a + (b - a) * f), pinch=1.0)
        self.show(frames=8, at=self.key(spots[-1]), pinch=1.0)
        self.show(frames=6, at=self.key(spots[-1]))


@pytest.fixture
def rig(cfg, scribe):
    return Rig(cfg, scribe)


def test_asleep_does_nothing(rig):
    rig.show(0.5, at=rig.reach(0.5, 0.5))
    rig.show(0.5, at=rig.reach(0.5, 0.5), pinch=1.0)
    assert rig.touch.log == [] and not rig.touch.armed


def test_wake_point_and_click(rig):
    rig.wake()
    rig.show(1.0, at=rig.reach(0.25, 0.75))
    assert rig.touch.at == pytest.approx((400, 675), abs=12)
    rig.show(frames=5, at=rig.reach(0.25, 0.75), pinch=1.0)
    rig.show(frames=5, at=rig.reach(0.25, 0.75))
    (down, up) = rig.touch.log
    assert down[:2] == ("press", "left") and up[:2] == ("release", "left")
    assert down[2:] == pytest.approx((400, 675), abs=20)


def test_the_show_types_hello_and_sends_it(rig):
    rig.keyboard()
    at_rest = rig.touch.at
    rig.sweep("helo")
    assert rig.touch.box == "hello"
    resolved = [x for x in rig.halo.cues if isinstance(x, c.WordResolved)]
    assert [r.word for r in resolved] == ["hello"]
    rig.sweep("there")
    assert rig.touch.box == "hello there"
    rig.sweep([layout.SPECIALS[layout.ENTER]])
    assert rig.touch.sent == ["hello there"]
    assert rig.touch.at == at_rest, "typing must leave the mouse alone"
    assert not [x for x in rig.touch.log if x[0] == "press"]
    rig.show(0.9, pose=c.Pose.FIST)
    assert rig.pilot.reflex.mode is c.Mode.ASLEEP and not rig.touch.armed


def test_a_lost_hand_lets_go_of_a_drag_at_once(rig):
    rig.wake()
    rig.show(0.5, at=rig.reach(0.4, 0.4))
    rig.show(frames=5, at=rig.reach(0.4, 0.4), pinch=1.0)
    rig.show(frames=5, at=rig.reach(0.6, 0.6), pinch=1.0)
    assert rig.touch.held == {"left"}
    rig.show()
    assert rig.touch.held == set()


def test_kill_switch_wins_and_a_palm_brings_it_back(rig):
    rig.wake()
    rig.show(0.5, at=rig.reach(0.4, 0.4))
    rig.show(frames=5, at=rig.reach(0.4, 0.4), pinch=1.0)
    rig.pilot.kill()
    assert rig.touch.held == set() and not rig.touch.armed
    rig.show(frames=5, at=rig.reach(0.4, 0.4), pinch=1.0)
    assert rig.touch.held == set() and rig.pilot.reflex.mode is c.Mode.ASLEEP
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
