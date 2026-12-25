import json
import math

import numpy as np
import pytest

from keymouse import config
from keymouse import contracts as c
from keymouse.eyes.landmarker import Look
from keymouse.tools import puppet
from keymouse.trace import Trace


def test_it_saves_points_and_gestures_but_not_which_key(tmp_path):
    trace = Trace(keep=3)
    hand = puppet.hand()
    hud = c.HudFrame(0, mode=c.Mode.TYPE, pose=c.Pose.POINT)
    trace.add(Look(0, hand, 9.0), hud, [])  # falls out: only the last three are kept
    trace.add(Look(33, hand, 9.0), hud, [c.KeyTap("q"), c.MoveTo(1, 2)])
    trace.add(Look(66, None, math.nan), hud, [c.Scroll(1.5)])
    trace.add(Look(99, hand, 9.0), hud, [])
    with np.load(trace.save(tmp_path)) as f:
        assert f["t_ms"].tolist() == [33, 66, 99]
        assert f["events"].tolist() == ["KeyTap", "Scroll(notches=1.5)", ""]
        assert f["mode"].tolist() == ["TYPE"] * 3
        assert (f["image"][0] == hand.image).all() and np.isnan(f["world"][1]).all()
        assert f["latency_ms"][0] == 9 and np.isnan(f["latency_ms"][1])


def test_the_second_hand_and_the_settings_are_in_it_and_nothing_personal(tmp_path):
    cfg = config.load(config.DEFAULTS)
    trace = Trace(cfg=cfg)
    trace.screen = (1600, 900)
    one, two = puppet.hand(), puppet.hand()
    hud = c.HudFrame(0, mode=c.Mode.TYPE)
    trace.add(Look(0, one, 9.0, two), hud, [])
    trace.add(Look(33, one, 9.0), hud, [])
    with np.load(trace.save(tmp_path)) as f:
        assert (f["other_image"][0] == two.image).all() and (f["other_world"][0] == two.world).all()
        assert np.isnan(f["other_image"][1]).all()
        assert f["screen"].tolist() == [1600, 900]
        settings = json.loads(str(f["settings"]))
    assert settings["tap"]["press"] == cfg.tap.press
    assert settings["reach"] == {"x": list(cfg.reach.x), "y": list(cfg.reach.y)}
    assert {"scribe", "voice", "oracle"}.isdisjoint(settings)


@pytest.mark.parametrize(
    "tap, want",
    [
        (c.KeyTap("f", (4, 1)), "KeyTap"),
        (c.KeyTap("j", (7, 1)), "KeyTap other"),
        (c.KeyTap("g", (4.6, 1)), "KeyTap"),  # neither is over it any more: the nearer one
        (c.KeyTap("h", (6.2, 1)), "KeyTap other"),
    ],
)
def test_it_says_which_hand_tapped(tmp_path, tap, want):
    trace = Trace()
    other = c.Finger(puppet.hand().image, pen=(7, 1), key="j")
    hud = c.HudFrame(0, mode=c.Mode.TYPE, pen=(4, 1), key="f", other=other)
    trace.add(Look(0, puppet.hand(), 9.0), hud, [tap])
    with np.load(trace.save(tmp_path)) as f:
        assert f["events"].tolist() == [want]


def test_nothing_seen_nothing_saved(tmp_path):
    assert Trace().save(tmp_path) is None and not list(tmp_path.iterdir())


def test_a_pointing_hand_beside_an_open_one(tmp_path):
    trace = Trace()
    other = c.Finger(puppet.hand().image, pen=None, tips=(c.Tip((3, 1), "f", 3),))
    hud = c.HudFrame(0, mode=c.Mode.TYPE, pen=(7, 1), key="j", other=other)
    taps = [c.KeyTap("j", (7, 1)), c.KeyTap("f", (3, 1), 3)]
    trace.add(Look(0, puppet.hand(), 9.0), hud, taps)
    with np.load(trace.save(tmp_path)) as f:
        assert f["events"].tolist() == ["KeyTap; KeyTap finger 3"]
