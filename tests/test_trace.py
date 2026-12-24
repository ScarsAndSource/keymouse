import math

import numpy as np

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


def test_nothing_seen_nothing_saved(tmp_path):
    assert Trace().save(tmp_path) is None and not list(tmp_path.iterdir())
