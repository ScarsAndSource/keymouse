import math
import tomllib

import numpy as np
import pytest

from keymouse import config
from keymouse.contracts import Pose
from keymouse.eyes.landmarker import Look
from keymouse.tools import calibrate, puppet
from keymouse.tools.calibrate import STEPS, Session, draw, fit_join, fit_reach, fit_tap, save


def joining(closed=0.1, opened=0.7, times=6, noise=0.0, seed=0):
    """Gaps of someone joining two fingers about once a second at 30 fps."""
    wave = (1 + np.cos(np.linspace(0, 2 * math.pi * times, 30 * times))) / 2
    wave = np.clip(1.6 * wave - 0.3, 0, 1)  # dwell a little at both ends
    clean = closed + (opened - closed) * wave
    return clean + np.random.default_rng(seed).normal(0, noise, len(clean))


def loop(x=(0.25, 0.75), y=(0.1, 0.56), n=300):
    a = np.linspace(0, 4 * math.pi, n)
    centre, radius = (x[0] + x[1]) / 2, (x[1] - x[0]) / 2
    middle, height = (y[0] + y[1]) / 2, (y[1] - y[0]) / 2
    return np.c_[centre + radius * np.cos(a), middle + height * np.sin(a)]


# -- join -------------------------------------------------------------------


def test_thresholds_land_between_joined_and_apart():
    assert fit_join(np.full(90, 0.7), joining()) == pytest.approx((0.25, 0.40), abs=0.01)


@pytest.mark.parametrize("seed", range(10))
def test_noise_and_glitches_barely_move_the_thresholds(seed):
    rng = np.random.default_rng(seed)
    opened = rng.normal(0.75, 0.04, 90)
    joins = joining(noise=0.03, seed=seed)
    joins[rng.integers(0, len(joins), 5)] = rng.uniform(0, 3, 5)
    opened[:2] = math.nan, math.inf
    close, release = fit_join(opened, joins)
    assert 0.17 < close < 0.32
    assert 0.33 < release < 0.50


def test_every_join_registers_and_every_parting_releases():
    lazy = np.concatenate([joining(0.05, 0.9, 3), joining(0.25, 0.6, 3)])
    close, release = fit_join(np.full(90, 0.9), lazy)
    assert close > 0.25
    assert release < 0.6


@pytest.mark.parametrize(
    ("opened", "joins"),
    [
        ([], []),
        (np.full(90, 0.7), joining()[:20]),
        (np.full(10, 0.7), joining()),
        (np.full(90, 0.7), joining(times=2)),  # too few joins
        (np.full(90, 0.7), np.full(270, 0.7)),  # never joined
        (np.full(90, 0.7), np.random.default_rng(1).normal(0.7, 0.04, 270)),
        (np.full(90, 0.25), joining(0.15, 0.25)),  # open and closed look alike
        (np.full(90, math.nan), joining()),
    ],
    ids=["nothing", "short", "short open", "two", "none", "noise", "alike", "nan"],
)
def test_unconvincing_joins_are_refused(opened, joins):
    assert fit_join(opened, joins) is None


# -- tap --------------------------------------------------------------------


def tapping(depth=0.4, times=6, noise=0.01):
    heights = np.full(40 * times, 0.7)
    for i in range(times):
        heights[40 * i + 20 : 40 * i + 25] -= depth * np.array((0.3, 0.8, 1, 0.7, 0.2))
    return heights + np.random.default_rng(2).normal(0, noise, len(heights))


def test_press_is_a_good_part_of_your_own_taps():
    assert fit_tap(tapping(0.4)) == pytest.approx(0.18, abs=0.02)
    assert fit_tap(tapping(0.2)) < 0.11
    assert fit_tap(tapping(1.5)) == 0.3


def test_unconvincing_taps_are_refused():
    for heights in ([], tapping(times=2), tapping(0.05), np.full(200, 0.7), [math.nan] * 99):
        assert fit_tap(heights) is None


# -- reach ------------------------------------------------------------------


def test_reach_is_the_traced_area():
    x, y = fit_reach(loop())
    assert x == pytest.approx((0.25, 0.75), abs=0.01)
    assert y == pytest.approx((0.1, 0.56), abs=0.01)


def test_reach_ignores_tracking_glitches():
    points = loop()
    points[::40] = (0.99, 0.01)
    points[5] = math.nan
    x, y = fit_reach(points)
    assert x == pytest.approx((0.25, 0.75), abs=0.02)
    assert y == pytest.approx((0.1, 0.56), abs=0.02)


@pytest.mark.parametrize(
    "points",
    [loop((0.45, 0.6), (0.4, 0.55)), loop((0.8, 1.0), (0.85, 1.0)), loop((-0.1, 0.1), (0, 0.12))],
    ids=["centre", "bottom right", "top left"],
)
def test_a_small_reach_grows_to_a_usable_box_inside_the_frame(points):
    for (low, high), span in zip(fit_reach(points), calibrate.MIN_SPAN, strict=True):
        assert high - low == pytest.approx(span, abs=0.002)
        assert low >= 0.05 and high <= 0.95
    assert fit_reach(points)[1][1] <= calibrate.lowest() + 1e-3


def test_reach_stays_off_the_edges():
    x, y = fit_reach(loop((-0.1, 1.1), (0, 1)))
    assert x == (0.05, 0.95) and y == pytest.approx((0.07, 0.573), abs=1e-3)


@pytest.mark.parametrize(
    "points", [[], loop(n=10), loop((0.5, 0.52)), loop(y=(0.5, 0.51)), np.full((99, 2), math.nan)]
)
def test_an_unconvincing_trace_is_refused(points):
    assert fit_reach(points) is None


# -- file -------------------------------------------------------------------

CHANGES = {"join": {"close": 0.2, "release": 0.35}, "reach": {"x": [0.1, 0.9], "y": [0.2, 0.6]}}


def test_save_creates_the_file(tmp_path):
    path = tmp_path / "home" / "config.toml"
    save(path, CHANGES)
    cfg = config.load(path)
    assert (cfg.join.close, cfg.join.release, cfg.reach.x) == (0.2, 0.35, (0.1, 0.9))
    assert tomllib.loads(path.read_text("utf-8")) == CHANGES
    assert [p.name for p in path.parent.iterdir()] == ["config.toml"]


def test_save_keeps_everything_else(tmp_path):
    path = tmp_path / "config.toml"
    original = """# mine
[join]
close = 0.3   # old
frames = 3

[scribe]
my_words = ["naïve", "quote\\"d", "back\\\\slash", "del\\u007f", "日本"]

[oracle]
enabled = false

[spells]
"my spell" = "ctrl+shift+s"

[halo]
"""
    path.write_text(original, "utf-8")
    before = tomllib.loads(original)
    save(path, CHANGES)
    after = tomllib.loads(path.read_text("utf-8"))
    assert after.pop("join") == {"close": 0.2, "release": 0.35, "frames": 3}
    assert after.pop("reach") == CHANGES["reach"]
    del before["join"]
    assert after == before
    assert path.with_name("config.toml.bak").read_text("utf-8") == original


@pytest.mark.parametrize(
    ("original", "changes"),
    [("[join]\nclose = 0.3\n", {"join": {"close": 0.9}}), ("[nonsense]\na = 1\n", CHANGES)],
    ids=["bad result", "bad original"],
)
def test_a_config_that_would_not_load_never_replaces_the_old_one(tmp_path, original, changes):
    path = tmp_path / "config.toml"
    path.write_text(original, "utf-8")
    with pytest.raises(ValueError):
        save(path, changes)
    assert path.read_text("utf-8") == original
    assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


# -- session ----------------------------------------------------------------


def hand(t, at=(0.5, 0.5), moving=True):
    """What the hand of a patient user does at this time of the session."""
    when = t % 1000 / 1000
    if t < 15_000:  # apart, then joining
        join = float(moving and t > 5000 and when > 0.6)
        return puppet.hand(Pose.TWO, at, join=join, t_ms=t)
    tap = math.sin(math.pi * when * 4) ** 2 if moving and t < 25_000 and when < 0.25 else 0.0
    return puppet.hand(Pose.POINT, at, tap=tap, t_ms=t)


def good_loop(t):
    return 0.5 + 0.25 * math.cos(t / 900), 0.33 + 0.24 * math.sin(t / 900)


def perform(at=good_loop, moving=True):
    """A whole session at 30 fps."""
    for t in range(0, 120_000, 33):
        yield Look(t, hand(t, at(t), moving), 15.0)


def test_a_session_measures_everything():
    session = Session()
    canvas = np.zeros((480, 640, 3), np.uint8)
    for look in perform():
        session.feed(look)
        draw(canvas, session, look)
        assert 0 <= session.progress <= 1.05
        if session.done:
            break
    assert look.t_ms <= 42_000  # the promised forty seconds
    assert not session.gave_up
    changes, lines = session.result(config.load(config.DEFAULTS))
    assert changes["join"]["close"] == pytest.approx(0.28, abs=0.03)
    assert changes["join"]["release"] == pytest.approx(0.37, abs=0.03)
    assert 0.1 < changes["tap"]["press"] <= 0.3
    assert changes["reach"]["x"] == pytest.approx([0.25, 0.75], abs=0.02)
    assert changes["reach"]["y"] == pytest.approx([0.09, 0.57], abs=0.02)
    assert len(lines) == 3


def test_places_where_the_wrist_is_out_of_the_picture_do_not_count():
    session, canvas = Session(), np.zeros((480, 640, 3), np.uint8)
    for look in perform(lambda t: (0.5 + 0.25 * math.cos(t / 900), 0.55 + 0.4 * math.sin(t / 900))):
        session.feed(look)
        draw(canvas, session, look)
        if session.done:
            break
    assert session.points and max(y for _, y in session.points) < 0.75


def test_a_hand_too_near_is_told_so():
    session = Session()
    session.palms = [0.4] * 100
    assert "close to the camera" in session.result(config.load(config.DEFAULTS))[1][-1]


def test_a_lazy_session_keeps_the_defaults_and_says_so():
    session = Session()
    for look in perform(lambda t: (0.5, 0.5), moving=False):
        session.feed(look)
    changes, lines = session.result(config.load(config.DEFAULTS))
    assert changes == {}
    assert all("kept" in line for line in lines)


def test_time_stands_still_without_a_hand_and_then_gives_up():
    session = Session()
    session.feed(Look(0, hand(0), 15.0))
    for t in range(250, 15_000, 250):
        session.feed(Look(t, None, math.nan))
    assert session.step is STEPS[0] and session.spent_ms == 0 and not session.done
    session.feed(Look(15_000, hand(0), 15.0))
    for t in range(15_250, 40_000, 250):
        session.feed(Look(t, None, math.nan))
    assert session.gave_up and session.done


@pytest.mark.parametrize(
    ("moving", "stays_open", "code", "sections"),
    [
        (True, True, 0, {"join", "tap", "reach"}),
        (False, True, 0, {"reach"}),
        (True, False, 1, None),
    ],
    ids=["all", "reach only", "window closed"],
)
def test_main_end_to_end(monkeypatch, tmp_path, capsys, moving, stays_open, code, sections):
    class FakeCamera:
        def __init__(self, cfg):
            pass

        def close(self):
            pass

    def fake_watch(camera, cfg, asleep, stop, both):
        assert not both()
        yield from perform(moving=moving)

    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(calibrate, "Camera", FakeCamera)
    monkeypatch.setattr(calibrate, "watch", fake_watch)
    monkeypatch.setattr(calibrate, "show", lambda title, canvas: stays_open)
    monkeypatch.setattr(calibrate.cv2, "destroyAllWindows", lambda: None)
    assert calibrate.main() == code
    out = capsys.readouterr().out
    path = tmp_path / "config.toml"
    if sections is None:
        assert not path.exists() and "Nothing was changed" in out
    else:
        assert set(tomllib.loads(path.read_text("utf-8"))) == sections
        assert ("join: kept" in out) == ("join" not in sections)
