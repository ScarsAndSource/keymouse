import math
import tomllib

import numpy as np
import pytest

from keymouse import config
from keymouse.contracts import HandFrame
from keymouse.eyes.landmarker import Look
from keymouse.tools import calibrate
from keymouse.tools.calibrate import STEPS, Session, draw, fit_pinch, fit_reach, save


def pinching(closed=0.1, opened=0.7, times=6, noise=0.0, seed=0):
    """Ratios of someone pinching about once a second at 30 fps."""
    wave = (1 + np.cos(np.linspace(0, 2 * math.pi * times, 30 * times))) / 2
    wave = np.clip(1.6 * wave - 0.3, 0, 1)  # dwell a little at both ends
    clean = closed + (opened - closed) * wave
    return clean + np.random.default_rng(seed).normal(0, noise, len(clean))


def loop(x=(0.25, 0.75), y=(0.2, 0.6), n=300):
    a = np.linspace(0, 4 * math.pi, n)
    centre, radius = (x[0] + x[1]) / 2, (x[1] - x[0]) / 2
    middle, height = (y[0] + y[1]) / 2, (y[1] - y[0]) / 2
    return np.c_[centre + radius * np.cos(a), middle + height * np.sin(a)]


# -- pinch ------------------------------------------------------------------


def test_a_typical_hand_lands_on_the_shipped_thresholds():
    assert fit_pinch(np.full(90, 0.7), pinching()) == pytest.approx((0.25, 0.40), abs=0.01)


@pytest.mark.parametrize("seed", range(10))
def test_noise_and_glitches_barely_move_the_thresholds(seed):
    rng = np.random.default_rng(seed)
    opened = rng.normal(0.75, 0.04, 90)
    pinches = pinching(noise=0.03, seed=seed)
    pinches[rng.integers(0, len(pinches), 5)] = rng.uniform(0, 3, 5)
    opened[:2] = math.nan, math.inf
    close, release = fit_pinch(opened, pinches)
    assert 0.17 < close < 0.32
    assert 0.33 < release < 0.50


def test_every_pinch_registers_and_every_opening_releases():
    lazy = np.concatenate([pinching(0.05, 0.9, 3), pinching(0.25, 0.6, 3)])
    close, release = fit_pinch(np.full(90, 0.9), lazy)
    assert close > 0.25
    assert release < 0.6


@pytest.mark.parametrize(
    ("opened", "pinches"),
    [
        ([], []),
        (np.full(90, 0.7), pinching()[:20]),
        (np.full(10, 0.7), pinching()),
        (np.full(90, 0.7), pinching(times=2)),  # too few pinches
        (np.full(90, 0.7), np.full(270, 0.7)),  # never pinched
        (np.full(90, 0.7), np.random.default_rng(1).normal(0.7, 0.04, 270)),
        (np.full(90, 0.25), pinching(0.1, 0.25)),  # open and closed look alike
        (np.full(90, math.nan), pinching()),
    ],
    ids=["nothing", "short", "short open", "two", "none", "noise", "alike", "nan"],
)
def test_unconvincing_pinches_are_refused(opened, pinches):
    assert fit_pinch(opened, pinches) is None


# -- reach ------------------------------------------------------------------


def test_reach_is_the_traced_area():
    x, y = fit_reach(loop())
    assert x == pytest.approx((0.25, 0.75), abs=0.01)
    assert y == pytest.approx((0.2, 0.6), abs=0.01)


def test_reach_ignores_tracking_glitches():
    points = loop()
    points[::40] = (0.99, 0.01)
    points[5] = math.nan
    x, y = fit_reach(points)
    assert x == pytest.approx((0.25, 0.75), abs=0.02)
    assert y == pytest.approx((0.2, 0.6), abs=0.02)


@pytest.mark.parametrize(
    "points",
    [loop((0.45, 0.6), (0.4, 0.55)), loop((0.8, 1.0), (0.85, 1.0)), loop((-0.1, 0.1), (0, 0.12))],
    ids=["centre", "bottom right", "top left"],
)
def test_a_small_reach_grows_to_a_usable_box_inside_the_frame(points):
    for (low, high), span in zip(fit_reach(points), calibrate.MIN_SPAN, strict=True):
        assert high - low == pytest.approx(span, abs=0.002)
        assert low >= 0.05 and high <= 0.95


def test_reach_stays_off_the_edges():
    assert fit_reach(loop((-0.1, 1.1), (0, 1))) == ((0.05, 0.95), (0.05, 0.95))


@pytest.mark.parametrize(
    "points", [[], loop(n=10), loop((0.5, 0.52)), loop(y=(0.5, 0.51)), np.full((99, 2), math.nan)]
)
def test_an_unconvincing_trace_is_refused(points):
    assert fit_reach(points) is None


# -- file -------------------------------------------------------------------

CHANGES = {"pinch": {"close": 0.2, "release": 0.35}, "reach": {"x": [0.1, 0.9], "y": [0.2, 0.6]}}


def test_save_creates_the_file(tmp_path):
    path = tmp_path / "home" / "config.toml"
    save(path, CHANGES)
    cfg = config.load(path)
    assert (cfg.pinch.close, cfg.pinch.release, cfg.reach.x) == (0.2, 0.35, (0.1, 0.9))
    assert tomllib.loads(path.read_text("utf-8")) == CHANGES
    assert [p.name for p in path.parent.iterdir()] == ["config.toml"]


def test_save_keeps_everything_else(tmp_path):
    path = tmp_path / "config.toml"
    original = """# mine
[pinch]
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
    assert after.pop("pinch") == {"close": 0.2, "release": 0.35, "frames": 3}
    assert after.pop("reach") == CHANGES["reach"]
    del before["pinch"]
    assert after == before
    assert path.with_name("config.toml.bak").read_text("utf-8") == original


@pytest.mark.parametrize(
    ("original", "changes"),
    [("[pinch]\nclose = 0.3\n", {"pinch": {"close": 0.9}}), ("[nonsense]\na = 1\n", CHANGES)],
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


def hand(ratio, at=(0.5, 0.5)):
    image = np.full((21, 3), 0.5, np.float32)
    image[4, :2] = at[0] - 0.02, at[1]
    image[8, :2] = at[0] + 0.02, at[1]
    world = np.zeros((21, 3), np.float32)
    world[9] = 0, -0.1, 0
    world[8] = 0, -0.1, 0
    world[4] = 0.1 * ratio, -0.1, 0
    return HandFrame(0, image, world)


def perform(ratio, at):
    """A whole session at 30 fps; ratio and at are functions of the time in ms."""
    t = 0
    while t < 120_000:
        yield Look(t, hand(ratio(t), at(t)), 15.0)
        t += 33


def good_ratio(t):
    in_pinch_step = 5000 < t < 16_000
    return 0.7 if not in_pinch_step or t % 1000 < 600 else 0.1


def good_loop(t):
    return 0.5 + 0.25 * math.cos(t / 900), 0.45 + 0.2 * math.sin(t / 900)


def test_a_session_measures_both(monkeypatch):
    session = Session()
    canvas = np.zeros((480, 640, 3), np.uint8)
    for look in perform(good_ratio, good_loop):
        session.feed(look)
        draw(canvas, session, look)
        assert 0 <= session.progress <= 1.05
        if session.done:
            break
    assert look.t_ms <= 32_000  # the promised half minute
    assert not session.gave_up
    changes, lines = session.result(config.load(config.DEFAULTS))
    assert changes["pinch"]["close"] == pytest.approx(0.25, abs=0.02)
    assert changes["pinch"]["release"] == pytest.approx(0.40, abs=0.02)
    assert changes["reach"]["x"] == pytest.approx([0.25, 0.75], abs=0.02)
    assert changes["reach"]["y"] == pytest.approx([0.25, 0.65], abs=0.02)
    assert len(lines) == 2


def test_a_lazy_session_keeps_the_defaults_and_says_so():
    session = Session()
    for look in perform(lambda t: 0.7, lambda t: (0.5, 0.5)):
        session.feed(look)
    changes, lines = session.result(config.load(config.DEFAULTS))
    assert changes == {}
    assert all("kept" in line for line in lines)


def test_time_stands_still_without_a_hand_and_then_gives_up():
    session = Session()
    session.feed(Look(0, hand(0.7), 15.0))
    for t in range(250, 15_000, 250):
        session.feed(Look(t, None, math.nan))
    assert session.step is STEPS[0] and session.spent_ms == 0 and not session.done
    session.feed(Look(15_000, hand(0.7), 15.0))
    for t in range(15_250, 40_000, 250):
        session.feed(Look(t, None, math.nan))
    assert session.gave_up and session.done


@pytest.mark.parametrize(
    ("ratio", "stays_open", "code", "sections"),
    [
        (good_ratio, True, 0, {"pinch", "reach"}),
        (lambda t: 0.7, True, 0, {"reach"}),
        (good_ratio, False, 1, None),
    ],
    ids=["both", "reach only", "window closed"],
)
def test_main_end_to_end(monkeypatch, tmp_path, capsys, ratio, stays_open, code, sections):
    class FakeCamera:
        def __init__(self, cfg):
            pass

        def close(self):
            pass

    def fake_watch(camera, cfg, asleep, stop):
        yield from perform(ratio, good_loop)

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
        assert ("pinch: kept" in out) == ("pinch" not in sections)
