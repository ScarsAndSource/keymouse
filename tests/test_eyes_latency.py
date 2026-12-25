import math

import numpy as np
import pytest

from keymouse import config
from keymouse.contracts import HandFrame
from keymouse.eyes.landmarker import Look
from keymouse.tools import latency
from keymouse.tools.latency import draw_hand, main, measure, summarize

HAND = HandFrame(0, np.full((21, 3), 0.5, np.float32), np.zeros((21, 3), np.float32))


def run(n, step_ms=33.0, latency_ms=20.0, hand=HAND):
    return [Look(int(i * step_ms), hand, latency_ms) for i in range(n)]


def test_a_healthy_run_passes():
    report = summarize(run(300), 30)
    assert report.verdict == "PASS"
    assert report.fps == pytest.approx(30.3, abs=0.2)
    assert (report.p50_ms, report.p95_ms, report.hand_share) == (20, 20, 1)
    assert "PASS" in str(report) and "light" not in str(report)


def test_one_and_two_hands_are_counted_apart():
    looks = run(200, latency_ms=8)
    looks[120:] = [Look(k.t_ms, k.hand, 12.0, HAND) for k in looks[120:]]
    report = summarize(looks, 30)
    assert (report.one, report.two) == ((8, 8), (12, 12))
    assert "95 of 100 within 12 ms" in str(report) and "keep up" in str(report)
    assert summarize(run(200), 30).two is None
    assert "two hands: not in view" in str(summarize(run(200), 30))


def test_the_real_rate_is_printed_and_half_of_it_blames_the_light():
    report = summarize(run(200, step_ms=64), 30)
    assert report.verdict == "FAIL"
    assert "15.6 frames per second, one every 64 ms (asked for: 30)" in str(report)
    assert "under 25" in str(report) and "light" in str(report)
    assert "steady_fps" in str(summarize(run(200, step_ms=64), 30, steady=False))


def test_the_hint_begins_under_25_fps():
    assert "under 25" not in str(summarize(run(200, step_ms=39), 30))
    assert "under 25" in str(summarize(run(200, step_ms=41), 30))


def test_a_slow_computer_is_not_blamed_on_the_light():
    text = str(summarize(run(200, step_ms=60, latency_ms=65), 30))
    assert "close other programs" in text and "light" not in text


def test_slow_tail_fails():
    looks = run(300)
    looks[100:130] = [Look(k.t_ms, k.hand, 45.0) for k in looks[100:130]]
    report = summarize(looks, 30)
    assert report.p50_ms == 20
    assert report.p95_ms > 30
    assert report.verdict == "FAIL"
    assert "late" in str(report)


def test_stalls_cost_frame_rate_not_latency():
    looks = run(150) + [Look(150 * 33 + 250 * i, None, math.nan) for i in range(20)]
    looks += [Look(k.t_ms + 10_000, k.hand, k.latency_ms) for k in run(150)]
    report = summarize(looks, 30)
    assert report.fps < 21
    assert report.p95_ms == 20
    assert report.hand_share == 1


def test_latency_is_judged_on_frames_with_a_hand():
    looks = run(300)
    looks[50:140] = [Look(k.t_ms, None, 2.0) for k in looks[50:140]]
    assert summarize(looks, 30).p50_ms == 20


def test_without_a_hand_there_is_no_verdict():
    assert summarize(run(300, hand=None), 30).verdict == "NO HAND"


@pytest.mark.parametrize("looks", [[], run(5), [Look(i * 250, None, math.nan) for i in range(40)]])
def test_too_little_to_judge(looks):
    assert summarize(looks, 30) is None


def test_measure_starts_at_the_first_frame_and_ends_on_time():
    waiting = [Look(250 * i, None, math.nan) for i in range(8)]
    looks = waiting + [Look(k.t_ms + 2000, k.hand, k.latency_ms) for k in run(1000)]
    seen = measure(iter(looks), 5)
    assert seen[0].t_ms == 2000
    assert seen[-1].t_ms == pytest.approx(2000 + 5000 + latency.WARMUP_MS, abs=33)


def test_measure_gives_up_without_a_camera_and_obeys_the_window():
    never = (Look(250 * i, None, math.nan) for i in range(10**6))
    assert measure(never, 5) == []
    assert len(measure(iter(run(100)), 5, on_look=lambda look: look.t_ms < 330)) == 11


def test_drawing_survives_points_outside_the_picture():
    canvas = np.zeros((48, 64, 3), np.uint8)
    points = np.random.default_rng(0).uniform(-0.5, 1.5, (21, 3)).astype(np.float32)
    draw_hand(canvas, points)
    assert canvas.any()


def test_main_end_to_end_without_a_camera_or_a_screen(monkeypatch, capsys, tmp_path):
    closed, shown, wanted = [], [], []

    class FakeCamera:
        def __init__(self, cfg):
            assert cfg.idle_stride == 1

        def latest(self, timeout_s):
            return np.full((48, 64, 3), 40, np.uint8), 0

        def close(self):
            closed.append(True)

    def fake_watch(camera, cfg, asleep, stop, both):
        wanted.append(both())
        for look in run(300):
            camera.latest(0.25)
            yield look

    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(latency, "Camera", FakeCamera)
    monkeypatch.setattr(latency, "watch", fake_watch)
    monkeypatch.setattr(latency, "show", lambda title, canvas: shown.append(canvas) or True)
    monkeypatch.setattr(latency.cv2, "destroyAllWindows", lambda: None)

    assert main(["--seconds", "5"]) == 0
    assert "PASS" in capsys.readouterr().out
    assert not shown
    assert main(["--seconds", "2", "--window"]) == 0
    assert (shown[0][0, 0] == 0).all()  # black: no camera picture unless asked for
    assert main(["--seconds", "2", "--video"]) == 0
    assert (shown[-1][0, 0] == 40).all()
    assert wanted == [True] * 3  # as at the keyboard
    assert closed == [True] * 3
    assert list(tmp_path.iterdir()) == []
