import math
import threading

import cv2
import numpy as np
import pytest

from keymouse import config
from keymouse.contracts import HandFrame
from keymouse.eyes.camera import now_ms
from keymouse.eyes.landmarker import MISSES_TO_IDLE, Landmarker, watch

CFG = config.load(config.DEFAULTS)
STRIDE = CFG.camera.idle_stride
FRAME = np.zeros((8, 8, 3), np.uint8)


class FakeCamera:
    """Plays a list: a timestamp is a frame, None is a stall. Then it sets stop."""

    def __init__(self, shots, stop):
        self.shots, self.stop = list(shots), stop

    def latest(self, timeout_s):
        t_ms = self.shots.pop(0)
        if not self.shots:
            self.stop.set()
        return None if t_ms is None else (FRAME, t_ms)


class FakeLandmarker:
    def __init__(self, sees=lambda n: True):
        self.sees = sees
        self.stamps = []
        self.closed = 0

    def find(self, frame, t_ms):
        self.stamps.append(t_ms)
        points = np.zeros((21, 3), np.float32)
        return HandFrame(t_ms, points, points) if self.sees(len(self.stamps)) else None

    def close(self):
        self.closed += 1


def play(shots, landmarker, asleep=lambda: False, cfg=CFG):
    stop = threading.Event()
    return list(watch(FakeCamera(shots, stop), cfg, asleep, stop, lambda: landmarker))


def frames(n, start=1000):
    return [start + 33 * i for i in range(n)]


def test_awake_with_a_hand_every_frame_counts():
    fake = FakeLandmarker()
    looks = play(frames(20), fake)
    assert [k.t_ms for k in looks] == frames(20)
    assert all(k.hand.t_ms == k.t_ms for k in looks)
    assert fake.closed == 1


def test_asleep_looks_at_every_third_frame_even_with_a_hand():
    assert len(play(frames(30), FakeLandmarker(), asleep=lambda: True)) == 30 // STRIDE


def test_waking_up_restores_the_full_rate_at_once():
    left = [True] * 9
    looks = play(frames(29), FakeLandmarker(), asleep=lambda: bool(left and left.pop()))
    assert len(looks) == 9 // STRIDE + 20


def test_a_short_dropout_keeps_the_full_rate():
    looks = play(frames(40), FakeLandmarker(sees=lambda n: n % MISSES_TO_IDLE == 0))
    assert len(looks) == 40


def test_no_hand_for_a_while_idles_and_a_hand_ends_it():
    back = MISSES_TO_IDLE + 2  # the second look taken while idling finds the hand again
    looks = play(frames(MISSES_TO_IDLE + 2 * STRIDE + 5), FakeLandmarker(lambda n: n >= back))
    assert len(looks) == MISSES_TO_IDLE + 2 + 5


def test_a_stall_yields_empty_looks():
    now = int(now_ms())
    looks = play([now - 40, None, None, None], FakeLandmarker())
    assert looks[0].hand
    assert [k.hand for k in looks[1:]] == [None] * 3
    assert all(math.isnan(k.latency_ms) for k in looks[1:])
    assert looks[1].t_ms >= now


@pytest.mark.parametrize("asleep", [True, False])
def test_timestamps_strictly_rise_whatever_the_camera_says(asleep):
    late = int(now_ms())
    shots = [5, 5, 5, 4, 100, 99, 99, None, late - 10, late - 10, None, late, 3] * 3
    fake = FakeLandmarker()
    looks = play(shots, fake, asleep=lambda: asleep)
    for stamps in ([k.t_ms for k in looks], fake.stamps):
        assert all(a < b for a, b in zip(stamps, stamps[1:], strict=False))


def test_latency_counts_from_capture():
    [look] = play([int(now_ms()) - 50], FakeLandmarker())
    assert 49 <= look.latency_ms < 150


def test_landmarker_is_closed_on_early_exit_and_on_errors():
    fake = FakeLandmarker()
    stop = threading.Event()
    looks = watch(FakeCamera(frames(5), stop), CFG, lambda: False, stop, lambda: fake)
    next(looks)
    looks.close()
    assert fake.closed == 1

    def explode(n):
        raise RuntimeError("graph error")

    broken = FakeLandmarker(explode)
    with pytest.raises(RuntimeError):
        play(frames(3), broken)
    assert broken.closed == 1


def draw_hand(cx, cy):
    """A cartoon hand, good enough for the real model. Finger tips are easy to work out."""
    fingers = {
        23: [
            [(-30, 0), (-38, -45), (-42, -75), (-44, -102)],
            [(-5, -6), (-6, -58), (-7, -90), (-8, -120)],
            [(18, -2), (24, -50), (28, -80), (30, -106)],
        ],
        19: [[(38, 10), (52, -28), (60, -50), (66, -72)]],
        26: [[(-30, 70), (-62, 40), (-85, 15), (-105, -8)]],
        58: [[(4, 90), (6, 260)]],
    }
    palm = np.array([(-36, -2), (42, 4), (48, 40), (30, 100), (-22, 100), (-42, 60)], np.int32)
    canvas = np.full((480, 640, 3), (70, 75, 80), np.uint8)
    for colour, outline in (((95, 120, 170), 6), ((135, 165, 215), 0)):
        for width, lines in fingers.items():
            for line in lines:
                points = np.array(line, np.int32) + (cx, cy)
                cv2.polylines(canvas, [points], False, colour, width + outline, cv2.LINE_AA)
        cv2.fillPoly(canvas, [palm + (cx, cy)], colour, cv2.LINE_AA)
        cv2.polylines(canvas, [palm + (cx, cy)], True, colour, 14 + outline, cv2.LINE_AA)
    return cv2.GaussianBlur(canvas, (5, 5), 0)


def test_the_real_model_follows_a_drawn_hand_mirrored_and_quietly(capfd):
    centres = [(200 + 8 * i, 260 - 3 * i) for i in range(8)]
    pictures = [np.full((480, 640, 3), 90, np.uint8)] + [draw_hand(*c) for c in centres]
    stamps = [10, 10, 9, 43, 76, 109, 142, 175, 208]

    class Film(FakeCamera):
        def latest(self, timeout_s):
            _, t_ms = super().latest(timeout_s)
            return pictures.pop(0), t_ms

    stop = threading.Event()
    empty, *looks = watch(Film(stamps, stop), CFG, lambda: False, stop, Landmarker)
    assert empty.hand is None
    assert [k.t_ms for k in (empty, *looks)] == [10, 11, 12, 43, 76, 109, 142, 175, 208]
    for look, (cx, cy) in zip(looks, centres, strict=True):
        assert look.hand.image.shape == look.hand.world.shape == (21, 3)
        assert look.hand.image.dtype == look.hand.world.dtype == np.float32
        index_tip = (1 - (cx - 44) / 640, (cy - 102) / 480)  # x mirrored
        thumb_tip = (1 - (cx - 105) / 640, (cy - 8) / 480)
        assert look.hand.image[8, :2] == pytest.approx(index_tip, abs=0.04)
        assert look.hand.image[4, :2] == pytest.approx(thumb_tip, abs=0.04)
        # Metres, and mirrored like the picture: the thumb is to the right of the little finger.
        assert 0.05 < np.linalg.norm(look.hand.world[0] - look.hand.world[9]) < 0.15
        assert look.hand.world[4, 0] > look.hand.world[20, 0]
    assert capfd.readouterr().err == ""
