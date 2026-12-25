import math
import threading

import cv2
import numpy as np
import pytest

from keymouse import config
from keymouse.contracts import HandFrame
from keymouse.eyes.camera import now_ms
from keymouse.eyes.hands import GRACE_MS, Seen
from keymouse.eyes.landmarker import RETRY_MS, watch

CFG = config.load(config.DEFAULTS)
STRIDE = CFG.camera.idle_stride
FRAME = np.zeros((6, 8, 3), np.uint8)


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

    def find(self, frame, t_ms, within=None):
        self.stamps.append(t_ms)
        return [hand_at(0.5, t_ms)] if self.sees(len(self.stamps)) else []

    def forget(self):
        pass

    def close(self):
        self.closed += 1


def hand_at(x, t_ms=0, side="Left"):
    """A hand reduced to its palm, 0.3 frame heights long, with its centre near x."""
    points = np.zeros((21, 3), np.float32)
    points[:, :2] = (x, 0.5)
    points[0, 1], points[9, 1] = 0.65, 0.35
    return Seen(HandFrame(t_ms, points, points), side)


def play(shots, landmarker, asleep=lambda: False, cfg=CFG):
    """The same landmarker in both roles."""
    stop = threading.Event()
    return list(
        watch(FakeCamera(shots, stop), cfg, asleep, stop, open_landmarker=lambda n: landmarker)
    )


def frames(n, start=1000):
    return [start + 33 * i for i in range(n)]


def test_awake_with_a_hand_every_frame_counts():
    fake = FakeLandmarker()
    looks = play(frames(20), fake)
    assert [k.t_ms for k in looks] == frames(20)
    assert all(k.hand.t_ms == k.t_ms for k in looks)
    assert fake.closed == 2  # one for each role


def test_asleep_looks_at_every_third_frame_even_with_a_hand():
    assert len(play(frames(30), FakeLandmarker(), asleep=lambda: True)) == 30 // STRIDE


def test_waking_up_restores_the_full_rate_at_once():
    left = [True] * 9
    looks = play(frames(29), FakeLandmarker(), asleep=lambda: bool(left and left.pop()))
    assert len(looks) == 9 // STRIDE + 20


def test_awake_without_a_hand_every_frame_counts_too():
    back = 50
    looks = play(frames(60), FakeLandmarker(lambda n: n >= back))
    assert len(looks) == 60
    assert [bool(k.hand) for k in looks] == [False] * (back - 1) + [True] * (60 - back + 1)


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
    looks = watch(
        FakeCamera(frames(5), stop), CFG, lambda: False, stop, open_landmarker=lambda n: fake
    )
    next(looks)
    looks.close()
    assert fake.closed == 2

    def explode(n):
        raise RuntimeError("graph error")

    broken = FakeLandmarker(explode)
    with pytest.raises(RuntimeError):
        play(frames(3), broken)
    assert broken.closed == 2


class Scene:
    """Hands in a room. Its landmarkers behave like the real ones: they follow what they have,
    start with the most conspicuous hand, and stay blind for a frame when that hand is gone."""

    def __init__(self, room):
        self.room = room  # per frame: {name: x}, most conspicuous first
        self.hidden = ()  # hands that can be followed but not found
        self.n = -1
        self.calls = []

    def open(self, hands):
        scene = self

        class Fake:
            following: tuple = ()

            def find(self, frame, t_ms, within=None):
                scene.calls.append((scene.n, hands))
                now = scene.room[scene.n]
                left, right = within[::2] if within else (0, 1)
                kept = [h for h in self.following if h in now]
                if len(self.following) < hands:
                    kept += [
                        h
                        for h, x in now.items()
                        if h not in kept and h not in scene.hidden and left < x < right
                    ]
                self.following = tuple(kept[:hands])
                return [hand_at(now[h], t_ms, SIDES[h]) for h in self.following]

            def forget(self):
                self.following = ()

            def close(self):
                pass

        return Fake()

    def play(self, both=lambda n: False):
        """What was seen, as (hand, other) names per frame."""
        stop = threading.Event()
        camera = FakeCamera(frames(len(self.room)), stop)

        class Counting:
            def latest(_, timeout_s):
                self.n += 1
                return camera.latest(timeout_s)

        looks = watch(
            Counting(), CFG, lambda: False, stop, lambda: both(self.n), open_landmarker=self.open
        )
        return [(self._name(k.hand), self._name(k.other)) for k in looks]

    def _name(self, hand):
        if hand is None:
            return None
        [name] = [h for h, x in self.room[self.n].items() if abs(x - hand.image[8, 0]) < 1e-3]
        return name


SIDES = {"a": "Left", "b": "Right"}
GRACE = GRACE_MS // 33 + 1  # frames until another hand takes over
A, B, AB, BA = {"a": 0.3}, {"b": 0.8}, {"a": 0.3, "b": 0.8}, {"b": 0.8, "a": 0.3}


def test_pointing_uses_only_the_fast_landmarker_and_never_reports_a_second_hand():
    scene = Scene([AB] * 20)
    assert scene.play() == [("a", None)] * 20
    assert scene.calls == [(n, 1) for n in range(20)]


def test_the_second_hand_appears_with_the_keyboard_and_nothing_is_lost_on_the_way():
    scene = Scene([A] * 3 + [BA] * 27)
    seen = scene.play(both=lambda n: n // 5 % 2 == 1)
    want = [("a", "b" if n // 5 % 2 else None) for n in range(30)]
    assert seen == want  # b is the more conspicuous one, and still never takes over


def test_a_dropout_does_not_promote_the_other_hand():
    room = [AB] * 5 + [B] * 6 + [BA] * 5
    seen = Scene(room).play(both=lambda n: True)
    assert seen == [("a", "b")] * 5 + [(None, "b")] * 6 + [("a", "b")] * 5
    seen = Scene(room).play()
    assert seen == [("a", None)] * 5 + [(None, None)] * 6 + [("a", None)] * 5


@pytest.mark.parametrize("both", [True, False])
def test_the_other_hand_takes_over_after_the_grace_period(both):
    scene = Scene([AB] * 5 + [B] * 30)
    seen = scene.play(both=lambda n: both)
    gone = [hand for hand, _ in seen[5:]]
    assert gone == [None] * (GRACE - 1) + ["b"] * (30 - GRACE + 1)
    assert seen[-1] == ("b", None)
    if not both:
        assert scene.calls[-1] == (34, 1)  # back to the fast one


def test_a_hand_that_can_only_be_followed_is_not_lost_to_the_switch():
    scene = Scene([A] * 3 + [AB] * 30)

    def keyboard(n):
        if n == 1:
            scene.hidden = ("a",)  # from now on, such as with the wrist out of the picture
        return n >= 5

    assert scene.play(keyboard) == [("a", None)] * 33
    tries = [n for n, hands in scene.calls if hands == 2]
    assert tries[0] == 5 and len(tries) > 2
    assert all(b - a >= RETRY_MS // 33 for a, b in zip(tries, tries[1:], strict=False))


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
    empty, *looks = watch(Film(stamps, stop), CFG, lambda: False, stop, lambda: False)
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


def test_the_real_model_keeps_two_drawn_hands_apart(capfd):
    left, right = draw_hand(170, 260), draw_hand(470, 260)
    both = left.copy()
    both[:, 320:] = right[:, 320:]
    # Mirrored, `left` is at x 0.73. It comes first, so it stays in charge.
    pictures = [left] * 2 + [both] * 8 + [right] * 2 + [both] * 3
    keyboard = [False] * 4 + [True] * 4 + [False] * 4 + [True] * 3
    n = -1

    class Film(FakeCamera):
        def latest(self, timeout_s):
            nonlocal n
            n += 1
            _, t_ms = super().latest(timeout_s)
            return pictures[n], t_ms

    stop = threading.Event()
    camera = Film(frames(len(pictures)), stop)
    looks = list(watch(camera, CFG, lambda: False, stop, lambda: keyboard[n]))
    for i, look in enumerate(looks):
        assert (look.hand is not None) == (i not in (10, 11)), i
        assert (look.other is not None) == keyboard[i], i
        if look.hand:
            assert look.hand.image[9, 0] == pytest.approx(0.73, abs=0.04)
        if look.other:
            assert look.other.image[9, 0] == pytest.approx(0.26, abs=0.04)
    assert capfd.readouterr().err == ""
