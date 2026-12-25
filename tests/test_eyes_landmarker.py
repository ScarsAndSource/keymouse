import math
import sys
import threading
from concurrent.futures import Future

import cv2
import numpy as np
import pytest

from keymouse import config
from keymouse.contracts import HandFrame
from keymouse.eyes import landmarker as landmarker_module
from keymouse.eyes.camera import now_ms
from keymouse.eyes.hands import GRACE_MS, Seen
from keymouse.eyes.landmarker import SEARCH_MS, Landmarker, Picture, watch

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

    def find(self, picture, t_ms):
        self.stamps.append(t_ms)
        return hand_at(0.5, t_ms) if self.sees(len(self.stamps)) else None

    def forget(self):
        pass

    def close(self):
        self.closed += 1


class AtOnce:
    """The helper thread, but done before submit() returns."""

    def __init__(self, *_):
        pass

    def submit(self, run, *args):
        job = Future()
        try:
            job.set_result(run(*args))
        except Exception as e:
            job.set_exception(e)
        return job

    def shutdown(self):
        pass


def hand_at(x, t_ms=0, side="Left"):
    """A hand reduced to its palm, 0.3 frame heights long, with its centre near x."""
    points = np.zeros((21, 3), np.float32)
    points[:, :2] = (x, 0.5)
    points[0, 1], points[9, 1] = 0.65, 0.35
    return Seen(HandFrame(t_ms, points, points), side)


def play(shots, landmarker, asleep=lambda: False, cfg=CFG):
    """One hand wanted. The same landmarker twice, the second never at work."""
    stop = threading.Event()
    camera = FakeCamera(shots, stop)
    return list(watch(camera, cfg, asleep, stop, lambda: False, lambda: landmarker))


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
    looks = play(frames(60), FakeLandmarker(lambda n: n >= back))  # one search a frame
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
        FakeCamera(frames(5), stop), CFG, lambda: False, stop, open_landmarker=lambda: fake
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


def test_it_is_ahead_of_other_programs_only_while_it_runs():
    kernel = landmarker_module.ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = landmarker_module.wintypes.HANDLE
    kernel.GetPriorityClass.argtypes = [landmarker_module.wintypes.HANDLE]
    state = lambda: (kernel.GetPriorityClass(kernel.GetCurrentProcess()), sys.getswitchinterval())  # noqa: E731
    before = state()
    stop = threading.Event()
    looks = watch(
        FakeCamera(frames(5), stop), CFG, lambda: False, stop, lambda: False, FakeLandmarker
    )
    next(looks)
    during = state()
    looks.close()
    assert during[1] < before[1]
    assert during[0] == (0x8000 if before[0] == 0x20 else before[0])
    assert state() == pytest.approx(before)


class Scene:
    """Hands in a room. Its landmarkers behave like the real ones: they follow what they have,
    start with the most conspicuous hand, and stay blind for a frame when that hand is gone."""

    def __init__(self, room):
        self.room = room  # per frame: {name: x}, most conspicuous first
        self.n = -1
        self.finds = []  # per call: frame, which landmarker, whether it had a hand to follow
        self.opened = 0

    def picture(self, frame):
        scene = self

        class Fake:
            hidden = None

            def __init__(self):
                self.n = scene.n

            def without(self, hand):
                copy = Fake()
                copy.hidden = hand.image[8, 0]
                return copy

        return Fake()

    def open(self):
        scene, me = self, self.opened
        self.opened += 1

        class Fake:
            on = None

            def find(self, picture, t_ms):
                scene.finds.append((scene.n, me, self.on is not None))
                now = scene.room[picture.n]
                if self.on is None:
                    free = [h for h, x in now.items() if abs(x - (picture.hidden or -1)) > 0.05]
                    self.on = free[0] if free else None
                elif self.on not in now:
                    self.on = None
                return hand_at(now[self.on], t_ms, SIDES[self.on]) if self.on else None

            def forget(self):
                self.on = None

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

        looks = watch(Counting(), CFG, lambda: False, stop, lambda: both(self.n), self.open)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(landmarker_module, "ThreadPoolExecutor", AtOnce)
            patch.setattr(landmarker_module, "Picture", self.picture)
            return [(self._name(k.hand), self._name(k.other)) for k in looks]

    def _name(self, hand):
        if hand is None:
            return None
        [name] = [h for h, x in self.room[self.n].items() if abs(x - hand.image[8, 0]) < 1e-3]
        return name


SIDES = {"a": "Left", "b": "Right"}
GRACE = GRACE_MS // 33 + 1  # frames until another hand takes over
A, B, AB, BA = {"a": 0.3}, {"b": 0.8}, {"a": 0.3, "b": 0.8}, {"b": 0.8, "a": 0.3}
always, never = lambda n: True, lambda n: False


def test_pointing_uses_one_landmarker_and_never_reports_a_second_hand():
    scene = Scene([AB] * 20)
    assert scene.play() == [("a", None)] * 20
    assert scene.finds == [(n, 0, n > 0) for n in range(20)]


def test_the_second_hand_appears_with_the_keyboard_and_nothing_is_lost_on_the_way():
    seen = Scene([A] * 3 + [BA] * 27).play(both=lambda n: n // 5 % 2 == 1)
    want = [("a", "b" if n // 5 % 2 and n % 5 else None) for n in range(30)]
    assert seen == want  # b is the more conspicuous one, and still never takes over


@pytest.mark.parametrize("comes", [10, 11, 12])
def test_a_second_hand_is_found_within_100_ms_and_then_followed_in_every_frame(comes):
    scene = Scene([A] * comes + [BA] * 20)
    seen = scene.play(always)
    first = seen.index(("a", "b"))
    assert first - comes <= 3
    assert seen == [("a", None)] * first + [("a", "b")] * (comes + 20 - first)


def test_looking_for_a_second_hand_is_not_done_in_every_frame():
    scene = Scene([A] * 60)
    scene.play(always)
    looked = [n for n, _, had in scene.finds if not had][1:]
    assert min(b - a for a, b in zip(looked, looked[1:], strict=False)) * 33 >= SEARCH_MS
    assert sum(had for *_, had in scene.finds) == 59


def test_a_search_that_takes_long_delays_nobody():
    held, stop = threading.Event(), threading.Event()
    left = [FakeLandmarker(), FakeLandmarker()]
    slow = left[1]
    find = slow.find
    slow.find = lambda *args: held.wait(5) and find(*args)
    looks = watch(
        FakeCamera(frames(9), stop), CFG, lambda: False, stop, open_landmarker=lambda: left.pop(0)
    )
    seen = [next(looks) for _ in range(8)]
    held.set()
    looks.close()
    assert all(k.hand and not k.other for k in seen) and not slow.stamps[1:]


def test_a_dropout_does_not_promote_the_other_hand():
    room = [AB] * 5 + [B] * 6 + [BA] * 5
    seen = Scene(room).play(always)
    assert (
        seen
        == [("a", None)] + [("a", "b")] * 4 + [(None, "b")] * 6 + [(None, "b")] + [("a", "b")] * 4
    )
    seen = Scene(room).play()
    assert seen == [("a", None)] * 5 + [(None, None)] * 7 + [("a", None)] * 4


def test_when_one_of_two_hands_leaves_the_other_goes_on():
    for room, gone in ((B, 0), (A, 1)):
        seen = Scene([AB] * 5 + [room] * 30).play(always)
        stays = [pair[1 - gone] for pair in seen[5 : 5 + GRACE - 1]]
        assert stays == ["ab"[1 - gone]] * (GRACE - 1)


@pytest.mark.parametrize("both", [True, False])
def test_the_other_hand_takes_over_after_the_grace_period(both):
    scene = Scene([AB] * 5 + [B] * 30)
    seen = scene.play(both=lambda n: both)
    gone = [hand for hand, _ in seen[5:]]
    assert gone == [None] * (GRACE - 1) + ["b"] * (30 - GRACE + 1)
    assert seen[-1] == ("b", None)
    if not both:
        assert [had for n, _, had in scene.finds if n > 30] == [True] * 4  # back to one


def test_two_landmarkers_on_one_hand_let_go_of_it():
    """b passes behind a, and its landmarker slips onto a."""
    left = [0.8 - 0.05 * i for i in range(10)] + [0.3] * 20
    room = [{"a": 0.3, "b": x} if x > 0.36 else {"a": 0.3, "b": 0.3} for x in left]
    stop = threading.Event()
    n = -1

    class Fake:
        def __init__(self, name):
            self.name = name

        def find(self, picture, t_ms):
            return hand_at(room[n][self.name], t_ms, SIDES[self.name])

        def forget(self):
            pass

        def close(self):
            pass

    class Counting(FakeCamera):
        def latest(self, timeout_s):
            nonlocal n
            n += 1
            return super().latest(timeout_s)

    names = iter("ab")
    camera = Counting(frames(30), stop)
    looks = [
        (look.hand.image[8, 0], look.other)
        for look in watch(
            camera, CFG, lambda: False, stop, open_landmarker=lambda: Fake(next(names))
        )
    ]
    assert [x for x, _ in looks] == pytest.approx([0.3] * 30)
    assert looks[5][1] and not any(other for _, other in looks[10:])


def test_the_picture_goes_on_below_its_edge_and_hides_a_hand():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, 100:200] = (10, 20, 30)
    picture = Picture(frame)
    assert picture.rgb.shape == (640, 640, 3) and picture.stretch == pytest.approx(4 / 3)
    assert picture.rgb[620, 640 - 150].tolist() == [30, 20, 10]  # mirrored, and RGB
    assert picture.rgb[620, 300].tolist() == [0, 0, 0]
    without = picture.without(hand_at(1 - 150 / 640).frame)
    assert not without.rgb[240, 640 - 150].any() and without.rgb[40, 640 - 150].any()
    assert picture.rgb[240, 640 - 150].any()  # the original is still whole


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


def both_of(left, right):
    both = left.copy()
    both[:, 320:] = right[:, 320:]
    return both


def test_the_real_model_keeps_two_drawn_hands_apart(capfd, monkeypatch):
    monkeypatch.setattr(landmarker_module, "ThreadPoolExecutor", AtOnce)
    left, right = draw_hand(170, 260), draw_hand(470, 260)
    both = both_of(left, right)
    # Mirrored, `left` is at x 0.73. It comes first, so it stays in charge.
    pictures = [left] * 2 + [both] * 8 + [right] * 2 + [both] * 4
    keyboard = [False] * 4 + [True] * 12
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
        assert (look.hand is not None) == (i not in (10, 11, 12)), i
        assert (look.other is not None) == (i > 4), i
        if look.hand:
            assert look.hand.image[9, 0] == pytest.approx(0.73, abs=0.04)
        if look.other:
            assert look.other.image[9, 0] == pytest.approx(0.26, abs=0.04)
    assert capfd.readouterr().err == ""


def test_the_real_model_finds_a_hand_whose_wrist_is_below_the_picture():
    model = Landmarker()
    try:
        seen = model.find(Picture(draw_hand(320, 430)), 1)  # the wrist would be at y 530
    finally:
        model.close()
    assert seen.frame.image[8, :2] == pytest.approx((1 - 276 / 640, 328 / 480), abs=0.04)
    assert seen.frame.image[0, 1] > 1
