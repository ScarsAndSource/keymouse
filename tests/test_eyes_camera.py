import threading
import time

import numpy as np
import pytest

from keymouse import config
from keymouse.eyes import camera as camera_module
from keymouse.eyes.camera import Camera, now_ms

CFG = config.load(config.DEFAULTS).camera


class FakeCapture:
    """Delivers numbered frames, one per `period`, until `dies_after` of them."""

    def __init__(self, dies_after=None, period=0.001, opened=True):
        self.dies_after, self.period, self.opened = dies_after, period, opened
        self.count = 0
        self.released_by = None

    def isOpened(self):
        return self.opened

    def read(self):
        time.sleep(self.period)
        if not self.opened or self.count == self.dies_after:
            self.opened = False
            return False, None
        self.count += 1
        return True, np.full((4, 4, 3), self.count, np.int64)

    def release(self):
        self.released_by = threading.current_thread().name


class Gate(FakeCapture):
    """Delivers a frame only when told to."""

    def __init__(self):
        super().__init__()
        self.go = threading.Semaphore(0)

    def read(self):
        if not self.go.acquire(timeout=0.01):
            return False, None
        return super().read()


@pytest.fixture
def cameras():
    made = []

    def make(*captures, retry_s=(0.001, 0.004)):
        """Each open() takes the next capture; an exception in the list is raised instead."""
        left = list(captures)

        def open_capture(cfg):
            nxt = left.pop(0) if len(left) > 1 else left[0]
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        made.append(Camera(CFG, open_capture, retry_s))
        return made[-1]

    yield make
    for cam in made:
        cam.close()


def test_frames_only_move_forward_and_never_repeat(cameras):
    cam = cameras(FakeCapture())
    seen = [cam.latest(1.0) for _ in range(50)]
    numbers = [int(frame[0, 0, 0]) for frame, _ in seen]
    stamps = [t for _, t in seen]
    assert numbers == sorted(set(numbers))
    assert stamps == sorted(stamps)


def test_a_slow_consumer_gets_the_newest_frame(cameras):
    capture = FakeCapture()
    cam = cameras(capture)
    cam.latest(1.0)
    time.sleep(0.04)
    before = capture.count
    frame, _ = cam.latest(1.0)
    assert frame[0, 0, 0] >= before


def test_one_frame_is_served_once(cameras):
    capture = Gate()
    cam = cameras(capture)
    capture.go.release()
    assert cam.latest(1.0) is not None
    assert cam.latest(0.02) is None


def test_every_frame_wakes_a_waiting_consumer(cameras):
    """Ping-pong: a lost wakeup would cost the whole timeout."""
    capture = Gate()
    cam = cameras(capture)
    for n in range(1, 101):
        capture.go.release()
        frame, _ = cam.latest(5.0)
        assert frame[0, 0, 0] == n


def test_frame_and_timestamp_belong_together(cameras):
    class Stamped(FakeCapture):
        def read(self):
            time.sleep(0.0005)
            return True, np.full((2, 2), now_ms())

    cam = cameras(Stamped())
    for _ in range(200):
        frame, t_ms = cam.latest(1.0)
        assert -1 <= t_ms - frame[0, 0] < 60


def test_an_old_frame_is_dropped(cameras, monkeypatch):
    capture = Gate()
    cam = cameras(capture)
    capture.go.release()
    while cam._slot is None:
        time.sleep(0.001)
    monkeypatch.setattr(camera_module, "STALE_MS", -1)
    assert cam.latest(0.01) is None


def test_reopens_after_unplugging(cameras):
    first, second = FakeCapture(dies_after=3), FakeCapture()
    cam = cameras(first, second)
    deadline = time.monotonic() + 5
    while second.count == 0 and time.monotonic() < deadline:
        cam.latest(0.05)
    assert cam.latest(1.0) is not None
    assert first.released_by == "camera"


def test_survives_a_busy_camera_and_a_driver_error(cameras):
    busy = FakeCapture(opened=False)
    cam = cameras(busy, RuntimeError("driver"), FakeCapture())
    assert cam.latest(5.0) is not None
    assert busy.released_by == "camera"


def test_a_single_bad_read_does_not_reopen(cameras):
    class Hiccup(FakeCapture):
        def read(self):
            ok, frame = super().read()
            return (False, None) if self.count == 2 else (ok, frame)

    capture = Hiccup()
    cam = cameras(capture, AssertionError("reopened"))
    while capture.count < 10:
        assert cam.latest(1.0) is not None
    assert capture.released_by is None


def test_a_device_that_goes_silent_is_reopened(cameras, monkeypatch):
    monkeypatch.setattr(camera_module, "DEAD_MS", 20)

    class Silent(FakeCapture):
        def read(self):
            time.sleep(0.001)
            return False, None

    silent = Silent()
    cam = cameras(silent, FakeCapture())
    assert cam.latest(5.0) is not None
    assert silent.released_by == "camera"


def test_timeout_returns_none(cameras):
    assert cameras(Gate()).latest(0.01) is None


def test_close_joins_releases_and_serves_nothing_more(cameras):
    capture = FakeCapture()
    cam = cameras(capture)
    cam.latest(1.0)
    cam.close()
    assert capture.released_by == "camera"
    assert not cam._thread.is_alive()
    assert cam.latest(0.01) is None
    cam.close()


def test_close_does_not_wait_for_the_backoff(cameras):
    cam = cameras(FakeCapture(opened=False), retry_s=(30.0, 30.0))
    time.sleep(0.02)
    began = time.perf_counter()
    cam.close()
    assert time.perf_counter() - began < 1.0


def test_clock_is_monotonic_time_without_the_steps():
    fine, coarse = [], []
    end = time.perf_counter() + 0.05
    while time.perf_counter() < end:
        coarse.append(time.monotonic_ns() / 1e6)
        fine.append(now_ms())
    step = time.get_clock_info("monotonic").resolution * 1000
    assert all(a <= b for a, b in zip(fine, fine[1:], strict=False))
    assert all(-0.01 <= f - c <= step + 2 for f, c in zip(fine, coarse, strict=True))
    assert max(np.diff(fine)) < 10 or step < 1
