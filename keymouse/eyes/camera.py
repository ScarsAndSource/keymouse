"""The webcam, reduced to its newest frame.

One daemon thread reads the device and overwrites one slot. Whoever asks gets the newest frame
once, or nothing: an old frame is worse than none when it moves a cursor.
"""

import logging
import threading
import time
from collections.abc import Callable

import cv2
import numpy as np

from keymouse import config

STALE_MS = 250  # a frame older than this describes a hand that has moved on
DEAD_MS = 1000  # this long without a good read and the device gets reopened
RETRY_S = (0.5, 5.0)  # first and longest pause between attempts to open the device
JOIN_S = 5.0  # a wedged driver must not keep the app from quitting

log = logging.getLogger(__name__)


class _Clock:
    """time.monotonic with the steps smoothed out.

    Before Python 3.13 it advances in 15.6 ms jumps on Windows, half a frame: useless for hand
    speed or latency. The performance counter fills in between the ticks, and staying within one
    tick of the real thing keeps the two from drifting apart in a long session.
    """

    def __init__(self):
        self._step = time.get_clock_info("monotonic").resolution * 1000
        self._offset = 0.0
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            fine = time.perf_counter_ns() / 1e6
            tick = time.monotonic_ns() / 1e6
            now = min(max(fine + self._offset, tick), tick + self._step)
            self._offset = now - fine
            return now


now_ms = _Clock()


def open_webcam(cfg: config.Camera) -> cv2.VideoCapture:
    # A missing camera is retried for as long as it takes, and OpenCV would complain every time.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    cap = cv2.VideoCapture(cfg.index, cv2.CAP_DSHOW)
    # MJPG first: uncompressed 640x480 does not reach 30 fps on many USB cameras.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.fps)
    return cap


class Camera:
    def __init__(
        self,
        cfg: config.Camera,
        open_capture: Callable[[config.Camera], cv2.VideoCapture] = open_webcam,
        retry_s: tuple[float, float] = RETRY_S,
    ):
        self._cfg = cfg
        self._open = open_capture
        self._retry_s = retry_s
        self._slot: tuple[np.ndarray, int] | None = None
        self._filled = threading.Condition()
        self._closing = threading.Event()
        self._reported = False
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def latest(self, timeout_s: float) -> tuple[np.ndarray, int] | None:
        """The newest frame nobody has seen yet and when it was captured, or None on timeout."""
        with self._filled:
            self._filled.wait_for(self._fresh, timeout_s)
            shot, self._slot = self._slot, None
            return shot

    def close(self) -> None:
        self._closing.set()
        self._thread.join(JOIN_S)
        with self._filled:
            self._slot = None

    def _fresh(self) -> bool:
        if self._slot is not None and now_ms() - self._slot[1] > STALE_MS:
            self._slot = None
        return self._slot is not None

    def _run(self) -> None:
        shortest, longest = self._retry_s
        pause = shortest
        while not self._closing.is_set():
            if self._stream():
                pause = shortest
            if self._closing.is_set():
                break
            if not self._reported:
                log.warning("camera %d is unplugged or busy, retrying", self._cfg.index)
                self._reported = True
            self._closing.wait(pause)
            pause = min(pause * 2, longest)

    def _stream(self) -> bool:
        """Read until the device dies or we close. True when it delivered at least one frame."""
        delivered = False
        cap = None
        try:
            cap = self._open(self._cfg)
            alive = now_ms()
            while not self._closing.is_set():
                ok, frame = cap.read()
                # Stamped after read(), not grab(): DirectShow does its waiting in retrieve().
                now = now_ms()
                if ok and frame is not None and frame.size:
                    with self._filled:
                        self._slot = (frame, int(now))
                        self._filled.notify_all()
                    alive = now
                    delivered = True
                    self._reported = False
                elif not cap.isOpened() or now - alive > DEAD_MS:
                    break
                else:
                    self._closing.wait(0.01)
        except Exception as e:  # a driver error must cost a retry, not the camera thread
            log.debug("camera error: %s", e)
        finally:
            if cap is not None:
                cap.release()  # on this thread: releasing during a read crashes some drivers
        return delivered
