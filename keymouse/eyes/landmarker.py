"""Frames in, 21 hand points out, on the vision thread."""

import contextlib
import math
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from keymouse.config import DEFAULTS, Config
from keymouse.contracts import HandFrame
from keymouse.eyes.camera import STALE_MS, Camera, now_ms

MODEL = DEFAULTS.parent / "models" / "hand_landmarker.task"
CONFIDENCE = 0.6
MISSES_TO_IDLE = 10  # frames without a hand; fewer and one bad frame mid-sweep would cost 200 ms
QUIET = 3  # LiteRT log level: warnings and up


@dataclass(frozen=True, slots=True)
class Look:
    """One processed frame. hand is None without a hand; latency_ms is nan without a frame."""

    t_ms: int
    hand: HandFrame | None
    latency_ms: float  # capture to points ready


class Landmarker:
    """MediaPipe's hand model in video mode, fed with raw camera frames."""

    def __init__(self):
        # Two seconds of import, wanted on the vision thread and not by everyone who needs a Look.
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.core.mediapipe_c_bindings import load_raw_library

        with contextlib.suppress(AttributeError):  # undocumented export; chatter if it goes away
            load_raw_library().litert_lm_set_min_log_level(QUIET)
        self._mp = mp
        self._model = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=CONFIDENCE,
                min_hand_presence_confidence=CONFIDENCE,
                min_tracking_confidence=CONFIDENCE,
            )
        )

    def find(self, frame: np.ndarray, t_ms: int) -> HandFrame | None:
        """t_ms must rise with every call; MediaPipe refuses a repeat."""
        rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        found = self._model.detect_for_video(image, t_ms)
        if not found.hand_landmarks:
            return None
        return HandFrame(t_ms, _pack(found.hand_landmarks[0]), _pack(found.hand_world_landmarks[0]))

    def close(self) -> None:
        self._model.close()


def _pack(points) -> np.ndarray:
    return np.array([(p.x, p.y, p.z) for p in points], np.float32)


def watch(
    camera: Camera,
    cfg: Config,
    asleep: Callable[[], bool],
    stop: threading.Event,
    open_landmarker: Callable[[], Landmarker] = Landmarker,
) -> Iterator[Look]:
    """A Look per processed frame, with strictly rising t_ms.

    Asleep, or with no hand for a while, only every idle_stride-th frame is processed and the rest
    yield nothing. A stalled camera yields empty Looks, so that whoever holds a button lets go.
    """
    landmarker = open_landmarker()
    last_ms = -1
    misses = skipped = 0
    try:
        while not stop.is_set():
            shot = camera.latest(STALE_MS / 1000)
            if shot is None:
                last_ms = max(int(now_ms()), last_ms + 1)
                yield Look(last_ms, None, math.nan)
                continue
            idle = asleep() or misses >= MISSES_TO_IDLE
            if idle and skipped + 1 < cfg.camera.idle_stride:
                skipped += 1
                continue
            skipped = 0
            frame, captured_ms = shot
            last_ms = max(captured_ms, last_ms + 1)
            hand = landmarker.find(frame, last_ms)
            misses = 0 if hand else misses + 1
            yield Look(last_ms, hand, now_ms() - captured_ms)
    finally:
        landmarker.close()
