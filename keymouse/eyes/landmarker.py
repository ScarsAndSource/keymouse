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
from keymouse.eyes.hands import Hands, Seen

MODEL = DEFAULTS.parent / "models" / "hand_landmarker.task"
# Lower values were tried on drawn hands: sinking out of the picture, blurred, turned sideways. They
# hold on for a frame or two more, not worth the risk of following something that is no hand.
CONFIDENCE = 0.6
RETRY_MS = 200  # between attempts to move a hand to the other landmarker
QUIET = 3  # LiteRT log level: warnings and up


@dataclass(frozen=True, slots=True)
class Look:
    """One processed frame. hand is None without a hand; latency_ms is nan without a frame.

    hand can be None while other is there: the hand in charge has only just gone, see hands.py.
    """

    t_ms: int
    hand: HandFrame | None
    latency_ms: float  # capture to points ready
    other: HandFrame | None = None  # a second hand; `hand` stays the same hand while it is seen


class Landmarker:
    """MediaPipe's hand model in video mode, fed with raw camera frames.

    It follows the hands it has and looks for new ones only while it has fewer than `hands`. That
    search doubles the time per frame, so one hand is best followed by a landmarker for one.
    """

    def __init__(self, hands: int = 1):
        # Two seconds of import, wanted on the vision thread and not by everyone who needs a Look.
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.core.mediapipe_c_bindings import load_raw_library

        with contextlib.suppress(AttributeError):  # undocumented export; chatter if it goes away
            load_raw_library().litert_lm_set_min_log_level(QUIET)
        self._mp = mp
        self._last_ms = -1
        self._model = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=hands,
                min_hand_detection_confidence=CONFIDENCE,
                min_hand_presence_confidence=CONFIDENCE,
                min_tracking_confidence=CONFIDENCE,
            )
        )

    def find(
        self, frame: np.ndarray, t_ms: int, within: tuple[float, ...] | None = None
    ) -> list[Seen]:
        """The hands in this frame. within: left, top, right, bottom of the only part to look at."""
        rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        if within:
            rgb = _only(rgb, within)
        found = self._detect(rgb, t_ms)
        return [
            Seen(HandFrame(t_ms, _pack(image), _pack(world)), side[0].category_name or "")
            for image, world, side in zip(
                found.hand_landmarks, found.hand_world_landmarks, found.handedness, strict=True
            )
        ]

    def forget(self) -> None:
        """Drop the hands it follows, or it would look for them in the old place next time."""
        self._detect(np.zeros((64, 64, 3), np.uint8), self._last_ms + 1)

    def close(self) -> None:
        self._model.close()

    def _detect(self, rgb: np.ndarray, t_ms: int):
        self._last_ms = max(t_ms, self._last_ms + 1)  # MediaPipe refuses a repeat
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        return self._model.detect_for_video(image, self._last_ms)


def _pack(points) -> np.ndarray:
    return np.array([(p.x, p.y, p.z) for p in points], np.float32)


def _only(rgb: np.ndarray, box: tuple[float, ...]) -> np.ndarray:
    """The picture with everything outside the box blacked out."""
    height, width = rgb.shape[:2]
    left, right = (int(np.clip(x, 0, 1) * width) for x in box[::2])
    top, bottom = (int(np.clip(y, 0, 1) * height) for y in box[1::2])
    out = np.zeros_like(rgb)
    out[top:bottom, left:right] = rgb[top:bottom, left:right]
    return out


class _Eyes:
    """Two landmarkers, one at work: `solo` follows one hand fast, `pair` finds a second one."""

    def __init__(self, open_landmarker: Callable[[int], Landmarker]):
        self._solo = self._using = open_landmarker(1)
        try:
            self._pair = open_landmarker(2)
        except BaseException:
            self._solo.close()
            raise
        self._hands = Hands()
        self._retry_ms = 0
        self._leaving: Landmarker | None = None

    def look(
        self, frame: np.ndarray, t_ms: int, both: bool
    ) -> tuple[HandFrame | None, HandFrame | None]:
        aspect, hands = frame.shape[1] / frame.shape[0], self._hands
        # Pointing, a second hand matters only when ours has vanished: is this ours or not?
        wanted = self._pair if both or hands.unsure else self._solo
        found = None
        if wanted is not self._using and t_ms >= self._retry_ms:
            # solo must not pick the wrong one of two hands.
            ours = hands.tracking and wanted is self._solo
            within = hands.around(aspect) if ours else None
            found = wanted.find(frame, t_ms, within)
            if hands.tracking and not hands.holds(found, t_ms, aspect):
                # Following a hand works where finding it does not, such as half out of the picture.
                self._retry_ms = t_ms + RETRY_MS
                self._leaving, found = wanted, None
            else:
                self._leaving, self._using = self._using, wanted
        if found is None:
            found = self._using.find(frame, t_ms)
        return hands.sort(found, t_ms, aspect)

    def tidy(self) -> None:
        """What can wait until the frame is dealt with."""
        if self._leaving:
            self._leaving.forget()
            self._leaving = None

    def close(self) -> None:
        self._solo.close()
        self._pair.close()


def watch(
    camera: Camera,
    cfg: Config,
    asleep: Callable[[], bool],
    stop: threading.Event,
    both: Callable[[], bool] = lambda: True,
    open_landmarker: Callable[[int], Landmarker] = Landmarker,
) -> Iterator[Look]:
    """A Look per processed frame, with strictly rising t_ms.

    Asleep, only every idle_stride-th frame is processed and the rest yield nothing. A stalled
    camera yields empty Looks, so that whoever holds a button lets go. both() says, frame by frame,
    whether a second hand is wanted; looking for one takes about 10 ms more.
    """
    eyes = _Eyes(open_landmarker)
    last_ms = -1
    skipped = 0
    try:
        while not stop.is_set():
            shot = camera.latest(STALE_MS / 1000)
            if shot is None:
                last_ms = max(int(now_ms()), last_ms + 1)
                yield Look(last_ms, None, math.nan)
                continue
            if asleep() and skipped + 1 < cfg.camera.idle_stride:
                skipped += 1
                continue
            skipped = 0
            frame, captured_ms = shot
            last_ms = max(captured_ms, last_ms + 1)
            two = both()
            hand, other = eyes.look(frame, last_ms, two)
            yield Look(last_ms, hand, now_ms() - captured_ms, other if two else None)
            eyes.tidy()
    finally:
        eyes.close()
