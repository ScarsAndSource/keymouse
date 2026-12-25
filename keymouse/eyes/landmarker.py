"""Frames in, 21 hand points out, on the vision thread."""

import contextlib
import ctypes
import math
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from ctypes import wintypes
from dataclasses import dataclass, replace

import cv2
import numpy as np

from keymouse.config import DEFAULTS, Config
from keymouse.contracts import HandFrame
from keymouse.eyes.camera import STALE_MS, Camera, now_ms
from keymouse.eyes.hands import GRACE_MS, SAME, Hands, Seen, apart

MODEL = DEFAULTS.parent / "models" / "hand_landmarker.task"
# Lower values were tried on drawn hands: sinking out of the picture, blurred, turned sideways. They
# hold on for a frame or two more, not worth the risk of following something that is no hand.
CONFIDENCE = 0.6
THREADS = 2  # per landmarker. One, the default, takes 1.6 times as long; four gain nothing more
SEARCH_MS = 60  # between looks for a second hand
HIDE = 0.25  # palm lengths: how much wider than its bones a hand gets hidden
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


class Picture:
    """A camera frame the way the model wants it: mirrored, RGB, and longer at the bottom.

    Hands leave through the bottom edge first, and without a wrist the model neither finds nor holds
    them. So the last rows, smoothed, go on below the edge: that looks enough like more forearm.
    The model squares its input anyway, so this costs it neither time nor detail.
    """

    def __init__(self, frame: np.ndarray):
        height = frame.shape[0]
        rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        edge = cv2.blur(rgb[-6:].mean(0, keepdims=True).astype(np.uint8), (15, 1))
        self.rgb = np.vstack([rgb, np.repeat(edge, height // 3, 0)])
        self.stretch = self.rgb.shape[0] / height

    def without(self, hand: HandFrame) -> "Picture":
        """The same with this hand blacked out, for finding another one."""
        height, width = self.rgb.shape[:2]
        points = (hand.image[:, :2] * (width, height / self.stretch)).astype(np.int32)
        outline = cv2.convexHull(points)
        room = max(1, int(HIDE * np.hypot(*(points[0] - points[9]))))
        out = object.__new__(Picture)
        out.rgb, out.stretch = self.rgb.copy(), self.stretch
        cv2.fillConvexPoly(out.rgb, outline, (0, 0, 0))
        cv2.polylines(out.rgb, [outline], True, (0, 0, 0), room)
        return out


class Landmarker:
    """MediaPipe's hand model in video mode, for one hand.

    It follows the hand it has, and looks for one, which takes twice as long, only without.
    """

    def __init__(self):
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
                base_options=BaseOptions(model_asset_path=str(MODEL), cpu_num_threads=THREADS),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=CONFIDENCE,
                min_hand_presence_confidence=CONFIDENCE,
                min_tracking_confidence=CONFIDENCE,
            )
        )

    def find(self, picture: Picture, t_ms: int) -> Seen | None:
        found = self._detect(picture.rgb, t_ms)
        if not found.hand_landmarks:
            return None
        image, world = _pack(found.hand_landmarks[0]), _pack(found.hand_world_landmarks[0])
        image[:, 1] *= picture.stretch
        return Seen(HandFrame(t_ms, image, world), found.handedness[0][0].category_name or "")

    def forget(self) -> None:
        """Drop the hand it follows, or it would look for it in the old place next time."""
        self._detect(np.zeros((64, 64, 3), np.uint8), self._last_ms + 1)

    def close(self) -> None:
        self._model.close()

    def _detect(self, rgb: np.ndarray, t_ms: int):
        self._last_ms = max(t_ms, self._last_ms + 1)  # MediaPipe refuses a repeat
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        return self._model.detect_for_video(image, self._last_ms)


def _pack(points) -> np.ndarray:
    return np.array([(p.x, p.y, p.z) for p in points], np.float32)


class _Tracker:
    """A landmarker, and the hand it is on."""

    def __init__(self, model: Landmarker):
        self.model = model
        self.seen: Seen | None = None  # in the last frame it looked at
        self.tried_ms = self.lost_ms = -GRACE_MS - 1
        self._stale = False
        self._search: Future | None = None

    def follow(self, picture: Picture, t_ms: int) -> None:
        found = self.model.find(picture, t_ms)
        if found is None:
            self.lost_ms = t_ms
        self.seen = found and replace(found, after=self.seen.frame)

    def search(self, picture: Picture, t_ms: int) -> None:
        self.tried_ms = t_ms
        if self._stale:
            self.model.forget()
            self._stale = False
        self.seen = self.model.find(picture, t_ms)

    def search_on(self, helper: ThreadPoolExecutor, picture: Picture, t_ms: int, near: Seen):
        def run():
            self.search(picture.without(near.frame), t_ms)

        self._search = helper.submit(run)

    def busy(self) -> bool:
        if self._search and self._search.done():
            done, self._search = self._search, None
            done.result()  # raises here what went wrong there
        return self._search is not None

    def due(self, t_ms: int) -> bool:
        """A hand that was here a moment ago is looked for in every frame."""
        return t_ms - self.lost_ms <= GRACE_MS or t_ms - self.tried_ms >= SEARCH_MS

    def drop(self) -> None:
        if self.seen:
            self.seen, self._stale = None, True


class _Eyes:
    """Two landmarkers with one hand each, side by side.

    Whoever follows a hand is waited for. Whoever looks for one while the other follows is not: it
    gets a copy of the frame with the known hand hidden, and joins in with the next frame.
    """

    def __init__(self, open_landmarker: Callable[[], Landmarker]):
        first = open_landmarker()
        try:
            self._trackers = [_Tracker(first), _Tracker(open_landmarker())]
        except BaseException:
            first.close()
            raise
        self._helper = ThreadPoolExecutor(1, "vision-2")
        self._hands = Hands()

    def look(
        self, frame: np.ndarray, t_ms: int, both: bool
    ) -> tuple[HandFrame | None, HandFrame | None]:
        picture, aspect = Picture(frame), frame.shape[1] / frame.shape[0]
        free = [t for t in self._trackers if not t.busy()]  # the one with our hand comes first
        # Pointing, a second hand matters only when ours has vanished: is this ours or not?
        if not both and not self._hands.unsure:
            for extra in free[1:]:
                extra.drop()
            del free[1:]
        on = [t for t in free if t.seen]
        if on:
            self._follow(on, picture, t_ms, aspect)
        if not any(t.seen for t in free):
            free[0].search(picture, t_ms)
        hand, other = self._hands.sort([t.seen for t in free if t.seen], t_ms, aspect)
        if hand:
            self._trackers.sort(key=lambda t: t.seen is None or t.seen.frame is not hand)
        self._look_for_another(free, picture, t_ms)  # last: it changes what a tracker has seen
        return hand, other

    def _follow(self, on: list[_Tracker], picture: Picture, t_ms: int, aspect: float) -> None:
        before = [t.seen for t in on]
        job = self._helper.submit(on[1].follow, picture, t_ms) if len(on) > 1 else None
        on[0].follow(picture, t_ms)
        if job is None:
            return
        job.result()
        if all(t.seen for t in on) and apart(on[0].seen, on[1].seen, aspect) < SAME:
            # Both on one hand: the one that jumped there lets go.
            jumps = [apart(t.seen, old, aspect) for t, old in zip(on, before, strict=True)]
            on[jumps[1] >= jumps[0]].drop()

    def _look_for_another(self, free: list[_Tracker], picture: Picture, t_ms: int) -> None:
        known, idle = ([t for t in free if bool(t.seen) is has] for has in (True, False))
        if known and idle and (self._hands.unsure or idle[0].due(t_ms)):
            idle[0].search_on(self._helper, picture, t_ms, known[0].seen)

    def close(self) -> None:
        self._helper.shutdown()
        for tracker in self._trackers:
            tracker.model.close()


@contextlib.contextmanager
def ahead():
    """Ahead of the other programs, and of the thread that draws, for as long as it lasts.

    With every core busy elsewhere, a frame took seconds instead of 12 ms. And whoever comes back
    from the model had to wait up to 5 ms for a painter to hand over the interpreter.
    """
    normal, above = 0x20, 0x8000
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    me, patience = kernel.GetCurrentProcess(), sys.getswitchinterval()
    raised = kernel.GetPriorityClass(me) == normal and kernel.SetPriorityClass(me, above)
    sys.setswitchinterval(0.0005)
    try:
        yield
    finally:
        sys.setswitchinterval(patience)
        if raised:
            kernel.SetPriorityClass(me, normal)


def watch(
    camera: Camera,
    cfg: Config,
    asleep: Callable[[], bool],
    stop: threading.Event,
    both: Callable[[], bool] = lambda: True,
    open_landmarker: Callable[[], Landmarker] = Landmarker,
) -> Iterator[Look]:
    """A Look per processed frame, with strictly rising t_ms.

    Asleep, only every idle_stride-th frame is processed and the rest yield nothing. A stalled
    camera yields empty Looks, so that whoever holds a button lets go. both() says, frame by frame,
    whether a second hand is wanted.
    """
    last_ms = -1
    skipped = 0
    with ahead(), contextlib.closing(_Eyes(open_landmarker)) as eyes:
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
