"""Gate 1: how fast do your camera and this machine really turn a hand into 21 points?

    python -m keymouse.tools.latency [--seconds 20] [--window] [--video]

Run it with everything else you normally have open. Hold one hand in view, and the second one as
well for the last half: that is what typing asks of this computer. Nothing is ever saved.
"""

import argparse
import dataclasses
import math
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from keymouse import config
from keymouse.eyes.camera import Camera
from keymouse.eyes.landmarker import Look, watch

GATE_FPS = 28.0
GATE_P95_MS = 30.0
LOW_FPS = 25.0  # below this a quick tap falls between two frames
MIN_HAND_SHARE = 0.5  # fewer frames with a hand than this and the run proves nothing
MIN_FRAMES = 10  # fewer than this say nothing about their latency
WARMUP_MS = 1000  # exposure settles, models load their caches
NO_CAMERA_MS = 10_000

# BGR, as OpenCV wants it.
FROST = (255, 246, 234)
AURUM = (71, 179, 255)
DIM = (120, 105, 95)

BONES = [
    *[(0, 1), (1, 2), (2, 3), (3, 4)],
    *[(0, 5), (5, 6), (6, 7), (7, 8)],
    *[(5, 9), (9, 10), (10, 11), (11, 12)],
    *[(9, 13), (13, 14), (14, 15), (15, 16)],
    *[(13, 17), (0, 17), (17, 18), (18, 19), (19, 20)],
]


@dataclass(frozen=True, slots=True)
class Report:
    fps: float
    p50_ms: float
    p95_ms: float
    hand_share: float
    nominal_fps: int
    steady: bool = True  # [camera] steady_fps
    one: tuple[float, float] | None = None  # p50 and p95 with one hand in view
    two: tuple[float, float] | None = None  # and with two; None: too few such frames

    @property
    def verdict(self) -> str:
        if self.hand_share < MIN_HAND_SHARE:
            return "NO HAND"
        return "PASS" if self.fps >= GATE_FPS and self.p95_ms < GATE_P95_MS else "FAIL"

    @property
    def _advice(self) -> str:
        if self.p50_ms > 1000 / LOW_FPS:
            return "This computer cannot keep up: close other programs."
        if not self.steady:
            return "Set steady_fps = true under [camera], or put more light on your hand."
        return "The camera is slow, often because of dim light: put more light on your hand."

    def __str__(self) -> str:
        lines = [
            f"{self.fps:.1f} frames per second, one every {1000 / self.fps:.0f} ms "
            f"(asked for: {self.nominal_fps})",
            f"latency p50 {self.p50_ms:.0f} ms, p95 {self.p95_ms:.0f} ms, "
            f"hand in view {self.hand_share:.0%} of the time",
            _of("one hand ", self.one),
            _of("two hands", self.two),
            f"gate 1 ({GATE_FPS:.0f} fps, p95 under {GATE_P95_MS:.0f} ms): {self.verdict}",
        ]
        if self.verdict == "NO HAND":
            lines.append("Hold your hand in view for the whole run and try again.")
        elif self.verdict == "PASS":
            lines.append("Good: camera and computer keep up with your hands.")
        elif self.p95_ms >= GATE_P95_MS and self.p50_ms <= 1000 / LOW_FPS:
            lines.append("Now and then this computer is late: close what keeps it busy.")
        if self.fps < LOW_FPS:
            lines.append(f"That is under {LOW_FPS:.0f}: quick taps will be missed. {self._advice}")
        return "\n".join(lines)


def _of(who: str, ms: tuple[float, float] | None) -> str:
    if ms is None:
        return f"  {who}: not in view for long enough"
    return f"  {who}: half of the frames within {ms[0]:.0f} ms, 95 of 100 within {ms[1]:.0f} ms"


def _spread(looks: Sequence[Look]) -> tuple[float, float] | None:
    if len(looks) < MIN_FRAMES:
        return None
    p50, p95 = np.percentile([k.latency_ms for k in looks], [50, 95])
    return float(p50), float(p95)


def summarize(looks: Sequence[Look], nominal_fps: int, steady: bool = True) -> Report | None:
    """None when there are too few frames to say anything. Stalls count against the frame rate."""
    if not looks:
        return None
    looks = [k for k in looks if k.t_ms - looks[0].t_ms >= WARMUP_MS]
    frames = [k for k in looks if not math.isnan(k.latency_ms)]
    if len(frames) < MIN_FRAMES:
        return None
    with_hand = [k for k in frames if k.hand]
    p50, p95 = np.percentile([k.latency_ms for k in with_hand or frames], [50, 95])
    return Report(
        fps=(len(frames) - 1) * 1000 / (looks[-1].t_ms - looks[0].t_ms),
        p50_ms=float(p50),
        p95_ms=float(p95),
        one=_spread([k for k in with_hand if not k.other]),
        two=_spread([k for k in with_hand if k.other]),
        hand_share=len(with_hand) / len(frames),
        nominal_fps=nominal_fps,
        steady=steady,
    )


def draw_hand(canvas: np.ndarray, image: np.ndarray) -> None:
    """The 21 points and their bones, from image points (0..1)."""
    height, width = canvas.shape[:2]
    points = [(round(float(x) * width), round(float(y) * height)) for x, y in image[:, :2]]
    for a, b in BONES:
        cv2.line(canvas, points[a], points[b], DIM, 1, cv2.LINE_AA)
    for i, point in enumerate(points):
        cv2.circle(canvas, point, 4 if i in (4, 8) else 2, FROST, -1, cv2.LINE_AA)


def show(title: str, canvas: np.ndarray) -> bool:
    """False once the user pressed q or Esc, or closed the window."""
    cv2.imshow(title, canvas)
    key = cv2.waitKey(1) & 0xFF
    return key not in (ord("q"), 27) and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1


def every_frame(cfg: config.Config) -> config.Config:
    """The tools want all frames, hand or not."""
    return dataclasses.replace(cfg, camera=dataclasses.replace(cfg.camera, idle_stride=1))


class _Peek:
    """A camera that remembers the frame behind the current Look, for --video."""

    def __init__(self, camera: Camera):
        self._camera = camera
        self.frame: np.ndarray | None = None

    def latest(self, timeout_s: float) -> tuple[np.ndarray, int] | None:
        shot = self._camera.latest(timeout_s)
        self.frame = shot[0] if shot else None
        return shot


def measure(
    looks: Iterable[Look], seconds: float, on_look: Callable[[Look], bool] = lambda look: True
) -> list[Look]:
    """Collect Looks for that long after the first frame. on_look returning False ends it early."""
    out: list[Look] = []
    began = None
    for look in looks:
        began = look.t_ms if began is None else began
        if out or not math.isnan(look.latency_ms):
            out.append(look)
        elif look.t_ms - began > NO_CAMERA_MS:
            break
        if not on_look(look) or (out and look.t_ms - out[0].t_ms >= seconds * 1000 + WARMUP_MS):
            break
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m keymouse.tools.latency",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--window", action="store_true", help="draw the 21 points on black")
    parser.add_argument("--video", action="store_true", help="draw them over the camera picture")
    args = parser.parse_args(argv)
    cfg = every_frame(config.load())
    camera = Camera(cfg.camera)
    peek = _Peek(camera)

    def draw(look: Look) -> bool:
        if args.video and peek.frame is not None:
            canvas = cv2.flip(peek.frame, 1)
        else:
            canvas = np.zeros((cfg.camera.height, cfg.camera.width, 3), np.uint8)
        for hand in (look.hand, look.other):
            if hand:
                draw_hand(canvas, hand.image)
        if not math.isnan(look.latency_ms):
            text = f"{look.latency_ms:.0f} ms"
            cv2.putText(canvas, text, (16, 32), cv2.FONT_HERSHEY_DUPLEX, 0.7, AURUM, 1, cv2.LINE_AA)
        return show("KEYMOUSE latency", canvas)

    print(
        f"Measuring for {args.seconds:.0f} s. Hold one hand in view, and both for the last half.",
        flush=True,
    )
    looks = watch(peek, cfg, asleep=lambda: False, stop=threading.Event(), both=lambda: True)
    try:
        draws = args.window or args.video
        seen = measure(looks, args.seconds, draw if draws else lambda look: True)
    finally:
        looks.close()
        camera.close()
        cv2.destroyAllWindows()
    report = summarize(seen, cfg.camera.fps, cfg.camera.steady_fps)
    print(report or "Not enough frames. Is another app using the camera?")
    return 0 if report and report.verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
