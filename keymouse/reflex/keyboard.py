"""Typing with the index fingers of one or two hands.

Each hand gets a Writer of its own: a pen that hangs over the keyboard, a lit key, a tap detector.
Writers belong to hands and not to places in a list: a hand is known by where its palm just was.
"""

from collections import deque
from math import dist

from keymouse import layout
from keymouse.config import Config, Reach
from keymouse.contracts import Finger, KeyTap, Pose
from keymouse.reflex import poses
from keymouse.reflex.filters import OneEuro, Tap
from keymouse.reflex.poses import Hand

GAP_MS = 150  # losing the hand for less than this changes nothing: one frame at 15 fps, 3 at 30
JUMP = 0.3  # frame heights between two frames: the tracker slipped, the hand did not fly
SAME = 0.5  # palm lengths: two palms this close are one hand, seen twice
AIM_MS = 70  # a tap lands where the fingertip was, on average, for this long before it dipped,
STILL = 0.2  # key widths: except where it was still on its way
EDGE = (0.03, 0.97)  # of the picture: how far the keyboard may widen the reach box


def keyboard_box(cfg: Config) -> Reach:
    """The part of the picture that maps to the keyboard: the reach box, widened sideways."""
    left, right = cfg.reach.x
    middle, half = (left + right) / 2, (right - left) / 2 * cfg.typing.widen
    low, high = min(EDGE[0], left), max(EDGE[1], right)
    half = min(half, (high - low) / 2)
    middle = min(max(middle, low + half), high - half)
    return Reach((middle - half, middle + half), cfg.reach.y)


class Writer:
    """One hand at the keyboard. It knows nothing of the other one."""

    def __init__(self, cfg: Config, pitch: float):
        self._cfg, self._pitch = cfg, pitch  # pixels per key width
        self._box = keyboard_box(cfg)
        self._aspect = cfg.camera.width / cfg.camera.height
        self._tap = Tap(cfg.tap)
        self.reset()

    def reset(self) -> None:
        self._tap.reset()
        pointer = self._cfg.pointer
        self._x, self._y = (OneEuro(pointer.min_cutoff, pointer.beta) for _ in range(2))
        self._pens: deque[tuple[int, tuple[float, float], str | None]] = deque()  # raw pen, key
        self._seen_ms: int | None = None
        self._hand: Hand | None = None
        self.pen: tuple[float, float] | None = None
        self.key: str | None = None  # what a tap would type now

    def far(self, t_ms: int, hand: Hand) -> float | None:
        """How far this hand is from where mine was just now, None when I have none."""
        if self._seen_ms is None or t_ms - self._seen_ms > GAP_MS:
            return None
        return dist(hand.palm, self._hand.palm)

    @property
    def down(self) -> bool:
        return self._tap.since is not None

    @property
    def squeeze(self) -> float:
        return self._tap.depth()

    def finger(self) -> Finger:
        return Finger(self._hand.frame.image, self.pen, self.key, self.squeeze, self.down)

    def update(self, t_ms: int, hand: Hand) -> tuple[int, KeyTap] | None:
        """A tap and when it began, on the frame that completes it."""
        if self._seen_ms is None or t_ms - self._seen_ms > GAP_MS:
            self.reset()
        self._seen_ms, self._hand = t_ms, hand
        raw = self._over_keys(hand.p[8])
        # Filtered in pixels, so that [pointer] tuning means the same in both modes.
        smooth = (
            self._x(t_ms, raw[0] * self._pitch) / self._pitch,
            self._y(t_ms, raw[1] * self._pitch) / self._pitch,
        )
        w, p = hand.w, hand.p
        ready = hand.pose is not Pose.PALM and poses.reaching(w)
        began = self._tap.update(t_ms, poses.lift(p, w), poses.lift(p, w, 12, 9), ready)
        tapped = None
        if began is not None:
            at, key = self._aimed(began)
            if key:
                tapped = began, KeyTap(key, at)
        elif self._tap.since is None:
            self.pen, self.key = smooth, layout.tap_at(smooth, self.key)
        else:  # the fingertip is dipping: the light stays on the key that will be typed
            self.key = self._aimed(self._tap.since)[1]
        self._pens.append((t_ms, raw, self.key))
        while self._pens[0][0] < t_ms - self._cfg.tap.max_ms - Tap.REST_MS:
            self._pens.popleft()
        return tapped

    def _over_keys(self, tip: tuple[float, float]) -> tuple[float, float]:
        """A point in frame heights to key widths, never further out than the pen may go."""
        left, top, right, bottom = layout.REACH
        (x0, x1), (y0, y1) = self._box.x, self._box.y
        u, v = (tip[0] / self._aspect - x0) / (x1 - x0), (tip[1] - y0) / (y1 - y0)
        u, v = min(1.0, max(0.0, u)), min(1.0, max(0.0, v))
        return left + u * (right - left), top + v * (bottom - top)

    def _aimed(self, began: int) -> tuple[tuple[float, float] | None, str | None]:
        """Where the finger was just before it dipped, and the key there."""
        aims = [(at, key) for t, at, key in self._pens if began - AIM_MS <= t <= began]
        if not aims:
            return None, None
        last, key = aims[-1]
        still = [at for at, _ in aims if dist(at, last) <= STILL]
        x, y = (sum(c) / len(still) for c in zip(*still, strict=True))
        return (x, y), layout.tap_at((x, y), key)


class Keyboard:
    """The writers of up to two hands."""

    def __init__(self, cfg: Config, pitch: float):
        self._writers = Writer(cfg, pitch), Writer(cfg, pitch)

    def reset(self) -> None:
        for writer in self._writers:
            writer.reset()

    def knows(self, t_ms: int, hand: Hand) -> bool:
        """Was one of my hands here a moment ago?"""
        return any((far := w.far(t_ms, hand)) is not None and far < JUMP for w in self._writers)

    def update(
        self, t_ms: int, hand: Hand | None, other: Hand | None
    ) -> tuple[list[KeyTap], Writer | None, Writer | None]:
        """What was typed, in the order in which the dips began, and who wrote for which hand."""
        if hand and other and dist(hand.palm, other.palm) < SAME * max(hand.size, other.size):
            other = None  # typed by both, one tap would count twice
        mine, theirs = self._who(t_ms, hand, other)
        taps = [tap for w, h in ((mine, hand), (theirs, other)) if w and (tap := w.update(t_ms, h))]
        return [tap for _, tap in sorted(taps, key=lambda t: t[0])], mine, theirs

    def _who(self, t_ms: int, hand, other) -> tuple[Writer | None, Writer | None]:
        a, b = self._writers

        def cost(writer: Writer, h: Hand | None) -> float:
            """A writer without a hand is as good as one whose hand has jumped."""
            far = writer.far(t_ms, h) if h else 0.0
            return JUMP if far is None else far

        if cost(a, other) + cost(b, hand) < cost(a, hand) + cost(b, other):
            a, b = b, a
        return a if hand else None, b if other else None
