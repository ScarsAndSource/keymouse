"""Typing with the index fingers of one or two hands.

Each hand gets a Writer of its own: a pen that hangs over the keyboard, a lit key, a tap detector.
Writers belong to hands and not to places in a list: a hand is known by where its palm just was.
"""

from collections import deque
from math import dist, hypot
from statistics import median

from keymouse import layout
from keymouse.config import Config, Reach
from keymouse.contracts import Finger, KeyTap
from keymouse.reflex import poses
from keymouse.reflex.filters import OneEuro, Tap
from keymouse.reflex.poses import Hand
from keymouse.reflex.reach import PALM, keyboard_box

GAP_MS = 150  # losing the hand for less than this changes nothing: one frame at 15 fps, 3 at 30
JUMP = 0.3  # frame heights between two frames: the tracker slipped, the hand did not fly
SAME = 0.5  # palm lengths: two palms this close are one hand, seen twice
AIM_MS = 70  # a tap aims where the fingertip was, on average, for this long before it dipped
BURST_MS = 300  # a tap this soon after the last one starts before the finger is up again: it aims
UNFOLD = 0.4  # with the finger as high as it was lately, at most these key widths higher
PEN_FILTER = (2.0, 0.02)  # in pixels. Quicker than the cursor's: a key forgives more than a link
TRAVEL = (0.1, 0.25)  # key widths a hand moves during a dip: less is nothing, more is a journey
TURN = 1.1  # the fingertip travels a little further than its knuckle: hands turn at the wrist
FIT_MS = 200  # the keyboard is fitted to the palm as it looks for this long
SAME_PALM = 0.08  # it stays as it is for a palm that differs by less than this share
AWAY_MS = 1500  # with no hand for this long it may be fitted anew

Point = tuple[float, float]


class Writer:
    """One hand at the keyboard. It knows nothing of the other one."""

    def __init__(self, cfg: Config, pitch: float):
        self._cfg, self._pitch = cfg, pitch  # pixels per key width
        self._aspect = cfg.camera.width / cfg.camera.height
        self._tap = Tap(cfg.tap)
        self.fit(keyboard_box(cfg))
        self.reset()

    def fit(self, box: Reach) -> None:
        """Another part of the picture is the keyboard now: old places mean nothing any more."""
        self._box = box
        self._forget()

    def reset(self) -> None:
        self._tap.reset()
        self._forget()
        self._seen_ms: int | None = None
        self._hand: Hand | None = None
        self.pen: Point | None = None
        self.key: str | None = None  # what a tap would type now

    def _forget(self) -> None:
        self._x, self._y = OneEuro(*PEN_FILTER), OneEuro(*PEN_FILTER)
        # time, knuckle, from there to the fingertip, key: all in key widths
        self._trail: deque[tuple[int, Point, Point, str | None]] = deque()
        self._last_ms: int | None = None  # the lowest point of the last tap

    def far(self, t_ms: int, hand: Hand) -> float | None:
        """How far this hand is from where mine was just now, None when I have none."""
        if self._seen_ms is None or t_ms - self._seen_ms > GAP_MS:
            return None
        return dist(hand.palm, self._hand.palm)

    @property
    def box(self) -> Reach:
        """The part of the picture that is the keyboard."""
        return self._box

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
        w, p = hand.w, hand.p
        tip, knuckle = self._over_keys(p[8]), self._over_keys(p[5])
        self._trail.append((t_ms, knuckle, (tip[0] - knuckle[0], tip[1] - knuckle[1]), self.key))
        while self._trail[0][0] < t_ms - self._cfg.tap.max_ms - Tap.FALL_MS - AIM_MS:
            self._trail.popleft()
        middle, ring = poses.lift(p, w, 12, 9), poses.lift(p, w, 16, 13)
        began = self._tap.update(t_ms, poses.lift(p, w), middle, poses.reaching(w), ring)
        start = began if began is not None else self._tap.since
        if start is None:
            hangs = tip[0] - knuckle[0], self._unfolded(tip[1] - knuckle[1], t_ms)
            at = _within_reach((knuckle[0] + hangs[0], knuckle[1] + hangs[1]))
            self.pen = self._smooth(t_ms, at)
            self.key = layout.tap_at(self.pen, self.key)
            return None
        # The fingertip is dipping, or just was: the light is on the key that is typed.
        at, self.key = self._aimed(start)
        if at is None:
            return None
        self._smooth(t_ms, at)  # the dip itself is no movement of the pen
        self.pen = at
        if began is None:
            return None
        self._last_ms = self._tap.low_ms
        return (began, KeyTap(self.key, at)) if self.key else None

    def _smooth(self, t_ms: int, at: Point) -> Point:
        """What the eye sees. A tap is aimed with the finger as it is."""
        k = self._pitch
        return self._x(t_ms, at[0] * k) / k, self._y(t_ms, at[1] * k) / k

    def _unfolded(self, y: float, t_ms: int) -> float:
        """How low the tip hangs, without what is left of the last tap."""
        if self._last_ms is None or t_ms - self._last_ms >= BURST_MS:
            return y
        lately = sorted(s[2][1] for s in self._trail if s[0] <= t_ms)
        return max(y - UNFOLD, min(y, lately[len(lately) // 4]))

    def _over_keys(self, point: Point) -> Point:
        """A point in frame heights to key widths."""
        left, top, right, bottom = layout.REACH
        (x0, x1), (y0, y1) = self._box.x, self._box.y
        u, v = (point[0] / self._aspect - x0) / (x1 - x0), (point[1] - y0) / (y1 - y0)
        return left + u * (right - left), top + v * (bottom - top)

    def _aimed(self, began: int) -> tuple[Point | None, str | None]:
        """Where the finger aims, and the key there.

        It is the place just before the dip, moved by what the hand has travelled since: whoever
        types fast is still on the way to the key when the finger goes down.
        """
        aims = [s for s in self._trail if began - AIM_MS <= s[0] <= began]
        if not aims:
            return None, None
        fx, fy = (sum(s[2][i] for s in aims) / len(aims) for i in (0, 1))
        fy = self._unfolded(fy, began)
        _, (x, y), _, key = aims[-1]
        low = next(s[1] for s in reversed(self._trail) if s[0] <= self._tap.low_ms)
        dx, dy = low[0] - x, low[1] - y
        some, much = TRAVEL
        share = TURN * min(1.0, max(0.0, (hypot(dx, dy) - some) / (much - some)))
        at = _within_reach((x + fx + dx * share, y + fy + dy * share))
        return at, layout.tap_at(at, key)


def _within_reach(at: Point) -> Point:
    """Never further out than the pen may go."""
    left, top, right, bottom = layout.REACH
    return min(right, max(left, at[0])), min(bottom, max(top, at[1]))


class Keyboard:
    """The writers of up to two hands."""

    def __init__(self, cfg: Config, pitch: float):
        self._cfg = cfg
        self._writers = Writer(cfg, pitch), Writer(cfg, pitch)
        self._palm = PALM  # the one the keyboard is fitted to
        self.reset()

    @property
    def box(self) -> Reach:
        return self._writers[0].box

    def reset(self) -> None:
        for writer in self._writers:
            writer.reset()
        self._seen_ms: int | None = None
        self._start_fitting()

    def _start_fitting(self) -> None:
        self._fitted = False
        self._looks: list[tuple[int, float]] = []  # time, the larger palm

    def knows(self, t_ms: int, hand: Hand) -> bool:
        """Was one of my hands here a moment ago?"""
        return any((far := w.far(t_ms, hand)) is not None and far < JUMP for w in self._writers)

    def update(
        self, t_ms: int, hand: Hand | None, other: Hand | None
    ) -> tuple[list[KeyTap], Writer | None, Writer | None]:
        """What was typed, in the order in which the dips began, and who wrote for which hand."""
        if hand and other and dist(hand.palm, other.palm) < SAME * max(hand.size, other.size):
            other = None  # typed by both, one tap would count twice
        self._fit(t_ms, [h.size for h in (hand, other) if h and poses.reaching(h.w)])
        if hand or other:
            self._seen_ms = t_ms
        mine, theirs = self._who(t_ms, hand, other)
        taps = [tap for w, h in ((mine, hand), (theirs, other)) if w and (tap := w.update(t_ms, h))]
        if not self._fitted:
            taps = []  # the keys may still move
        return [tap for _, tap in sorted(taps, key=lambda t: t[0])], mine, theirs

    def _fit(self, t_ms: int, sizes: list[float]) -> None:
        """Fits the keyboard to the palm when typing starts, and then leaves it where it is."""
        if self._seen_ms is not None and t_ms - self._seen_ms > AWAY_MS:
            self._start_fitting()
        if self._fitted or not sizes:
            return
        self._looks.append((t_ms, max(sizes)))
        if t_ms - self._looks[0][0] < FIT_MS:
            return
        self._fitted = True
        palm = median(size for _, size in self._looks)
        if abs(palm - self._palm) > SAME_PALM * self._palm:
            self._palm = palm
            for writer in self._writers:
                writer.fit(keyboard_box(self._cfg, palm))

    def _who(self, t_ms: int, hand, other) -> tuple[Writer | None, Writer | None]:
        a, b = self._writers

        def cost(writer: Writer, h: Hand | None) -> float:
            """A writer without a hand is as good as one whose hand has jumped."""
            far = writer.far(t_ms, h) if h else 0.0
            return JUMP if far is None else far

        if cost(a, other) + cost(b, hand) < cost(a, hand) + cost(b, other):
            a, b = b, a
        return a if hand else None, b if other else None
