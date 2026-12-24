"""Hand frames in, events out. Pure: no clock, no mouse, no screen.

ASLEEP emits nothing until an open palm is held. POINT drives the cursor. TYPE drives a pen over the
keyboard. One thread at a time: call sleep() and wake() from the thread that calls update(), and
carry out the events they return.
"""

from collections import deque
from math import dist

import numpy as np

from keymouse.config import Config
from keymouse.contracts import (
    Accept,
    DeleteWord,
    Event,
    HandFrame,
    HudFrame,
    Mode,
    ModeChanged,
    MoveTo,
    Pose,
    Press,
    Release,
    ReleaseAll,
    Scroll,
    Stroke,
    StrokeDone,
)
from keymouse.layout import REACH, Board
from keymouse.reflex import poses
from keymouse.reflex.filters import Grip, Hold, Leash, OneEuro, Switch

HOLDABLE = {Pose.PALM, Pose.FIST, Pose.SHAKA, Pose.THUMB_UP}
OTHER_WORK = HOLDABLE | {Pose.TWO}  # the fingers are neither pointing nor about to pinch
STROKE_GAP_MS = 100  # a sweep survives losing the hand for less than this
DOUBLE_CLICK_MS = 500  # the Windows default; the second click must land on the same few pixels
PALM_M = (0.01, 1.0)  # a palm length outside this is not a hand
SPREADING = 0.0015  # pinch ratio per ms: beyond it the fingers are moving, not the hand
CREEPING = 0.0004  # the same for a slow pinch, measured on simulated noise
PALM = (0, 5, 9, 13, 17)  # wrist and knuckles: the part of the hand a pinch leaves alone


class Reflex:
    def __init__(self, cfg: Config, screen: tuple[int, int]):
        self._cfg = cfg
        self._screen = screen
        self._pitch = Board.for_screen(*screen, cfg.halo.keyboard_scale).pitch
        hold = cfg.hold_ms
        awake = {Pose.FIST: hold.sleep, Pose.SHAKA: hold.keyboard}
        self._holds = {
            Mode.ASLEEP: {Pose.PALM: hold.wake},
            Mode.POINT: awake,
            Mode.TYPE: {**awake, Pose.THUMB_UP: hold.accept},
        }
        self.mode = Mode.ASLEEP
        self._hold = Hold()
        self._index, self._middle = Switch(cfg.pinch), Switch(cfg.pinch)
        self._pose = self._raw_pose = Pose.OTHER
        self._t_ms: int | None = None
        self._seen_ms: int | None = None  # last frame with a hand
        self._missing = False  # no hand in the previous frame
        self._held: str | None = None  # mouse button
        self._cursor: tuple[float, float] | None = None
        self._told: tuple[int, int] | None = None  # last pixel sent in an event
        self._seq = 0
        self._forget()

    # ---------------------------------------------------------------- control

    def sleep(self, reason: str) -> list[Event]:
        return [] if self.mode is Mode.ASLEEP else self._go(Mode.ASLEEP, reason)

    def wake(self, reason: str) -> list[Event]:
        return self._go(Mode.POINT, reason) if self.mode is Mode.ASLEEP else []

    def _go(self, new: Mode, reason: str) -> list[Event]:
        events = [*self._let_go(), ModeChanged(self.mode, new, reason)]
        self.mode = new
        self._forget()
        self._hold.spend()
        self._seen_ms = None
        self._missing = False
        if new is Mode.ASLEEP:
            self._cursor = self._told = None  # the real mouse may move it meanwhile
        return events

    def _let_go(self) -> list[Event]:
        held, self._held = self._held, None
        return [ReleaseAll()] if held else []

    def _forget(self) -> None:
        """Drop everything learned from the hand's motion. The cursor stays where it is."""
        self._index.reset()
        self._middle.reset()
        self._ratio = self._ratio2 = None  # None: that finger is not reaching for the thumb
        self._spread = 0.0  # how fast the pinch ratio changes, per ms
        self._fingers: tuple[float, float] | None = None  # pinch point as seen from the palm
        self._shift = (0.0, 0.0)  # what the pointer adds to hide the fingers' own motion
        self._palm = (0.0, 0.0)
        self._smooth_aim()
        self._scroll_filter = self._one_euro()
        self._scroll_leash: Leash | None = None
        self._grip: Grip | None = None
        self._history: deque[tuple[int, tuple[float, float]]] = deque()
        self._last_press: tuple[int, tuple[float, float]] | None = None
        self._pinched_at = (0.0, 0.0)  # where the hand was, not the cursor
        self._dragging = False
        self._path: list[tuple[float, float]] = []

    def _one_euro(self) -> OneEuro:
        return OneEuro(self._cfg.pointer.min_cutoff, self._cfg.pointer.beta)

    def _smooth_aim(self) -> None:
        self._aim_x, self._aim_y = self._one_euro(), self._one_euro()

    # ------------------------------------------------------------ every frame

    def update(self, t_ms: int, hand: HandFrame | None) -> tuple[list[Event], HudFrame]:
        dt_ms = 0 if self._t_ms is None else max(0, t_ms - self._t_ms)
        self._t_ms = t_ms
        world = _world(hand)
        if world is None:
            return self._without_hand(t_ms, dt_ms)
        if self._missing and t_ms - self._seen_ms > STROKE_GAP_MS:
            self._forget()
        self._missing = False
        self._read_pose(world, hand.image)
        events = self._read_hold(dt_ms)
        self._seen_ms = t_ms

        pen, following = None, False
        if self.mode is not Mode.ASLEEP:
            index, middle = self._read_pinches(world, dt_ms)
            if self.mode is Mode.POINT:
                following = self._point(t_ms, hand.image, index, middle, events)
            else:
                pen = self._type(t_ms, hand.image, index, middle, events)

        index_curled = self._pose not in (Pose.POINT, Pose.TWO, Pose.PALM)
        return events, HudFrame(
            t_ms=t_ms,
            mode=self.mode,
            pose=self._pose,
            hand=hand.image,
            cursor=self._cursor,
            pen=pen,
            pinch=self._closeness(self._ratio),
            pinch_down=self._index.down,
            pinch2=self._closeness(self._ratio2),
            pinch2_down=self._middle.down,
            hold=self._hold.progress(self._holds[self.mode]),
            stroke=self._sweep(),
            parked=self.mode is Mode.POINT and index_curled and not following,
        )

    def _without_hand(self, t_ms: int, dt_ms: int) -> tuple[list[Event], HudFrame]:
        self._missing = True
        if self._seen_ms is None:
            self._seen_ms = t_ms
        gone_ms = t_ms - self._seen_ms
        self._hold.update(dt_ms, None, self._holds[self.mode])
        events = self._let_go()
        sweeping = self.mode is Mode.TYPE and self._index.down
        if not sweeping or gone_ms >= STROKE_GAP_MS:
            self._forget()
        if self.mode is not Mode.ASLEEP and gone_ms >= self._cfg.hold_ms.lost:
            events += self._go(Mode.ASLEEP, "lost")
        return events, HudFrame(
            t_ms=t_ms,
            mode=self.mode,
            cursor=self._cursor,
            pinch_down=self._index.down,
            hold=self._hold.progress(self._holds[self.mode]),
            stroke=self._sweep(),
        )

    # ------------------------------------------------------- reading the hand

    def _read_pose(self, world: list, image: np.ndarray) -> None:
        pose = poses.pose(world)
        if pose is Pose.THUMB_UP and image[4, 1] >= image[0, 1]:
            pose = Pose.OTHER  # thumbs down accepts nothing
        # One misread frame must not turn pointing into scrolling, or back.
        flicker = {pose, self._pose} == {Pose.POINT, Pose.TWO} and pose is not self._raw_pose
        self._raw_pose = pose
        if not flicker:
            self._pose = pose

    def _read_hold(self, dt_ms: int) -> list[Event]:
        if self._index.down or self._middle.down:
            self._hold.reset()
            return []
        seen = self._raw_pose if self._raw_pose in HOLDABLE else None
        fired = self._hold.update(dt_ms, seen, self._holds[self.mode])
        if fired is Pose.PALM:
            return self._go(Mode.POINT, "palm")
        if fired is Pose.FIST:
            return self._go(Mode.ASLEEP, "fist")
        if fired is Pose.SHAKA:
            return self._go(Mode.POINT if self.mode is Mode.TYPE else Mode.TYPE, "shaka")
        return [Accept()] if fired is Pose.THUMB_UP else []

    def _read_pinches(self, w: list, dt_ms: int) -> tuple[str | None, str | None]:
        """Edges of the index and middle pinch. While one is down the other must open to count."""
        index, middle = self._index, self._middle
        before = self._ratio
        r1, r2 = poses.pinch_ratio(w, 8), poses.pinch_ratio(w, 12)
        reach1, reach2 = _reaching(w, 8, 5, index.down), _reaching(w, 12, 9, middle.down)
        self._ratio = r1 if reach1 else None
        self._ratio2 = r2 if reach2 else None
        self._spread = (r1 - before) / max(dt_ms, 1) if reach1 and before is not None else 0.0
        if index.down:
            middle.reset()
            return index.update(r1, reach1), None
        if middle.down:
            index.reset()
            return None, middle.update(r2, reach2)
        index_wins = reach1 and (r1 <= r2 or not reach2)
        return index.update(r1, reach1, index_wins), middle.update(r2, reach2, not index_wins)

    def _opening(self) -> bool:
        """The index pinch is on its way to release, though the debounce has not confirmed it."""
        loose = self._ratio is None or self._ratio > self._cfg.pinch.close
        return self._index.run > 0 or (loose and self._spread > SPREADING)

    def _closeness(self, ratio: float | None) -> float:
        if ratio is None:
            return 0.0
        close = self._cfg.pinch.close
        return min(1.0, max(0.0, (poses.NEAR - ratio) / max(poses.NEAR - close, 1e-6)))

    def _pointer(self, image: np.ndarray) -> tuple[float, float]:
        """Midpoint of thumb and index tip, minus the way it sags while a pinch opens or closes.

        Without this a slow pinch drags the cursor off its target before the click. While the
        fingers move, the pointer follows the palm instead.
        """
        (x4, y4), (x8, y8) = _xy(image[4]), _xy(image[8])
        x, y = (x4 + x8) / 2, (y4 + y8) / 2
        palm = _xy(image[PALM, :2].mean(axis=0))
        fingers = x - palm[0], y - palm[1]
        pinched = self._index.down or self._middle.down
        if self._raw_pose in OTHER_WORK and not pinched:
            self._fingers, self._shift = None, (0.0, 0.0)
            return x, y
        if self._fingers is not None:
            if abs(self._spread) > CREEPING:
                self._shift = (
                    self._shift[0] + self._fingers[0] - fingers[0],
                    self._shift[1] + self._fingers[1] - fingers[1],
                )
            elif not pinched:
                # Opening undoes the shift by itself. Let travel wear off whatever noise left over.
                reach = self._cfg.reach.x[1] - self._cfg.reach.x[0]
                travel = dist(palm, self._palm) / reach * self._screen[0]
                k = max(0.0, 1 - travel / max(self._cfg.pointer.clutch_px, 1.0))
                self._shift = self._shift[0] * k, self._shift[1] * k
        self._fingers, self._palm = fingers, palm
        return x + self._shift[0], y + self._shift[1]

    def _across_reach(self, x: float, y: float) -> tuple[float, float]:
        """Image point to 0..1 across the reach box, and somewhat beyond it."""
        (x0, x1), (y0, y1) = self._cfg.reach.x, self._cfg.reach.y
        u, v = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
        return min(2.0, max(-1.0, u)), min(2.0, max(-1.0, v))

    # ------------------------------------------------------------ POINT mode

    def _point(self, t_ms, image, index, middle, events: list[Event]) -> bool:
        """Returns whether the cursor is following the hand."""
        u, v = self._across_reach(*self._pointer(image))
        raw = u * self._screen[0], v * self._screen[1]
        hand = self._aim_x(t_ms, raw[0]), self._aim_y(t_ms, raw[1])
        following = False

        if index == "down":
            self._press("left", t_ms, hand, events)
            self._held = "left"
            self._dragging = False
            # The cursor is pinned now, so the filter may catch up with the hand unseen. Otherwise
            # its lag would keep arriving after the pinch and look like the start of a drag.
            self._smooth_aim()
            self._pinched_at = self._aim_x(t_ms, raw[0]), self._aim_y(t_ms, raw[1])
        elif index == "up":
            events.append(Release("left", *self._cursor))
            self._held = None
        elif self._index.down:
            # Closing or opening the fingers shifts their midpoint. That is not the hand moving.
            if self._spread < -SPREADING and not self._dragging:
                self._pinched_at = hand
            elif not self._opening():
                far = dist(hand, self._pinched_at) >= self._cfg.pointer.drag_px
                self._dragging = following = self._dragging or far
        elif middle == "down":
            self._press("right", t_ms, hand, events)
            events.append(Release("right", *self._cursor))
        elif not self._middle.down:
            following = self._pose is Pose.POINT

        if following:
            self._follow(hand, events)
        else:
            self._grip = None
        self._scroll(t_ms, image, events)
        self._remember(t_ms)
        return following

    def _follow(self, hand: tuple[float, float], events: list[Event]) -> None:
        if self._cursor is None:
            self._cursor = self._on_screen(hand)
        if self._grip is None:
            self._grip = Grip(self._cursor, hand, self._cfg.pointer.clutch_px)
        self._cursor = self._on_screen(self._grip.follow(hand))
        pixel = _pixel(self._cursor)
        if pixel != self._told:
            self._told = pixel
            events.append(MoveTo(*self._cursor))

    def _press(self, button: str, t_ms: int, hand, events: list[Event]) -> None:
        at = self._rewound(t_ms) or self._cursor or self._on_screen(hand)
        if self._last_press is not None:
            then, there = self._last_press
            if t_ms - then <= DOUBLE_CLICK_MS and dist(at, there) < self._cfg.pointer.drag_px:
                at = there
        self._last_press = t_ms, at
        self._cursor = at
        self._told = _pixel(at)
        events.append(Press(button, *at))

    def _rewound(self, t_ms: int) -> tuple[float, float] | None:
        """Where the cursor was before the fingers started to close, or as far back as we know."""
        then = t_ms - self._cfg.pointer.rewind_ms
        later = None
        for t, p in reversed(self._history):
            if t <= then:
                if later is None:
                    return p
                k = (then - t) / (later[0] - t)
                return p[0] + (later[1][0] - p[0]) * k, p[1] + (later[1][1] - p[1]) * k
            later = t, p
        return later[1] if later else None

    def _remember(self, t_ms: int) -> None:
        if self._cursor is None:
            return
        self._history.append((t_ms, self._cursor))
        p = self._cfg.pointer
        oldest = t_ms - max(p.history_ms, p.rewind_ms)
        while len(self._history) > 1 and self._history[1][0] <= oldest:
            self._history.popleft()

    def _scroll(self, t_ms: int, image: np.ndarray, events: list[Event]) -> None:
        height = self._screen[1]
        tip = 0.0, self._scroll_filter(t_ms, self._across_reach(*_xy(image[8]))[1] * height)
        if self._pose is not Pose.TWO or self._index.down or self._middle.down:
            self._scroll_leash = None
        elif self._scroll_leash is None:
            self._scroll_leash = Leash(self._cfg.scroll.dead_px, tip)
        elif down := self._scroll_leash.pull(tip)[1]:
            events.append(Scroll(-down / height * self._cfg.scroll.notches_per_screen))

    def _on_screen(self, p: tuple[float, float]) -> tuple[float, float]:
        w, h = self._screen
        return min(w - 1.0, max(0.0, p[0])), min(h - 1.0, max(0.0, p[1]))

    # ------------------------------------------------------------- TYPE mode

    def _type(self, t_ms, image, index, middle, events: list[Event]) -> tuple[float, float]:
        """Returns the pen. Filtered in pixels, so [pointer] tuning means the same in both modes."""
        left, top, right, bottom = REACH
        u, v = self._across_reach(*self._pointer(image))
        u, v = min(1.0, max(0.0, u)), min(1.0, max(0.0, v))
        pen = (
            left + self._aim_x(t_ms, u * (right - left) * self._pitch) / self._pitch,
            top + self._aim_y(t_ms, v * (bottom - top) * self._pitch) / self._pitch,
        )
        if index == "up":
            self._seq += 1
            events.append(StrokeDone(Stroke(self._seq, np.array(self._path))))
            self._path = []
        elif not self._index.down and not self._index.run:
            self._path = []  # not even the start of a pinch
        elif not (self._index.down and self._index.run):  # else the fingers are opening
            self._path.append(pen)
        if middle == "down":
            events.append(DeleteWord())
        return pen

    def _sweep(self) -> np.ndarray | None:
        return np.array(self._path) if self.mode is Mode.TYPE and self._index.down else None


def _world(hand: HandFrame | None) -> list | None:
    """World points as nested lists (much faster than numpy here), None unless it is a real hand."""
    if hand is None or not (np.isfinite(hand.world).all() and np.isfinite(hand.image).all()):
        return None
    w = hand.world.tolist()
    return w if PALM_M[0] < dist(w[0], w[9]) < PALM_M[1] else None


def _reaching(w: list, tip: int, knuckle: int, down: bool) -> bool:
    """Once pinched, a finger may curl a little further before it counts as let go."""
    return poses.reaching(w, tip, knuckle, 1.0 if down else poses.STRETCH)


def _xy(point: np.ndarray) -> tuple[float, float]:
    return float(point[0]), float(point[1])


def _pixel(p: tuple[float, float]) -> tuple[int, int]:
    return round(p[0]), round(p[1])
