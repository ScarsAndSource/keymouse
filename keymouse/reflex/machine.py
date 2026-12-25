"""Hand frames in, events out. Pure: no clock, no mouse, no screen.

ASLEEP emits nothing until an open palm is held.
POINT: the index fingertip drives the cursor. Join index and middle finger and let go: a click.
With the ring finger beside them it is a right click.
Join them and move the hand: scrolling, and never a click as well.
TYPE: the index fingertip hangs over the keyboard, and a short dip of it types one key.

One hand is in charge. A second one types and does nothing else: no cursor, no clicks, no poses.

One thread at a time: call sleep(), wake() and keyboard() from the thread that calls update(), and
carry out the events they return.
"""

from collections import Counter, deque
from math import dist

from keymouse import layout
from keymouse.config import Config
from keymouse.contracts import (
    Click,
    Event,
    FindBox,
    HandFrame,
    HudFrame,
    Mode,
    ModeChanged,
    MoveTo,
    Pose,
    Scroll,
)
from keymouse.reflex import poses
from keymouse.reflex.filters import Grip, Hold, Leash, OneEuro, Swipe, Switch
from keymouse.reflex.keyboard import GAP_MS, JUMP, Keyboard
from keymouse.reflex.poses import Hand

HOLDABLE = {Pose.PALM, Pose.FIST, Pose.SHAKA, Pose.THUMB_UP}
POINTING = {Pose.POINT, Pose.TWO, Pose.THREE}
JOINABLE = {Pose.TWO, Pose.THREE}
DOUBLE_CLICK_MS = 500  # the Windows default; the second click must land on the same few pixels
SNAP_PX = 24
JUMPS = 2  # frames after which it was the hand after all
CLOSING = 0.0008  # palm lengths per ms: faster than this two fingertips are joining or parting
CURLING = 0.003  # the same for the index finger folding in or out, which is no pointing either
SETTLED = 0.001  # after a clutch the cursor waits until the finger is this calm
SPEED_MS = 90  # ... all measured over about this long, because one frame is mostly noise
MEMORY_MS = 600
SCROLL_FILTER = (2.0, 4.0)  # One Euro in frame heights: the palm is far steadier than a fingertip
SCROLL_SLACK = 0.02  # palm lengths


class Reflex:
    def __init__(self, cfg: Config, screen: tuple[int, int]):
        self._cfg = cfg
        self._screen = screen
        self._aspect = cfg.camera.width / cfg.camera.height
        pitch = layout.Board.for_screen(*screen, cfg.halo.keyboard_scale).pitch
        self._keyboard = Keyboard(cfg, pitch)
        hold = cfg.hold_ms
        awake = {Pose.FIST: hold.sleep, Pose.SHAKA: hold.keyboard, Pose.THUMB_UP: hold.find}
        self._holds = {
            Mode.ASLEEP: {Pose.PALM: hold.wake},
            Mode.POINT: awake,
            Mode.TYPE: awake,
        }
        self.mode = Mode.ASLEEP
        self._hold = Hold()
        self._join = Switch(cfg.join.close, cfg.join.release, cfg.join.frames)
        self._swipe = Swipe(cfg.swipe)
        self._pose = Pose.OTHER
        self._t_ms: int | None = None
        self._seen_ms: int | None = None  # last frame with a hand
        self._missing = False  # no hand in the previous frame
        self._cursor: tuple[float, float] | None = None
        self._told: tuple[int, int] | None = None  # last pixel sent in an event
        self._last_click: tuple[int, tuple[float, float]] | None = None
        self._forget()

    # ---------------------------------------------------------------- control

    def sleep(self, reason: str) -> list[Event]:
        return [] if self.mode is Mode.ASLEEP else self._go(Mode.ASLEEP, reason)

    def wake(self, reason: str) -> list[Event]:
        return self._go(Mode.POINT, reason) if self.mode is Mode.ASLEEP else []

    def keyboard(self, on: bool, reason: str) -> list[Event]:
        """Bring the keyboard from any mode, or put it away."""
        if on:
            return [] if self.mode is Mode.TYPE else self._go(Mode.TYPE, reason)
        return self._go(Mode.POINT, reason) if self.mode is Mode.TYPE else []

    def _go(self, new: Mode, reason: str) -> list[Event]:
        events = [ModeChanged(self.mode, new, reason)]
        self.mode = new
        self._forget()
        self._keyboard.reset()
        self._hold.spend()
        self._seen_ms = None
        self._missing = False
        if new is Mode.ASLEEP:
            self._cursor = self._told = None  # the real mouse may move it meanwhile
        return events

    def _forget(self) -> None:
        """Drop everything learned from the hand's motion. The cursor stays where it is."""
        self._join.reset()
        self._swipe.reset()
        self._aim_x, self._aim_y = self._one_euro(), self._one_euro()
        self._palm_x, self._palm_y = OneEuro(*SCROLL_FILTER), OneEuro(*SCROLL_FILTER)
        self._grip: Grip | None = None
        self._rest: Leash | None = None
        self._palm: tuple[float, float] | None = None
        self._jumps = 0
        self._gaps: deque[tuple[int, float]] = deque()  # between the two fingertips
        self._lifts: deque[tuple[int, float]] = deque()  # height of the index fingertip
        self._settled = False  # the index finger has unfolded since the cursor was parked
        self._trail: deque[tuple[int, tuple[float, float]]] = deque()  # cursor
        self._votes: Counter[tuple[bool, bool]] = Counter()  # ring, little finger out
        self._joined_ms = 0
        self._joined_at = (0.0, 0.0)  # palm
        self._unit = 1.0  # palm length when the fingers joined
        self._scroll: Leash | None = None  # set once a join has become a scroll

    def _one_euro(self) -> OneEuro:
        return OneEuro(self._cfg.pointer.min_cutoff, self._cfg.pointer.beta)

    # ------------------------------------------------------------ every frame

    def update(
        self, t_ms: int, hand: HandFrame | None, other: HandFrame | None = None
    ) -> tuple[list[Event], HudFrame]:
        """hand: the one in charge. other: a second one, which matters only in TYPE mode."""
        dt_ms = 0 if self._t_ms is None else max(0, t_ms - self._t_ms)
        self._t_ms = t_ms
        mine = poses.read(hand, self._aspect)
        if mine is not None and self._slipped(t_ms, mine):
            mine = None
        if mine is None:
            events, following = self._without_hand(t_ms, dt_ms), False
        else:
            events, following = self._with_hand(t_ms, dt_ms, mine)
        writer = helper = None
        if self.mode is Mode.TYPE:
            both = self._cfg.typing.two_hands
            theirs = poses.read(other, self._aspect) if both else None
            taps, writer, helper = self._keyboard.update(t_ms, mine, theirs)
            events += taps
        pointing = self.mode is Mode.POINT and mine is not None
        return events, HudFrame(
            t_ms=t_ms,
            mode=self.mode,
            pose=mine.pose if mine else Pose.OTHER,
            hand=hand.image if mine else None,
            cursor=self._cursor,
            pen=writer.pen if writer else None,
            key=writer.key if writer else None,
            squeeze=writer.squeeze if writer else self._closeness() if pointing else 0.0,
            down=writer.down if writer else pointing and self._join.down,
            scrolling=pointing and self._scroll is not None,
            hold=self._hold.progress(self._holds[self.mode]),
            parked=pointing and not following and not self._join.down,
            other=helper.finger() if helper else None,
        )

    def _with_hand(self, t_ms: int, dt_ms: int, hand: Hand) -> tuple[list[Event], bool]:
        """Events, and whether the cursor is following the finger."""
        if self._missing and t_ms - self._seen_ms > GAP_MS:
            self._forget()
        self._missing = False
        self._pose = hand.pose
        events = self._read_hold(dt_ms)
        if self.mode is not Mode.ASLEEP:
            events += self._read_swipe(t_ms, hand)
        self._palm, self._seen_ms = hand.palm, t_ms
        if self.mode is not Mode.POINT:
            return events, False
        return events, self._point(t_ms, hand, events)

    def _without_hand(self, t_ms: int, dt_ms: int) -> list[Event]:
        self._missing = True
        if self._seen_ms is None:
            self._seen_ms = t_ms
        gone_ms = t_ms - self._seen_ms
        self._hold.update(dt_ms, None, self._holds[self.mode])
        if gone_ms >= GAP_MS:
            self._forget()
        if self.mode is not Mode.ASLEEP and gone_ms >= self._cfg.hold_ms.lost:
            return self._go(Mode.ASLEEP, "lost")
        return []

    # ------------------------------------------------------- reading the hand

    def _slipped(self, t_ms: int, hand: Hand) -> bool:
        """The hand is suddenly somewhere else. Believe it only when it stays there."""
        known = self._palm is not None and t_ms - self._seen_ms <= GAP_MS
        if not known or dist(hand.palm, self._palm) < JUMP:
            self._jumps = 0
            return False
        if self.mode is Mode.TYPE and self._keyboard.knows(t_ms, hand):
            self._jumps = 0  # the two hands have changed places in the list
            self._swipe.reset()
            return False
        self._jumps += 1
        if self._jumps <= JUMPS:
            return True
        self._forget()
        return False

    def _read_hold(self, dt_ms: int) -> list[Event]:
        if self._join.down:
            self._hold.reset()
            return []
        seen = self._pose if self._pose in HOLDABLE else None
        fired = self._hold.update(dt_ms, seen, self._holds[self.mode])
        if fired is Pose.PALM:
            return self._go(Mode.POINT, "palm")
        if fired is Pose.FIST:
            return self._go(Mode.ASLEEP, "fist")
        if fired is Pose.SHAKA:
            return self._go(Mode.POINT if self.mode is Mode.TYPE else Mode.TYPE, "shaka")
        return [FindBox(self._cursor)] if fired is Pose.THUMB_UP else []

    def _read_swipe(self, t_ms: int, hand: Hand) -> list[Event]:
        (x, y), size = hand.palm, hand.size
        at = (x / size, y / size) if hand.pose is Pose.PALM else None
        way = self._swipe.update(t_ms, at)
        return self.keyboard(way == "up", "swipe") if way else []

    def _across_reach(self, tip: tuple[float, float]) -> tuple[float, float]:
        """A point in frame heights to 0..1 across the reach box, and somewhat beyond it."""
        (x0, x1), (y0, y1) = self._cfg.reach.x, self._cfg.reach.y
        u, v = (tip[0] / self._aspect - x0) / (x1 - x0), (tip[1] - y0) / (y1 - y0)
        return min(2.0, max(-1.0, u)), min(2.0, max(-1.0, v))

    # ------------------------------------------------------------ POINT mode

    def _point(self, t_ms: int, hand: Hand, events: list[Event]) -> bool:
        """Returns whether the cursor is following the finger."""
        w, p = hand.w, hand.p
        palm = self._palm_x(t_ms, hand.palm[0]), self._palm_y(t_ms, hand.palm[1])
        both = poses.out(w, 8) and poses.out(w, 12)
        swaying = _speed(self._gaps, t_ms, poses.gap(p)) > CLOSING and both
        folding = _speed(self._lifts, t_ms, poses.lift(p, w))

        # Once joined the fingers may bend a little. To join they stand up, the little finger not:
        # an open palm with its fingers together means something else.
        if self._join.down:
            ready = poses.reaching(w, 8, 5, 1.0) and poses.reaching(w, 12, 9, 1.0)
        else:
            ready = both and self._pose in JOINABLE
        edge = self._join.update(self._gaps[-1][1], ready)
        if edge == "down":
            self._votes.clear()
        if self._join.down and not self._join.run:
            self._votes[poses.out(w, 16), poses.out(w, 20)] += 1
        if edge == "down":
            self._pin(t_ms, palm, hand.size, events)
        elif edge == "up":
            self._let_go(t_ms, w, events)
        elif self._join.down and not self._join.run:
            self._drag_page(palm, events)

        pointing = self._pose in POINTING
        self._settled = pointing and (self._settled or folding < SETTLED)
        still = self._join.down or edge or swaying or folding > CURLING
        following = self._settled and not still
        if following:
            u, v = self._across_reach(p[8])
            x, y = self._aim_x(t_ms, u * self._screen[0]), self._aim_y(t_ms, v * self._screen[1])
            self._follow((x, y), events)
        else:  # afterwards start from where the finger is then, not from where it was
            self._grip = None
            self._aim_x, self._aim_y = self._one_euro(), self._one_euro()
        self._remember(t_ms)
        return following

    def _closeness(self) -> float:
        if self._join.down:
            return 1.0
        if self._pose not in JOINABLE or not self._gaps:
            return 0.0
        join = self._cfg.join
        return min(1.0, max(0.0, (2 * join.release - self._gaps[-1][1]) / join.release))

    def _pin(self, t_ms: int, palm, size: float, events: list[Event]) -> None:
        """The fingers met: the cursor goes back to where it was before they began to."""
        self._joined_ms, self._joined_at, self._unit = t_ms, palm, size
        self._scroll = None
        lately = [g for g in self._gaps if g[0] >= t_ms - self._cfg.pointer.rewind_ms]
        widest = max(g for _, g in lately)
        began = max(t for t, g in lately if g > widest - 0.08)
        before = [at for t, at in self._trail if t <= began]
        at = before[-1] if before else self._trail[0][1] if self._trail else None
        if at is not None:
            self._move(at, events)

    def _drag_page(self, palm, events: list[Event]) -> None:
        if self._scroll is None:
            if dist(palm, self._joined_at) < self._cfg.join.move * self._unit:
                return
            self._scroll = Leash(SCROLL_SLACK * self._unit, palm)
        elif down := self._scroll.pull(palm)[1]:
            notches = down / self._unit * self._cfg.scroll.notches_per_palm
            events.append(Scroll(notches if self._cfg.scroll.natural else -notches))

    def _let_go(self, t_ms: int, w, events: list[Event]) -> None:
        """The fingers parted. A click only if nothing else could have been meant."""
        scrolled, self._scroll = self._scroll is not None, None
        brief = t_ms - self._joined_ms <= self._cfg.join.click_ms
        pointing = self._pose in POINTING and poses.reaching(w)
        if scrolled or not brief or not pointing or self._cursor is None:
            return
        button = self._button()
        if button is None:
            return
        at = self._cursor
        if button == "right":
            self._last_click = None
            self._move(at, events)
            events.append(Click(*at, button))
            return
        if self._last_click is not None:
            then, there = self._last_click
            if t_ms - then <= DOUBLE_CLICK_MS and dist(at, there) < SNAP_PX:
                at = there
        self._last_click = t_ms, at
        self._move(at, events)
        events.append(Click(*at))

    def _button(self) -> str | None:
        """What most frames since the fingers met say: a single one is easily misread."""
        ring = sum(n for (ring, _), n in self._votes.items() if ring)
        palm = self._votes[True, True]
        if 2 * ring < self._votes.total():
            return "left"
        return "right" if 2 * palm < ring else None

    def _follow(self, hand: tuple[float, float], events: list[Event]) -> None:
        if self._cursor is None:
            self._cursor = self._on_screen(hand)
        if self._grip is None:
            self._grip = Grip(self._cursor, hand, self._cfg.pointer.clutch_px)
            self._rest = Leash(self._cfg.pointer.steady_px, self._cursor)
        self._rest.pull(self._grip.follow(hand))
        self._move(self._rest.at, events)

    def _move(self, at: tuple[float, float], events: list[Event]) -> None:
        self._cursor = self._on_screen(at)
        pixel = round(self._cursor[0]), round(self._cursor[1])
        if pixel != self._told:
            self._told = pixel
            events.append(MoveTo(*self._cursor))

    def _remember(self, t_ms: int) -> None:
        if self._cursor is not None:
            self._trail.append((t_ms, self._cursor))
        while self._trail and self._trail[0][0] < t_ms - MEMORY_MS:
            self._trail.popleft()

    def _on_screen(self, p: tuple[float, float]) -> tuple[float, float]:
        w, h = self._screen
        return min(w - 1.0, max(0.0, p[0])), min(h - 1.0, max(0.0, p[1]))


def _speed(history: deque, t_ms: int, value: float) -> float:
    """Remember a value and say how fast it has changed lately, per ms."""
    history.append((t_ms, value))
    while history[0][0] < t_ms - MEMORY_MS:
        history.popleft()
    then, before = next(h for h in history if h[0] >= t_ms - SPEED_MS - 20)
    return abs(value - before) / (t_ms - then) if t_ms > then else 0.0
