"""Hand frames in, events out. Pure: no clock, no mouse, no screen.

ASLEEP emits nothing until an open palm is held.
POINT: the index fingertip drives the cursor, and a short dip of it clicks. So does joining index
and middle finger and letting go; with the ring finger beside them it is a right click.
Two fingers held together scroll once they leave the place where they met, and then never click.
TYPE: an open hand types with all its fingers. One that points types one key with a short dip of its
index finger, and draws words with index and middle finger held together.

One hand is in charge. A second one types and does nothing else: no cursor, no clicks, no poses.

One thread at a time: call sleep(), wake() and keyboard() from the thread that calls update(), and
carry out the events they return.
"""

from collections import Counter, deque
from dataclasses import replace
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
    Pose,
    Scroll,
)
from keymouse.habits import Habits
from keymouse.reflex import poses
from keymouse.reflex.filters import Hold, Swipe
from keymouse.reflex.keyboard import GAP_MS, JUMP, Keyboard
from keymouse.reflex.pointer import POINTING, Dip, Pointer
from keymouse.reflex.poses import Hand
from keymouse.reflex.reach import pointing_box
from keymouse.reflex.scroll import JOINABLE, Drag, Pair, Push, Tips

HOLDABLE = {Pose.PALM, Pose.FIST, Pose.SHAKA, Pose.THUMB_UP}
DOUBLE_CLICK_MS = 500  # the Windows default; the second click must land on the same few pixels
SNAP_PX = 24
JUMPS = 2  # frames after which it was the hand after all
CLOSING = 0.0008  # palm lengths per ms: faster than this two fingertips are joining or parting
CURLING = 0.003  # the same for the index finger folding in or out, which is no pointing either
SETTLED = 0.001  # after a clutch the cursor waits until the finger is this calm ...
SETTLED_MS = 250  # ... but no longer than this
SPEED_MS = 90  # ... all measured over about this long, because one frame is mostly noise
SLIP_MS = 100  # poses flicker: only what lasts longer than this ends the pointing
MEMORY_MS = 600
RESUME_MS = 500  # fingers joined again so soon after a slip go on scrolling from the same start
RESUME_NEAR = 0.5  # palm lengths; somewhere else it is a new beginning
RAISED_MS = 400  # a finger that comes up beside the other for longer than this was no click
EDGES = 0.03, 0.05  # of the picture: nearer to its edge the hand is about to be lost; well again
LOW = 1.04, 1.01  # the same for the wrist, which may hang a little below the picture
TYPED_MS = 800  # so soon after a key no swipe is meant
STAYS_MS = 100  # a hand that swipes the keyboard away is still there after this: others just leave
TYPE_TRAVEL = 1.15  # times [swipe] travel: over the keyboard a swipe must be clearer


class Reflex:
    def __init__(self, cfg: Config, screen: tuple[int, int], habits: Habits | None = None):
        """habits: how the user's ten fingers type, see habits.py. None: like anybody's."""
        self._cfg = cfg
        self._screen = screen
        self._aspect = cfg.camera.width / cfg.camera.height
        self._box = pointing_box(cfg)
        pitch = layout.Board.for_screen(*screen, cfg.halo.keyboard_scale).pitch
        self._keyboard = Keyboard(cfg, pitch, habits)
        hold = cfg.hold_ms
        awake = {Pose.FIST: hold.sleep, Pose.SHAKA: hold.keyboard, Pose.THUMB_UP: hold.find}
        self._holds = {
            Mode.ASLEEP: {Pose.PALM: hold.wake},
            Mode.POINT: awake,
            Mode.TYPE: awake,
        }
        self.mode = Mode.ASLEEP
        self._hold = Hold()
        self._pair = Pair(cfg.join)
        self._dip = Dip(cfg.tap)
        self._pointer = Pointer(cfg.pointer, screen)
        far = replace(cfg.swipe, travel=cfg.swipe.travel * TYPE_TRAVEL)
        self._swipes = {Mode.POINT: Swipe(cfg.swipe), Mode.TYPE: Swipe(far)}
        self._typed_ms: int | None = None
        self._scroll: Push | Drag | None = None  # while two fingers are joined
        self._tips: Tips | None = None
        self._last_scroll: tuple[int, Push | Drag, Tips] | None = None
        self._frame_ms = 33.0  # about how long a frame takes lately
        self._pose = Pose.OTHER
        self._t_ms: int | None = None
        self._seen_ms: int | None = None  # last frame with a hand
        self._missing = False  # no hand in the previous frame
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
        self._scroll = self._last_scroll = None
        self.mode = new
        self._forget()
        self._keyboard.reset()
        self._hold.spend()
        self._seen_ms = None
        self._missing = False
        if new is Mode.ASLEEP:
            self._pointer.forget()
        return events

    def _forget(self) -> None:
        """Drop everything learned from the hand's motion. The cursor stays where it is."""
        self._pair.reset()
        self._dip.reset()
        self._pointer.reset()
        for swipe in self._swipes.values():
            swipe.reset()
        if self._scroll is not None:
            self._last_scroll = self._t_ms or 0, self._scroll, self._tips
        self._palm: tuple[float, float] | None = None
        self._jumps = 0
        self._swiped_ms: int | None = None  # the keyboard was swiped down, if the hand stays
        self._leaving: str | None = None
        self._gaps: deque[tuple[int, float]] = deque()  # between the two fingertips
        self._lifts: deque[tuple[int, float]] = deque()  # height of the index fingertip
        self._settled = False  # the index finger has unfolded since the cursor was parked
        self._pointing_ms: int | None = None  # last frame that pointed
        self._unfolded_ms = 0
        self._votes: Counter[tuple[bool, bool]] = Counter()  # ring, little finger out
        self._joined_ms, self._joined_at = 0, (0.0, 0.0)  # when, and where the palm was
        self._moved = False  # the joined hand did not stay there
        self._scroll = self._tips = None

    # ------------------------------------------------------------ every frame

    def update(
        self, t_ms: int, hand: HandFrame | None, other: HandFrame | None = None
    ) -> tuple[list[Event], HudFrame]:
        """hand: the one in charge. other: a second one, which matters only in TYPE mode."""
        dt_ms = 0 if self._t_ms is None else max(0, t_ms - self._t_ms)
        self._t_ms = t_ms
        self._frame_ms += 0.1 * (min(dt_ms, 100) - self._frame_ms)
        mine = poses.read(hand, self._aspect)
        if mine is not None and self._slipped(t_ms, mine):
            mine = None
        if mine is None:
            events, following = self._without_hand(t_ms, dt_ms), False
        else:
            events, following = self._with_hand(t_ms, dt_ms, mine)
        writer = helper = None
        taps = []
        if self.mode is Mode.TYPE:
            both = self._cfg.typing.two_hands
            theirs = poses.read(other, self._aspect) if both else None
            taps, writer, helper = self._keyboard.update(t_ms, mine, theirs)
            events += taps
        if taps:
            self._typed_ms = t_ms
        pointing = self.mode is Mode.POINT and mine is not None
        dipping = pointing and self._dip.since is not None
        scroll = self._scroll if pointing and self._scroll and self._scroll.running else None
        near = max(self._closeness(), self._dip.depth) if pointing else 0.0
        return events, HudFrame(
            t_ms=t_ms,
            mode=self.mode,
            pose=mine.pose if mine else Pose.OTHER,
            hand=hand.image if mine else None,
            cursor=self._pointer.at,
            pen=writer.pen if writer else None,
            key=writer.key if writer else None,
            squeeze=writer.squeeze if writer else near,
            down=writer.down if writer else pointing and (self._pair.down or dipping),
            scrolling=scroll is not None,
            push=scroll.push if scroll else 0.0,
            leaving=self._leaving if mine and self.mode is not Mode.ASLEEP else None,
            hold=self._hold.progress(self._holds[self.mode]),
            parked=pointing and not following and not self._pair.down and not dipping,
            other=helper.finger() if helper else None,
            stroke=writer.stroke if writer else None,
            tips=writer.tips if writer else (),
        )

    def _with_hand(self, t_ms: int, dt_ms: int, hand: Hand) -> tuple[list[Event], bool]:
        """Events, and whether the cursor is following the finger."""
        if self._missing and t_ms - self._seen_ms > self._gap_ms():
            self._forget()
        self._missing = False
        self._pose = hand.pose
        events = self._read_hold(dt_ms, hand)
        if self.mode is not Mode.ASLEEP:
            events += self._read_swipe(t_ms, hand)
        self._palm, self._seen_ms = hand.palm, t_ms
        self._leaving = self._edge(hand)
        if self.mode is not Mode.POINT:
            return events, False
        return events, self._point(t_ms, hand, events)

    def _without_hand(self, t_ms: int, dt_ms: int) -> list[Event]:
        self._missing = True
        if self._seen_ms is None:
            self._seen_ms = t_ms
        gone_ms = t_ms - self._seen_ms
        self._hold.update(dt_ms, None, self._holds[self.mode])
        if gone_ms >= self._gap_ms():
            self._forget()
        if self.mode is not Mode.ASLEEP and gone_ms >= self._cfg.hold_ms.lost:
            return self._go(Mode.ASLEEP, "lost")
        return []

    # ------------------------------------------------------- reading the hand

    def _gap_ms(self) -> float:
        """Losing the hand for less than this changes nothing. A slow camera may lose a frame."""
        return max(GAP_MS, 2.6 * self._frame_ms)

    def _slipped(self, t_ms: int, hand: Hand) -> bool:
        """The hand is suddenly somewhere else. Believe it only when it stays there."""
        known = self._palm is not None and t_ms - self._seen_ms <= GAP_MS
        if not known or dist(hand.palm, self._palm) < JUMP:
            self._jumps = 0
            return False
        if self.mode is Mode.TYPE and self._keyboard.knows(t_ms, hand):
            self._jumps = 0  # the two hands have changed places in the list
            self._swipes[Mode.TYPE].reset()
            return False
        self._jumps += 1
        if self._jumps <= JUMPS:
            return True
        self._forget()
        return False

    def _read_hold(self, dt_ms: int, hand: Hand) -> list[Event]:
        if self._pair.down:
            self._hold.reset()
            return []
        seen = self._pose if self._pose in HOLDABLE else None
        if seen is Pose.FIST and not poses.clenched(hand.w):
            seen = None
        fired = self._hold.update(dt_ms, seen, self._holds[self.mode])
        if fired is Pose.PALM:
            return self._go(Mode.POINT, "palm")
        if fired is Pose.FIST:
            return self._go(Mode.ASLEEP, "fist")
        if fired is Pose.SHAKA:
            return self._go(Mode.POINT if self.mode is Mode.TYPE else Mode.TYPE, "shaka")
        return [FindBox(self._pointer.at)] if fired is Pose.THUMB_UP else []

    def _read_swipe(self, t_ms: int, hand: Hand) -> list[Event]:
        (x, y), size = hand.palm, hand.size
        shown = hand.pose is Pose.PALM
        if self.mode is Mode.TYPE:  # relaxed hands type like that, and travel fast between keys
            busy = self._typed_ms is not None and t_ms - self._typed_ms < TYPED_MS
            both = self._keyboard.both_open  # they lie on the keys, and move all over them
            shown = shown and not busy and not both and poses.wide_open(hand.w)
        way = self._swipes[self.mode].update(t_ms, (x / size, y / size) if shown else None)
        if way == "down" and self.mode is Mode.TYPE:
            self._swiped_ms, way = t_ms, None
        elif self._swiped_ms is not None and t_ms - self._swiped_ms >= STAYS_MS:
            way = "down"
        return self.keyboard(way == "up", "swipe") if way else []

    def _edge(self, hand: Hand) -> str | None:
        """Where the hand is about to leave the picture. Once said, it takes a little to unsay."""
        (x, y), (px, py) = hand.p[8], hand.palm
        x, px = x / self._aspect, px / self._aspect
        room = {
            "left": min(x, px),
            "right": 1 - max(x, px),
            "top": min(y, py),
        }
        if hand.p[0][1] > LOW[self._leaving == "bottom"]:
            return "bottom"
        side = min(room, key=room.get)
        return side if room[side] < EDGES[self._leaving == side] else None

    def _across_reach(self, tip: tuple[float, float]) -> tuple[float, float]:
        """A point in frame heights to 0..1 across the reach box, and somewhat beyond it."""
        (x0, x1), (y0, y1) = self._box.x, self._box.y
        u, v = (tip[0] / self._aspect - x0) / (x1 - x0), (tip[1] - y0) / (y1 - y0)
        return min(2.0, max(-1.0, u)), min(2.0, max(-1.0, v))

    # ------------------------------------------------------------ POINT mode

    def _point(self, t_ms: int, hand: Hand, events: list[Event]) -> bool:
        """Returns whether the cursor is following the finger."""
        w, p = hand.w, hand.p
        both = poses.out(w, 8) and poses.out(w, 12)
        gap, lift = poses.gap(p), poses.lift(p, w)
        swaying = _speed(self._gaps, t_ms, gap) > CLOSING and both
        folding = _speed(self._lifts, t_ms, lift)
        self._settle(t_ms, folding)

        edge = self._pair.update(t_ms, hand, gap)
        if edge == "down":
            self._votes.clear()
        if self._pair.down and not self._pair.run:
            self._votes[poses.out(w, 16), poses.out(w, 20)] += 1
        if edge == "down":
            self._meet(t_ms, hand, events)
        elif edge == "up":
            self._part(t_ms, w, events)
        elif self._pair.down and not self._pair.run:
            self._roll(t_ms, hand, events)

        if self._pair.down or edge:
            self._pointer.let_go()
            following = False
        else:
            following = self._aim(t_ms, hand, lift, folding, swaying, events)
        self._pointer.remember(t_ms)
        return following

    def _settle(self, t_ms: int, folding: float) -> None:
        """Is the finger out to point, and has it come to rest since it unfolded?"""
        if self._pose in POINTING:
            self._pointing_ms = t_ms
            if not self._settled:
                self._unfolded_ms = self._unfolded_ms or t_ms
                self._settled = folding < SETTLED or t_ms - self._unfolded_ms > SETTLED_MS
        elif self._pointing_ms is None or t_ms - self._pointing_ms > SLIP_MS:
            self._settled, self._unfolded_ms = False, 0

    def _aim(self, t_ms, hand: Hand, lift, folding, swaying, events: list[Event]) -> bool:
        """The cursor follows the finger, unless the finger is up to something else."""
        pointing = self._pose in POINTING
        if self._cfg.tap.clicks:
            was = self._dip.since
            ready = self._settled and pointing and poses.reaching(hand.w)
            clicked = self._dip.update(t_ms, hand, lift, ready)
            if self._dip.since is not None and was is None:
                events += self._pointer.back_to(self._dip.since)
            if clicked:
                self._pair.spend()
                self._click(t_ms, "left", events)
                self._pointer.let_go()
        if not self._settled or swaying or self._pointer.at is None and folding > CURLING:
            self._pointer.let_go()
            return False
        if self._dip.since is not None or folding > CURLING or not pointing:
            self._pointer.hold()
            return False
        u, v = self._across_reach(hand.p[8])
        events += self._pointer.follow(t_ms, (u * self._screen[0], v * self._screen[1]))
        return True

    def _closeness(self) -> float:
        if self._pair.down:
            return 1.0
        if self._pose not in JOINABLE or not self._gaps:
            return 0.0
        join = self._cfg.join
        return min(1.0, max(0.0, (2 * join.release - self._gaps[-1][1]) / join.release))

    def _meet(self, t_ms: int, hand: Hand, events: list[Event]) -> None:
        """The fingers met: the cursor goes back to where it was before they began to."""
        self._joined_ms, self._joined_at, self._moved = t_ms, hand.palm, False
        self._dip.reset()
        cfg, last, self._last_scroll = self._cfg, self._last_scroll, None
        self._tips = Tips()
        at = self._tips(t_ms, hand.p)
        slip = last and not self._pair.met and t_ms - last[0] < RESUME_MS
        if slip and abs(at - last[1].at) < RESUME_NEAR * hand.size:
            _, self._scroll, self._tips = last
            return
        if cfg.scroll.style == "drag":
            self._scroll = Drag(cfg.scroll, cfg.join.move, hand.size, at, self._pair.met)
        else:
            pair = self._pair
            self._scroll = Push(cfg.scroll, hand.size, t_ms, at, pair.met, pair.raised)
        lately = [g for g in self._gaps if g[0] >= t_ms - cfg.pointer.rewind_ms]
        widest = max(g for _, g in lately)
        events += self._pointer.back_to(max(t for t, g in lately if g > widest - 0.08))

    def _roll(self, t_ms: int, hand: Hand, events: list[Event]) -> None:
        if dist(hand.palm, self._joined_at) > self._cfg.join.move * hand.size:
            self._moved = True
        if notches := self._scroll.update(t_ms, self._tips(t_ms, hand.p)):
            scroll = self._cfg.scroll
            # Dragged, the page goes with the fingers. Pushed, fingers held down run down the list.
            along = scroll.natural == (scroll.style == "drag")
            events.append(Scroll(notches if along else -notches))

    def _part(self, t_ms: int, w, events: list[Event]) -> None:
        """The fingers parted. A click only if nothing else could have been meant."""
        moved = self._moved or self._scroll.ever
        self._last_scroll, self._scroll = (t_ms, self._scroll, self._tips), None
        limit = min(self._cfg.join.click_ms, RAISED_MS if self._pair.raised else 1 << 30)
        brief = t_ms - self._joined_ms <= limit
        pointing = self._pose in POINTING and poses.reaching(w)
        if self._pair.met and brief and pointing and not moved and (button := self._button()):
            self._click(t_ms, button, events)

    def _click(self, t_ms: int, button: str, events: list[Event]) -> None:
        at = self._pointer.at
        if at is None:
            return
        if button == "right":
            self._last_click = None
        else:
            if self._last_click is not None:
                then, there = self._last_click
                if t_ms - then <= DOUBLE_CLICK_MS and dist(at, there) < SNAP_PX:
                    at = there
            self._last_click = t_ms, at
        events += self._pointer.move(at)
        events.append(Click(*at, button))

    def _button(self) -> str | None:
        """What most frames since the fingers met say: a single one is easily misread."""
        ring = sum(n for (ring, _), n in self._votes.items() if ring)
        palm = self._votes[True, True]
        if 2 * ring < self._votes.total():
            return "left"
        return "right" if 2 * palm < ring else None


def _speed(history: deque, t_ms: int, value: float) -> float:
    """Remember a value and say how fast it has changed lately, per ms."""
    history.append((t_ms, value))
    while history[0][0] < t_ms - MEMORY_MS:
        history.popleft()
    then, before = next(h for h in history if h[0] >= t_ms - SPEED_MS - 20)
    return abs(value - before) / (t_ms - then) if t_ms > then else 0.0
