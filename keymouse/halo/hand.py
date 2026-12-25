"""Your hand as a constellation, and the ring that shows where it points."""

import math

import numpy as np
from PySide6.QtGui import QColor

from keymouse.contracts import Finger, Pose
from keymouse.halo import theme
from keymouse.halo.theme import AURUM, EMBER, FROST, Follow, Ramp, clamp, smooth

INDEX, MIDDLE = 8, 12
TIPS = (4, 8, 12, 16, 20)
PALM = [0, 5, 9, 13, 17]
BONES = np.array(
    [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11)]
    + [(11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19)]
    + [(19, 20)]
)
PALM_SHARE = 0.46  # wrist to middle knuckle, as a share of an open hand's height
GAP = 6.0  # like on a star chart, the lines stop short of the stars
GATHER_MS = 380.0
FOLD_MS = 420.0
STILL_PX = 7.0


def _scatter() -> np.ndarray:
    """Where each star waits before there is a hand: a loose spiral, the same every time."""
    i = np.arange(21)
    angle = i * 2.39996 + 0.7
    radius = 95 + 150 * ((i * 0.618) % 1)
    return np.stack([np.cos(angle) * radius, np.sin(angle) * radius * 0.8], axis=1)


SCATTER = _scatter()


def constellation(scene, pts: np.ndarray, bones: float, stars, size: float = 1.0) -> None:
    """Draw 21 points as a hand. bones and stars: how bright. size: smaller stars, closer lines."""
    a, b = pts[BONES[:, 0]], pts[BONES[:, 1]]
    d = b - a
    length, gap = np.hypot(*d.T), GAP * size
    keep = length > gap * 2 + 2 * size
    if bones > 0 and keep.any():
        cut = d[keep] / length[keep, None] * gap
        ends = np.concatenate([a[keep] + cut, b[keep] - cut], axis=1)
        scene.lines(ends, FROST, 1.15, 0.62 * bones)
    cores = [3.0 if i == INDEX else 2.0 if i in TIPS else 1.4 for i in range(21)]
    scene.points([theme.star(FROST, core * size, scene.dpr) for core in cores], pts, stars)


class Ghost:
    """21 stars and thin lines. Never the camera image."""

    def __init__(self, height_px: float, aspect: float, dpr: float, whole: bool = False):
        """whole: the stars are in place already, so that it only fades in and out."""
        self._height, self._aspect, self.dpr = height_px, aspect, dpr
        self._scale: float | None = None  # screen pixels per image height
        self._hold = np.zeros(2)  # from the tip of the index finger to the palm
        self._joints = Follow()  # relative to the palm
        self._palm = Follow()
        self._seen = Ramp()
        self._gather = Ramp(float(whole))
        self._folding = False

    def palm(self, now: float) -> np.ndarray | None:
        """Where letters come from and go back to."""
        return None if self._palm.goal is None else self._palm.at(now)

    def see(self, hand, at, squeeze: float, now: float, glide_ms=0.0, steps=Follow.STEPS) -> None:
        """Place the hand so that the tip of the index finger is at `at`.

        Joining two fingers or tapping moves the fingers, not the palm. So the palm keeps the
        distance it had before, and you see the finger dip.
        """
        flat = hand[:, :2] * (self._aspect, 1.0)
        # Knuckle width stands in when the palm is tilted away from the camera.
        reach = max(math.dist(flat[0], flat[9]), 1.2 * math.dist(flat[5], flat[17]), 1e-3)
        fit = self._height * PALM_SHARE / reach
        palm = flat[PALM].mean(axis=0)
        hold = palm - flat[INDEX]
        if self._scale is None or self._seen.at(now) == 0:
            self._scale, self._hold = fit, hold * fit
            self._joints, self._palm = Follow(), Follow()
        self._scale += (fit - self._scale) * 0.12
        follow = 0.03 + 0.25 * (1 - clamp(squeeze)) ** 4
        self._hold = self._hold + (hold * self._scale - self._hold) * follow
        self._joints.aim(self._calm((flat - palm) * self._scale), now, steps=steps)
        self._palm.aim(np.asarray(at) + self._hold, now, glide_ms, steps)

    def _calm(self, joints: np.ndarray) -> np.ndarray:
        """Hand points tremble by a pixel or two at rest. Only what is more than that is motion."""
        if self._joints.goal is None:
            return joints
        step = joints - self._joints.goal
        far = np.hypot(*step.T)[:, None]
        return self._joints.goal + step * (0.25 + 0.75 * smooth(far / STILL_PX))

    def show(self, strength: float, now: float) -> None:
        self._seen.to(strength, 220, now)

    def assemble(self, share: float, now: float) -> None:
        """How much of the constellation has found its place, 0..1."""
        if share > 0:
            self._folding = False
        if not self._folding:
            self._gather.to(share, GATHER_MS, now)

    def fold(self, now: float) -> None:
        """Everything goes back into the palm."""
        self._folding = True
        self._gather.to(0.0, FOLD_MS, now)
        self._seen.to(0.0, FOLD_MS * 1.6, now)

    def moving(self, now: float) -> bool:
        parts = (self._seen, self._gather, self._joints, self._palm)
        return self._seen.at(now) + self._seen.goal > 0 and any(p.moving(now) for p in parts)

    def draw(self, scene, now: float) -> None:
        seen, gather = self._seen.at(now), self._gather.at(now)
        if self._joints.goal is None or seen <= 0 or gather <= 0:
            return
        joints, palm = self._joints.at(now), self._palm.at(now)
        if self._folding:
            home = joints * float(smooth(gather))
            lit = np.full(21, clamp(gather * 3))
        else:
            # Nearer stars arrive first, each on its own slightly curved way in.
            order = np.argsort(np.argsort(np.hypot(*SCATTER.T))) / 20
            g = smooth(gather * 1.5 - 0.5 * order)[:, None]
            swirl = SCATTER[:, ::-1] * (0.45, -0.45) * np.sin(g * math.pi)
            home = joints + SCATTER * (1 - g) + swirl * (1 - g)
            lit = np.clip(gather * 4 - order, 0, 1) * (0.45 + 0.55 * g[:, 0])
        pts = home + palm
        bones = clamp(gather * 3 - 2 if not self._folding else gather)
        constellation(scene, pts, seen * bones, seen * lit)
        if self._folding:
            flash = math.sin(math.pi * clamp(1 - gather)) ** 2 * clamp(2.2 - gather * 2.2)
            scene.sprite(theme.glow(FROST, 26, self.dpr), *palm, flash, add=True)


HOLD_INKS = {Pose.FIST: EMBER, Pose.THUMB_UP: AURUM, Pose.SHAKA: AURUM}
TURN = 5760  # Qt counts sixteenths of a degree


class Ring:
    """Two arcs that turn and close like an iris as two fingers meet or one taps, then snap shut."""

    OPEN, SHUT = 17.0, 7.5
    SNAP_MS = 190.0

    def __init__(self, dpr: float):
        self.dpr = dpr
        self._at = Follow()
        self._closed = Follow()
        self._seen = Ramp()
        self._down = Ramp()
        self._hold = Follow()
        self._hold_ink = FROST
        self._snap_t0 = -math.inf
        self._ink = FROST

    def at(self, now: float) -> np.ndarray | None:
        return None if self._at.goal is None else self._at.at(now)

    def aim(self, at, now: float, glide_ms: float = 0.0, steps: int = Follow.STEPS) -> None:
        if self._seen.at(now) == 0:
            self._at = Follow()
        self._at.aim(at, now, glide_ms, steps)

    def show(self, strength: float, now: float) -> None:
        self._seen.to(strength, 160, now)

    def squeeze(self, closed: float, down: bool, ink: QColor, now: float) -> None:
        if down and not self._down.goal:
            self._snap_t0 = now
        self._down.to(float(down), 70, now)
        self._closed.aim([clamp(closed)], now)
        self._ink = ink

    def charge(self, hold: tuple[Pose, float] | None, now: float) -> None:
        """The arc that fills while a pose is held."""
        if hold:
            self._hold_ink = HOLD_INKS.get(hold[0], FROST)
        self._hold.aim([clamp(hold[1]) if hold else 0.0], now, 0 if hold else 60)

    def moving(self, now: float) -> bool:
        parts = (self._at, self._closed, self._seen, self._down, self._hold)
        return any(p.moving(now) for p in parts) or now - self._snap_t0 < self.SNAP_MS

    def draw(self, scene, now: float, hold_at=None) -> None:
        """hold_at: where to charge when there is no ring yet, i.e. asleep."""
        hold = float(self._hold.at(now)[0]) if self._hold.goal is not None else 0.0
        seen = self._seen.at(now)
        if seen > 0 and self._at.goal is not None and self._closed.goal is not None:
            self._draw_iris(scene, *self._at.at(now), seen, now)
            hold_at = self._at.at(now)
        if hold > 0.02 and hold_at is not None:
            ink, spin = self._hold_ink, int(-hold * TURN)
            scene.arcs(*hold_at, 29.0, [(1440, spin)], ink, 1.8, 0.35 + 0.65 * hold)
            angle = math.pi / 2 - hold * 2 * math.pi
            x, y = hold_at[0] + 29 * math.cos(angle), hold_at[1] - 29 * math.sin(angle)
            scene.sprite(theme.star(ink, 2.0, self.dpr), x, y, clamp(hold * 6))

    def _draw_iris(self, scene, x: float, y: float, seen: float, now: float) -> None:
        closed, down = float(self._closed.at(now)[0]), self._down.at(now)
        snap = clamp((now - self._snap_t0) / self.SNAP_MS)
        shut = max(closed * 0.86, down)
        radius = self.OPEN + (self.SHUT - self.OPEN) * shut
        radius -= 2.0 * math.sin(snap * math.pi) * (1 - snap)  # bites a little too far, then rests
        gap = int(1100 * (1 - shut))
        turn = int(720 + 1300 * shut)
        arcs = [(turn + gap // 2 + k, TURN // 2 - gap) for k in (0, TURN // 2)]
        alpha = seen * (0.6 + 0.4 * shut)
        scene.arcs(x, y, radius, arcs, self._ink, 1.5 + 0.9 * down, alpha)
        scene.sprite(theme.star(self._ink, 1.5, self.dpr), x, y, seen * (0.55 + 0.45 * shut))
        if snap < 1:
            flash = (1 - snap) ** 2 * seen
            scene.sprite(theme.glow(self._ink, 30, self.dpr), x, y, flash * 0.8, add=True)


class Second:
    """The other hand at the keyboard. It looks like the first one, and comes and goes quietly."""

    def __init__(self, height_px: float, aspect: float, dpr: float):
        self._ghost, self._ring = Ghost(height_px, aspect, dpr, whole=True), Ring(dpr)
        self._missed = True
        self.key: str | None = None

    def read(self, finger: Finger | None, board, now: float) -> None:
        """One camera frame. A single one without the hand is a slip of the tracker."""
        # An open hand has no pen: its fingertips are drawn, or it has not settled yet.
        there = finger is not None and finger.pen is not None
        if not there or not (np.isfinite(finger.hand).all() and np.isfinite(finger.pen).all()):
            if self._missed:
                self.leave(now)
            self._missed = True
            return
        self._missed, self.key = False, finger.key
        at = board.to_screen(finger.pen)
        self._ghost.see(finger.hand, at, finger.squeeze, now)
        self._ghost.show(0.7, now)
        self._ring.aim(at, now)
        self._ring.squeeze(finger.squeeze, finger.down, FROST, now)
        self._ring.show(1.0, now)

    def leave(self, now: float) -> None:
        self.key = None
        self._ghost.show(0.0, now)
        self._ring.show(0.0, now)

    def pen(self, now: float) -> np.ndarray | None:
        """Where its ring is on screen, None when it is not there."""
        return None if self.key is None else self._ring.at(now)

    def moving(self, now: float) -> bool:
        return self._ghost.moving(now) or self._ring.moving(now)

    def draw(self, scene, now: float) -> None:
        self._ghost.draw(scene, now)
        self._ring.draw(scene, now)


class Outline:
    """The text box that was found, traced once so that you see where your words will go."""

    MS = 900.0

    def __init__(self, left: float, top: float, right: float, bottom: float, now: float):
        self._ends = [(left, top, right, top), (right, top, right, bottom),
                      (right, bottom, left, bottom), (left, bottom, left, top)]  # fmt: skip
        self._t0, self.end = now, now + self.MS

    def draw(self, scene, now: float) -> None:
        u = (now - self._t0) / self.MS
        scene.lines(self._ends, AURUM, 2.0, clamp(u * 8) * (1 - float(smooth(u))))


class Pulse:
    """One quiet circle leaving the place you clicked."""

    MS = 280.0

    def __init__(self, x: float, y: float, now: float):
        self._at, self._t0 = (x, y), now
        self.end = now + self.MS

    def draw(self, scene, now: float) -> None:
        u = (now - self._t0) / self.MS
        if u < 0:  # the second ring of a right click is still to come
            return
        x, y = self._at
        scene.arcs(x, y, 8 + 20 * theme.ease_out(u), [(0, TURN)], FROST, 1.6 - u, (1 - u) ** 1.5)


def _arrow(scene, tip, way: tuple[float, float], size: float, ink: QColor, alpha: float) -> None:
    """A chevron with its point at `tip`, pointing along `way` (a unit vector)."""
    (x, y), (dx, dy) = tip, way
    back = x - dx * size, y - dy * size
    wings = [(back[0] - dy * size * k, back[1] + dx * size * k) for k in (1.1, -1.1)]
    scene.lines([(x, y, *wing) for wing in wings], ink, 2.0, alpha)


class Push:
    """Scrolling: chevrons over or under the ring, more of them the faster it runs."""

    def __init__(self):
        self._push = Follow()

    def set(self, push: float, now: float) -> None:
        if not math.isfinite(push):
            push = 0.0
        self._push.aim([max(-1.0, min(1.0, push))], now)

    def moving(self, now: float) -> bool:
        return self._push.moving(now)

    def draw(self, scene, now: float, ring) -> None:
        if self._push.goal is None or ring is None:
            return
        push = float(self._push.at(now)[0])
        way = -1.0 if push > 0 else 1.0
        for i in range(3):
            strength = clamp(abs(push) * 3.2 - i + 0.2)
            if abs(push) > 0.01 and strength > 0:
                tip = float(ring[0]), float(ring[1]) + way * (32 + 9 * i)
                _arrow(scene, tip, (0.0, way), 6.0, AURUM, 0.95 * strength)


class Edge:
    """The hand is about to leave the camera's picture: a light on that side, and the way back."""

    # The light's place as a share of the screen, and the way back into the picture.
    SIDES = {
        "left": ((0.0, 0.5), (1.0, 0.0)),
        "right": ((1.0, 0.5), (-1.0, 0.0)),
        "top": ((0.5, 0.0), (0.0, 1.0)),
        "bottom": ((0.5, 1.0), (0.0, -1.0)),
    }

    def __init__(self, size: tuple[float, float], dpr: float):
        self._size, self.dpr = size, dpr
        self._side: str | None = None
        self._seen = Ramp()

    def set(self, side: str | None, now: float) -> None:
        if side in self.SIDES:
            self._side = side
            self._seen.to(1.0, 160, now)
        else:
            self._seen.to(0.0, 320, now)

    def moving(self, now: float) -> bool:
        return self._seen.moving(now)

    def draw(self, scene, now: float) -> None:
        seen = self._seen.at(now)
        if seen <= 0 or self._side is None:
            return
        (u, v), (dx, dy) = self.SIDES[self._side]
        x, y = u * self._size[0], v * self._size[1]
        glow = theme.glow(AURUM, 44, self.dpr)
        for k in range(-3, 4):  # along the edge, brightest in the middle
            along = x + dy * k * 62, y + dx * k * 62
            scene.sprite(glow, *along, seen * (0.75 - 0.17 * abs(k)), add=True)
        for i in range(2):
            _arrow(scene, (x + dx * (34 + 14 * i), y + dy * (34 + 14 * i)), (dx, dy), 10.0, AURUM,
                   seen * (0.95 - 0.35 * i))  # fmt: skip


class Tips:
    """The fingertips of open hands: one light for each finger, on the key it is over."""

    RADIUS = 9.0

    def __init__(self, dpr: float):
        self.dpr = dpr
        self._at = [Follow() for _ in range(10)]
        self._seen = [Ramp() for _ in range(10)]
        self._down = [Ramp() for _ in range(10)]
        self._missed = [0] * 10
        self.keys: frozenset[str] = frozenset()  # under a finger that is going down

    def read(self, tips, board, now: float) -> None:
        """One camera frame: the fingertips of both hands."""
        there = {t.finger: t for t in tips if 0 <= t.finger < 10 and np.isfinite(t.at).all()}
        self.keys = frozenset(t.key for t in there.values() if t.down and t.key)
        for f in range(10):
            tip = there.get(f)
            if tip is None:
                self._missed[f] += 1
                if self._missed[f] > 1:  # a single frame is a slip of the tracker
                    self._seen[f].to(0.0, 200, now)
                continue
            self._missed[f] = 0
            if self._seen[f].at(now) == 0:
                self._at[f] = Follow()
            self._at[f].aim(board.to_screen(tip.at), now)
            self._seen[f].to(1.0, 160, now)
            self._down[f].to(float(tip.down), 60, now)

    def leave(self, now: float) -> None:
        self.keys = frozenset()
        for seen in self._seen:
            seen.to(0.0, 200, now)

    def pens(self, now: float) -> list[np.ndarray]:
        """Where they are on screen."""
        return [
            at.at(now)
            for at, seen in zip(self._at, self._seen, strict=True)
            if at.goal is not None and seen.goal > 0
        ]

    def moving(self, now: float) -> bool:
        return any(p.moving(now) for p in (*self._at, *self._seen, *self._down))

    def draw(self, scene, now: float) -> None:
        for at, seen, down in zip(self._at, self._seen, self._down, strict=True):
            strength = seen.at(now)
            if at.goal is None or strength <= 0:
                continue
            (x, y), pressed = at.at(now), down.at(now)
            ink = theme.mix(FROST, AURUM, pressed)
            radius = self.RADIUS * (1 - 0.35 * pressed)
            scene.arcs(x, y, radius, [(0, TURN)], ink, 1.3 + pressed, strength * 0.75)
            scene.sprite(theme.star(FROST, 1.6, self.dpr), x, y, strength)
