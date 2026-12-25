"""Everything you read: the floating letters, the word orbs, the suggestion and the quiet line."""

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainterPath, QPainterPathStroker, QPixmap

from keymouse import layout
from keymouse.halo import theme
from keymouse.halo.theme import AURUM, EMBER, FROST, SCRIM, Follow, Ramp, clamp, settle, smooth

HOMES = layout.PAD
NAMES = list(HOMES)
SPOTS = np.array([HOMES[n] for n in NAMES])

STAGGER_MS = 8.0
FLIGHT_MS = 430.0
FOLD_PACE = 0.62  # going home is quicker than coming out

KEY_PX = 0.36  # sizes of type, in key widths
WORD_PX = 0.42
ORB_PX = 0.27
STRIP_PX = 0.32
WHISPER_PX = 0.29
NOTICE_PX = 0.23


def _hairline(width: float, *strokes: list[tuple[float, float]]) -> QPainterPath:
    pen = QPainterPathStroker()
    pen.setWidth(width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    path = QPainterPath()
    for points in strokes:
        path.moveTo(*points[0])
        for q in points[1:]:
            path.lineTo(*q)
    return pen.createStroke(path).simplified()


def _spark(r: float) -> QPainterPath:
    """The four-pointed star that starts a spell."""
    path = QPainterPath(QPointF(0, -r))
    for x, y in ((r, 0), (0, r), (-r, 0), (0, -r)):
        path.quadTo(0, 0, x, y)
    return path


def glyph(name: str, pitch: float) -> QPainterPath:
    u, thin = pitch, max(1.4, pitch * 0.021)
    if name == layout.STAR:
        return _spark(u * 0.23)
    if name == layout.SHIFT:
        roof = [(-0.2 * u, 0.0), (0, -0.2 * u), (0.2 * u, 0.0)]
        return _hairline(thin, roof, [(0, -0.18 * u), (0, 0.17 * u)])
    if name == layout.SPACE:
        half = layout.SPACE_HALF_WIDTH * u * 0.92
        return _hairline(thin, [(-half, 0), (half, 0)])
    if name == layout.ENTER:
        bend = [(0.2 * u, -0.15 * u), (0.2 * u, 0.06 * u), (-0.2 * u, 0.06 * u)]
        head = [(-0.09 * u, -0.05 * u), (-0.2 * u, 0.06 * u), (-0.09 * u, 0.17 * u)]
        return _hairline(thin, bend, head)
    if name == layout.DELETE:
        head = [(-0.09 * u, -0.13 * u), (-0.22 * u, 0), (-0.09 * u, 0.13 * u)]
        cross = [(0.05 * u, -0.07 * u), (0.19 * u, 0.07 * u)]
        return _hairline(thin, head, cross, [(0.05 * u, 0.07 * u), (0.19 * u, -0.07 * u)])
    return theme.text_path(name, theme.KEY, u * KEY_PX)


CLOUD_AT = (4.5, 1.0)  # its middle, in key space


def _cloud(board: layout.Board, dpr: float) -> QPixmap:
    """One soft shade shaped like the keyboard itself, so letters read on a white window."""
    left, top, right, bottom = -1.7, -2.3, 10.7, 4.3
    unit = board.pitch * dpr
    w, h = round((right - left) * unit), round((bottom - top) * unit)
    x = np.linspace(left, right, w, dtype=np.float32)
    y = np.linspace(top, bottom, h, dtype=np.float32)
    field = np.zeros((h, w), np.float32)
    for name, (kx, ky) in HOMES.items():
        wide = layout.SPACE_HALF_WIDTH * 0.8 if name == layout.SPACE else 0
        dx = np.clip(np.abs(x - kx) - wide, 0, None)
        field += np.outer(np.exp(-((y - ky) ** 2) / 0.34), np.exp(-(dx**2) / 0.50))
    # Reaches zero before the edge of the sprite, or its outline would show on white.
    a = np.clip(1 - np.exp(-1.5 * field) - 0.02, 0, None)[..., None] * theme.SCRIM_MAX
    return theme.to_pixmap(np.concatenate([theme.rgb(SCRIM) * a, a], axis=2))


class Keyboard:
    """Letters hanging in the air. They come out of the palm and go back into it."""

    def __init__(self, board: layout.Board, dpr: float):
        self.dpr = dpr
        self._open = Ramp()  # in milliseconds of flight, for the last letter to arrive
        self._shifted = False
        self._warm = np.full(len(NAMES), -math.inf)  # when a sweep last went through
        self._from = np.array(board.to_screen((4.5, 3.0)))
        self.move(board)

    def move(self, board: layout.Board) -> None:
        """Hang the same letters somewhere else. The size must stay: they are baked."""
        self.board = board
        self._homes = np.array([board.to_screen(s) for s in SPOTS])
        self._still: list | None = None

    def bake(self) -> None:
        """Do this ahead of time: it takes a tenth of a second."""
        self._cloud = _cloud(self.board, self.dpr)
        self._ink = []
        for name in NAMES:
            path = glyph(name, self.board.pitch)
            hot = EMBER if name == layout.DELETE else AURUM
            self._ink.append(
                (
                    theme.bake(path, FROST, self.dpr),
                    theme.bake(path, FROST, self.dpr, bloom=0.75),
                    theme.bake(path, hot, self.dpr, bloom=1.0),
                )
            )

    def show(self, on: bool, palm, now: float) -> None:
        if on == bool(self._open.goal):
            return
        if palm is not None:
            self._from = np.asarray(palm)
        if self._open.at(now) == 0:  # nearest letters leave the palm first
            rank = np.argsort(np.argsort(np.hypot(*(self._homes - self._from).T), kind="stable"))
            self._delay = rank * STAGGER_MS
        full = STAGGER_MS * (len(NAMES) - 1) + FLIGHT_MS
        self._open.to(full if on else 0.0, 1.0 if on else FOLD_PACE, now)

    def follow(self, palm) -> None:
        """Letters in flight keep an eye on the hand."""
        if palm is not None:
            self._from = np.asarray(palm)

    def sweep(self, points: np.ndarray, now: float) -> None:
        """Gild every key this piece of a sweep goes through."""
        if len(points):
            d = np.hypot(*(SPOTS[:, None] - points[None]).transpose(2, 0, 1)).min(axis=1)
            self._warm[d < 0.42] = now

    def understood(self, word: str, now: float) -> None:
        """Only the letters that were meant stay gold for a moment."""
        meant = np.array([n in word for n in NAMES])
        self._warm = np.where(meant, now, np.minimum(self._warm, now - 500))

    def tap(self, key: str, now: float) -> None:
        if key in HOMES:
            self._warm[NAMES.index(key)] = now

    def shift(self, on: bool) -> None:
        self._shifted = on

    def cool(self) -> None:
        self._warm[:] = -math.inf
        self._shifted = False

    def lit(self, name: str) -> QPixmap:
        return self._ink[NAMES.index(name)][2]

    def out(self, now: float) -> float:
        """How far the letters have come out, 0..1."""
        return self._open.at(now) / (STAGGER_MS * (len(NAMES) - 1) + FLIGHT_MS)

    def moving(self, now: float) -> bool:
        lit = self._open.at(now) > 0 and now - self._warm.max() < 1800
        return self._open.moving(now) or bool(lit)

    def draw(self, scene, now: float, pens=(), on=(), space: float = 0.0) -> None:
        """pens: where the fingers are, in key widths. on: the keys a tap would type now. They
        must stand out from their neighbours at a glance. space: how golden the space bar is."""
        clock = self._open.at(now)
        if clock <= 0:
            return
        x, y = self.board.to_screen(CLOUD_AT)
        scene.sprite(self._cloud, x, y, float(smooth(self.out(now) * 1.4)), snap=True)
        near = np.zeros(len(NAMES))
        for pen in pens:
            glow = 0.35 * np.exp(-((np.hypot(*(SPOTS - np.asarray(pen)).T) / 0.95) ** 2))
            near = np.maximum(near, glow)
        for key in on:
            if key in HOMES:
                near[NAMES.index(key)] = 1.0
        gold = np.exp(-(now - self._warm) / 420)
        bar = NAMES.index(layout.SPACE)
        gold[bar] = max(gold[bar], space)
        if self._shifted:
            gold[NAMES.index(layout.SHIFT)] = 1.0
        busy = range(len(NAMES))
        if not self._open.moving(now):  # most keys just hang there, the same in every frame
            glows = (near > 0.03) | (gold > 0.02)
            still = self._at_rest(scene)
            scene.marks += [still[i] for i in np.flatnonzero(~glows)]
            busy = np.flatnonzero(glows)
        for i in busy:
            base, lit, hot = self._ink[i]
            t = clamp((clock - self._delay[i]) / FLIGHT_MS)
            if t <= 0:
                continue
            x, y = self._homes[i]
            scale = 1.18 if NAMES[i] in on else 1.0
            if t < 1:
                k = settle(t)
                way = self._homes[i] - self._from
                bow = math.sin(math.pi * t) * 0.16 * (1 - t)
                x, y = self._from + way * k + (-way[1] * bow, way[0] * bow)
                scale = 0.3 + 0.7 * k
            there, g = clamp(t * 2.2), round(float(gold[i]), 2)
            n = round(float(near[i]), 2) * (1 - g)
            snap = t >= 1
            scene.sprite(base, x, y, there * (0.80 - 0.5 * g), scale, snap=snap)
            if n > 0.03:
                scene.sprite(lit, x, y, there * n, scale, snap=snap)
            if g > 0.02:
                scene.sprite(hot, x, y, there * g, scale, snap=snap)

    def _at_rest(self, scene) -> list:
        """The marks of all keys that nothing happens to."""
        if self._still is None:
            blank = type(scene)(self.dpr)
            for (base, _, _), (x, y) in zip(self._ink, self._homes, strict=True):
                blank.sprite(base, x, y, 0.80, snap=True)
            self._still = blank.marks
        return self._still


def fit(text: str, style: str, px: float, room: float) -> tuple[str, float]:
    """Shrink a long text into its room; past the limits of the eye, drop its middle."""
    smallest = min(px, max(12.0, px * 0.5))
    width = theme.text_width(text, style, px)
    if width <= room:
        return text, px
    px = max(smallest, math.floor(px * room / width))
    keep = len(text)
    while theme.text_width(text, style, px) > room and keep > 4:
        keep -= 1
        text = text[: (keep + 1) // 2].rstrip() + "…" + text[-(keep // 2) :].lstrip()
    return text, px


class Place:
    """One word of the strip. A new word fades in where the old one fades out."""

    TURN_MS = 130.0

    def __init__(self, at: tuple[float, float]):
        self.at = at
        self.text = ""
        self._was = ("", 0.0, 0.0)  # the word before: its text, gold and strength at the time
        self._t0 = self._tapped = -math.inf
        self._gold = Ramp()
        self._there = Ramp()

    def say(self, text: str, chosen: bool, now: float) -> None:
        if text != self.text:
            self._was = self.text, self._shine(now), self._new(now)
            self.text, self._t0, self._tapped = text, now, -math.inf
            self._there.to(float(bool(text)), 180, now)
            self._gold = Ramp(float(chosen))
        self._gold.to(float(chosen), self.TURN_MS, now)

    def tap(self, now: float) -> None:
        self._tapped = now

    def gold(self, now: float) -> float:
        return self._gold.at(now) * self._there.at(now)

    def _shine(self, now: float) -> float:
        return max(self._gold.at(now), math.exp(-(now - self._tapped) / 420))

    def _new(self, now: float) -> float:
        return float(smooth((now - self._t0) / self.TURN_MS))

    def moving(self, now: float) -> bool:
        return (
            now - self._t0 < self.TURN_MS
            or now - self._tapped < 1800
            or self._gold.moving(now)
            or self._there.moving(now)
        )

    def words(self, now: float) -> list[tuple[str, float, float]]:
        """What to draw: text, gold and strength."""
        new, (old, gold, left) = self._new(now), self._was
        both = [(old, gold, left * (1 - new)), (self.text, self._shine(now), new)]
        return [w for w in both if w[0] and w[2] > 0]

    def there(self, now: float) -> float:
        return self._there.at(now)


class Strip:
    """Up to three words above the digits, to tap like keys. Gold is what space will type."""

    ROOM = 2.62  # key widths for a word, of the 3 from one place to the next

    def __init__(self, board: layout.Board, dpr: float):
        self.dpr = dpr
        self._places = {name: Place((0, 0)) for name in layout.SLOTS}
        self._composing = False
        self.move(board)

    def move(self, board: layout.Board) -> None:
        self.board = board
        for name, place in self._places.items():
            place.at = board.to_screen(layout.SLOTS[name])

    def say(self, options: tuple[str, ...], chosen: int | None, now: float) -> None:
        for i, place in enumerate(self._places.values()):
            place.say(options[i] if i < len(options) else "", i == chosen, now)

    def compose(self, on: bool) -> None:
        """The golden word is still being typed: it gets a caret."""
        self._composing = on

    def outline(self, word: str, n: int) -> np.ndarray:
        """This word as n points on screen, where the strip shows it, or in its first place."""
        shown = (p for p in self._places.values() if p.text == word)
        place = next(shown, next(iter(self._places.values())))
        room = self.ROOM * self.board.pitch
        text, px = fit(word or "-", theme.WORD, self.board.pitch * STRIP_PX, room)
        return theme.outline(theme.text_path(text, theme.WORD, px), n) + place.at

    def tap(self, name: str, now: float) -> None:
        if name in self._places:
            self._places[name].tap(now)

    def gold(self, now: float) -> float:
        """How sure it is that space will type one of these words."""
        return max(place.gold(now) for place in self._places.values())

    def moving(self, now: float) -> bool:
        return any(place.moving(now) for place in self._places.values())

    def draw(self, scene, now: float, seen: float, on=()) -> None:
        """seen: how much of the keyboard is there. on: the keys a tap would type now."""
        pitch, dpr = self.board.pitch, self.dpr
        # Two neighbouring shades add up to an even one where they meet.
        shade = theme.veil(round(pitch * 1.95), round(pitch * 0.56), dpr, theme.LINE_SCRIM)
        for place in self._places.values():
            scene.sprite(shade, *place.at, seen * place.there(now), snap=True)
        for name, place in self._places.items():
            lit = name in on
            for text, gold, alpha in place.words(now):
                self._word(scene, *place.at, text, gold, seen * alpha, lit)
            if self._composing and place.text and place.gold(now) > 0.5:
                style = theme.WORD, pitch * STRIP_PX
                text, px = fit(place.text, *style, self.ROOM * pitch)
                x = place.at[0] + theme.text_width(text, theme.WORD, px) / 2 + 5
                line = [(x, place.at[1] - pitch * 0.2, x, place.at[1] + pitch * 0.2)]
                scene.lines(line, AURUM, 2.0, seen * place.there(now))
            if lit and place.text:
                x, y = place.at[0], place.at[1] + pitch * 0.30
                ends = [(x - pitch * 0.3, y, x + pitch * 0.3, y)]
                scene.lines(ends, FROST, 1.8, seen * place.there(now))

    def _word(self, scene, x, y, text: str, gold: float, alpha: float, lit: bool) -> None:
        # Measured in the wider style, so that a word keeps its size when it turns gold.
        text, px = fit(text, theme.WORD, self.board.pitch * STRIP_PX, self.ROOM * self.board.pitch)
        scale = 1.1 if lit else 1.0
        if gold < 1:
            white = theme.word(FROST, text, theme.KEY, px, 0.75 if lit else 0.0, self.dpr)
            scene.sprite(white, x, y, alpha * (1 - gold) * (1 if lit else 0.8), scale, snap=True)
        if gold > 0.02:
            warm = theme.word(AURUM, text, theme.WORD, px, 0.55, self.dpr)
            scene.sprite(warm, x, y, alpha * gold, scale, snap=True)


class Undo:
    """A word was changed: next to the delete key stands what that key would bring back."""

    IN_MS, STAY_MS, OUT_MS = 220.0, 3600.0, 420.0
    OWN_TAP_MS = 60.0  # the tap that finished the word is reported together with the change

    def __init__(self, board: layout.Board, width: float, old: str, key: QPixmap, dpr, now):
        """width: of the screen. key: the delete key, lit."""
        self.dpr, self._pitch, self._delete = dpr, board.pitch, key
        x, y = board.to_screen(layout.SPECIALS[layout.DELETE])
        self._key = x, y
        left = x + board.pitch * 0.72
        room = min(board.pitch * 3.2, width - left - 16)
        self._text, self._px = fit(f"back to “{old}”", theme.KEY, board.pitch * NOTICE_PX, room)
        self._half = theme.text_width(self._text, theme.KEY, self._px) / 2
        self._at = left + self._half, y
        self._t0, self.end = now, now + self.STAY_MS

    def tapped(self, now: float) -> None:
        """Another key: the offer is over."""
        if now - self._t0 > self.OWN_TAP_MS:
            self.leave(now)

    def leave(self, now: float) -> None:
        self.end = min(self.end, now + self.OUT_MS)

    def draw(self, scene, now: float) -> None:
        seen = min((now - self._t0) / self.IN_MS, (self.end - now) / self.OUT_MS)
        seen = float(smooth(seen))
        half_w, half_h = round(self._half + self._pitch * 0.45), round(self._pitch * 0.36)
        scene.sprite(
            theme.veil(half_w, half_h, self.dpr, theme.LINE_SCRIM), *self._at, seen, snap=True
        )
        scene.sprite(self._delete, *self._key, seen * 0.6, snap=True)
        line = theme.word(FROST, self._text, theme.KEY, self._px, 0.0, self.dpr)
        scene.sprite(line, *self._at, seen * 0.85, snap=True)


class Orbs:
    """The word you drew, with the words you may have meant on either side."""

    ARRIVE_MS = 220.0  # the trail needs this long to become the word
    SWAP_MS = 260.0

    def __init__(self, board: layout.Board, dpr: float, seq: int, words: list[str], now: float):
        self.board, self.dpr, self.seq = board, dpr, seq
        self.words = words[: layout.MAX_ORBS]  # by slot: 0 is the middle
        self._slots = [board.to_screen(c) for c in layout.orb_centers(len(self.words))]
        self._t0 = now
        self._seen = Ramp(1.0)
        self._swap: tuple[int, float] = (0, -math.inf)
        self._hint: tuple[str, float] | None = None
        self._fits: dict[tuple[str, bool], tuple[str, str, float]] = {}
        self._near = Follow()
        self._near.aim(np.zeros(len(self.words)), now)

    def _text(self, slot: int, chosen: bool) -> tuple[str, str, float]:
        """What to write in a slot: text, style and size."""
        key = self.words[slot], chosen
        if key not in self._fits:
            room = (layout.ORB_PITCH if len(self.words) > 1 else 8.0) * self.board.pitch - 22
            style, size = (theme.WORD, WORD_PX) if chosen else (theme.KEY, ORB_PX)
            text, px = fit(key[0], style, self.board.pitch * size, room)
            self._fits[key] = text, style, px
        return self._fits[key]

    def outline(self, n: int) -> np.ndarray:
        """The chosen word as n points on screen, in writing order."""
        return theme.outline(theme.text_path(*self._text(0, True)), n) + self._slots[0]

    def swap(self, word: str, now: float) -> None:
        if word in self.words[1:]:
            slot = self.words.index(word)
            self.words[0], self.words[slot] = self.words[slot], self.words[0]
            self._swap, self._hint = (slot, now), None

    def hint(self, word: str, now: float) -> None:
        if word in self.words:
            self._hint = (word, now)

    def approach(self, pen, now: float) -> None:
        near = np.zeros(len(self.words))
        slot = layout.orb_at(pen, len(self.words)) if pen is not None else None
        if slot is not None:
            near[slot] = 1.0
        if not np.array_equal(near, self._near.goal):
            self._near.aim(near, now, glide_ms=45)

    def leave(self, now: float, ms: float = 160) -> None:
        self._seen.to(0.0, ms, now)

    def gone(self, now: float) -> bool:
        return self._seen.at(now) == 0

    def moving(self, now: float) -> bool:
        return (
            now - self._t0 < self.ARRIVE_MS + 400
            or now - self._swap[1] < self.SWAP_MS
            or (self._hint is not None and now - self._hint[1] < 900)
            or self._seen.moving(now)
            or self._near.moving(now)
        )

    def draw(self, scene, now: float) -> None:
        seen, age = self._seen.at(now), now - self._t0
        if seen <= 0:
            return
        pitch, dpr = self.board.pitch, self.dpr
        edges = []
        for i, (x, _) in enumerate(self._slots):
            half = theme.text_width(*self._text(i, i == 0)) / 2
            edges += [x - half, x + half]
        mid, half = (min(edges) + max(edges)) / 2, (max(edges) - min(edges)) / 2
        shade = theme.veil(round(half + pitch * 0.55), round(pitch * 0.46), dpr)
        scene.sprite(shade, mid, self._slots[0][1], seen * clamp(age / 200), snap=True)

        other, t0 = self._swap
        u = float(smooth((now - t0) / self.SWAP_MS))
        near = self._near.at(now)
        for i, (x, y) in enumerate(self._slots):
            gold = float(i == 0)
            if u < 1 and i in (0, other):  # over and under each other, never through
                start = self._slots[other if i == 0 else 0]
                x = start[0] + (x - start[0]) * u
                y += math.sin(math.pi * u) * pitch * (-0.34 if i == 0 else 0.34)
                gold = u if i == 0 else 1 - u
            if i == 0 and t0 < self._t0:
                there = clamp((age - self.ARRIVE_MS * 0.72) / (self.ARRIVE_MS * 0.28))
            else:
                there = clamp((age - 90 - 45 * i) / 160)
                x += (4.5 * pitch + self.board.x0 - x) * (1 - theme.ease_out(there)) * 0.12
            self._draw_word(scene, i, x, y, gold, seen * there, float(near[i]), now)

    def _draw_word(self, scene, i, x, y, gold, alpha, near, now) -> None:
        if alpha <= 0:
            return
        dpr, pitch = self.dpr, self.board.pitch
        rest = gold in (0.0, 1.0)
        growth = ORB_PX / WORD_PX
        if self._hint and self._hint[0] == self.words[i]:
            t = (now - self._hint[1]) / 900
            breath = clamp(t * 5) * (0.75 + 0.25 * math.cos(2 * math.pi * clamp(t)))
            text, style, px = self._text(i, False)
            halo = theme.word(AURUM, text, style, px, 1.7, dpr)
            scene.sprite(halo, x, y, alpha * breath * (1 - gold), snap=rest)
            line = 1.0
        else:
            line = near
            if gold < 1:
                sprite = theme.word(FROST, *self._text(i, False), 0.0, dpr)
                size = 1 + (1 / growth - 1) * gold
                shown = alpha * (1 - gold) * (0.72 + 0.28 * near)
                scene.sprite(sprite, x, y, shown, size, snap=rest)
        if gold > 0:
            sprite = theme.word(AURUM, *self._text(i, True), 0.55, dpr)
            scene.sprite(sprite, x, y, alpha * gold, growth + (1 - growth) * gold, snap=rest)
        else:  # a point under each word you could still pick; it opens as the pen comes near
            ink = AURUM if self._hint and self._hint[0] == self.words[i] else FROST
            half = 0.26 * line * pitch
            y += pitch * 0.27
            scene.lines([(x - half, y, x + half, y)], ink, 1.8, alpha * (0.5 + 0.5 * line))


class Whisper:
    """The rest of your sentence, as a ghost, until a thumbs up makes it real."""

    TURN_MS, REST_MS, LEAVE_MS = 240.0, 520.0, 380.0

    def __init__(self, board: layout.Board, dpr: float):
        self.board, self.dpr = board, dpr
        self._text, self._px = "", 1.0
        self._seen = Ramp()
        self._t0 = 0.0
        self._taken: float | None = None

    def say(self, text: str, now: float) -> None:
        if text:
            room = 10.5 * self.board.pitch
            self._text, self._px = fit(text, theme.WHISPER, self.board.pitch * WHISPER_PX, room)
            self._seen, self._t0, self._taken = Ramp(), now, None
            self._seen.to(1.0, 320, now)
        elif self._taken is None:
            self._seen.to(0.0, 160, now)

    def accept(self, text: str, now: float) -> None:
        if self._seen.at(now) == 0:
            self.say(text, now)
        self._seen = Ramp(1.0)
        self._taken = now

    def moving(self, now: float) -> bool:
        if self._taken is not None:
            return now - self._taken < self.TURN_MS + self.REST_MS + self.LEAVE_MS
        return self._seen.moving(now)

    def draw(self, scene, now: float) -> None:
        seen = self._seen.at(now)
        if self._taken is not None:
            leave = (now - self._taken - self.TURN_MS - self.REST_MS) / self.LEAVE_MS
            seen *= 1 - float(smooth(leave))
        if seen <= 0:
            return
        pitch, dpr = self.board.pitch, self.dpr
        x, y = self.board.to_screen((4.5, layout.SUGGEST_ROW))
        y += (1 - theme.ease_out((now - self._t0) / 320)) * pitch * 0.08
        half = theme.text_width(self._text, theme.WHISPER, self._px) / 2
        shade = theme.veil(round(half + pitch * 0.5), round(pitch * 0.40), dpr)
        scene.sprite(shade, x, y, seen, snap=True)
        solid = 0.0
        if self._taken is not None:
            solid = float(smooth((now - self._taken) / self.TURN_MS))
            y += solid * pitch * 0.07  # settles, like something put down
        ghost = theme.word(FROST, self._text, theme.WHISPER, self._px, 0.0, dpr)
        scene.sprite(ghost, x, y, seen * 0.84 * (1 - solid), snap=solid == 0)
        if solid:
            gold = theme.word(AURUM, self._text, theme.KEY, self._px, 0.5, dpr)
            scene.sprite(gold, x, y, seen * solid)


class Murmur:
    """One quiet line from the app itself. The only thing that may appear while asleep."""

    STAY_MS, FADE_MS = 3200.0, 420.0

    def __init__(self, text: str, at: tuple[float, float], room: float, pitch: float, dpr, now):
        self._text, self._px = fit(text, theme.KEY, pitch * NOTICE_PX, room)
        self.at, self._pitch, self.dpr = at, pitch, dpr
        self._t0, self.end = now, now + self.STAY_MS

    def draw(self, scene, now: float) -> None:
        alpha = float(smooth(min(now - self._t0, self.end - now) / self.FADE_MS))
        half = theme.text_width(self._text, theme.KEY, self._px) / 2
        pitch = self._pitch
        room = round(half + pitch * 0.45), round(pitch * 0.36)
        shade = theme.veil(*room, self.dpr, theme.LINE_SCRIM)
        scene.sprite(shade, *self.at, alpha, snap=True)
        line = theme.word(FROST, self._text, theme.KEY, self._px, 0.0, self.dpr)
        scene.sprite(line, *self.at, alpha * 0.9, snap=True)
