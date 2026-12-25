"""The keyboard as geometry. Reflex aims at it, halo draws it.

Key space: one unit is one key width. q sits at (0, 0), x grows right, y grows down.
PAD is what you tap: digits on row -1, letters on 0 to 2, shift, space and enter on row 3. Above
it, on row -2, SLOTS hold up to three words, which you tap as well.
The star, the orbs and the suggestion belong to sweeping whole words, which is parked.
"""

from dataclasses import dataclass

ROWS = [("qwertyuiop", 0.0), ("asdfghjkl", 0.5), ("zxcvbnm", 1.5)]
KEYS: dict[str, tuple[float, float]] = {
    c: (i + shift, float(y)) for y, (row, shift) in enumerate(ROWS) for i, c in enumerate(row)
}

STAR, SPACE, ENTER, DELETE, COMMA, PERIOD = "star", "space", "enter", "delete", ",", "."
SPECIALS: dict[str, tuple[float, float]] = {
    DELETE: (8.75, 2.0),
    STAR: (0.0, 3.0),
    COMMA: (2.0, 3.0),
    SPACE: (4.5, 3.0),
    PERIOD: (7.0, 3.0),
    ENTER: (9.0, 3.0),
}
SPACE_HALF_WIDTH = 1.5

SHIFT = "shift"
DIGITS = {c: (float(i), -1.0) for i, c in enumerate("1234567890")}
PAD: dict[str, tuple[float, float]] = {
    **DIGITS,
    **KEYS,
    **{name: at for name, at in SPECIALS.items() if name != STAR},
    SHIFT: SPECIALS[STAR],
}
SHIFTED = {**dict(zip("1234567890", "!@#$%^&*()", strict=True)), COMMA: "?", PERIOD: "!"}
STICKY = 0.12  # key widths by which the key you are on wins over its neighbours

# The word strip above the digits: three places to tap.
SLOTS = {"slot1": (1.5, -2.0), "slot2": (4.5, -2.0), "slot3": (7.5, -2.0)}
SLOT_HALF_WIDTH = 1.0
WIDE = {SPACE: SPACE_HALF_WIDTH, **dict.fromkeys(SLOTS, SLOT_HALF_WIDTH)}

ORB_ROW = -1.15
SUGGEST_ROW = -2.05
MAX_ORBS = 5
ORB_PITCH = 2.0

# What the pen can reach in TYPE mode (left, top, right, bottom).
REACH = (-0.9, -2.5, 9.9, 3.6)


def orb_centers(n: int) -> list[tuple[float, float]]:
    """Best word in the middle, then alternating right and left."""
    n = min(n, MAX_ORBS)
    out = []
    for i in range(n):
        step = (i + 1) // 2 * (1 if i % 2 else -1)
        out.append((4.5 + step * ORB_PITCH, ORB_ROW))
    return out


def orb_at(p: tuple[float, float], n: int) -> int | None:
    x, y = p
    if abs(y - ORB_ROW) > 0.5:
        return None
    for i, (cx, _) in enumerate(orb_centers(n)):
        if abs(x - cx) <= ORB_PITCH / 2:
            return i
    return None


def key_at(p: tuple[float, float]) -> str | None:
    """Nearest key to a point, or None when it is off the keyboard."""
    return _nearest(p, {**KEYS, **SPECIALS})


def tap_at(p: tuple[float, float], now_on: str | None = None) -> str | None:
    """The key a tap at this point means. The key you are on holds on to you a little."""
    return _nearest(p, {**PAD, **SLOTS}, now_on)


def typed(key: str, shift: bool) -> str | None:
    """The character a key types, None for the keys that do something else."""
    if key == SPACE:
        return " "
    if key in (DELETE, ENTER, SHIFT) or key in SLOTS:
        return None
    return SHIFTED.get(key, key.upper()) if shift else key


def _nearest(p, keys: dict[str, tuple[float, float]], favourite: str | None = None) -> str | None:
    x, y = p
    best, best_d = None, 0.95
    for name, (kx, ky) in keys.items():
        dx = max(0.0, abs(x - kx) - WIDE[name]) if name in WIDE else x - kx
        d = (dx * dx + (y - ky) ** 2) ** 0.5 - (STICKY if name == favourite else 0.0)
        if d < best_d:
            best, best_d = name, d
    return best


@dataclass(frozen=True, slots=True)
class Board:
    """Where the keyboard floats: key space <-> screen, in whatever pixels you built it with."""

    x0: float  # centre of q
    y0: float
    pitch: float  # pixels per key width

    @classmethod
    def for_screen(
        cls, width: float, height: float, scale: float = 0.62, top: bool = False
    ) -> "Board":
        """Centred, `scale` of the width for ten keys, in the lower or upper part of the screen."""
        pitch = min(width * scale / 10, height * 0.115)
        y0 = height * 0.04 + 2.5 * pitch if top else height * 0.93 - 3.4 * pitch
        return cls(width / 2 - 4.5 * pitch, y0, pitch)

    def to_screen(self, p):
        return self.x0 + p[0] * self.pitch, self.y0 + p[1] * self.pitch

    def to_keys(self, p):
        return (p[0] - self.x0) / self.pitch, (p[1] - self.y0) / self.pitch
