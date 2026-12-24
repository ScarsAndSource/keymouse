"""The keyboard as geometry. Scribe matches against it, reflex aims at it, halo draws it.

Key space: one unit is one key width. q sits at (0, 0), x grows right, y grows down.
Row -1 holds the word orbs, row -2 the ghost suggestion, row 3 the star, space and enter.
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

ORB_ROW = -1.15
SUGGEST_ROW = -2.05
MAX_ORBS = 5
ORB_PITCH = 2.0

# What the pen can reach in TYPE mode (left, top, right, bottom).
REACH = (-0.9, -1.75, 9.9, 3.6)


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
    x, y = p
    best, best_d = None, 0.95
    for name, (kx, ky) in {**KEYS, **SPECIALS}.items():
        dx = max(0.0, abs(x - kx) - SPACE_HALF_WIDTH) if name == SPACE else x - kx
        d = (dx * dx + (y - ky) ** 2) ** 0.5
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
    def for_screen(cls, width: float, height: float, scale: float = 0.62) -> "Board":
        """Centred, in the lower part of the screen, `scale` of the width for ten keys."""
        pitch = min(width * scale / 10, height * 0.115)
        return cls(width / 2 - 4.5 * pitch, height * 0.93 - 3.4 * pitch, pitch)

    def to_screen(self, p):
        return self.x0 + p[0] * self.pitch, self.y0 + p[1] * self.pitch

    def to_keys(self, p):
        return (p[0] - self.x0) / self.pitch, (p[1] - self.y0) / self.pitch
