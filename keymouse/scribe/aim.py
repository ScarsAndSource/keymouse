"""How far off its keys a hand lands all the time: a third of a row too low, say.

Learned from words that turned out right, a little with every tap, and forgotten at the end.
"""

from keymouse.layout import KEYS

RATE = 0.03  # of what is left, per tap: about a dozen words to get there
MOST = 0.45  # key widths, each way: more than that is another key, not a habit
STRAY = 1.2  # key widths: further from its letter a tap says nothing about the aim


class Aim:
    def __init__(self):
        self.off = (0.0, 0.0)

    def correct(self, at: tuple[float, float]) -> tuple[float, float]:
        return at[0] - self.off[0], at[1] - self.off[1]

    def learn(self, word: str, at: list[tuple[float, float]]) -> None:
        """word: what was meant by these taps, which are corrected already."""
        letters = [KEYS[c] for c in word.lower() if c in KEYS]
        if len(letters) != len(at):
            return  # one too many or too few: whose is whose?
        for (x, y), (kx, ky) in zip(at, letters, strict=True):
            dx, dy = x - kx, y - ky
            if max(abs(dx), abs(dy)) < STRAY:
                self.off = _bound(self.off[0] + RATE * dx), _bound(self.off[1] + RATE * dy)


def _bound(x: float) -> float:
    return min(MOST, max(-MOST, x))
