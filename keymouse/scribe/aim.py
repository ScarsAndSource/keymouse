"""How far off its keys a hand lands all the time: a third of a row too low, say.

Learned from words that turned out right, a little with every tap, and forgotten at the end.
"""

from dataclasses import replace

from keymouse.habits import COLUMNS, HOME_KEYS, THUMBS, Habits
from keymouse.layout import KEYS
from keymouse.scribe.speller import HOMES, REACHED, Tap, who_types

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
                self.move(dx, dy, RATE)

    def move(self, dx: float, dy: float, rate: float) -> None:
        self.off = _bound(self.off[0] + rate * dx), _bound(self.off[1] + rate * dy)


class HandAim:
    """The same for every finger of open hands, on top of what practice has shown.

    A hand that was laid down askew is askew with all fingers, so its neighbours learn as well. And
    hardly anybody types with the fingers that are taught, so it learns who types which letter. How
    far the fingers seem to go, see speller.REACHED, is learned for all of them together.
    """

    RATE = 0.015  # their taps scatter more, and some of the words were not meant
    ALSO = 0.4  # how much of what one finger learns the others of its hand do
    SURE, PRACTISED = 4.0, 15.0  # what was believed before counts as so many taps of a letter
    FAR = 1.1  # the furthest that a finger seems to go
    ALIKE = 0.3  # a letter typed by another finger says this much about those above and below it

    def __init__(self, habits: Habits):
        self._habits = habits
        self._more = [Aim() for _ in HOME_KEYS]
        self.reached = REACHED
        self._who = {
            char: (self.PRACTISED if char in habits.who else self.SURE) * who_types(char, habits)
            for char in KEYS
        }

    @property
    def habits(self) -> Habits:
        """The habits it began with, and what was learned about who types what."""
        return replace(self._habits, who={k: tuple(v / v.sum()) for k, v in self._who.items()})

    def correct(self, finger: int, at: tuple[float, float]) -> tuple[float, float]:
        off = self._habits.fingers[finger].off
        return self._more[finger].correct((at[0] - off[0], at[1] - off[1]))

    def learn(self, word: str, taps: list[Tap]) -> None:
        """word: what was meant by these taps, which are corrected already."""
        letters = [char for char in word.lower() if char in KEYS]
        if len(letters) != len(taps):
            return
        for tap, char in zip(taps, letters, strict=True):
            if tap.finger is None:
                continue
            way = [key - home for key, home in zip(KEYS[char], HOMES[tap.finger], strict=True)]
            dx, dy = (
                at - home - part * far
                for at, home, part, far in zip(
                    tap.at, HOMES[tap.finger], self.reached, way, strict=True
                )
            )
            if max(abs(dx), abs(dy)) >= STRAY:
                continue
            self.reached = tuple(
                min(self.FAR, max(0.0, part + self.RATE * off * far / (1 + far * far)))
                for part, off, far in zip(self.reached, (dx, dy), way, strict=True)
            )
            for f, aim in enumerate(self._more):
                if f not in THUMBS and (f < 5) == (tap.finger < 5):
                    aim.move(dx, dy, self.RATE * (1.0 if f == tap.finger else self.ALSO))
            for other in next(column for column in COLUMNS if char in column):
                self._who[other][tap.finger] += 1.0 if other == char else self.ALIKE


def _bound(x: float) -> float:
    return min(MOST, max(-MOST, x))
