"""Spells: a sweep that starts on the star is a command, recognised by its shape alone.

The same comparison the decoder uses for words, without place and size. A few drawings of each
known spell ship as code; recording a spell replaces ours with yours.

The star sits in the bottom left corner, so a z or a tick usually begins with a straight stroke
towards free space. That lead-in may be there or not: every straight beginning is tried as one.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np

from keymouse import config
from keymouse.scribe.decoder import clean, mean_gap, resample, shape, write_whole

log = logging.getLogger(__name__)

MIN_EXTENT = 1.0  # key widths; anything smaller is a twitch, not a drawing
SAMPLES = 64  # how finely a drawing is cut to look for the end of its lead-in
MAX_LEAD = 0.45  # of the drawing: a longer lead-in would be the drawing
BEND = 0.12  # how far a lead-in may stray from straight, as a share of its length


def _circles() -> list[np.ndarray]:
    turn = np.linspace(0, 2 * math.pi, 33)
    return [
        np.stack([np.cos(start + way * turn), np.sin(start + way * turn)], axis=1)
        for start in np.arange(16) * math.pi / 8
        for way in (1, -1)
    ]


def _zs() -> list[np.ndarray]:
    return [np.array([(0, 0), (1, 0), (0, h), (1, h)], float) for h in (0.6, 0.9, 1.3)]


def _ticks() -> list[np.ndarray]:
    return [
        np.array([(0, -dip), (foot, 0), (1, -rise)], float)
        for dip in (0.35, 0.6)
        for foot in (0.15, 0.35)
        for rise in (0.7, 1.1, 1.6)
    ]


def _lines() -> list[np.ndarray]:
    return [np.array([(0, 0), (math.cos(a), math.sin(a))]) for a in np.arange(16) * math.pi / 8]


BUILT_IN = {"circle": _circles, "z": _zs, "tick": _ticks}


class Spellbook:
    def __init__(self, cfg: config.Config, path: Path | None = None):
        self._cfg = cfg
        self._path = config.HOME / "spells.json" if path is None else Path(path)
        self._own = self._read()
        self._prepare()

    @property
    def names(self) -> tuple[str, ...]:
        """The spells that can be cast: in the config, and drawn by us or by you."""
        return tuple(n for n in self._cfg.spells if n in self._own or n in BUILT_IN)

    def match(self, points) -> str | None:
        p = clean(points)
        if not self._labels or len(p) < 2 or np.ptp(p, axis=0).max() < MIN_EXTENT:
            return None
        drawings = self._shapes_of(_bodies(p))
        gaps = mean_gap(drawings[:, None], self._shapes[None]).min(axis=0)
        best = int(gaps.argmin())
        # A line is close to a tick. Closer still to a line, lead-in included: then it is no spell.
        limit = min(self._cfg.spell_match.max_gap, mean_gap(drawings[0], self._lines).min())
        return self._labels[best] if gaps[best] <= limit else None

    def record(self, name: str, points):
        """Your drawing of a spell takes the place of the built-in ones, now and next time."""
        if name not in self._cfg.spells:
            raise ValueError(f"no spell called {name!r} under [spells] in the config")
        p = clean(points)
        if len(p) < 2 or np.ptp(p, axis=0).max() < MIN_EXTENT:
            raise ValueError("that drawing is too small to recognise again")
        own = {**self._own, name: resample(p, SAMPLES)}
        self._write(own)
        self._own = own
        self._prepare()

    def _prepare(self):
        self._labels: list[str] = []
        drawings = []
        for name in self.names:
            mine = [self._own[name]] if name in self._own else BUILT_IN[name]()
            drawings += mine
            self._labels += [name] * len(mine)
        self._shapes = self._shapes_of(drawings)
        self._lines = self._shapes_of(_lines())

    def _shapes_of(self, drawings: list[np.ndarray]) -> np.ndarray:
        n = self._cfg.scribe.points
        return shape(np.array([resample(d, n) for d in drawings]).reshape(-1, n, 2))

    def _read(self) -> dict[str, np.ndarray]:
        try:
            raw = json.loads(self._path.read_text("utf-8"))
            own = {name: clean(points) for name, points in raw.items()}
            return {name: p for name, p in own.items() if len(p) >= 2}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, AttributeError) as e:
            log.warning("recorded spells are unreadable, using the built-in ones: %s", e)
            return {}

    def _write(self, own: dict[str, np.ndarray]):
        text = json.dumps({name: p.round(3).tolist() for name, p in own.items()})
        write_whole(self._path, lambda f: f.write(text.encode()))


def _bodies(p: np.ndarray) -> list[np.ndarray]:
    """The whole drawing, then what is left of it after every possible straight lead-in."""
    fine = resample(p, SAMPLES)
    bodies = [fine]
    for i in range(2, int(MAX_LEAD * SAMPLES)):
        way = fine[i] - fine[0]
        length = np.hypot(*way)
        off = fine[1:i] - fine[0]
        if np.abs(way[0] * off[:, 1] - way[1] * off[:, 0]).max() <= BEND * length**2:
            bodies.append(fine[i:])
    return bodies
