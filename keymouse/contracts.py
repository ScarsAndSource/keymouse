"""Everything that crosses a module boundary has a type, and it lives here.

Units, once and for all:
  image points   0..1 of the camera frame, already mirrored (x grows to the user's right)
  world points   metres, origin near the palm centre
  screen points  PHYSICAL pixels, origin top-left of the primary monitor
  key points     key widths, see layout.py (q is 0,0 and y grows downwards)
  times          milliseconds from time.monotonic_ns() // 1_000_000, named *_ms
"""

from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np


class Mode(Enum):
    ASLEEP = auto()
    POINT = auto()
    TYPE = auto()


class Pose(Enum):
    OTHER = auto()
    POINT = auto()
    TWO = auto()
    PALM = auto()
    FIST = auto()
    SHAKA = auto()
    THUMB_UP = auto()


@dataclass(frozen=True, slots=True)
class HandFrame:
    t_ms: int
    image: np.ndarray  # (21, 3), 0..1, mirrored
    world: np.ndarray  # (21, 3), metres


@dataclass(frozen=True, slots=True)
class Stroke:
    seq: int  # used to drop late oracle replies
    points: np.ndarray  # (n, 2), in key widths


@dataclass(frozen=True, slots=True)
class Candidate:
    word: str
    score: float


# --------------------------------------------------------------------------
# Reflex -> everyone. The state machine is pure: it takes hand frames and
# returns these. It never touches the mouse, the clock or the screen itself.
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MoveTo:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Press:
    """Button goes down at (x, y). Always followed by Release or ReleaseAll."""

    button: str  # "left" | "right"
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Release:
    button: str
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class ReleaseAll:
    """Hand lost, fist, or kill switch. Let go of everything, now."""


@dataclass(frozen=True, slots=True)
class Scroll:
    notches: float  # wheel notches, positive scrolls up (content moves down); may be fractional


@dataclass(frozen=True, slots=True)
class ModeChanged:
    old: Mode
    new: Mode
    reason: str  # "palm" | "fist" | "shaka" | "lost" | "kill" | "remote"


@dataclass(frozen=True, slots=True)
class StrokeDone:
    """Index pinch released over the keyboard. A tap is just a very short stroke."""

    stroke: Stroke


@dataclass(frozen=True, slots=True)
class DeleteWord:
    pass


@dataclass(frozen=True, slots=True)
class Accept:
    """Thumbs up: take the suggestion."""


Event = (
    MoveTo | Press | Release | ReleaseAll | Scroll | ModeChanged | StrokeDone | DeleteWord | Accept
)


@dataclass(frozen=True, slots=True)
class HudFrame:
    """What reflex knows after one hand frame. Halo interpolates between these."""

    t_ms: int
    mode: Mode = Mode.ASLEEP
    pose: Pose = Pose.OTHER
    hand: np.ndarray | None = None  # (21, 3) image points, None when no hand
    cursor: tuple[float, float] | None = None  # physical pixels
    pen: tuple[float, float] | None = None  # key widths, TYPE mode only
    pinch: float = 0.0  # 0 open .. 1 closed, index pinch
    pinch_down: bool = False
    pinch2: float = 0.0  # same for the middle pinch
    pinch2_down: bool = False
    hold: tuple[Pose, float] | None = None  # a held pose charging up, 0..1
    stroke: np.ndarray | None = None  # (n, 2) key widths, the sweep so far
    parked: bool = False  # clutch: index curled, cursor deliberately still


# --------------------------------------------------------------------------
# Typist -> halo. One-off moments worth drawing. The text is already typed by
# the time a cue exists: animation never delays input.
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WordResolved:
    seq: int
    word: str
    candidates: tuple[Candidate, ...]  # best first; candidates[0].word == word
    path: np.ndarray  # (n, 2) key widths, the sweep that made it


@dataclass(frozen=True, slots=True)
class KeyTapped:
    key: str  # a letter or one of layout.SPECIALS
    at: tuple[float, float]


@dataclass(frozen=True, slots=True)
class WordDeleted:
    word: str


@dataclass(frozen=True, slots=True)
class OrbHint:
    """The oracle prefers another candidate. Light it; never rewrite by itself."""

    seq: int
    word: str


@dataclass(frozen=True, slots=True)
class WordSwapped:
    seq: int
    word: str


@dataclass(frozen=True, slots=True)
class OrbsCleared:
    """The swap window is over (click, focus change, new text)."""


@dataclass(frozen=True, slots=True)
class Suggested:
    text: str  # "" clears it


@dataclass(frozen=True, slots=True)
class SuggestionAccepted:
    text: str


@dataclass(frozen=True, slots=True)
class SpellCast:
    name: str | None  # None: a sweep from the star that matched nothing
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))


@dataclass(frozen=True, slots=True)
class Clicked:
    x: float  # physical pixels
    y: float
    button: str


@dataclass(frozen=True, slots=True)
class Notice:
    """A short, quiet line of text: "private field", "daily cap reached"."""

    text: str


Cue = (
    WordResolved
    | KeyTapped
    | WordDeleted
    | OrbHint
    | WordSwapped
    | OrbsCleared
    | Suggested
    | SuggestionAccepted
    | SpellCast
    | Clicked
    | Notice
)


@dataclass(frozen=True, slots=True)
class Advice:
    """An oracle reply, tagged with the sweep it answers."""

    seq: int
    word: str | None  # one of the candidates offered, or None
    next: str  # likely next words, may be ""
    source: str  # "groq" | "gemini"
