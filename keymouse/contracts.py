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
    THREE = auto()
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
class Click:
    """Fingers joined and let go without moving: two for left, three for right. Down and up."""

    x: float
    y: float
    button: str = "left"


@dataclass(frozen=True, slots=True)
class Scroll:
    notches: float  # wheel notches, positive scrolls up (content moves down); may be fractional


@dataclass(frozen=True, slots=True)
class ModeChanged:
    old: Mode
    new: Mode
    reason: (
        str  # "palm" | "fist" | "shaka" | "swipe" | "voice" | "box" | "lost" | "kill" | "remote"
    )


@dataclass(frozen=True, slots=True)
class KeyTap:
    """A finger tapped a key. One tap, one of these.

    A pointing index finger means exactly the key it was on. With open hands all fingers type, as on
    a real keyboard: then `finger` says which one it was, `key` is only the nearest guess, and the
    word is worked out from all taps together.
    """

    key: str  # a name from layout.PAD or layout.SLOTS
    at: tuple[float, float] | None = None  # where the finger aimed, key widths; None: its centre
    finger: int | None = None  # 0..9, left little to right little finger; None: it was pointing


@dataclass(frozen=True, slots=True)
class FindBox:
    """Thumbs up: find the text box nearest to the cursor and type there."""

    near: tuple[float, float] | None  # physical pixels, None before the cursor ever moved


@dataclass(frozen=True, slots=True)
class StrokeDone:
    """Two fingers held together have drawn a line through the letters of a word, and parted."""

    stroke: Stroke


# Parked with the old typist and the oracle: only they know these two.


@dataclass(frozen=True, slots=True)
class DeleteWord:
    pass


@dataclass(frozen=True, slots=True)
class Accept:
    """Thumbs up: take the suggestion."""


Event = MoveTo | Click | Scroll | ModeChanged | KeyTap | StrokeDone | FindBox


@dataclass(frozen=True, slots=True)
class Tip:
    """One fingertip of an open hand over the keyboard."""

    at: tuple[float, float]  # key widths
    key: str | None  # what a tap of it would mean, taken literally
    finger: int  # see KeyTap
    down: bool = False


@dataclass(frozen=True, slots=True)
class Finger:
    """The second hand at the keyboard. It types and does nothing else."""

    hand: np.ndarray  # (21, 3) image points
    pen: tuple[float, float] | None  # key widths, None for an open hand
    key: str | None = None
    squeeze: float = 0.0
    down: bool = False
    tips: tuple[Tip, ...] = ()  # all fingers, when the hand is open to type with all of them
    stroke: np.ndarray | None = None  # (n, 2) key widths, the line drawn so far


@dataclass(frozen=True, slots=True)
class HudFrame:
    """What reflex knows after one hand frame. Halo interpolates between these."""

    t_ms: int
    mode: Mode = Mode.ASLEEP
    pose: Pose = Pose.OTHER
    hand: np.ndarray | None = None  # (21, 3) image points, None when no hand
    cursor: tuple[float, float] | None = None  # physical pixels
    pen: tuple[float, float] | None = None  # key widths, TYPE mode only
    key: str | None = None  # the key a tap would type now
    squeeze: float = 0.0  # 0..1: how far two fingers have joined, or a tap has gone down
    down: bool = False  # joined, or in the middle of a tap
    scrolling: bool = False
    push: float = 0.0  # -1..1 while scrolling in "push" style: how hard, and up is positive
    leaving: str | None = (
        None  # "left", "right", "top", "bottom": the hand is about to be lost there
    )
    hold: tuple[Pose, float] | None = None  # a held pose charging up, 0..1
    stroke: np.ndarray | None = None  # (n, 2) key widths, the sweep so far
    parked: bool = False  # clutch: index curled, cursor deliberately still
    other: Finger | None = None  # TYPE mode only
    tips: tuple[Tip, ...] = ()  # TYPE mode, open hand: see Finger.tips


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
    key: str  # a name from layout.PAD or layout.SLOTS
    at: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Words:
    """What the strip above the digits offers now, left to right. Empty options clear it."""

    options: tuple[str, ...] = ()  # up to three
    chosen: int | None = None  # this one will be typed when you tap space; None: what you tapped


@dataclass(frozen=True, slots=True)
class Composing:
    """The word that open hands are typing. Nothing of it is in the text before a space. "" ends it.

    The strip (Words) shows the same word as chosen, next to the others it could be.
    """

    word: str


@dataclass(frozen=True, slots=True)
class Drawn:
    """A word was drawn and typed. The strip offers the others it could be."""

    word: str
    path: np.ndarray  # (n, 2) key widths


@dataclass(frozen=True, slots=True)
class Corrected:
    """A word was replaced as you finished it. Delete, tapped next, brings back `old`."""

    old: str
    new: str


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
class Shifted:
    on: bool


@dataclass(frozen=True, slots=True)
class BoxFound:
    """A text box was selected. Physical pixels."""

    left: float
    top: float
    width: float
    height: float


@dataclass(frozen=True, slots=True)
class Notice:
    """A short, quiet line of text: "private field", "daily cap reached"."""

    text: str


Cue = (
    WordResolved
    | KeyTapped
    | Words
    | Composing
    | Drawn
    | Corrected
    | WordDeleted
    | OrbHint
    | WordSwapped
    | OrbsCleared
    | Suggested
    | SuggestionAccepted
    | SpellCast
    | Clicked
    | Shifted
    | BoxFound
    | Notice
)


@dataclass(frozen=True, slots=True)
class Advice:
    """An oracle reply, tagged with the sweep it answers."""

    seq: int
    word: str | None  # one of the candidates offered, or None
    next: str  # likely next words, may be ""
    source: str  # "groq" | "gemini"
