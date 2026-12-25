"""Which part of the camera picture stands for the screen, and which for the keyboard.

The hand hangs below its fingertip. Whatever calibration says, nothing may be placed where reaching
for it with the fingertip would push the wrist out of the picture: there the hand gets lost.
"""

from keymouse import layout
from keymouse.config import Config, Reach

PALM = 0.26  # frame heights, wrist to middle knuckle: a hand at arm's length from a laptop
DROP = 1.45  # palm lengths from a pointing fingertip down to the wrist, on real hands
WRIST = 0.95  # of the picture: how low the wrist may get
TOP = 0.07  # the fingertip itself has to stay in the picture too
SIDE = (0.05, 0.95)
SPAN = 0.45  # squeezed into less than this, the cursor is twitchy ...
KEYS_SPAN = 0.52  # ... and the rows of keys are too close
_LOWEST = 0.45


def lowest(palm: float = PALM) -> float:
    """How far down a fingertip can go with the whole hand still in the picture."""
    return max(_LOWEST, WRIST - DROP * palm)


def _up_down(y: tuple[float, float], bottom: float, span: float) -> tuple[float, float]:
    low = min(y[1], bottom)
    return max(TOP, min(y[0], low - span)), max(low, TOP + span)


def _sideways(x: tuple[float, float], widen: float = 1.0) -> tuple[float, float]:
    middle, half = (x[0] + x[1]) / 2, (x[1] - x[0]) / 2 * widen
    half = min(half, (SIDE[1] - SIDE[0]) / 2)
    middle = min(max(middle, SIDE[0] + half), SIDE[1] - half)
    return middle - half, middle + half


def pointing_box(cfg: Config, palm: float = PALM) -> Reach:
    """What maps to the screen."""
    return Reach(_sideways(cfg.reach.x), _up_down(cfg.reach.y, lowest(palm), SPAN))


def keyboard_box(cfg: Config, palm: float = PALM) -> Reach:
    """What maps to layout.REACH: wider than the pointing box, and the space bar within reach."""
    _, top, _, bottom = layout.REACH
    share = (layout.SPECIALS[layout.SPACE][1] - top) / (bottom - top)
    lo, _ = _up_down(cfg.reach.y, lowest(palm), KEYS_SPAN)
    end = lo + (lowest(palm) - lo) / share
    return Reach(_sideways(cfg.reach.x, cfg.typing.widen), (lo, max(end, lo + KEYS_SPAN)))
