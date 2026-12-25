import dataclasses

import pytest

from keymouse import config, layout
from keymouse.config import Reach
from keymouse.reflex.reach import DROP, SIDE, TOP, WRIST, keyboard_box, pointing_box

CFG = config.load(config.DEFAULTS)
REACHES = [
    ((0.2, 0.8), (0.2, 0.7)),
    ((0.0, 1.0), (0.0, 1.0)),
    ((0.069, 0.927), (0.115, 0.874)),  # traced around the whole picture
    ((0.05, 0.5), (0.05, 0.45)),
    ((0.6, 0.98), (0.6, 1.0)),
]


@pytest.mark.parametrize("palm", [0.18, 0.26, 0.32, 0.45])
@pytest.mark.parametrize("reach", REACHES)
def test_nothing_is_placed_where_the_hand_would_be_lost(reach, palm):
    cfg = dataclasses.replace(CFG, reach=Reach(*reach))
    point, keys = pointing_box(cfg, palm), keyboard_box(cfg, palm)
    for box in (point, keys):
        assert SIDE[0] - 1e-9 <= box.x[0] < box.x[1] <= SIDE[1] + 1e-9
        assert box.y[0] >= TOP - 1e-9 and box.y[1] - box.y[0] >= 0.45 - 1e-9
    assert keys.x[1] - keys.x[0] >= point.x[1] - point.x[0] - 1e-9
    _, top, _, bottom = layout.REACH
    space = keys.y[0] + (keys.y[1] - keys.y[0]) * (3 - top) / (bottom - top)
    if palm <= 0.3:  # nearer to the camera than that, no keyboard fits above the wrist
        assert space + DROP * palm <= WRIST + 0.03
        assert point.y[1] + DROP * palm <= WRIST + 0.03


def test_a_smaller_reach_is_respected():
    cfg = dataclasses.replace(CFG, reach=Reach((0.3, 0.7), (0.1, 0.55)))
    assert pointing_box(cfg) == Reach(pytest.approx((0.3, 0.7)), pytest.approx((0.1, 0.55)))
