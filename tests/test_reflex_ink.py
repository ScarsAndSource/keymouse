import numpy as np
import pytest

from keymouse import config
from keymouse.contracts import Pose
from keymouse.layout import KEYS
from keymouse.reflex import ink as module
from keymouse.reflex import poses
from keymouse.reflex.ink import Ink
from keymouse.tools import puppet

CFG = config.load(config.Path("none"))
ASPECT = CFG.camera.width / CFG.camera.height


class Drawer:
    """A puppet hand, its pen, and what came out."""

    def __init__(self, fps=30):
        self.ink, self.fps = Ink(CFG), fps
        self.t_ms, self.at = 0.0, np.array(KEYS["h"], float)
        self.tremor = puppet.Tremor(0.012, seed=1)
        self.strokes, self.drew = [], False

    def frame(self, pose=Pose.TWO, join=0.0, off=(0.0, 0.0), read_as=None, **kw):
        t = round(self.t_ms)
        hand = None
        if pose is not None:
            shown = puppet.hand(pose, join=join, t_ms=t, tremor=self.tremor.at(t), **kw)
            hand = poses.read(shown, ASPECT)
            hand = hand._replace(pose=read_as or hand.pose)
        done = self.ink.update(t, hand, tuple(self.at + off) if hand else None)
        self.strokes += [done] if done else []
        self.drew |= self.ink.drawing
        self.t_ms += 1000 / self.fps

    def hold(self, ms, **kw):
        for _ in range(max(1, round(ms * self.fps / 1000))):
            self.frame(**kw)

    def go(self, to, ms, **kw):
        start, n = self.at, max(1, round(ms * self.fps / 1000))
        for i in range(1, n + 1):
            self.at = start + (np.asarray(to, float) - start) * i / n
            self.frame(**kw)

    def draw(self, word, letter_ms=250, jump=(0.0, 0.0)):
        """Apart to the first letter, together, along the letters, apart."""
        self.go(KEYS[word[0]], 300)
        for join in (0.3, 0.7):
            self.frame(join=join, off=np.multiply(jump, 1 - join))
        self.hold(100, join=1.0)
        for letter in word[1:]:
            self.go(KEYS[letter], letter_ms, join=1.0)
        for join in (0.8, 0.5, 0.2):
            self.frame(join=join, off=np.multiply(jump, 1 - join))
        self.hold(200, off=jump)


def nearest(points, key):
    return np.linalg.norm(points - KEYS[key], axis=1).min()


@pytest.mark.parametrize("fps", [30, 15])
def test_a_word_is_one_line_through_its_letters(fps):
    d = Drawer(fps)
    d.draw("world")
    (stroke,) = d.strokes
    assert all(nearest(stroke.points, key) < 0.3 for key in "world")
    assert stroke.points[0] == pytest.approx(KEYS["w"], abs=0.3)
    assert stroke.points[-1] == pytest.approx(KEYS["d"], abs=0.3)
    assert not d.ink.drawing and d.ink.points is None


def test_words_follow_each_other_and_the_way_between_them_is_not_drawn():
    d = Drawer()
    for word in ("hello", "to", "we"):
        d.draw(word)
    assert [s.seq for s in d.strokes] == [1, 2, 3]
    for word, stroke in zip(("hello", "to", "we"), d.strokes, strict=True):
        assert stroke.points[0] == pytest.approx(KEYS[word[0]], abs=0.3)
        assert stroke.points[-1] == pytest.approx(KEYS[word[-1]], abs=0.3)


def test_the_fingers_bending_apart_is_no_part_of_the_line():
    d = Drawer()
    d.draw("the", jump=(0.8, 0.8))
    (stroke,) = d.strokes
    assert stroke.points[0] == pytest.approx(KEYS["t"], abs=0.35)
    assert stroke.points[-1] == pytest.approx(KEYS["e"], abs=0.35)


def test_the_line_shows_while_it_is_drawn_but_not_before_it_is_one():
    d = Drawer()
    d.hold(200)
    d.hold(500, join=1.0)
    d.go(np.add(KEYS["h"], (0.6, 0)), 200, join=1.0)
    assert not d.ink.drawing and d.ink.points is None
    d.go(KEYS["l"], 200, join=1.0)
    assert d.ink.drawing and d.ink.points[-1] == pytest.approx(KEYS["l"], abs=0.05)


def test_fingers_that_always_touch_draw_too_and_curling_one_ends_it():
    d = Drawer()
    d.hold(300, pose=Pose.POINT)
    d.hold(150, join=1.0)
    d.go(KEYS["p"], 300, join=1.0)
    assert d.ink.drawing
    d.hold(150, pose=Pose.POINT)
    (stroke,) = d.strokes
    assert stroke.points[-1] == pytest.approx(KEYS["p"], abs=0.2)


def test_what_is_no_drawing_leaves_no_line():
    d = Drawer()
    d.go(KEYS["p"], 400, pose=Pose.POINT)  # pointing
    d.go(KEYS["q"], 400)  # two fingers up, apart
    d.go(KEYS["p"], 400, pose=Pose.PALM)
    d.hold(150, pose=Pose.POINT)
    d.hold(100, join=1.0)  # a finger raised by accident
    d.hold(150, pose=Pose.POINT)
    for i in range(12):  # tapping with both
        d.frame(join=1.0, tap=(i % 4) / 3, drag=1.0, off=(0, 0.2 * (i % 4)))
    d.hold(5000, join=1.0)  # standing still
    x, y = d.at
    d.go((x - 1.2, y), 6000, join=1.0)  # a tired hand sinks
    assert not d.drew and not d.strokes


def test_a_finger_that_flickers_up_while_the_hand_travels_draws_nothing():
    d = Drawer()
    for i in range(60):
        d.go(KEYS["qp"[i % 2]], 300, pose=Pose.POINT)
        d.go(np.add(d.at, (1.0, 0)), 100, join=1.0)
    assert not d.drew


def test_an_open_hand_whose_fingers_touch_does_not_draw():
    d = Drawer()
    d.hold(200)
    open_hand = {"into": Pose.PALM, "turn": 0.8, "read_as": Pose.THREE}  # poses flicker
    d.go(KEYS["p"], 400, join=1.0, **open_hand)
    assert d.ink._start is not None and not d.drew


def test_a_short_loss_is_bridged_and_a_long_one_ends_the_line():
    d = Drawer()
    d.hold(200)
    d.hold(100, join=1.0)
    d.go(KEYS["k"], 200, join=1.0)
    d.hold(130, pose=None)
    d.at = np.array(KEYS["o"], float)
    d.hold(100, join=1.0)
    assert d.ink.drawing and not d.strokes
    d.hold(400, pose=None)
    (stroke,) = d.strokes
    assert nearest(stroke.points, "o") < 0.1 and not d.ink.drawing


def test_a_loss_ends_the_line_even_when_nobody_reports_it():
    d = Drawer()
    d.hold(200)
    d.hold(100, join=1.0)
    d.go(KEYS["l"], 200, join=1.0)
    d.t_ms += 1000
    d.frame(pose=Pose.POINT)
    assert len(d.strokes) == 1


def test_a_slip_of_the_tracker_and_broken_places_leave_no_trace():
    d = Drawer()
    d.hold(200)
    d.hold(100, join=1.0)
    d.go(KEYS["j"], 150, join=1.0)
    d.frame(join=1.0, off=(0, 5.0))
    d.frame(join=1.0, off=(np.nan, 0.0))
    d.go(KEYS["l"], 200, join=1.0)
    d.hold(200)
    (stroke,) = d.strokes
    assert np.isfinite(stroke.points).all() and stroke.points[:, 1].max() < 1.5


def test_scribbling_without_end_is_dropped_and_points_stay_few():
    d = Drawer()
    d.hold(200)
    d.hold(100, join=1.0)
    most = 0
    for i in range(module.LONGEST_MS // 200 + 5):
        d.go(KEYS["qpzm"[i % 4]], 200, join=1.0)
        most = max(most, len(d.ink.points) if d.ink.drawing else 0)
    assert 50 < most <= module.MOST + 1
    assert not d.ink.drawing
    d.hold(200)
    assert not d.strokes
    d.draw("hello")
    assert len(d.strokes) == 1


def test_reset_forgets_the_line():
    d = Drawer()
    d.hold(200)
    d.hold(100, join=1.0)
    d.go(KEYS["l"], 300, join=1.0)
    d.ink.reset()
    assert not d.ink.drawing
    d.hold(200)
    assert not d.strokes
