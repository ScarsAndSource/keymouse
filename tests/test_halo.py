import math
import threading
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QRect, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from keymouse import config, layout
from keymouse import contracts as c
from keymouse.halo import theme
from keymouse.halo.keys import Orbs, fit
from keymouse.halo.overlay import Halo
from keymouse.halo.scene import Scene
from keymouse.tools import puppet

SIZE = (1280, 720)
FRAME = 1000 / 30


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def cfg():
    cfg = config.load(config.DEFAULTS)
    return replace(cfg, halo=replace(cfg.halo, sound=False))


class Rig:
    """A halo on a clock we hold, painted into an image."""

    def __init__(self, cfg, dpr=1.0):
        self.now = 0.0

        class Scaled(Halo):
            def devicePixelRatioF(self):
                return dpr

        self.halo = Scaled(cfg, clock=lambda: self.now, stage=SIZE)
        self.dpr = dpr
        self.image = self.blank()

    def blank(self) -> QImage:
        image = QImage(*self.halo.screen_px, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(self.dpr)
        image.fill(0)
        return image

    def push(self, **frame):
        self.halo.push(c.HudFrame(int(self.now), **frame))
        self.deliver()

    def cue(self, *cues):
        for cue in cues:
            self.halo.cue(cue)
        self.deliver()

    def deliver(self):
        QCoreApplication.sendPostedEvents(self.halo)

    def play(self, ms, **frame):
        end = self.now + ms
        while self.now < end:
            self.push(**frame)
            self.now += FRAME

    def pixels(self) -> np.ndarray:
        """Everything on screen right now, premultiplied, as (h, w, bgra)."""
        image = self.blank()
        p = QPainter(image)
        self.halo.draw_now(p)
        p.end()
        return as_array(image)

    def last_drawn(self) -> np.ndarray:
        """The same for the scene as it was composed last."""
        image = self.blank()
        p = QPainter(image)
        self.halo._scene.paint(p, QRect(0, 0, *self.halo.screen_px))
        p.end()
        return as_array(image)


def as_array(image: QImage) -> np.ndarray:
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1, 4).astype(int)


@pytest.fixture
def rig(qt, cfg):
    return Rig(cfg)


def hand(pose=c.Pose.POINT, **k):
    return puppet.hand(pose, **k).image


def pointing(**k):
    return {"mode": c.Mode.POINT, "hand": hand(), "pose": c.Pose.POINT, "cursor": (640, 300)} | k


def typing(**k):
    return {"mode": c.Mode.TYPE, "hand": hand(), "pose": c.Pose.POINT, "pen": (4.5, 1.0)} | k


def ranked(*words):
    return tuple(c.Candidate(w, -float(i)) for i, w in enumerate(words))


def sweep(word, per_key=8):
    keys = np.array([layout.KEYS[k] for k in word])
    t = np.linspace(0, len(keys) - 1, per_key * (len(keys) - 1))
    return np.column_stack([np.interp(t, np.arange(len(keys)), keys[:, k]) for k in (0, 1)])


def resolved(word="hello", others=("help", "hell"), seq=1):
    return c.WordResolved(seq, word, ranked(word, *others), sweep("helo"))


ALL_CUES = [
    resolved(),
    c.KeyTapped("k", layout.KEYS["k"]),
    c.KeyTapped(layout.DELETE, layout.SPECIALS[layout.DELETE]),
    c.OrbHint(1, "help"),
    c.WordSwapped(1, "help"),
    c.OrbsCleared(),
    c.WordDeleted("hello"),
    c.WordDeleted(""),
    c.Suggested("from thin air"),
    c.Suggested(""),
    c.SuggestionAccepted("from thin air"),
    c.SpellCast("circle", sweep("qwedsa")),
    c.SpellCast(None, sweep("qwedsa")),
    c.SpellCast(None),
    c.Clicked(300, 200, "left"),
    c.Shifted(True),
    c.BoxFound(100, 600, 500, 40),
    c.Shifted(False),
]


# -- the window -------------------------------------------------------------


def test_clicks_and_focus_pass_through(rig):
    flags = rig.halo.windowFlags()
    for flag in (
        Qt.WindowType.WindowTransparentForInput,
        Qt.WindowType.WindowDoesNotAcceptFocus,
        Qt.WindowType.WindowStaysOnTopHint,
        Qt.WindowType.FramelessWindowHint,
        Qt.WindowType.Tool,
    ):
        assert flags & flag == flag
    assert rig.halo.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert rig.halo.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)


def test_covers_the_primary_screen(qt, cfg):
    halo = Halo(cfg)
    screen = qt.primaryScreen()
    assert halo.geometry() == screen.geometry()
    ratio = screen.devicePixelRatio()
    size = screen.geometry().size()
    assert halo.screen_px == (round(size.width() * ratio), round(size.height() * ratio))


def test_a_new_resolution_moves_the_keyboard(rig):
    before = rig.halo.board
    rig.play(300, **typing())
    rig.halo.resize(1600, 900)
    rig.halo._lay_out()
    assert rig.halo.screen_px == (1600, 900) and rig.halo.board != before
    rig.play(900, **typing())  # and the show goes on
    assert rig.pixels()[..., 3].any()


# -- only paint when something moves ------------------------------------------


class Counted(Halo):
    paints = 0

    def paintEvent(self, event):
        self.paints += 1
        super().paintEvent(event)


@pytest.fixture
def shown(qt, cfg):
    halo = Counted(cfg)
    halo.show()
    QTest.qWait(30)
    halo.paints = 0
    yield halo
    halo.close()


def test_asleep_never_repaints(shown):
    for _ in range(10):
        shown.push(c.HudFrame(0, hand=hand(), pose=c.Pose.POINT))
        shown.push(c.HudFrame(0))
        for cue in ALL_CUES:
            shown.cue(cue)
        QTest.qWait(4)
    assert shown.paints == 0 and not shown._timer.isActive()


def test_awake_but_still_stops_painting(qt, rig):
    rig.play(1500, **pointing())
    scene = rig.halo._scene
    rig.push(**pointing())
    assert rig.halo._scene.changed(scene).isEmpty()
    assert not rig.halo._moving(rig.now)


def test_paints_come_back_and_stop_again(shown):
    shown.push(c.HudFrame(0, **pointing()))
    QTest.qWait(45)
    assert shown.paints > 0 and shown._timer.isActive()


def test_a_notice_shows_while_asleep_and_leaves(rig):
    rig.cue(c.Notice("hold up an open palm"))
    rig.now += 1000
    assert rig.pixels()[..., 3].max() > 200
    assert rig.halo._moving(rig.now)
    rig.now += 5000
    assert not rig.pixels().any()
    assert not rig.halo._moving(rig.now)


@pytest.mark.parametrize("dpr", [1.0, 1.25])
def test_repainting_only_what_changed_leaves_no_ghosts(qt, cfg, dpr):
    """Paint like Qt does, dirty box by dirty box, and end up with the same picture."""
    rig = Rig(cfg, dpr)
    kept = rig.blank()

    def catch_up(before: Scene):
        dirty = rig.halo._scene.changed(before).intersected(QRect(0, 0, *rig.halo.screen_px))
        p = QPainter(kept)
        p.save()
        p.scale(1 / dpr, 1 / dpr)
        p.setClipRect(dirty)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
        p.fillRect(dirty, Qt.GlobalColor.transparent)
        p.restore()
        p.save()
        p.scale(1 / dpr, 1 / dpr)
        p.setClipRect(dirty)
        p.scale(dpr, dpr)
        rig.halo._scene.paint(p, dirty)
        p.restore()
        p.end()

    stroke = sweep("helo")
    steps = [pointing(hold=(c.Pose.SHAKA, i / 6)) for i in range(6)]
    steps += [typing(pen=(4.5 + i / 9, 1.0)) for i in range(24)]
    steps += [
        typing(pen=tuple(stroke[i]), stroke=stroke[: i + 1], squeeze=1.0, down=True)
        for i in range(0, len(stroke), 2)
    ]
    steps += [typing()] * 10 + [{"mode": c.Mode.ASLEEP, "hand": hand(c.Pose.FIST)}] * 6
    cues = {42: resolved(), 46: c.WordSwapped(1, "help"), 48: c.WordDeleted("help")}
    for n, step in enumerate(steps):
        before = rig.halo._scene
        rig.push(**step)
        if n in cues:
            rig.cue(cues[n])
        catch_up(before)
        rig.now += FRAME / 2
        before = rig.halo._scene
        rig.halo._tick()
        catch_up(before)
        rig.now += FRAME / 2
    assert np.abs(as_array(kept) - rig.last_drawn()).max() <= 1


# -- light that stays clean -------------------------------------------------


def test_colour_never_exceeds_alpha(rig):
    rig.play(900, **typing())
    rig.cue(resolved(), c.Suggested("from thin air"), c.SpellCast("z", sweep("qpzm")))
    for _ in range(5):
        rig.now += 60
        seen = rig.pixels()
        assert (seen[..., :3] <= seen[..., 3:]).all()


def test_the_scrim_stays_under_its_limit(rig):
    """Where there is no letter, no more than 45 % of the window behind is taken away."""
    rig.play(1500, **typing(pen=(0.0, 3.0)))
    alpha = rig.pixels()[..., 3] / 255
    board = rig.halo.board
    empty = [(x + 0.5, y + 0.5) for y in range(-2, 3) for x in range(9)]
    seen = [alpha[round(y), round(x)] for x, y in map(board.to_screen, empty)]
    assert 0.2 < max(seen) <= theme.SCRIM_MAX + 0.01


def test_letters_are_legible_on_white_and_on_black(rig):
    rig.play(1500, **typing(pen=(0.0, 3.0)))
    seen = rig.pixels() / 255
    x, y = map(round, rig.halo.board.to_screen(layout.KEYS["h"]))
    here = np.s_[y - 14 : y + 14, x - 14 : x + 14]
    for paper in (0.0, 1.0):
        shade = (seen[..., :3] + paper * (1 - seen[..., 3:])).mean(axis=2)[here]
        assert shade.max() - shade.min() > 0.4


# -- motion -----------------------------------------------------------------


@pytest.mark.parametrize("fps", [30, 15])
def test_the_ring_catches_up_within_a_frame_and_never_overshoots(fps):
    follow, every = theme.Follow(), 1000 / fps
    follow.aim((0, 0), 0)
    for i in range(1, 30):
        follow.aim((300 * i, 0), i * every)
    start = 29 * every
    draws = [follow.at(start + k * 1000 / 60)[0] for k in range(60 // fps)]
    steps = np.diff([300 * 28, *draws])
    assert draws[-1] == pytest.approx(300 * 29, abs=6), "there before the next frame"
    assert steps.min() > 0.8 * steps.max(), "in even steps"
    after = [follow.at(start + t)[0] for t in np.arange(0, 200, 2.0)]
    assert all(b >= a for a, b in zip(after, after[1:], strict=False)) and after[-1] <= 300 * 29
    assert not follow.moving(start + 200)


def test_ring_sits_on_the_physical_cursor(qt, cfg):
    rig = Rig(cfg, 1.25)
    rig.play(600, **pointing(cursor=(500, 250)))
    assert rig.halo._ring.at(rig.now) == pytest.approx((400, 200), abs=0.1)
    rig.play(600, **typing(pen=(3.0, 1.0)))
    assert rig.halo._ring.at(rig.now) == pytest.approx(rig.halo.board.to_screen((3, 1)), abs=0.1)


@pytest.mark.parametrize(("pose", "how"), [(c.Pose.TWO, "join"), (c.Pose.POINT, "tap")])
def test_joining_and_tapping_move_the_fingers_and_leave_the_palm(rig, pose, how):
    rig.play(900, **pointing(hand=hand(pose), pose=pose))
    before = rig.halo._ghost.palm(rig.now)
    for u in (0.3, 0.6, 0.9, 1.0, 1.0, 1.0):
        rig.push(**pointing(hand=hand(pose, **{how: u}), pose=pose, squeeze=u, down=u == 1))
        rig.now += FRAME
    assert math.dist(before, rig.halo._ghost.palm(rig.now)) < 12
    tip = rig.halo._ghost._joints.at(rig.now)[8] + rig.halo._ghost.palm(rig.now)
    if how == "tap":
        assert tip[1] > 300 + 20  # you see it dip below the cursor


def test_the_tip_of_the_index_finger_is_the_cursor(rig):
    rig.play(900, **pointing(cursor=(500, 250)))
    ghost = rig.halo._ghost
    tip = ghost._joints.at(rig.now)[8] + ghost.palm(rig.now)
    assert tip == pytest.approx((500, 250), abs=2)


def test_the_key_you_would_type_stands_out(rig):
    rig.play(1500, **typing(pen=(4.5, 1.0), key=None))

    def light(key):
        x, y = map(round, rig.halo.board.to_screen(layout.PAD[key]))
        return rig.pixels()[y - 20 : y + 20, x - 20 : x + 20, :3].sum()

    before = {k: light(k) for k in "gh"}
    rig.push(**typing(pen=(4.5, 1.0), key="g"))
    assert light("g") > 1.3 * before["g"] and light("h") == pytest.approx(before["h"], rel=0.02)


def test_the_keyboard_makes_room_for_a_text_box_at_the_bottom(rig):
    low = rig.halo.board
    rig.play(300, **pointing())
    rig.cue(c.BoxFound(200, 640, 600, 40))
    rig.play(900, **typing())
    high = rig.halo.board
    assert high.to_screen((0, 3.6))[1] < 640 and high.to_screen((0, -1.6))[1] >= 0
    assert high.pitch == low.pitch and rig.pixels().any()
    rig.play(600, **pointing())
    rig.play(600, **typing())  # next time it is back in its usual place
    assert rig.halo.board == low
    for box in (c.BoxFound(200, 40, 600, 40), c.BoxFound(0, 0, 1280, 700)):  # above, whole page
        rig.cue(box)
        assert rig.halo.board == low


def test_shift_stays_lit_until_it_is_used(rig):
    rig.play(1500, **typing())
    rig.cue(c.Shifted(True))
    assert rig.halo._keys._shifted
    rig.play(3000, **typing())
    x, y = map(round, rig.halo.board.to_screen(layout.PAD[layout.SHIFT]))
    lit = rig.pixels()[y - 20 : y + 20, x - 20 : x + 20, :3].sum()
    rig.cue(c.Shifted(False))
    rig.play(100, **typing())
    assert rig.pixels()[y - 20 : y + 20, x - 20 : x + 20, :3].sum() < lit


def test_ghost_hand_has_the_configured_height_whatever_its_distance(rig, cfg):
    for size in (0.12, 0.3):
        rig.play(900, **pointing(hand=hand(c.Pose.PALM, size=size), pose=c.Pose.PALM))
        joints = rig.halo._ghost._joints.at(rig.now)
        assert np.ptp(joints[:, 1]) == pytest.approx(cfg.halo.hand_px, rel=0.2)


def test_letters_can_turn_around_in_mid_air(rig):
    rig.play(300, **typing())
    keys = rig.halo._keys
    out = keys._open.at(rig.now)
    rig.push(**pointing())
    assert keys._open.at(rig.now) == pytest.approx(out)
    rig.play(1500, **pointing())
    assert keys._open.at(rig.now) == 0


# -- robustness ---------------------------------------------------------------


def test_cues_before_the_first_frame(rig):
    rig.cue(*ALL_CUES, c.Notice("ready"))
    assert rig.pixels() is not None


@pytest.mark.parametrize("cue", ALL_CUES, ids=lambda cue: type(cue).__name__)
def test_every_cue_plays_out_and_ends(rig, cue):
    rig.play(900, **typing())
    rig.cue(resolved(), cue)
    for _ in range(60):
        rig.now += 40
        rig.pixels()
    assert not rig.halo._moving(rig.now)


def test_rapid_mode_flips(rig):
    modes = [c.Mode.ASLEEP, c.Mode.POINT, c.Mode.TYPE, c.Mode.ASLEEP, c.Mode.TYPE, c.Mode.POINT]
    for i in range(60):
        mode = modes[i % 6]
        rig.push(mode=mode, hand=hand() if i % 4 else None, cursor=(10, 10), pen=(1, 1))
        rig.cue(ALL_CUES[i % len(ALL_CUES)])
        rig.now += 11
        rig.pixels()
    rig.play(4000, mode=c.Mode.ASLEEP)
    assert not rig.pixels().any() and not rig.halo._moving(rig.now)


def test_missing_and_broken_hands(rig):
    broken = hand().copy()
    broken[3] = math.nan
    for bad in (None, broken, np.zeros((21, 3), np.float32)):
        for frame in (pointing, typing):
            rig.play(200, **frame(hand=bad))
            assert np.isfinite([m[:4] for m in rig.halo._scene.marks]).all()
    rig.push(**pointing(cursor=(math.nan, 1)))
    rig.push(**typing(pen=None))
    rig.push(**typing(stroke=np.zeros((1, 2)), down=True))
    rig.push(**typing(stroke=np.zeros((9, 2)), down=True))
    rig.cue(c.WordResolved(3, "a", ranked("a"), np.zeros((0, 2))))
    rig.cue(c.WordResolved(4, "a", ranked("a"), np.full((5, 2), math.nan)))
    rig.pixels()
    assert np.isfinite([m[:4] for m in rig.halo._scene.marks]).all()


def test_only_the_newest_frame_counts_and_cues_keep_their_order(rig):
    def elsewhere():
        for x in range(50):
            rig.halo.push(c.HudFrame(0, **pointing(cursor=(float(x), 0.0))))
        for text in ("a", "b", "c"):
            rig.halo.cue(c.Suggested(text))

    thread = threading.Thread(target=elsewhere)
    thread.start()
    thread.join()
    rig.deliver()
    assert rig.halo._ring.at(rig.now)[0] == 49
    assert rig.halo._whisper._text == "c"


def test_blink_hides_everything_for_a_while(rig):
    rig.play(900, **typing())
    rig.halo.blink(400)
    rig.deliver()
    assert not rig.pixels().any()
    rig.now += 401
    assert rig.pixels().any()


# -- words ------------------------------------------------------------------


@pytest.mark.parametrize("n", range(1, 6))
def test_long_words_stay_in_their_slots(rig, n):
    words = [
        "internationalization",
        "counterrevolutionaries",
        "a" * 60,
        "it's",
        "incomprehensibilities",
    ]
    orbs = Orbs(rig.halo.board, 1.0, 1, words[:n], 0.0)
    spans = sorted(
        (x - w / 2, x + w / 2)
        for i, (x, _) in enumerate(orbs._slots)
        for w in [theme.text_width(*orbs._text(i, i == 0))]
    )
    assert all(b[0] - a[1] > 8 for a, b in zip(spans, spans[1:], strict=False))
    assert spans[0][0] > 0 and spans[-1][1] < SIZE[0]


def test_short_words_keep_their_size(qt):
    assert fit("hello", theme.WORD, 40, 200) == ("hello", 40)


def test_a_swap_trades_places_and_ignores_older_orbs(rig):
    rig.play(900, **typing())
    rig.cue(resolved(seq=7), c.WordSwapped(6, "help"), c.OrbHint(6, "help"))
    assert rig.halo._orbs.words == ["hello", "help", "hell"]
    rig.cue(c.WordSwapped(7, "hell"))
    assert rig.halo._orbs.words == ["hell", "help", "hello"]


def test_the_trail_lands_on_the_letters_of_the_word(rig):
    rig.play(900, **typing())
    rig.cue(resolved())
    effect = rig.halo._passing[-1]
    letters = rig.halo._orbs.outline(effect.N)
    rig.now += effect.MS
    scene = Scene(1.0)
    effect.draw(scene, rig.now)
    ends = np.array([(m.x + m.w / 2, m.y + m.h / 2) for m in scene.marks])
    assert np.abs(ends - letters).max() <= 1


def test_the_comet_waits_for_its_word_and_gives_way(rig):
    stroke = sweep("helo")
    rig.play(900, **typing())
    rig.push(**typing(stroke=stroke, down=True, pen=tuple(stroke[-1])))
    rig.push(**typing())
    assert rig.halo._comet.moving(rig.now)  # let go, not yet understood: still there
    rig.cue(resolved())
    assert not rig.halo._comet.moving(rig.now)
    rig.push(**typing(stroke=stroke[:3], down=True))
    assert rig.halo._comet.moving(rig.now)  # and the next sweep is a new one


def test_leaving_the_keyboard_takes_the_words_along(rig):
    rig.play(900, **typing())
    rig.cue(resolved(), c.Suggested("from thin air"))
    rig.play(1500, **pointing())
    assert rig.halo._orbs is None and rig.halo._whisper._seen.at(rig.now) == 0


def test_a_right_click_sends_out_a_second_ring_a_moment_later(cfg, qt):
    def frames(button):
        rig = Rig(cfg)
        rig.play(900, **pointing())
        rig.cue(c.Clicked(300, 200, button))
        out = []
        for _ in range(12):
            out.append(rig.pixels()[150:250, 250:350].sum())
            rig.now += FRAME
        return out

    left, right = frames("left"), frames("right")
    assert right[:3] == left[:3]  # up to 66 ms: the same single ring
    assert right[5] > left[5]
    assert right[-1] == left[-1]  # and nothing stays behind


# -- the second hand, the strip and the card ----------------------------------


def second(pen=(1.0, 1.0), **k):
    return c.Finger(hand(left=True), pen, layout.tap_at(pen), **k)


def near(rig, at, r=60):
    """What is drawn around a point of the keyboard."""
    x, y = (round(v * rig.dpr) for v in rig.halo.board.to_screen(at))
    return rig.pixels()[max(0, y - r) : y + r, max(0, x - r) : x + r]


def test_a_second_hand_is_drawn_and_goes_away(rig):
    rig.play(1500, **typing(pen=(8.0, 1.0)))
    alone = near(rig, (1.0, 1.0)).copy()
    rig.play(600, **typing(pen=(8.0, 1.0), other=second()))
    assert np.abs(near(rig, (1.0, 1.0)) - alone).max() > 60
    rig.play(1500, **typing(pen=(8.0, 1.0)))
    assert np.abs(near(rig, (1.0, 1.0)) - alone).max() < 12


def test_a_broken_second_hand_is_not_drawn(rig):
    bad = c.Finger(np.full((21, 3), np.nan), (math.nan, 0.0))
    rig.play(300, **typing(other=bad))
    rig.pixels()
    rig.play(300, **pointing())
    assert rig.halo._second.key is None


def test_the_strip_shows_words_and_clears(rig):
    rig.play(1500, **typing(pen=(4.5, 3.0)))
    slot = layout.SLOTS["slot2"]
    empty = near(rig, slot, 20).copy()
    rig.cue(c.Words(("teh", "the"), 1))
    rig.play(400, **typing(pen=(4.5, 3.0)))
    assert np.abs(near(rig, slot, 20) - empty).max() > 60
    rig.cue(c.KeyTapped("slot2", slot), c.Words())
    rig.play(2500, **typing(pen=(4.5, 3.0)))
    assert np.abs(near(rig, slot, 20) - empty).max() < 12


def test_everything_the_writer_says_can_be_drawn(rig):
    rig.play(1500, **typing())
    odd = ("w" * 24, "don't", "I")
    rig.cue(c.Words(odd, 2), c.Corrected("w" * 24, "x"), c.KeyTapped("space", (4.5, 3.0)))
    for name, at in layout.SLOTS.items():
        rig.cue(c.KeyTapped(name, at))
    for frame in (typing(pen=(1.5, -2.0), other=second((7.5, -2.0))), pointing(), typing()):
        rig.play(200, **frame)
        rig.pixels()


def test_the_card_of_gestures_comes_and_goes(rig):
    calm = rig.pixels().copy()
    rig.halo.help()
    rig.deliver()
    rig.now += 500
    assert (rig.pixels() != calm).any()
    rig.halo.help()
    rig.deliver()
    rig.now += 600
    assert (rig.pixels() == calm).all()
    rig.halo.help(True)
    rig.deliver()
    rig.now += 60_000
    assert (rig.pixels() == calm).all() and rig.halo._card is None, "it goes by itself"


def test_the_card_never_covers_the_keys(rig):
    rig.halo.help(True)
    rig.deliver()
    rig.play(900, **typing())
    assert rig.halo._card is None
    rig.halo.help()
    rig.deliver()
    assert rig.halo._card is None


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_a_hand_about_to_leave_lights_that_edge(rig, side):
    rig.play(900, **pointing())
    calm = rig.pixels().copy()
    rig.play(400, **pointing(leaving=side))
    d = np.abs(rig.pixels() - calm).max(axis=2)
    strips = {"left": d[:, :30], "right": d[:, -30:], "top": d[:30], "bottom": d[-30:]}
    assert max(strips, key=lambda k: int(strips[k].sum())) == side and strips[side].max() > 60
    rig.play(1200, **pointing(leaving="nowhere"))
    assert np.abs(rig.pixels() - calm).max() < 12


def test_scrolling_shows_which_way_and_how_hard(rig):
    def light(push):
        rig.play(500, **pointing(scrolling=bool(push), push=push))
        scene = rig.pixels()[..., 0:3].sum(axis=2)
        return scene[245:275, 625:656].sum(), scene[325:356, 625:656].sum()

    calm, up, more = light(0.0), light(0.35), light(1.0)
    assert calm[0] < up[0] < more[0] and up[1] - calm[1] < up[0] - calm[0]
    down = light(-1.0)
    assert down[1] > calm[1] and down[1] - calm[1] > down[0] - calm[0]
    light(math.nan)


# -- typing with all fingers and drawing words --------------------------------


def tips(shift=0.0, down=()):
    home = "asdf  jklp"
    return tuple(
        c.Tip((layout.KEYS[k][0] + shift, layout.KEYS[k][1]), k, f, f in down)
        for f, k in enumerate(home)
        if k != " "
    )


def test_every_fingertip_of_open_hands_has_a_light(rig):
    rig.play(1500, **typing(pen=None, hand=None))
    dark = {k: near(rig, layout.KEYS[k], 14).copy() for k in "asdfjkl"}
    other = c.Finger(hand(left=True), (0.0, 0.0), tips=tips()[:4])
    for _ in range(10):
        rig.play(66, **typing(pen=None, tips=tips()[4:], other=other))
    for k, before in dark.items():
        assert np.abs(near(rig, layout.KEYS[k], 14) - before).max() > 60, k
    rig.play(500, **typing(pen=None, tips=tips(down=(6,))[4:], other=other))
    assert rig.halo._tips.keys == {"j"}
    assert rig.halo._ghost._seen.goal == 0 and rig.halo._ring._seen.goal == 0
    rig.play(1500, **typing(pen=None, hand=None))
    for k, before in dark.items():
        assert np.abs(near(rig, layout.KEYS[k], 14) - before).max() < 12, k


def test_leaving_the_keyboard_takes_the_fingertips_along(rig):
    rig.play(600, **typing(pen=None, tips=tips()))
    rig.play(900, **pointing())
    assert not rig.halo._tips.pens(rig.now) and not rig.halo._tips.keys


def test_a_word_in_the_making_has_a_caret(rig):
    rig.play(1500, **typing())
    rig.cue(c.Words(("hello", "help"), 0))
    rig.play(600, **typing())
    plain = near(rig, layout.SLOTS["slot1"], 60).copy()
    rig.cue(c.Composing("hello"))
    rig.play(100, **typing())
    assert np.abs(near(rig, layout.SLOTS["slot1"], 60) - plain).max() > 60
    rig.cue(c.Composing(""))
    rig.play(100, **typing())
    assert np.abs(near(rig, layout.SLOTS["slot1"], 60) - plain).max() < 12


@pytest.mark.parametrize("which", ["first", "second"])
def test_a_drawn_line_becomes_the_word(rig, which):
    line = np.array([(layout.KEYS[k][0], layout.KEYS[k][1]) for k in "helo"], float)
    rig.play(1200, **typing())
    for n in range(1, 5):
        here = tuple(line[n - 1])
        if which == "first":
            rig.play(100, **typing(pen=here, stroke=line[:n]))
        else:
            other = c.Finger(hand(left=True), here, stroke=line[:n])
            rig.play(100, **typing(other=other))
    comet = rig.halo._comet if which == "first" else rig.halo._comet2
    assert comet._points is not None and len(comet._points) == 4
    rig.cue(c.Drawn("hello", line), c.Words(("hello", "hell"), 0))
    assert rig.halo._passing and comet._points is None
    rig.play(1500, **typing())
    assert not rig.halo._passing
    rig.cue(c.Drawn("", np.zeros((0, 2))), c.Drawn("x" * 40, np.full((3, 2), np.nan)))
    rig.pixels()


def test_an_open_hand_that_has_not_settled_yet_draws_nothing_and_breaks_nothing(rig, monkeypatch):
    wrong = []
    monkeypatch.setattr("sys.excepthook", lambda *e: wrong.append(e))
    other = c.Finger(hand(left=True), None)
    rig.play(200, **typing(pen=None, other=other))
    rig.play(200, **typing(other=other))
    rig.pixels()
    assert not wrong and rig.halo._second.key is None
