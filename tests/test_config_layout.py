import pytest

from keymouse import config, layout


def test_defaults_load(tmp_path):
    cfg = config.load(tmp_path / "none.toml")
    assert cfg.join.close == 0.28 and cfg.reach.x == (0.2, 0.8)
    assert cfg.spells["z"] == "ctrl+z"


def test_user_file_wins_key_by_key(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[join]\nclose = 0.2\n")
    cfg = config.load(f)
    assert cfg.join.close == 0.2 and cfg.join.release == 0.38


@pytest.mark.parametrize(
    "text",
    [
        "[join]\nclsoe = 0.2",
        "[nope]\na = 1",
        "[join]\nclose = 0.9",
        "[tap]\nrebound = 1.5",
        "[pinch]\nclose = 0.2",
        '[join]\nframes = "2"',
        "[reach]\nx = [0.8, 0.2]",
        "[typing]\nwiden = 0.5",
    ],
)
def test_mistakes_are_loud(tmp_path, text):
    f = tmp_path / "c.toml"
    f.write_text(text)
    with pytest.raises(ValueError):
        config.load(f)


def test_every_key_is_found_at_its_own_centre():
    for name, p in {**layout.KEYS, **layout.SPECIALS}.items():
        assert layout.key_at(p) == name
    for name, p in {**layout.PAD, **layout.SLOTS}.items():
        assert layout.tap_at(p) == name


def test_the_key_you_are_on_holds_on_a_little():
    between = 4.54, 1.0  # just past the middle between f..g and h
    assert layout.tap_at((5.04, 1.0)) == "h" and layout.tap_at((5.04, 1.0), "g") == "g"
    assert layout.tap_at((5.2, 1.0), "g") == "h"
    assert layout.tap_at(between) == "g"
    assert layout.tap_at((4.5, 6.0)) is None


def test_what_keys_type():
    assert [layout.typed(k, False) for k in ("a", "7", ",", layout.SPACE)] == ["a", "7", ",", " "]
    assert [layout.typed(k, True) for k in ("a", "2", ",", layout.SPACE)] == ["A", "@", "?", " "]
    assert {
        layout.typed(k, False) for k in (layout.SHIFT, layout.ENTER, layout.DELETE, *layout.SLOTS)
    } == {None}


def test_keys_and_orbs_fit_inside_the_reach():
    left, top, right, bottom = layout.REACH
    for x, y in [*layout.PAD.values(), *layout.SLOTS.values(), *layout.orb_centers(5)]:
        assert left < x < right and top < y < bottom


def test_orbs():
    assert layout.orb_centers(3) == [(4.5, -1.15), (6.5, -1.15), (2.5, -1.15)]
    for i, c in enumerate(layout.orb_centers(5)):
        assert layout.orb_at(c, 5) == i
    assert layout.orb_at((4.5, 0.0), 5) is None


@pytest.mark.parametrize("size", [(1600, 900), (1920, 1080), (1280, 720), (1080, 1920)])
@pytest.mark.parametrize("top", [False, True])
def test_board_fits_the_screen_and_round_trips(size, top):
    b = layout.Board.for_screen(*size, top=top)
    x0, y0 = b.to_screen((-0.5, -2.5))
    x1, y1 = b.to_screen((9.5, 3.5))
    assert x0 >= 0 and y0 >= 0 and x1 <= size[0] and y1 <= size[1]
    assert b.to_keys(b.to_screen((3.25, 1.5))) == pytest.approx((3.25, 1.5))


def test_a_word_in_the_strip_is_easy_to_hit():
    assert layout.tap_at((3.4, -2.0)) == "slot2" and layout.tap_at((2.4, -1.8)) == "slot1"
    assert layout.tap_at((4.0, -1.1)) == "5"  # and the digits below it stay reachable
