import pytest

from keymouse import config, layout


def test_defaults_load(tmp_path):
    cfg = config.load(tmp_path / "none.toml")
    assert cfg.pinch.close == 0.25 and cfg.reach.x == (0.2, 0.8)
    assert cfg.spells["z"] == "ctrl+z"


def test_user_file_wins_key_by_key(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[pinch]\nclose = 0.2\n")
    cfg = config.load(f)
    assert cfg.pinch.close == 0.2 and cfg.pinch.release == 0.40


@pytest.mark.parametrize(
    "text",
    [
        "[pinch]\nclsoe = 0.2",
        "[nope]\na = 1",
        "[pinch]\nclose = 0.9",
        '[pinch]\nframes = "2"',
        "[reach]\nx = [0.8, 0.2]",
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


def test_keys_and_orbs_fit_inside_the_reach():
    left, top, right, bottom = layout.REACH
    for x, y in [*layout.KEYS.values(), *layout.SPECIALS.values(), *layout.orb_centers(5)]:
        assert left < x < right and top < y < bottom


def test_orbs():
    assert layout.orb_centers(3) == [(4.5, -1.15), (6.5, -1.15), (2.5, -1.15)]
    for i, c in enumerate(layout.orb_centers(5)):
        assert layout.orb_at(c, 5) == i
    assert layout.orb_at((4.5, 0.0), 5) is None


@pytest.mark.parametrize("size", [(1600, 900), (1920, 1080), (1280, 720), (1080, 1920)])
def test_board_fits_the_screen_and_round_trips(size):
    b = layout.Board.for_screen(*size)
    x0, y0 = b.to_screen((-0.5, layout.SUGGEST_ROW - 0.5))
    x1, y1 = b.to_screen((9.5, 3.5))
    assert x0 >= 0 and y0 >= 0 and x1 <= size[0] and y1 <= size[1]
    assert b.to_keys(b.to_screen((3.25, 1.5))) == pytest.approx((3.25, 1.5))
