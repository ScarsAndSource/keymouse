import dataclasses
import json

import numpy as np
import pytest

from keymouse import config
from keymouse.layout import KEYS, SPECIALS, STAR
from keymouse.scribe.decoder import letters_of, resample
from keymouse.scribe.spells import Spellbook

CFG = config.load(config.Path("none"))
STAR_AT = np.array(SPECIALS[STAR])


@pytest.fixture
def book(tmp_path):
    return Spellbook(CFG, tmp_path / "spells.json")


def drawing(corners, lead=False, noise=0.06, seed=0):
    """A polyline from the star, or after a straight stroke that leads from the star to it."""
    p = np.array(corners, float)
    p = np.vstack([STAR_AT, p + STAR_AT + (1.0, -2.6)]) if lead else p - p[0] + STAR_AT
    p = resample(p, 30)
    return p + np.random.default_rng(seed).normal(0, noise, p.shape)


def ring(radius=1.2, start=0.0, way=1, flat=1.0):
    t = start + way * np.linspace(0, 2 * np.pi, 24)
    return np.stack([radius * np.cos(t), flat * radius * np.sin(t)], axis=1)


Z = [(0, 0), (2.5, 0), (0, 2), (2.5, 2)]
TICK = [(0, 0), (0.7, 0.9), (2.4, -1.4)]


@pytest.mark.parametrize("lead", [False, True])
@pytest.mark.parametrize(("name", "corners"), [("z", Z), ("tick", TICK), ("circle", ring())])
def test_the_built_in_spells(book, name, corners, lead):
    for seed in range(10):
        assert book.match(drawing(corners, lead, seed=seed)) == name


@pytest.mark.parametrize("way", [1, -1])
@pytest.mark.parametrize("start", np.linspace(0, 6, 7))
@pytest.mark.parametrize("flat", [0.8, 1.25])
def test_a_circle_from_anywhere_in_either_direction(book, way, start, flat):
    assert book.match(drawing(ring(1.0, start, way, flat))) == "circle"


def test_size_does_not_matter_but_a_twitch_is_no_spell(book):
    assert book.match(drawing(np.array(Z) * 1.7)) == "z"
    assert book.match(drawing(np.array(Z) * 0.2, noise=0.01)) is None


@pytest.mark.parametrize("points", [np.zeros((0, 2)), [(0, 3)], [(np.nan, 1)] * 4, [(0, 3)] * 5])
def test_nothing_drawn_is_no_spell(book, points):
    assert book.match(points) is None


def test_straight_lines_are_no_spell(book):
    rng = np.random.default_rng(1)
    lines = [[(0, 0), (rng.uniform(1, 9), rng.uniform(-3, 0.5))] for _ in range(200)]
    cast = [book.match(drawing(line, seed=i)) for i, line in enumerate(lines)]
    assert sum(c is not None for c in cast) <= 8


def test_words_swept_from_the_star_are_rarely_spells(book):
    from wordfreq import top_n_list

    rng = np.random.default_rng(2)
    words = [w for w in top_n_list("en", 700) if len(letters_of(w)) >= 2]
    cast = []
    for word in words:
        keys = np.array([KEYS[c] for c in letters_of(word)])
        aims = np.vstack([STAR_AT, keys + rng.normal(0, 0.3, keys.shape)])
        cast.append(book.match(resample(aims, 30)))
    assert sum(c is not None for c in cast) <= 0.02 * len(words)


# -- recording -------------------------------------------------------------

LOOP = [(0, 0), (2, -2), (0, -2), (2, 0)]  # an alpha lying on its side: nothing we ship


def test_a_recorded_spell_replaces_ours_and_survives(tmp_path, book):
    assert book.match(drawing(LOOP)) is None
    book.record("tick", drawing(LOOP))
    for b in (book, Spellbook(CFG, tmp_path / "spells.json")):
        assert b.match(drawing(LOOP, seed=5)) == "tick"
        assert b.match(drawing(TICK)) is None
        assert b.match(drawing(Z)) == "z"


def test_a_spell_of_your_own_needs_the_config_and_a_drawing(tmp_path):
    cfg = dataclasses.replace(CFG, spells={**CFG.spells, "bold": "ctrl+b"})
    book = Spellbook(cfg, tmp_path / "s.json")
    assert book.names == ("circle", "z", "tick")
    book.record("bold", drawing(LOOP))
    assert book.names == ("circle", "z", "tick", "bold")
    assert book.match(drawing(LOOP, seed=3)) == "bold"
    # Taken out of the config again, it is never cast.
    assert Spellbook(CFG, tmp_path / "s.json").match(drawing(LOOP)) is None


def test_no_spells_at_all(tmp_path):
    book = Spellbook(dataclasses.replace(CFG, spells={}), tmp_path / "s.json")
    assert book.names == () and book.match(drawing(Z)) is None


def test_unusable_recordings_are_refused_and_change_nothing(tmp_path, book):
    with pytest.raises(ValueError):
        book.record("nope", drawing(LOOP))
    with pytest.raises(ValueError):
        book.record("z", [(0, 3), (0.1, 3)])
    assert not (tmp_path / "spells.json").exists() and book.match(drawing(Z)) == "z"


@pytest.mark.parametrize(
    "text", ["", "{", "[]", '{"z": 3}', '{"z": [["a", 1]]}', json.dumps({"z": [[1, 2]]})]
)
def test_a_damaged_file_leaves_the_built_in_spells(tmp_path, text):
    (tmp_path / "s.json").write_text(text)
    assert Spellbook(CFG, tmp_path / "s.json").match(drawing(Z)) == "z"
