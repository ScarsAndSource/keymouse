import dataclasses
import time

import numpy as np
import pytest

from keymouse import config
from keymouse.layout import KEYS
from keymouse.scribe import decoder
from keymouse.scribe.decoder import Scribe, letters_of, resample, shape

CFG = config.load(config.Path("none")).scribe


@pytest.fixture(scope="module")
def scribe():
    return Scribe(CFG)


def path(word):
    return np.array([KEYS[c] for c in letters_of(word)])


def words(candidates):
    return [c.word for c in candidates]


# -- geometry --------------------------------------------------------------


def test_resample_spaces_points_evenly_and_keeps_the_ends():
    p = np.array([(0, 0), (0, 0), (3, 0), (3, 0), (3, 1)], float)
    out = resample(p, 5)
    assert out == pytest.approx(np.array([(0, 0), (1, 0), (2, 0), (3, 0), (3, 1)]))


def test_resample_treats_a_batch_like_its_members():
    batch = np.random.default_rng(0).normal(size=(6, 9, 2))
    together = resample(batch, 32)
    assert together.shape == (6, 32, 2)
    for one, p in zip(together, batch, strict=True):
        assert one == pytest.approx(resample(p, 32))


def test_resample_of_a_standstill_stays_there():
    assert resample(np.full((4, 2), 2.5), 8) == pytest.approx(np.full((8, 2), 2.5))
    assert resample(np.array([(1.0, 2.0)]), 3) == pytest.approx(np.array([(1, 2)] * 3))


def test_shape_forgets_place_and_size_only():
    p = path("keymouse")
    assert shape(p * 3 + 7) == pytest.approx(shape(p))
    assert np.abs(shape(p) - shape(p[::-1])).max() > 0.1


# -- words -----------------------------------------------------------------


def test_letters_collapse_doubles_and_skip_what_has_no_key():
    assert [letters_of(w) for w in ("Hello", "don't", "too", "aa")] == ["helo", "dont", "to", "a"]


def test_the_vocabulary_is_worth_offering(scribe):
    known = set(scribe.words)
    assert {"don't", "i'm", "we'll", "its", "it's", "ill"} <= known
    assert not {"dont", "im", "didnt", "i", "a", "3rd", "u.s"} & known
    assert len(known) == len(scribe.words)


def test_own_words_keep_their_spelling_and_replace_ours():
    cfg = dataclasses.replace(CFG, vocabulary=3000, my_words=("London", "yk"))
    scribe = Scribe(cfg)
    assert "London" in scribe.words and "london" not in scribe.words
    assert words(scribe.decode(path("london")))[0] == "London"
    assert words(scribe.decode(path("yk")))[0] == "yk"


@pytest.mark.parametrize("pair", [("to", "too"), ("of", "off")])
def test_words_with_the_same_path_are_both_offered(scribe, pair):
    assert set(pair) <= set(words(scribe.decode(path(pair[0]), k=3)))


def test_a_clean_hello_is_hello(scribe):
    assert words(scribe.decode(path("hello")))[0] == "hello"


def test_common_words_come_back_from_their_own_path(scribe):
    common = sorted(range(len(scribe.words)), key=lambda i: -scribe.logf[i])[:2000]
    misses = []
    for word in (scribe.words[i] for i in common):
        offered = [letters_of(w) for w in words(scribe.decode(path(word)))]
        assert letters_of(word) in offered[:3], word
        if offered[0] != letters_of(word):
            misses.append(word)
    assert len(misses) <= 0.03 * len(common), misses


# -- sweeps of any quality -------------------------------------------------


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((0, 2)),
        [],
        [(1.0, 1.0)],
        [(1.0, 1.0)] * 9,
        [(np.nan, np.nan)] * 5,
        [(np.nan, 1.0), (2.0, 1.0), (np.inf, 0.0)],
    ],
)
def test_a_sweep_that_goes_nowhere_is_a_tap_and_no_word(scribe, points):
    assert scribe.decode(points) == []
    assert scribe.is_tap(points)


def test_bad_points_inside_a_sweep_do_not_matter(scribe):
    p = np.repeat(path("world"), 3, axis=0)
    dirty = np.insert(p, 4, np.nan, axis=0)
    assert scribe.decode(dirty) == scribe.decode(path("world"))


def test_rude_words_are_offered_but_not_typed_by_accident(scribe):
    words = [c.word for c in scribe.decode(path("sit"))]
    assert words[0] == "sit" and "shit" in words


def test_an_unsteady_tap_is_still_a_tap(scribe):
    wobble = [(3 + 0.1 * (-1) ** i, 1 + 0.1 * (-1) ** (i // 2)) for i in range(40)]
    assert scribe.is_tap(wobble)


def test_tap_or_sweep(scribe):
    assert scribe.is_tap([(3, 1), (3.2, 1), (3.2, 1.3)])
    assert not scribe.is_tap(path("we"))


def test_scores_are_sorted_and_k_is_respected(scribe):
    found = scribe.decode(path("there"), k=7)
    scores = [c.score for c in found]
    assert len(found) == 7 and scores == sorted(scores, reverse=True)
    assert all(np.isfinite(scores))


def test_the_search_widens_once_then_gives_up():
    scribe = Scribe(dataclasses.replace(CFG, vocabulary=3000, prune=0.5))
    p = path("hello")
    assert "hello" in words(scribe.decode(p + (0, -0.9)))
    assert scribe.decode(p + (0, -9.0)) == []


def test_decoding_is_quick(scribe):
    sweeps = [path(w) for w in ("the", "should", "world", "are", "going", "to", "different")] * 3
    ms = []
    for p in sweeps:
        t0 = time.perf_counter()
        scribe.decode(p)
        ms.append((time.perf_counter() - t0) * 1e3)
    assert np.median(ms) < 20


# -- the cache -------------------------------------------------------------

SMALL = dataclasses.replace(CFG, vocabulary=500)


def test_the_cache_gives_the_same_decoder_without_building(tmp_path, monkeypatch):
    fresh = Scribe(SMALL, tmp_path / "cache")
    monkeypatch.setattr(decoder, "_make", None)  # calling it would fail
    cached = Scribe(SMALL, tmp_path / "cache")
    assert cached.words == fresh.words
    assert cached.decode(path("hello")) == fresh.decode(path("hello"))


def test_a_changed_input_makes_a_new_cache_and_removes_the_old(tmp_path):
    Scribe(SMALL, tmp_path)
    (old,) = tmp_path.iterdir()
    scribe = Scribe(dataclasses.replace(SMALL, my_words=("zork",)), tmp_path)
    (new,) = tmp_path.iterdir()
    assert new != old and "zork" in scribe.words


@pytest.mark.parametrize("damage", [b"", b"not a zip", None])
def test_a_damaged_cache_is_rebuilt(tmp_path, damage):
    Scribe(SMALL, tmp_path)
    (file,) = tmp_path.iterdir()
    whole = file.read_bytes()
    file.write_bytes(whole[: len(whole) // 2] if damage is None else damage)
    assert words(Scribe(SMALL, tmp_path).decode(path("hello")))
    assert file.stat().st_size == len(whole)


def test_an_unwritable_cache_costs_only_time(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("in the way")
    assert Scribe(SMALL, blocker).words
