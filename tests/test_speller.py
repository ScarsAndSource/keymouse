"""The real word list, built once for all tests here."""

import dataclasses
import re
import tomllib

import numpy as np
import pytest

from keymouse import config, layout
from keymouse.scribe import speller as sp
from keymouse.scribe.aim import Aim
from keymouse.scribe.speller import Speller


@pytest.fixture(scope="module")
def cfg():
    return config.load(config.DEFAULTS)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("cache")


@pytest.fixture(scope="module")
def made(cfg, cache):
    return Speller(cfg.scribe, cache)


@pytest.fixture
def speller(made, cfg, cache):
    """A fresh one from the cache."""
    return Speller(cfg.scribe, cache)


def tapped(word, sigma=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [tuple(np.array(layout.KEYS[k]) + rng.normal(0, sigma, 2)) for k in sp.bare(word)]


def guess(speller, typed, at=None):
    return speller.guess(typed, at or tapped(typed))


@pytest.mark.parametrize(
    ("typed", "meant"),
    [
        ("teh", "the"),
        ("becasue", "because"),
        ("recieve", "receive"),
        ("tomorow", "tomorrow"),
        ("wprld", "world"),
        ("keybpard", "keyboard"),
        ("helllo", "hello"),
        ("dont", "don't"),
        ("Teh", "The"),
        ("TEH", "THE"),
        ("i", "I"),
        ("im", "I'm"),
        ("lets", "let's"),
        ("alot", "a lot"),
        ("tommorpw", "tomorrow"),  # two accidents
        ("becayde", "because"),
        ("kehboarf", "keyboard"),
        ("nahk", "nahi"),
        ("matkab", "matlab"),
        ("inthe", "in the"),
        ("ithink", "I think"),
    ],
)
def test_slips(speller, cfg, typed, meant):
    g = guess(speller, typed)
    assert g.best == meant and g.lead >= cfg.words.margin and meant in g.options


MEANT = """
    the hello were well its a kk lol keyboard maruti fastapi yk btw sooo hmmm iPhone quiz axe queue
    kuch theek nahi nhi yaar matlab mtlb karna haan accha acha toh abhi kyu kyun bohot jaunga dekhte
    idts js nah tbh wdym gonna ok u
"""


@pytest.mark.parametrize("word", MEANT.split())
def test_words_that_are_meant(speller, cfg, word):
    g = guess(speller, word)
    assert g.best is None or g.lead < cfg.words.margin


def test_where_you_tapped_decides(speller):
    """A tap between two keys may mean either of them. One in the middle of a key means it."""
    at = tapped("hrllo")
    sure = guess(speller, "hrllo", at).lead
    at[1] = (2.52, 0.0)  # hardly on r, almost on e
    assert guess(speller, "hrllo", at).lead > sure + 2


@pytest.mark.parametrize(
    ("typed", "low", "meant"),
    [
        ("w9rld", {1: 0.4}, "world"),
        ("5here", {0: 0.4}, "there"),
        ("computr5", {7: 0.3}, "computer"),
        ("co.puter", {2: -0.4}, "computer"),
        ("se en", {2: -0.4}, "seven"),
        ("thebcat", {3: 0.4}, "the cat"),
        ("kyavhai", {3: 0.4}, "kya hai"),
        ("ibthinkvso", {1: 0.45, 7: 0.45}, "I think so"),
    ],
)
def test_a_row_too_high_or_too_low(speller, cfg, typed, low, meant):
    at = [layout.PAD[layout.SPACE if k == " " else k] for k in typed]
    at = [(x, y + low.get(i, 0.0)) for i, (x, y) in enumerate(at)]
    g = speller.guess(typed, at)
    assert g.best == meant and g.lead >= cfg.words.margin and meant in g.options


@pytest.mark.parametrize(
    "typed", ["2nd", "5pm", "4k", "i5", "mp3", "b2b", "42", "h264", "to.go", "the.cat"]
)
def test_digits_and_stops_that_are_meant(speller, cfg, typed):
    g = speller.guess(typed, [layout.PAD[k] for k in typed])
    assert g.best is None or g.lead < cfg.words.margin


def test_the_words_before_help(speller):
    speller.before = ()
    alone = guess(speller, "hsi")
    speller.before = ("kya", "kar", "raha")
    assert guess(speller, "hsi").best == "hai" and guess(speller, "hsi").lead > alone.lead
    assert "hu" in speller.follow() or "hai" in speller.follow()
    speller.before = ("i", "want", "to")
    assert len(speller.follow()) == 3 and "be" in speller.follow()
    speller.before = ("",)
    assert speller.follow() == ()


def test_common_english_never_turns_into_anything_else(speller, cfg):
    """However much Hindi there is on the list."""
    english = [w for w, _ in sp.vocabulary(cfg.scribe)[:1500] if w.isalpha()]
    for w in english:
        g = guess(speller, w)
        assert not g.best or g.lead < cfg.words.margin or sp.bare(g.best) == w, w


def test_letters_tell_a_name_from_a_slip(speller):
    assert speller._sounds_like_a_word("priya") > speller._sounds_like_a_word("kehbo") + 1


def test_a_rude_word_that_you_typed_is_yours(speller):
    assert guess(speller, "shitty").best is None and speller.known("shitty")


def test_the_lists_are_sound(cfg):
    listed, hindi, usual = sp._hinglish()
    assert len(hindi) > 800 and usual <= listed.keys()
    assert all(w.isascii() and w.isalpha() and w.islower() for w in listed)
    assert all(2 < zipf < 7 for zipf in listed.values())
    pairs = sp._pairs()
    assert len(pairs) > 200 and all(re.fullmatch("[a-z' ]+", w) for w in pairs)


def test_the_lists_are_packed():
    with (config.DEFAULTS.parent.parent / "pyproject.toml").open("rb") as f:
        packed = tomllib.load(f)["tool"]["setuptools"]["package-data"]["keymouse"]
    assert "scribe/*.txt" in packed


def test_aim():
    aim = Aim()
    for _ in range(60):
        aim.learn("hello", [aim.correct((x + 0.1, y + 0.3)) for x, y in tapped("hello")])
    assert aim.off == pytest.approx((0.1, 0.3), abs=0.02)
    before = aim.off
    aim.learn("hello", tapped("hell"))
    aim.learn("a", [(5.0, 1.0)])
    assert aim.off == before
    for _ in range(500):
        aim.learn("a", [(1.0, 2.0)])
    assert max(aim.off) <= 0.45


def test_unfinished_words_are_offered(speller):
    options = guess(speller, "keyb").options
    assert "keyboard" in options and len(options) <= 3


def test_learned_words_are_words(speller):
    assert not speller.known("teh") and not speller.known("zzyzx")
    speller.learn("teh", "zzyzx", "zzyzx", "x")
    assert speller.known("teh") and guess(speller, "teh").best is None
    assert "zzyzx" in guess(speller, "zzyz").options
    speller.learn()


def test_nonsense_gives_nothing(speller):
    empty = sp.Guess()
    for typed, at in [("", []), ("a1", [(0, 0)] * 2), ("don't", [(0, 0)] * 4), ("ab", [(0, 0)])]:
        assert speller.guess(typed, at) == empty
    assert speller.guess("a" * 25, [(0.0, 1.0)] * 25) == empty
    far = speller.guess("qzxj", [(900.0, -900.0)] * 4)
    assert far.lead < 2.5


def test_reading_on_is_the_same_as_reading_afresh(speller, cfg, cache):
    at = tapped("definately", 0.3, 4)
    word = "definately"
    for n in range(1, len(word) + 1):
        speller.guess(word[:n], at[:n])
    speller.guess(word[:6], at[:6])
    ours, fresh = speller.guess(word, at), Speller(cfg.scribe, cache).guess(word, at)
    assert ours == fresh


def test_rude_words_are_never_offered(speller):
    for start in ("shi", "fuc", "bitc", "cun"):
        for option in guess(speller, start).options:
            assert not option.startswith(sp.RUDE_ROOTS) or option == start


def test_most_slips_are_found_and_right_words_left_alone(speller, cfg):
    """The promise, on taps that stray as they do on a real keyboard."""
    ranked = sorted(speller._zipf, key=speller._zipf.get, reverse=True)
    words = [w for w in ranked[200:4000:12] if w.isalpha() and len(w) > 2]
    fixed = slips = spoiled = right = 0
    for i, w in enumerate(words):
        at = tapped(w, 0.3, i)
        keys = [layout.tap_at(p) for p in at]
        if not all(k in layout.KEYS for k in keys):
            continue
        typed = "".join(keys)
        g = speller.guess(typed, at)
        text = g.best if g.best and g.lead >= cfg.words.margin else typed
        if typed == w:
            right += 1
            spoiled += text != w
        else:
            slips += 1
            fixed += text == w
    assert slips > 50 and right > 50
    assert spoiled == 0 and fixed / slips > 0.7


def test_the_cache_heals_itself(cfg, tmp_path, monkeypatch):
    arrays = sp._make(dataclasses.replace(cfg.scribe, vocabulary=300, my_words=()))
    made = []
    monkeypatch.setattr(sp, "_make", lambda _: made.append(1) or arrays)
    Speller(cfg.scribe, tmp_path)
    (path,) = tmp_path.glob("speller-*.npz")
    whole = path.read_bytes()
    for broken in (b"", b"PK\x03\x04junk", whole[: len(whole) // 2]):
        path.write_bytes(broken)
        assert Speller(cfg.scribe, tmp_path)._words == arrays[0]
    assert len(made) == 4 and path.read_bytes() == whole
    Speller(cfg.scribe, tmp_path)
    assert len(made) == 4


def test_a_changed_list_is_a_new_cache(cfg, tmp_path, monkeypatch):
    arrays = sp._make(dataclasses.replace(cfg.scribe, vocabulary=300, my_words=()))
    monkeypatch.setattr(sp, "_make", lambda _: arrays)
    Speller(cfg.scribe, tmp_path)
    (old,) = tmp_path.glob("speller-*.npz")
    more = tmp_path / "more.txt"
    more.write_text(sp.HINGLISH.read_text("utf-8") + ", naya\n[4.0]\nzzyzx\n", "utf-8")
    monkeypatch.setattr(sp, "HINGLISH", more)
    Speller(cfg.scribe, tmp_path)
    (new,) = tmp_path.glob("speller-*.npz")
    assert new != old
