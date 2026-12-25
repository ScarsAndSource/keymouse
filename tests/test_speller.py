"""The real word list, built once for all tests here."""

import dataclasses
import re
import tomllib

import numpy as np
import pytest

from keymouse import config, layout
from keymouse.habits import COLUMNS, Habit, Habits
from keymouse.scribe import speller as sp
from keymouse.scribe.aim import Aim, HandAim
from keymouse.scribe.speller import Speller, Tap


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


# -- open hands ---------------------------------------------------------------

TAUGHT = {char: f for f, column in enumerate(COLUMNS) for char in column}


def played(word, sigma=(0.0, 0.0), seed=0):
    """The taps of open hands, every letter by the finger that is taught."""
    rng = np.random.default_rng(seed)
    return [
        Tap(tuple((np.array(layout.KEYS[k]) + rng.normal(0, 1, 2) * sigma).tolist()), TAUGHT[k])
        for k in sp.bare(word)
    ]


@pytest.mark.parametrize(
    "word",
    ["hello", "the", "keyboard", "I", "don't", "nahi", "matlab", "karna", "tomorrow"],
)
def test_words_of_open_hands(speller, word):
    g = speller.compose(played(word))
    assert g.options[0] == g.best == word and g.known and len(g.options) <= 3


def test_open_hands_need_no_rows(speller):
    """Level hands: the fingertips hardly move up and down."""
    level = [tap._replace(at=(tap.at[0], 1.0)) for tap in played("because")]
    assert speller.compose(level).best == "because"


def test_accidents_of_open_hands(speller):
    taps = played("something")
    assert speller.compose(taps[:3] + taps[4:]).best == "something"
    along = Tap((8.5, 1.2), 8)  # the ring finger goes along with the middle finger on i
    assert speller.compose([*taps[:7], along, *taps[7:]]).best == "something"
    assert speller.compose([taps[1], taps[0], *taps[2:]]).best == "something"
    wild = taps[4]._replace(at=(taps[4].at[0] + 4, 3.5))
    assert speller.compose([*taps[:4], wild, *taps[5:]]).best == "something"


def test_a_thumb_that_was_missed(speller):
    assert speller.compose(played("thisproblem")).best == "this problem"
    assert speller.compose(played("goodmorning")).best == "good morning"


def test_the_words_before_help_open_hands(speller):
    taps = [tap._replace(at=(tap.at[0], 1.0)) for tap in played("hai")]
    speller.before = ("mujhe", "nahi", "pata")
    hindi = speller.compose(taps)
    speller.before = ("i", "will", "see")
    assert hindi.best == "hai" and hindi.lead > speller.compose(taps).lead + 1
    his, hai = speller.prior(["his", "hai"])
    assert his > hai


def test_a_pointing_finger_is_certain(speller):
    taps = played("cat")
    assert speller.compose(taps).best == "cat"
    pointed = Tap((3.5, 2.0), None, "v")
    options = speller.compose([pointed, *taps[1:]]).options
    assert options and all(word[0] == "v" for word in options)


def test_letters_that_make_no_word(speller):
    """Every letter pointed at: whatever it is, it comes out as it is."""
    taps = [Tap(layout.KEYS[k], None, k) for k in "xqzjvkw"]
    g = speller.compose(taps)
    assert g.best == "xqzjvkw" and not g.known
    speller.learn("xqzjvkw")
    assert speller.compose(played("xqzjvkw")).best == "xqzjvkw"


def test_open_hands_never_make_rude_words(speller):
    for word in ("fuck", "shit", "bitch"):
        for option in speller.compose(played(word)).options:
            assert not option.lower().startswith(sp.RUDE_ROOTS)


def test_practice_tells_who_types_what(speller):
    """Somebody who types everything with the index fingers."""
    word = "was"
    taps = [Tap(layout.KEYS[k], 3 if layout.KEYS[k][0] < 4.6 else 6) for k in word]
    unsure = speller.compose(taps)
    left = (0.0, 0.0, 0.0, 1.0) + (0.0,) * 6
    right = (0.0,) * 6 + (1.0,) + (0.0,) * 3
    who = {k: left if x < 4.6 else right for k, (x, _) in layout.KEYS.items()}
    speller.habits = Habits(who=who, practised=True)
    sure = speller.compose(taps)
    assert sure.best == word and (unsure.best != word or sure.lead > unsure.lead)


def test_open_hands_read_on_and_back(speller, cfg, cache):
    taps = played("definitely", (0.5, 0.8), 3)
    for n in range(1, len(taps) + 1):
        speller.compose(taps[:n])
    speller.compose(taps[:4])
    speller.compose(played("other"))
    fresh = Speller(cfg.scribe, cache)
    assert speller.compose(taps) == fresh.compose(taps)
    assert speller.compose(taps[:6]) == Speller(cfg.scribe, cache).compose(taps[:6])
    assert speller.compose([]) == sp.Guess()


def test_context_weighs_every_word_alike(speller):
    """Finding the best words anew for a context must not depend on the short cut taken."""
    for before in [(), ("i", "am"), ("kya", "kar", "raha")]:
        speller.before = before
        reader = speller._reader()
        best, ends = speller._tree.weigh(reader.scores)
        assert np.array_equal(best, reader.best) and np.array_equal(ends, reader.ends)


def test_mashing_does_no_harm(speller):
    rng = np.random.default_rng(1)
    fingers = [f for f in range(10) if f not in (4, 5)]
    taps = [
        Tap((float(x), float(y)), int(f))
        for x, y, f in zip(
            rng.uniform(-0.9, 9.9, 60), rng.uniform(-2.5, 3.6, 60), rng.choice(fingers, 60),
            strict=True,
        )
    ]  # fmt: skip
    for n in range(1, 61):
        g = speller.compose(taps[:n])
        assert g.options and all(g.options) and len(set(g.options)) == len(g.options)


def test_most_words_of_open_hands_come_out_right(speller):
    """Taps as loose as they are in the air, no other accidents, no context."""
    ranked = sorted(speller._zipf, key=speller._zipf.get, reverse=True)
    words = [w for w in ranked[:2000:16] if w.isalpha() and len(w) > 2]
    got = [speller.compose(played(w, (0.55, 0.9), i)).options for i, w in enumerate(words)]
    first = sum(sp.bare(o[0]) == w for o, w in zip(got, words, strict=True))
    offered = sum(w in map(sp.bare, o) for o, w in zip(got, words, strict=True))
    assert first / len(words) > 0.7 and offered / len(words) > 0.82


def test_hands_learn_who_types_what():
    aim = HandAim(Habits(tuple(Habit((0.1, 0.0)) for _ in range(10))))
    assert aim.correct(7, (1.0, 1.0)) == (0.9, 1.0)
    taps = [Tap(layout.KEYS["w"], 3), Tap(layout.KEYS["e"], 3)]
    before = aim.habits.who["w"][3]
    for _ in range(20):
        aim.learn("we", taps)
        aim.learn("wet", taps)  # one too few: says nothing
    after = aim.habits
    assert before < 0.2 and after.who["w"][3] > 0.8 and after.who["s"][3] > 0.4
    assert (
        sum(after.who["w"]) == pytest.approx(1)
        and after.who["o"] == HandAim(Habits()).habits.who["o"]
    )
    assert after.fingers[0].off == (0.1, 0.0), "what was learned about the aim stays here"
