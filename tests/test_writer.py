"""Taps in, text out: what the box contains is all that counts."""

import dataclasses
import math
import random
import threading
import time

import numpy as np
import pytest
from fakes import FakeGuard, FakeScribe, FakeSpeller, FakeTouch

from keymouse import config, layout, writer
from keymouse import contracts as c
from keymouse.habits import COLUMNS, THUMBS, Habit, Habits
from keymouse.scribe.speller import Guess, Speller
from keymouse.writer import Writer

SPECIAL = {" ": layout.SPACE, "<": layout.DELETE, "\n": layout.ENTER, "^": layout.SHIFT}
SPECIAL |= {"[": "slot1", "|": "slot2", "]": "slot3"}


LINE = np.array([(2.0, 0.0), (5.0, 1.0)])


def finger_of(char):
    return next((f for f, column in enumerate(COLUMNS) if char in column), 8)


class Rig:
    """Without the thread: every tap is handled at once. "<" is delete, "^" shift, "[|]" slots."""

    def __init__(self, cfg, speller=None, scribe=None, habits=None, **words):
        cfg = dataclasses.replace(cfg, words=dataclasses.replace(cfg.words, **words))
        self.touch, self.guard, self.cues = FakeTouch(), FakeGuard(), []
        self.speller = speller or FakeSpeller()
        self.now = 0.0
        self.w = Writer(
            cfg,
            touch=self.touch,
            guard=self.guard,
            make_speller=lambda: self.speller,
            cue=self.cues.append,
            make_scribe=(lambda: scribe) if scribe else None,
            habits=habits,
            clock=lambda: self.now,
        )
        self.w.load()

    def type(self, text):
        for char in text:
            self.w.tap(c.KeyTap(SPECIAL.get(char, char)))
            self.w.flush()
        return self.touch.box

    def tap(self, key, dx=0.0, dy=0.0):
        """Off the centre of its key."""
        x, y = layout.PAD[SPECIAL.get(key, key)]
        self.w.tap(c.KeyTap(SPECIAL.get(key, key), (x + dx, y + dy)))
        self.w.flush()
        return self.touch.box

    def play(self, text):
        """With open hands: every letter by the finger that is taught, "_" is a thumb."""
        for char in text:
            self.now += 1.0
            key = layout.SPACE if char == "_" else SPECIAL.get(char, char)
            at = (layout.PAD | layout.SLOTS)[key]
            self.w.tap(c.KeyTap(key, at, 4 if char == "_" else finger_of(char)))
            self.w.flush()
        return self.touch.box

    def draw(self, word=None):
        if word:
            self.w._scribe = FakeScribe(*word.split("|"))
        self.w.stroke(c.StrokeDone(c.Stroke(1, LINE)))
        self.w.flush()
        return self.touch.box

    @property
    def composed(self):
        said = self.said(c.Composing)
        return said[-1].word if said else ""

    def said(self, kind):
        return [x for x in self.cues if isinstance(x, kind)]

    @property
    def strip(self):
        said = self.said(c.Words)
        return said[-1] if said else c.Words()


@pytest.fixture
def rig(cfg):
    return Rig(cfg)


def test_keys_are_just_keys(rig):
    assert rig.type("cat 42, a^b^2^^d^.^,") == "cat 42, aB@d!?"
    assert rig.type("<<") == "cat 42, aB@d"
    rig.type("\n")
    assert rig.touch.sent == ["cat 42, aB@d"]
    assert len(rig.said(c.KeyTapped)) == 23


@pytest.mark.parametrize("stop", [" ", ",", ".", "^,"])
def test_finishing_a_word_corrects_it(rig, stop):
    char = "?" if stop == "^," else stop
    assert rig.type("teh" + stop) == "the" + char
    assert rig.said(c.Corrected) == [c.Corrected("teh", "the")]


def test_delete_brings_back_what_was_typed(rig):
    assert rig.type("a teh <") == "a teh "
    assert rig.type("<") == "a teh" and rig.type("<<") == "a t"
    assert rig.type("eh ") == "a the "  # deleting on meant: it was a slip after all


def test_a_correction_taken_back_is_never_made_again(cfg, rig, home):
    assert rig.type("teh <teh ") == "teh teh "
    assert (home / "words.txt").read_text() == "teh\n"
    assert Rig(cfg).type("teh ") == "teh "


def test_learning_can_be_switched_off(cfg, home):
    rig = Rig(cfg, learn=False)
    assert rig.type("teh <teh ") == "teh the "
    assert not home.exists()


def test_undo_is_only_for_the_very_next_tap(rig):
    assert rig.type("teh a<") == "the "
    assert rig.type("teh  <") == "the the "


def test_only_what_differs_is_retyped(rig):
    sent = []
    edit = rig.touch.edit
    rig.touch.edit = lambda n, text: sent.append((n, text)) or edit(n, text)
    rig.type("recieve ")
    assert sent[-1] == (4, "eive ")


def test_enter_sends_what_you_see(rig):
    rig.type("teh\n")
    assert rig.touch.sent == ["teh"]


def test_below_the_margin_nothing_is_corrected(cfg):
    assert Rig(cfg, margin=9.5).type("teh ") == "teh "
    assert Rig(cfg, correct=False).type("teh ") == "teh "


def test_the_strip_follows_the_word(rig):
    rig.type("te")
    assert rig.strip == c.Words(("te",))
    rig.type("h")
    assert rig.strip == c.Words(("teh", "the"), 1)
    rig.type("<")
    assert rig.strip == c.Words(("te",))
    rig.type(" ")
    assert rig.strip == c.Words()
    count = len(rig.said(c.Words))
    rig.type(" 1 2 ")
    assert len(rig.said(c.Words)) == count, "nothing new, nothing said"


def test_no_strip_when_it_is_switched_off(cfg):
    rig = Rig(cfg, suggest=False)
    assert rig.type("teh ") == "the " and rig.said(c.Words) == []


def test_a_word_from_the_strip_comes_with_its_space(rig):
    assert rig.type("th]") == "then "
    assert rig.type(" ") == "then ", "the space is there already"
    assert rig.type("th|.") == "then the."
    assert rig.type(" th]<") == "then the. then"
    assert rig.type("<") == "then the. the"
    assert rig.strip.options == ("then",)


def test_choosing_what_you_typed_teaches_it(rig, home):
    assert rig.type("xq[") == "xq " and rig.speller.known("xq")
    assert writer.learned() == ["xq"]


def test_an_empty_place_types_nothing(rig):
    assert rig.type("[|]") == "" and rig.type("cat]") == "cat"
    assert "slot3" not in [k.key for k in rig.said(c.KeyTapped)]


@pytest.mark.parametrize("text", ["4teh ", "cat.teh ", "^2teh ", "teh4 "])
def test_parts_of_something_longer_are_let_be(rig, text):
    plain = text.replace("^2", "@")
    assert rig.type(text) == plain
    assert rig.type("teh ") == plain + "the ", "a space starts afresh"


def test_the_rest_of_a_word_that_is_not_ours_is_let_be(rig):
    rig.touch.box = "some text"
    assert rig.type("<teh ") == "some texteh "


def test_a_click_starts_afresh(rig):
    rig.type("te")
    rig.w.reset()
    assert rig.type("h ") == "teh "
    rig.type("^")
    rig.w.reset()
    assert rig.type("teh ") == "teh the ", "shift is forgotten too"


@pytest.mark.parametrize("how", ["focus", "foreign"])
def test_someone_else_moves_the_caret(rig, how):
    rig.type("te")
    if how == "focus":
        rig.guard.focus_token += 1
    else:
        rig.touch.foreign = True
    rig.w.step()
    rig.touch.foreign = False
    assert rig.strip == c.Words()
    assert rig.type("h ") == "teh "
    rig.type("teh ")
    rig.guard.focus_token += 1
    assert rig.type("<") == "teh the", "one careful backspace"


def test_a_password_is_typed_and_forgotten(rig, home):
    rig.guard.private = True
    assert rig.type("teh <<^h1 teh[ ") == "teH1 teh "
    assert rig.speller.asked == [] and not home.exists()
    assert not rig.said(c.Words) and not rig.said(c.Corrected)


def test_a_field_that_turns_private_halfway(rig):
    rig.type("te")
    rig.guard.private = True
    assert rig.type("h ") == "teh "
    assert rig.strip == c.Words() and rig.w._word == ""


def test_a_late_answer_does_not_cost_the_word(rig):
    answers = [True, False] * 20
    rig.guard.refresh = lambda: answers.pop(0)
    assert rig.type("teh ") == "the "


def test_a_window_that_refuses_input_is_mentioned(rig):
    rig.type("te")
    rig.touch.blocked = True
    assert rig.type("h ") == "te"
    assert rig.said(c.Notice) and len(rig.said(c.KeyTapped)) == 2
    rig.touch.blocked = False
    assert rig.type("h teh ") == "teh the "


def test_an_edit_that_fails_halfway_is_forgotten(rig):
    rig.type("teh")
    edit, rig.touch.edit = rig.touch.edit, lambda n, text: False
    rig.type(" ")
    rig.touch.edit = edit
    assert rig.type(" <") == "teh" and not rig.said(c.Corrected)


def test_taps_from_before_a_reset_are_void(rig):
    rig.w.tap(c.KeyTap("a"))
    rig.w.reset()
    rig.w.tap(c.KeyTap("b"))
    rig.w.flush()
    assert rig.touch.box == "b"


def test_a_kill_in_the_middle_of_a_tap_stops_it(rig):
    rig.type("teh")
    refresh = rig.guard.refresh

    def slow():
        rig.w.reset()  # comes from another thread while this one waits
        return refresh()

    rig.guard.refresh = slow
    assert rig.type(" ") == "teh"


def test_keys_work_while_the_words_load_and_without_them(cfg):
    ready = threading.Event()

    def slow():
        ready.wait(5)
        raise OSError("no list")

    touch, cues = FakeTouch(), []
    w = Writer(cfg, touch=touch, guard=FakeGuard(), make_speller=slow, cue=cues.append)
    w.start()
    for key in ("t", "e", "h", layout.SPACE):
        w.tap(c.KeyTap(key))
    wait_for(lambda: touch.box == "teh ")
    ready.set()
    w.tap(c.KeyTap("a"))
    wait_for(lambda: touch.box == "teh a")
    w.close()
    assert not w._thread.is_alive()


def test_one_bad_tap_does_not_end_typing(cfg):
    rig = Rig(cfg)
    rig.w.start()
    rig.speller.guess = lambda *_: 1 / 0
    rig.w.tap(c.KeyTap("a"))
    wait_for(lambda: rig.touch.box == "a")
    rig.w.tap(c.KeyTap(layout.SPACE))
    wait_for(lambda: rig.touch.box == "a ")
    rig.w.close()


def test_closing_drops_what_is_queued(cfg):
    rig = Rig(cfg)
    for _ in range(50):
        rig.w.tap(c.KeyTap("a"))
    rig.w.close()
    rig.w.flush()
    assert rig.touch.box == ""


def wait_for(done):
    end = time.monotonic() + 5
    while not done():
        assert time.monotonic() < end
        time.sleep(0.005)


def test_a_broken_list_of_learned_words_does_no_harm(home):
    home.mkdir()
    (home / "words.txt").write_bytes(b"good\n\xff\xfe\n  Fine \n12\n../x\ndon't\ngood\n")
    assert writer.learned() == ["good", "fine", "don't"]
    for i in range(writer.MAX_LEARNED):
        letters = "".join(chr(97 + int(d)) for d in str(i))
        writer.remember("w" + letters)
    assert len(writer.learned()) == writer.MAX_LEARNED and "good" not in writer.learned()


def test_a_list_that_cannot_be_written_does_no_harm(rig, home):
    home.mkdir()
    (home / "words.txt").mkdir()
    assert rig.type("xq[") == "xq "


@pytest.mark.parametrize("seed", range(6))
def test_whatever_is_typed_only_our_own_word_changes(cfg, seed):
    """Against a model that knows nothing but keys, corrections and choices."""
    rng = random.Random(seed)
    rig = Rig(cfg)
    rig.touch.box = "text that was there "
    keys = "tehcalo" * 4 + "    ,.<<<^4[|]\n"
    for _ in range(3000):
        box, sent = rig.touch.box, len(rig.touch.sent)
        cues = len(rig.cues)
        key = rng.choice(keys)
        chance = rng.random()
        if chance < 0.01:
            rig.w.reset()
        elif chance < 0.02:
            rig.guard.focus_token += 1
        elif chance < 0.03:
            rig.guard.private = not rig.guard.private
        rig.type(key)
        new = rig.touch.box
        fixed = [x for x in rig.cues[cues:] if isinstance(x, c.Corrected)]
        if len(rig.touch.sent) > sent:
            assert key == "\n" and new == "" and rig.touch.sent[-1] == box
        elif key in "tehcalo4":
            assert len(new) == len(box) + 1 and new[:-1] == box
        elif key in " ,." and not fixed:
            assert new[:-1] in (box, box[:-1]) or new == box
        elif key in " ,.":
            ((old, better),) = [(x.old, x.new) for x in fixed]
            assert box.endswith(old) and new[:-1] == box[: len(box) - len(old)] + better
        elif key == "<":  # one letter less, or a correction taken back
            assert new == box[:-1] or len(new.split(" ")) == len(box.split(" "))
        elif key in "[|]" and new != box:
            assert (
                new.endswith(" ")
                and box.rstrip("tehcaloTEHCALO") == new[: len(box.rstrip("tehcaloTEHCALO"))]
            )


# -- taps that landed a row off -----------------------------------------------


@pytest.fixture
def missed(cfg):
    fixes = {"hel9o": "hello", "se en": "seven", "co.e": "come", "a t": "ant", "thecat": "the cat"}
    rig = Rig(cfg, FakeSpeller(fixes))
    rig.speller.follow = lambda: ("to", "the") if rig.speller.before[-1:] == ("cat",) else ()
    rig.w.load()
    return rig


def test_a_digit_inside_a_word_may_be_a_letter(missed):
    assert missed.type("hel9o") == "hel9o"
    assert missed.strip == c.Words(("hel9o", "hello"), 1)
    assert missed.type(" ") == "hello " and missed.type("<") == "hel9o "
    assert missed.type("hel9o ") == "hel9o hel9o ", "taken back once, never made again"


def test_a_space_may_have_been_a_letter(missed):
    missed.type("a se")
    missed.tap(" ", dy=-0.4)
    assert missed.type("en") == "a se en"
    assert missed.strip == c.Words(("en", "seven"), 1)
    assert missed.type(" ") == "a seven "
    assert missed.type("<") == "a se en " and missed.type("<") == "a se en"


def test_a_space_in_its_middle_was_a_space(missed):
    assert missed.type("se en ") == "se en "


def test_the_whole_is_replaced_even_if_its_first_half_was_corrected(missed):
    missed.speller.fixes["se"] = "see"
    missed.type("se")
    assert missed.tap(" ", dy=-0.4) == "see "
    assert missed.type("en ") == "seven " and missed.type("<") == "see en "


def test_two_words_that_are_words_are_only_offered_as_one(missed):
    missed.speller.learn("t")
    missed.type("cat ")
    missed.speller.learn("en", "se")
    missed.type("se")
    missed.tap(" ", dy=-0.4)
    missed.type("en")
    assert missed.strip.chosen is None and missed.strip.options[-1] == "seven"
    place = "[|]"[missed.strip.options.index("seven")]
    assert missed.type(place) == "cat seven "


def test_a_stop_may_have_been_a_letter(missed):
    missed.type("co")
    missed.tap(".", dy=-0.4)
    assert missed.type("e ") == "come " and missed.type("co.e ") == "come co.e "


def test_two_words_in_one_are_parted(missed):
    assert missed.type("thecat ") == "the cat "
    assert missed.type("<<") == "thecat"


def test_the_next_word_is_offered_after_a_space(missed):
    missed.type("cat ")
    assert missed.strip == c.Words(("to", "the"))
    assert missed.type("|") == "cat the " and missed.strip == c.Words()
    assert missed.type("cat [<") == "cat the cat to"
    missed.w.reset()
    assert missed.type("[") == "cat the cat to", "nothing is offered after a click"


def test_deleting_the_next_word_leads_back_into_the_one_before(rig):
    assert rig.type("te c<<h ") == "the "


def test_the_aim_is_learned_from_words_that_were_right(rig):
    for _ in range(12):
        for key in "hello ":
            rig.tap(key, dy=0.3)
    assert 0.2 < rig.w._aim.off[1] < 0.35 and abs(rig.w._aim.off[0]) < 0.05


def test_nothing_is_learned_from_what_was_taken_back(rig):
    for key in "helo <":
        rig.tap(key, dy=0.3)
    assert rig.w._aim.off == (0, 0)


def test_the_strip_may_lag_but_not_the_correction(rig):
    rig.w.start()
    slow = rig.speller.guess
    rig.speller.guess = lambda *a: time.sleep(0.01) or slow(*a)
    for key in "teh teh teh ".replace(" ", "_"):
        rig.w.tap(c.KeyTap(SPECIAL[" "] if key == "_" else key))
    wait_for(lambda: rig.touch.box.count(" ") == 3)
    rig.w.close()
    assert rig.touch.box == "the the the "


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    cfg = config.load(config.DEFAULTS)
    return cfg, tmp_path_factory.mktemp("words")


@pytest.mark.parametrize("seed", range(4))
def test_gold_is_what_space_types_and_older_words_stay(real, seed):
    """The real word list, sloppy taps, and every key there is."""
    cfg, cache = real
    rng = random.Random(seed)
    rig = Rig(cfg, Speller(cfg.scribe, cache))
    rig.touch.box = "text that was there "
    text = [
        "kya",
        "kar",
        "raha",
        "hai",
        "yaar",
        "i",
        "think",
        "we",
        "should",
        "meet",
        "tomorrow",
        "okay",
        "the",
        "seven",
        "people",
    ]
    for _ in range(250):
        for key in rng.choice(text) + rng.choice("       .,<[|]"):
            box, strip, cues = rig.touch.box, rig.strip, len(rig.cues)
            now = layout.tap_at(
                tuple(v + rng.gauss(0, 0.3) for v in layout.PAD.get(key, (4.5, 3)))
                if key.isalpha()
                else (layout.PAD | layout.SLOTS)[SPECIAL.get(key, key)]
            )
            if now is None or now == layout.ENTER:
                continue
            at = (layout.PAD | layout.SLOTS)[now]
            rig.w.tap(c.KeyTap(now, (at[0], at[1] + rng.uniform(-0.45, 0.45))))
            rig.w.flush()
            new = rig.touch.box
            fixed = [x.new for x in rig.cues[cues:] if isinstance(x, c.Corrected)]
            assert new.startswith(box[: max(0, len(box.rstrip()) - 60)])
            assert box.split(" ")[:-3] == new.split(" ")[: len(box.split(" ")) - 3]
            if now == layout.SPACE and strip.chosen is not None:
                assert fixed == [strip.options[strip.chosen]] and new.endswith(fixed[0] + " ")
            elif now == layout.SPACE:
                assert not fixed


def test_taking_back_a_joined_word_brings_back_what_stood_there(cfg):
    """The first half had been corrected already: its raw taps are history."""

    class Joiner(FakeSpeller):
        def guess(self, typed, at):
            if typed == "ze" or typed == "ze en":
                best = {"ze": "se", "ze en": "seven"}[typed]
                return Guess((typed, best), best, 9.0, False)
            return Guess((), None, -math.inf, typed in ("se",))

    rig = Rig(cfg, Joiner())
    rig.type("ze")
    x, y = layout.PAD[layout.SPACE]
    rig.w.tap(c.KeyTap(layout.SPACE, (x, y - 0.55)))  # nearly on the v above it
    rig.w.flush()
    assert rig.touch.box == "se "
    assert rig.type("en ") == "seven "
    assert rig.said(c.Corrected)[-1] == c.Corrected("se en", "seven")
    assert rig.type("<") == "se en "


# -- open hands ---------------------------------------------------------------


def test_a_word_is_composed_and_goes_in_with_the_thumb(rig):
    assert rig.play("cat") == "" and rig.composed == "cat"
    assert rig.strip == c.Words(("cat",), 0)
    edits = []
    edit = rig.touch.edit
    rig.touch.edit = lambda n, text: edits.append((n, text)) or edit(n, text)
    assert rig.play("_") == "cat " and edits == [(0, "cat ")]
    assert rig.composed == "" and rig.strip == c.Words(("cat",), 0)
    assert rig.play("then_") == "cat then "


def test_what_is_golden_is_what_goes_in(rig):
    rig.play("teh")
    assert rig.composed == "the" and rig.strip == c.Words(("the", "teh"), 0)
    assert rig.play("_") == "the "


@pytest.mark.parametrize(("stop", "text"), [(",", "the,"), (".", "the."), ("^,", "the?")])
def test_a_stop_puts_the_word_in(rig, stop, text):
    rig.play("teh")
    assert rig.type(stop) == text
    assert rig.play("_cat_") == text + " cat "


def test_enter_puts_the_word_in_and_sends_it(rig):
    rig.play("cat_teh")
    assert rig.type("\n") == "" and rig.touch.sent == ["cat the"]
    assert rig.composed == "" and rig.strip == c.Words()


def test_a_stop_goes_in_front_of_the_space_of_a_thumb(rig):
    rig.play("cat_")
    assert rig.type(",") == "cat,"
    rig.play("_then_")
    assert rig.type("^,") == "cat, then?"


def test_a_thumb_that_bounces_types_one_space(rig):
    thumb = c.KeyTap(layout.SPACE, None, 5)
    for now, text in [(1, " "), (1.2, " "), (1.4, "  "), (1.5, "  "), (3, "   ")]:
        rig.now = now
        rig.w.tap(thumb)
        rig.w.flush()
        assert rig.touch.box == text
    rig.play("cat")
    rig.w.tap(thumb)
    rig.w.tap(thumb)
    rig.w.flush()
    assert rig.touch.box == "   cat "


def test_a_word_from_the_strip_is_put_in_with_its_space(rig):
    rig.play("teh")
    assert rig.type("|") == "teh " and rig.speller.known("teh"), "you insisted"
    assert rig.play("_") == "teh ", "the space is there already"
    assert rig.play("_") == "teh  "


def test_the_strip_replaces_the_word_that_went_in(rig):
    rig.play("cat_teh_")
    assert rig.strip == c.Words(("the", "teh"), 0)
    assert rig.type("|") == "cat teh " and rig.strip == c.Words(("the", "teh"), 1)
    assert rig.type("[") == "cat the " and rig.type("]") == "cat the "
    assert rig.speller.before[-1:] != ("teh",)
    rig.play("c")
    assert rig.type("|") == "cat the ", "that word is over"


def test_a_new_word_can_be_drawn_from_then_on(cfg, home):
    scribe = FakeScribe("cat")
    rig = Rig(cfg, scribe=scribe)
    rig.play("xqz")
    assert rig.type("[") == "xqz " and scribe.learned == ["xqz"]
    Rig(cfg, scribe=scribe)
    assert scribe.learned == ["xqz"] * 2


def test_the_strip_keeps_the_stop(rig):
    rig.play("teh")
    rig.type(".")
    assert rig.type("|") == "teh."


def test_delete_takes_back_the_last_tap(rig):
    rig.play("cath")
    assert rig.type("<") == "" and rig.composed == "cat"
    assert rig.type("<<<") == "" and rig.composed == "" and rig.strip == c.Words()
    rig.play("cat_c")
    assert rig.type("<") == "cat " and rig.type("<") == "cat", "from here on as with one finger"
    assert rig.type("<") == "ca"


def test_delete_takes_a_word_back_above_the_keys(rig):
    rig.play("a_the_")
    assert rig.type("<") == "a " and rig.composed == "the"
    assert rig.play("n_") == "a then ", "go on with it"
    assert rig.type("<") == "a " and rig.type("<") == "a " and rig.composed == ""
    assert rig.type("<") == "a", "somewhere before that word"


def test_a_pointing_finger_adds_exact_letters(rig):
    rig.play("ca")
    assert rig.type("t") == "" and rig.composed == "cat"
    assert rig.speller.composed[-1] == "cat" and rig.w._taps[-1].letter == "t"
    assert rig.play("_") == "cat "


def test_letters_typed_before_belong_to_the_word(rig):
    assert rig.type("a t") == "a t"
    assert rig.play("eh") == "a t" and rig.composed == "the"
    assert rig.type("<<") == "a t" and rig.composed == ""
    assert rig.type("eh ") == "a the "
    rig.type("^te")
    assert rig.play("h_") == "a the The "
    assert rig.type("<") == "a the Te" and rig.type("<") == "a the "


def test_capitals(rig):
    rig.type("^")
    rig.play("cat")
    assert rig.composed == "Cat" and not rig.said(c.Shifted)[-1].on
    assert rig.play("_cat_") == "Cat cat "


def test_a_digit_puts_the_word_in_as_well(rig):
    rig.play("cat")
    assert rig.type("4") == "cat4"


@pytest.mark.parametrize("how", ["reset", "focus", "foreign", "private"])
def test_a_word_in_the_air_is_dropped(rig, how):
    rig.play("cat")
    if how == "reset":
        rig.w.reset()
        rig.w.flush()
    elif how == "focus":
        rig.guard.focus_token += 1
    elif how == "foreign":
        rig.touch.foreign = True
    else:
        rig.guard.private = True
    rig.w.step()
    rig.touch.foreign = False
    if how != "private":
        assert rig.composed == "" and rig.strip == c.Words()
    assert rig.play("_") == ("" if how == "private" else " ")
    assert rig.composed == ""


def test_a_mouse_used_just_before_does_not_stop_you(rig):
    """The touch says so until we type something, and a composed word types nothing for long."""
    rig.touch.foreign = True
    rig.play("cat")
    assert rig.composed == "cat" and rig.play("_") == "cat "


def test_nobody_touches_a_word_after_someone_else_came(rig):
    rig.play("teh_")
    rig.touch.foreign = True
    assert rig.type("|") == "the "


def test_a_password_box_takes_no_words(rig, home):
    rig.guard.private = True
    rig.w._scribe = FakeScribe("cat")
    assert rig.play("cat_") == "" and rig.draw() == ""
    assert [n.text for n in rig.said(c.Notice)] == [writer.PRIVATE]
    assert rig.speller.composed == [] and rig.w._scribe.asked == 0 and not home.exists()
    assert not rig.said(c.Composing) and not rig.said(c.KeyTapped)
    assert rig.type("cat") == "cat"
    rig.guard.focus_token += 1
    rig.play("c")
    assert len(rig.said(c.Notice)) == 2, "another field, another word about it"


def test_a_field_that_turns_out_private_gets_nothing(rig):
    rig.play("cat")
    rig.guard.refresh = lambda: True
    assert rig.play("_") == "" and rig.composed == "" and rig.said(c.Notice)


def test_open_hands_before_the_words_are_there(cfg):
    rig = Rig(cfg)
    rig.w._speller = None
    assert rig.play("cat") == "" and len(rig.said(c.Notice)) == 1
    assert rig.play("_") == " ", "a thumb needs no words"


@pytest.mark.parametrize("key", [".", "enter", "delete", "shift", "slot1", "4", "space"])
def test_the_fingers_of_open_hands_type_letters_only(rig, key):
    """However far from the letters they seem to come down. Only thumbs are the space."""
    rig.play("cat_te")
    rig.w.tap(c.KeyTap(key, (layout.PAD | layout.SLOTS)[key], 7))
    rig.w.flush()
    assert rig.touch.box == "cat " and not rig.touch.sent and len(rig.w._taps) == 3


def test_a_burst_of_taps_is_looked_at_once(rig):
    for char in "teh":
        rig.w.tap(c.KeyTap(char, layout.PAD[char], finger_of(char)))
    rig.w.tap(c.KeyTap(layout.SPACE, None, 4))
    rig.w.flush()
    assert rig.touch.box == "the " and rig.speller.composed == ["teh", ""]


def test_the_aim_of_each_finger_is_learned(cfg):
    fingers = tuple(Habit((0.2, 0.0)) for _ in range(10))
    rig = Rig(cfg, habits=Habits(fingers))
    assert rig.speller.habits.fingers == fingers
    for _ in range(80):
        for char in "hello":
            x, y = layout.PAD[char]
            rig.w.tap(c.KeyTap(char, (x + 0.4, y + 0.1), finger_of(char)))
        rig.w.tap(c.KeyTap(layout.SPACE, None, 5))
        rig.now += 1
        rig.w.flush()
    x, y = rig.w._hands.correct(6, (0.0, 0.0))
    assert -0.42 < x < -0.27 and -0.12 < y < -0.05, "from 0.2 on the way to 0.4, and to 0.1"
    x, y = rig.w._hands.correct(1, (0.0, 0.0))  # not a tap of its own, but its hand is askew
    assert -0.3 < x < -0.21


# -- drawn words --------------------------------------------------------------


def test_a_drawn_word_is_typed_at_once(rig):
    assert rig.draw("cat|car|cart|can") == "cat "
    assert rig.strip == c.Words(("cat", "car", "cart"), 0)
    assert rig.said(c.Drawn)[0].word == "cat" and rig.said(c.Drawn)[0].path is LINE
    assert rig.type("]") == "cart " and rig.type("|") == "car "
    assert rig.draw("then") == "car then "
    assert rig.type("<") == "car " and rig.type("<") == "car"


def test_stops_and_drawn_words(rig):
    rig.draw("cat")
    assert rig.type(" ") == "cat " and rig.type("<") == "cat"
    assert rig.type(" ") == "cat "
    rig.draw("then")
    assert rig.type(",") == "cat then,"
    assert rig.draw("the") == "cat then, the " and rig.type("<") == "cat then, "


def test_a_word_in_the_making_goes_in_before_a_drawn_one(rig):
    rig.play("teh")
    assert rig.draw("cat") == "the cat "
    rig.type("teh")
    assert rig.draw("cat") == "the cat the cat "


def test_a_drawn_capital(rig):
    rig.type("^")
    assert rig.draw("cat|i'm") == "Cat " and rig.strip.options == ("Cat", "I'm")


def test_a_line_that_is_no_word(rig):
    rig.w._scribe = FakeScribe()
    assert rig.draw() == "" and rig.said(c.Notice) == [c.Notice("no word there")]


def test_lines_before_the_words_are_there(rig):
    assert rig.draw() == "" and rig.said(c.Notice) == [c.Notice(writer.NO_LIST)]


def test_lines_from_before_a_click_are_void(rig):
    rig.w._scribe = FakeScribe("cat")
    rig.w.stroke(c.StrokeDone(c.Stroke(1, LINE)))
    rig.w.reset()
    rig.w.flush()
    assert rig.touch.box == ""


def test_the_words_before_help_a_drawn_one(real):
    cfg, cache = real
    speller, asked = Speller(cfg.scribe, cache), []

    class Curious(FakeScribe):
        def decode(self, points, k=5, prior=None):
            asked.append(prior(["hai", "his"]))
            return super().decode(points, k, prior)

    rig = Rig(cfg, speller, Curious("hai"))
    rig.type("kya kar raha ")
    assert rig.draw() == "kya kar raha hai " and asked[0][0] > asked[0][1] + 1


def test_a_scribe_that_fails_leaves_the_rest(cfg):
    rig = Rig(cfg)
    rig.w._make_scribe = lambda: 1 / 0
    rig.w.load()
    assert rig.play("cat_") == "cat "


@pytest.mark.parametrize("seed", range(6))
def test_whatever_happens_only_our_last_word_changes(cfg, seed):
    """All three ways to type, mixed at random, with everything that can come in between."""
    rng = random.Random(seed)
    rig = Rig(cfg, scribe=FakeScribe("cat", "then", "hello"))
    text = "text that was there "
    rig.touch.box = text
    for _ in range(2500):
        box, sent, gold = rig.touch.box, len(rig.touch.sent), rig.composed
        chance = rng.random()
        if chance < 0.01:
            rig.w.reset()
            rig.w.flush()
            gold = ""
        elif chance < 0.02:
            rig.guard.focus_token += 1
            gold = ""
        elif chance < 0.025:
            rig.guard.private = not rig.guard.private
        elif chance < 0.03:
            rig.touch.foreign = True
            rig.w.step()
            rig.touch.foreign = False
            gold = rig.composed
        way = rng.choice("ooooooof d".replace(" ", "f"))
        key = rng.choice("tehcalo" * 3 + "____,.<<^[|]\n")
        private = rig.guard.private
        if way == "d":
            new = rig.draw()
        elif way == "o":
            new = rig.play(key)
        else:
            new = rig.type(key.replace("_", " "))
        if private and way != "f":
            assert new == box
            continue
        if len(rig.touch.sent) > sent:
            assert key == "\n" and new == ""
            continue
        # Whatever stood before the last word but one is as it was, except for a plain delete.
        kept = box.rstrip(" ,.?!").rpartition(" ")[0].rpartition(" ")[0]
        assert new.startswith(kept)
        if way == "o" and key != "_":  # fingers of open hands: letters, up in the air
            assert new == box
        elif way != "d" and key in "_,." and gold and not private:
            assert new[:-1].endswith(gold) and len(new) <= len(box) + len(gold) + 1


@pytest.mark.parametrize("seed", range(3))
def test_all_three_ways_with_the_real_words(real, seed):
    """Gold above the keys is what the thumb puts in, and nothing before it is touched."""
    cfg, cache = real
    rng = random.Random(seed)
    rig = Rig(cfg, Speller(cfg.scribe, cache), FakeScribe("okay"))
    right = 0
    words = ["kya", "kar", "raha", "hai", "yaar", "i", "think", "we", "should", "meet", "tomorrow"]
    for n, word in enumerate(words * 2):
        for char in word:
            x, y = layout.PAD[char]
            at = x + rng.gauss(0, 0.35), y + rng.gauss(0, 0.6)
            key = layout.tap_at(at) or char
            rig.now += 1
            rig.w.tap(c.KeyTap(key, at, finger_of(char)))
            rig.w.flush()
        box, gold = rig.touch.box, rig.composed
        assert rig.strip.options[0] == gold
        right += gold.lower() == word
        assert rig.play("_") == box + gold + " "
        if n % 3 == 0:
            assert rig.type("|") == box + rig.strip.options[1] + " "
        elif n % 3 == 1:
            assert rig.type("<") == box and rig.type("<") == box
        else:
            assert rig.draw() == box + gold + " okay "
    assert right > 14


def test_thumbs_have_no_letters():
    assert all(COLUMNS[f] == "" for f in THUMBS)
