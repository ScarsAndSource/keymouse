import numpy as np
import pytest
from fakes import FakeGuard, FakeOracle, FakeSpellbook, FakeTouch
from keymouse.scribe.ledger import Ledger

from keymouse import contracts as c
from keymouse import layout
from keymouse.typist import Typist


class FakeScribe:
    """Reads the word straight off the keys the path visits."""

    margin = 5.0

    def is_tap(self, points):
        return len(points) == 1

    def decode(self, points, k=5):
        word = "".join(layout.key_at(tuple(p)) for p in points)
        return [c.Candidate(word, 0.0), c.Candidate(word + "s", -self.margin)]


@pytest.fixture
def t(cfg):
    typist = Typist(
        cfg,
        touch=FakeTouch(),
        guard=FakeGuard(),
        ledger=Ledger(),
        make_scribe=FakeScribe,
        spellbook=FakeSpellbook(),
        cue=lambda cue: cues.append(cue),
    )
    typist._scribe = FakeScribe()
    typist.oracle = FakeOracle()
    typist.cues = cues = []
    return typist


def do(t, event):
    t.step((t._epoch, event))


def sweep(t, word):
    do(t, c.StrokeDone(c.Stroke(1, np.array([layout.KEYS[ch] for ch in word]))))


def tap(t, *where):
    for w in where:
        p = w if isinstance(w, tuple) else {**layout.KEYS, **layout.SPECIALS}[w]
        do(t, c.StrokeDone(c.Stroke(1, np.array([p]))))


def kinds(t):
    return [type(x) for x in t.cues]


def test_words_spaces_punctuation_and_enter(t):
    sweep(t, "see")
    sweep(t, "you")
    tap(t, ",")
    sweep(t, "then")
    tap(t, ".")
    assert t.touch.box == "see you, then."
    tap(t, layout.ENTER)
    assert t.touch.sent == ["see you, then."]
    sweep(t, "ok")
    assert t.touch.box == "ok"


def test_orb_swaps_only_the_last_word(t):
    sweep(t, "see")
    sweep(t, "cat")
    tap(t, layout.orb_centers(2)[1])
    assert t.touch.box == "see cats"
    tap(t, layout.orb_centers(2)[0])
    assert t.touch.box == "see cats", "the chosen word sits in the middle now"
    tap(t, layout.orb_centers(2)[1])
    assert t.touch.box == "see cat"
    assert kinds(t).count(c.WordSwapped) == 2


def test_orbs_die_with_new_text_click_and_focus(t):
    orb = layout.orb_centers(2)[1]
    for upset in (
        lambda: tap(t, "x"),
        lambda: (t.reset(), t.step((t._epoch, None))),
        lambda: setattr(t.guard, "focus_token", t.guard.focus_token + 1),
        lambda: setattr(t.touch, "foreign", True),
    ):
        t.touch.foreign = False
        sweep(t, "cat")
        upset()
        before = t.touch.box
        tap(t, orb)
        assert t.touch.box == before
        assert c.OrbsCleared in kinds(t)


def test_delete(t):
    sweep(t, "see")
    sweep(t, "you")
    do(t, c.DeleteWord())
    assert t.touch.box == "see"
    do(t, c.DeleteWord())
    assert t.touch.box == ""
    t.touch.box = "not ours"
    do(t, c.DeleteWord())
    assert t.touch.box == "not our"


def test_private_field_types_letters_and_leaks_nothing(t):
    t.guard.private = True
    sweep(t, "secret")
    assert t.touch.box == ""
    tap(t, "a", "b", layout.SPACE, "c")
    assert t.touch.box == "ab c"
    do(t, c.DeleteWord())
    assert t.touch.box == "ab "
    assert t.ledger.text == "" and t.oracle.asked == []
    assert set(kinds(t)) <= {c.Notice, c.KeyTapped}
    assert not any(isinstance(x, c.KeyTapped) and x.key != layout.DELETE for x in t.cues)


def test_oracle_is_asked_only_when_unsure(t):
    sweep(t, "see")
    assert t.oracle.asked == []
    t._scribe.margin = 0.1
    sweep(t, "cat")
    seq, text, words = t.oracle.asked[-1]
    assert (text, words) == ("see", ["cat", "cats"])
    do(t, c.Advice(seq, "cats", "are nice", "groq"))
    assert t.touch.box == "see cat", "advice must never rewrite text"
    assert t.cues[-1] == c.OrbHint(seq, "cats"), "what follows 'cats' must not follow 'cat'"
    do(t, c.Accept())
    assert t.touch.box == "see cat"
    tap(t, layout.orb_centers(2)[1])
    assert t.cues[-2:] == [c.WordSwapped(seq, "cats"), c.Suggested("are nice")]
    do(t, c.Accept())
    assert t.touch.box == "see cats are nice"
    assert t.cues[-1] == c.SuggestionAccepted("are nice")


def test_agreeing_advice_is_shown_at_once(t):
    t._scribe.margin = 0.1
    sweep(t, "cat")
    do(t, c.Advice(t.oracle.asked[-1][0], "cat", "sat down", "groq"))
    assert t.cues[-1] == c.Suggested("sat down")


def test_late_advice_is_dropped(t):
    t._scribe.margin = 0.1
    sweep(t, "cat")
    seq = t.oracle.asked[-1][0]
    sweep(t, "sat")
    do(t, c.Advice(seq, "cats", "are nice", "groq"))
    assert not {c.OrbHint, c.Suggested} & set(kinds(t))
    do(t, c.Accept())
    assert t.touch.box == "cat sat"


def test_a_pause_asks_once(t, monkeypatch):
    now = [100.0]
    monkeypatch.setattr("keymouse.typist.time.monotonic", lambda: now[0])
    sweep(t, "see")
    t.step()
    assert t.oracle.asked == []
    now[0] += 0.9
    t.step()
    t.step()
    assert [a[1:] for a in t.oracle.asked] == [("see", [])]


def test_spells(t):
    path = np.array([layout.SPECIALS[layout.STAR], (2, 1), (4, 1)])
    do(t, c.StrokeDone(c.Stroke(1, path)))
    assert t.cues[-1].name is None and t.touch.log == []
    sweep(t, "see")
    t.spellbook.answer = "z"
    do(t, c.StrokeDone(c.Stroke(2, path)))
    assert ("chord", "ctrl+z") in t.touch.log
    assert t.ledger.text == ""


def test_blocked_window_forgets_the_text(t):
    t.touch.blocked = True
    sweep(t, "see")
    assert t.ledger.text == "" and c.WordResolved not in kinds(t)
    assert isinstance(t.cues[-1], c.Notice)


def test_strokes_queued_before_a_reset_are_void(t):
    old = t._epoch
    t.reset()
    t.step((old, c.StrokeDone(c.Stroke(1, np.array([layout.KEYS["a"]])))))
    assert t.touch.box == ""


def test_thread_survives_an_exception(t):
    t._make_scribe = FakeScribe
    t.spellbook.match = None  # calling it raises
    t.start()
    t.submit(c.StrokeDone(c.Stroke(1, np.array([layout.SPECIALS[layout.STAR], (3, 1)]))))
    t.submit(c.StrokeDone(c.Stroke(2, np.array([layout.KEYS["a"]]))))
    t.close()
    assert not t._thread.is_alive()
    assert t.touch.box == "a"
