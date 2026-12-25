"""A simulated typist with habits of their own: does the session find them out?"""

import numpy as np
import pytest

from keymouse import habits, layout
from keymouse.contracts import HandFrame
from keymouse.habits import COLUMNS, Habit, Habits
from keymouse.tools import practice
from keymouse.tools.practice import SENTENCES, Session, Take, Tap, align, fit, good_enough, taught

LEFT_LOW = Habits(tuple(Habit((0.4 if f < 5 else -0.3, 0.5), (0.4, 0.6)) for f in range(10)))


def type_it(text, rng, ours=LEFT_LOW, missed=0.05, extra=0.05, cheat=None):
    """Taps of somebody with these habits. cheat: letters typed by another finger than taught."""
    out = []
    for char in text:
        if rng.random() < missed:
            continue
        if char == " ":
            out.append(Tap(5, (4.5, 3.0)))
            continue
        f = (cheat or {}).get(char) or next(i for i, k in enumerate(COLUMNS) if char in k)
        habit = ours.fingers[f]
        at = np.add(layout.KEYS[char], habit.off) + rng.normal(0, habit.spread)
        out.append(Tap(f, tuple(at)))
        if rng.random() < extra:  # the next finger went along
            g = min(9, f + 1) if f > 4 else max(0, f - 1)
            out.append(Tap(g, tuple(at + rng.normal(1, 0.5, 2))))
    return out


@pytest.fixture(scope="module")
def session():
    rng = np.random.default_rng(1)
    return [(type_it(text, rng, cheat={"b": 6, "p": 8}), text) for text in SENTENCES]


def test_the_sentences_hold_every_letter_often_enough():
    everything = "".join(SENTENCES)
    assert set(everything) <= set(layout.KEYS) | {" "} and set(layout.KEYS) <= set(everything)
    for f, letters in enumerate(COLUMNS):
        assert not letters or sum(everything.count(k) for k in letters) >= 3, f


def test_taught_fingers():
    for letter in layout.KEYS:
        share = taught(letter)
        assert sum(share) == pytest.approx(1) and share[4] == share[5] == 0
        assert letter in COLUMNS[int(np.argmax(share))]


def test_alignment_finds_who_meant_what(session):
    taps, text = session[0]
    total, pairs = align(taps, text, Habits())
    assert "".join(k for _, k in pairs).replace(" ", "") != "" and total < 6 * len(text)
    perfect = type_it(text, np.random.default_rng(0), Habits(), 0, 0)
    assert [k for _, k in align(perfect, text, Habits())[1]] == list(text)
    assert align([], "ab", Habits()) == (2 * practice.MISSED, [])
    assert align(perfect[:2], "", Habits()) == (2 * practice.EXTRA, [])


def test_the_habits_are_found_out(session):
    ours = fit(session, Habits())
    assert ours.practised
    for f in (0, 1, 2, 3, 6, 7, 8):
        assert ours.fingers[f].off == pytest.approx(LEFT_LOW.fingers[f].off, abs=0.4), f
    assert np.mean([h.off[1] for h in ours.fingers]) == pytest.approx(0.35, abs=0.15)
    assert ours.who["b"][6] > ours.who["b"][3] and ours.who["e"][2] > 0.7
    before = sum(align(taps, text, Habits())[0] for taps, text in session)
    assert sum(align(taps, text, ours)[0] for taps, text in session) < 0.9 * before
    habits.save(ours)
    assert habits.load() == ours


def test_a_finger_that_hardly_typed_keeps_what_it_had():
    ours = fit([([Tap(3, (3.5, 1.0))], "f")], Habits())
    assert ours.fingers == Habits().fingers


def test_noise_is_not_learned():
    assert not good_enough({"taps": 12, "found": 0.9})
    assert not good_enough({"taps": 200, "found": 0.4})
    assert good_enough({"taps": 200, "found": 0.8})


def hand(t):
    return HandFrame(t, np.zeros((21, 3), np.float32), np.zeros((21, 3), np.float32))


def test_a_session_goes_on_when_a_sentence_is_done_and_waits_for_hands():
    s, t = Session(("ab cd", "ef")), 0
    for _ in range(3000):  # nobody there: time stands still
        t += 33
        s.feed(t, None, None, 0)
    assert s.index == 0
    for _ in range(5):
        t += 300
        s.feed(t, hand(t), None, 1)
    assert s.index == 0
    for _ in range(100):
        t += 33
        s.feed(t, hand(t), None, 0)
    assert s.index == 1 and s.taps == 0
    s.again()
    assert s.take.frames == []
    s.next()
    assert s.take is None
    s.feed(t, hand(t), None, 1)


def test_what_is_kept_can_be_read(tmp_path):
    take = Take("ab", [(1, hand(1), None), (2, None, hand(2))])
    data = dict(np.load(practice.keep([take], tmp_path)))
    assert data["texts"].tolist() == ["ab"] and data["t_ms"].tolist() == [1, 2]
    assert np.isnan(data["image"][1]).all() and np.isnan(data["other_image"][0]).all()


def test_forgetting(home, capsys):
    habits.save(Habits(practised=True))
    assert practice.main(["--forget"]) == 0 and not habits.path().exists()
    assert practice.main(["--forget"]) == 0
