import json

import pytest

from keymouse import config, habits
from keymouse.habits import Habit, Habits


def test_what_is_saved_comes_back():
    ours = Habits(tuple(Habit((0.1 * i, -0.2), (0.4, 0.7), 0.2) for i in range(10)),
                  {"e": (0.0,) * 9 + (1.0,)}, True)  # fmt: skip
    habits.save(ours)
    assert habits.load() == ours


def test_nobody_has_practised_yet():
    assert habits.load() == Habits() and not habits.load().practised


@pytest.mark.parametrize("broken", ["", "[]", "{}", '{"fingers": 3}', "null", "\x00"])
def test_a_broken_file_means_ordinary_hands(broken):
    config.HOME.mkdir()
    habits.path().write_text(broken)
    assert habits.load() == Habits()


@pytest.mark.parametrize("value", [float("nan"), "x", None, [1]])
def test_odd_numbers_are_refused_and_wild_ones_bounded(value):
    habits.save(Habits())
    raw = json.loads(habits.path().read_text())
    raw["fingers"][3]["off"] = [value, 0]
    habits.path().write_text(json.dumps(raw))
    assert habits.load() == Habits()
    raw["fingers"][3]["off"] = [99, -99]
    habits.path().write_text(json.dumps(raw))
    assert habits.load().fingers[3].off == (habits.OFF, -habits.OFF)
