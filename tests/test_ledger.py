import random

import pytest

from keymouse.scribe.ledger import Edit, Ledger


def play(*steps):
    """Run (method, *args) steps on a fresh ledger and return it."""
    ledger = Ledger()
    for name, *args in steps:
        getattr(ledger, name)(*args)
    return ledger


@pytest.mark.parametrize(
    ("steps", "text"),
    [
        ([("word", "hello"), ("word", "world")], "hello world"),
        ([("word", "hello"), ("punct", ","), ("word", "world")], "hello, world"),
        ([("word", "hello"), ("space",), ("word", "world")], "hello world"),
        ([("word", "hello"), ("space",), ("letter", "a")], "hello a"),
        ([("word", "hello"), ("letter", "o"), ("letter", "k")], "hello ok"),
        ([("letter", "o"), ("letter", "k"), ("word", "then")], "ok then"),
        ([("letter", "o"), ("space",), ("letter", "k")], "o k"),
        ([("letter", "o"), ("punct", "."), ("letter", "k")], "o. k"),
        ([("punct", "("), ("word", "hello"), ("punct", ")")], "(hello)"),
        ([("letter", "i"), ("word", "am"), ("word", "i'm")], "i am i'm"),
        ([("word", "hello"), ("accept", "how are you")], "hello how are you"),
        ([("word", "hello"), ("accept", ", how are you ")], "hello, how are you"),
        ([("accept", "see you"), ("word", "soon")], "see you soon"),
    ],
)
def test_spacing(steps, text):
    assert play(*steps).text == text


def test_the_space_comes_with_the_next_word():
    ledger = Ledger()
    assert ledger.word("hello") == Edit(text="hello")
    assert ledger.word("world") == Edit(text=" world")


def test_after_a_reset_nothing_is_assumed_about_what_precedes_the_caret():
    ledger = play(("word", "hello"), ("reset",))
    assert ledger.text == "" and ledger.last_word == "" and not ledger.can_swap
    assert ledger.delete_word() is None
    assert ledger.word("world") == Edit(text="world")


def test_enter_presses_the_key_and_forgets():
    ledger = play(("word", "hello"))
    assert ledger.enter() == Edit(key="enter")
    assert ledger.text == "" and not ledger.can_swap and ledger.delete_word() is None


def test_delete_walks_back_word_by_word():
    ledger = play(("word", "hello"), ("accept", "my dear friend"), ("space",))
    assert ledger.last_word == "friend"
    assert ledger.delete_word() == Edit(backspaces=len(" friend "))
    assert ledger.text == "hello my dear" and ledger.last_word == "dear"
    for _ in range(3):
        ledger.delete_word()
    assert ledger.text == "" and ledger.delete_word() is None


def test_a_letter_after_a_deletion_starts_a_new_word():
    ledger = play(("word", "a"), ("letter", "b"), ("delete_word",), ("letter", "c"))
    assert ledger.text == "a c"


def test_swap_may_repeat_until_something_else_is_typed():
    ledger = play(("word", "say"), ("word", "hello"))
    assert ledger.swap("help") == Edit(5, "help")
    assert ledger.swap("hell") == Edit(4, "hell")
    assert ledger.swap("hell") is None
    assert ledger.text == "say hell" and ledger.can_swap
    ledger.punct(".")
    assert not ledger.can_swap and ledger.swap("help") is None


@pytest.mark.parametrize("step", [("letter", "x"), ("space",), ("accept", "y"), ("delete_word",)])
def test_anything_typed_ends_the_swap(step):
    ledger = play(("word", "one"), ("word", "two"), step)
    assert not ledger.can_swap and ledger.swap("three") is None


def test_a_suggestion_types_only_what_backspace_can_count():
    ledger = Ledger()
    assert ledger.accept("cafe\u0301 \U0001f602\nok \u2764\ufe0f\x07") == Edit(
        text="caf\u00e9 ok \u2764"
    )
    assert ledger.accept(" \U0001f44d\U0001f3fb ") is None


@pytest.mark.parametrize("seed", range(20))
def test_replaying_the_edits_always_gives_the_ledger_text(seed):
    rng = random.Random(seed)
    words = ["hello", "i'm", "don't", "a", "Maruti", "x"]
    moves = {
        "word": lambda: [rng.choice(words)],
        "letter": lambda: [rng.choice("abc")],
        "space": list,
        "punct": lambda: [rng.choice(",.(")],
        "enter": list,
        "delete_word": list,
        "swap": lambda: [rng.choice(words)],
        "accept": lambda: [rng.choice(["to the moon", ", ok", "  ", "h\u00e9 \U0001f602 b"])],
        "reset": list,
    }
    weights = [6, 6, 2, 2, 0.3, 3, 3, 2, 0.3]
    ledger = Ledger()
    field = before = "someone else's text"
    for _ in range(400):
        name = rng.choices(list(moves), weights)[0]
        edit = getattr(ledger, name)(*moves[name]())
        if edit:
            assert edit.backspaces <= len(field) - len(before)  # never eats what is not ours
            field = field[: len(field) - edit.backspaces] + edit.text
            field += "\n" if edit.key == "enter" else ""
        if name in ("enter", "reset"):
            before = field
        assert field == before + ledger.text
        assert ledger.last_word == (ledger.text.split() or [""])[-1]
