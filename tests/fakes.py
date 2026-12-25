"""Stand-ins for Windows: a text box that behaves, and a mouse that only takes notes."""

import math

from keymouse.contracts import Candidate
from keymouse.layout import KEYS
from keymouse.scribe.speller import Guess


class FakeTouch:
    def __init__(self):
        self.box = ""  # what the focused app would contain
        self.sent = []  # messages that left with Enter
        self.log = []
        self.held = set()
        self.at = None
        self.armed = True
        self.blocked = False
        self.foreign = False

    def arm(self):
        self.armed = True

    def kill(self):
        self.release_all()
        self.armed = False

    def move(self, x, y):
        self.at = (x, y)

    def press(self, button, x, y):
        if self.armed:
            assert not self.held, "two buttons down"
            self.held.add(button)
            self.log.append(("press", button, x, y))
        return self.armed

    def release(self, button, x, y):
        if button in self.held:
            self.held.remove(button)
            self.log.append(("release", button, x, y))

    def release_all(self):
        self.held.clear()

    def scroll(self, notches):
        self.log.append(("scroll", notches))

    def edit(self, backspaces, text):
        if not self.armed or self.blocked:
            return False
        assert backspaces <= len(self.box), "deleting text that is not ours"
        self.box = self.box[: len(self.box) - backspaces] + text
        return True

    def type_text(self, text):
        return self.edit(0, text)

    def backspace(self, n):
        if not self.armed or self.blocked:
            return False
        self.box = self.box[: max(0, len(self.box) - n)]
        return True

    def tap_key(self, name):
        if not self.armed or self.blocked:
            return False
        assert name == "enter"
        self.sent.append(self.box)
        self.box = ""
        return True

    def chord(self, chord):
        self.log.append(("chord", chord))

    def foreign_input(self):
        return self.foreign


class FakeGuard:
    def __init__(self):
        self.private = False
        self.focus_token = 1

    def refresh(self):
        return self.private


class FakeOracle:
    def __init__(self):
        self.asked = []
        self.cancelled = 0

    def ask(self, seq, text, words):
        self.asked.append((seq, text, words))

    def cancel(self):
        self.cancelled += 1


class FakeSpellbook:
    def __init__(self, answer=None):
        self.answer = answer

    def match(self, points):
        return self.answer


class FakeSpeller:
    """Knows a handful of words."""

    def __init__(self, fixes=None, words=("hello", "the", "then", "a", "cat")):
        self.fixes = {"teh": "the", "helo": "hello", "recieve": "receive", **(fixes or {})}
        self.words = set(words)
        self.asked, self.composed = [], []

    def learn(self, *words):
        self.words.update(words)

    def known(self, word):
        return word in self.words

    def compose(self, taps):
        """Taps mean the keys they are nearest to, or a word that is as long and starts alike."""
        w = "".join(t.letter or min(KEYS, key=lambda k: math.dist(KEYS[k], t.at)) for t in taps)
        self.composed.append(w)
        if not w:
            return Guess()
        alike = sorted(x for x in self.words if len(x) == len(w) and x[0] == w[0] and x != w)
        best = self.fixes.get(w)
        options = tuple(dict.fromkeys(([best] if best else []) + [w] + alike))[:3]
        return Guess(options, options[0], 1.0, options[0] in self.words)

    def prior(self, words):
        return [0.0 for _ in words]

    def guess(self, typed, at):
        assert len(at) == len(typed) or "'" in typed
        self.asked.append(typed)
        w = typed.lower()
        best = None if w in self.words else self.fixes.get(w)
        more = tuple(sorted(x for x in self.words if x.startswith(w) and x != w))
        options = (() if w in self.words else (typed,)) + ((best,) if best else ()) + more
        return Guess(options[:3], best, 9.0 if best else -math.inf, w in self.words)


class FakeScribe:
    """Reads the word that a test has put in, whatever the line."""

    def __init__(self, *words):
        self.words, self.asked, self.learned = words, 0, []

    def learn(self, *words):
        self.learned += words

    def decode(self, points, k=5, prior=None):
        self.asked += 1
        if prior:
            assert len(prior(self.words)) == len(self.words)
        return [Candidate(w, -float(i)) for i, w in enumerate(self.words[:k])]
