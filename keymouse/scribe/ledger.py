"""What KEYMOUSE typed since the last click, and the edits that change it.

Pure bookkeeping: every method updates the text and returns the Edit that brings the real text
field to the same state, or None when there is nothing to do. The space between two words is typed
with the second one, so punctuation lands right after the first.
"""

import re
import unicodedata
from dataclasses import dataclass

NO_SPACE_AFTER = "([{"
VARIATION_SELECTORS = range(0xFE00, 0xFE10)


@dataclass(frozen=True, slots=True)
class Edit:
    """Do it in this order: backspaces, text, key."""

    backspaces: int = 0
    text: str = ""
    key: str | None = None


def countable(text: str) -> str:
    """One line in which every character is exactly one press of backspace.

    A newline could send a half-finished message, and apps disagree about how many presses remove
    an emoji, so neither gets typed.
    """
    line = " ".join(unicodedata.normalize("NFC", text).split())
    kept = (
        c
        for c in line
        if ord(c) < 0x10000
        and ord(c) not in VARIATION_SELECTORS
        and unicodedata.category(c)[0] != "C"
        and unicodedata.category(c) != "Me"
    )
    return " ".join("".join(kept).split())


class Ledger:
    def __init__(self):
        self.reset()

    def reset(self):
        """The caret may be anywhere now: nothing before it is ours."""
        self._text = ""
        self._spelling = False  # letter taps are building the last word
        self._swept = ""  # the last word, while it may still be swapped

    @property
    def text(self) -> str:
        return self._text

    @property
    def last_word(self) -> str:
        """The last word with the punctuation attached to it, "" when there is none."""
        return self._text.split()[-1] if self._text.strip() else ""

    @property
    def can_swap(self) -> bool:
        return bool(self._swept)

    def word(self, w: str) -> Edit | None:
        w = countable(w)
        return self._type(self._gap() + w, swept=w) if w else None

    def letter(self, c: str) -> Edit:
        return self._type(c if self._spelling else self._gap() + c, spelling=True)

    def space(self) -> Edit:
        return self._type(" ")

    def punct(self, c: str) -> Edit:
        return self._type(c)

    def enter(self) -> Edit:
        """The message went, or the line ended. Either way it is no longer ours to change."""
        self.reset()
        return Edit(key="enter")

    def delete_word(self) -> Edit | None:
        """Take back the last word and the spaces around it."""
        kept = re.sub(r"\s*\S*\s*$", "", self._text)
        gone = len(self._text) - len(kept)
        if not gone:
            return None
        self.reset()
        self._text = kept
        return Edit(backspaces=gone)

    def swap(self, w: str) -> Edit | None:
        """Put another word where the last sweep went, as long as nothing was typed since."""
        w, old = countable(w), self._swept
        if not old or not w or w == old:
            return None
        self._text = self._text[: -len(old)]
        return Edit(len(old), self._type(w, swept=w).text)

    def accept(self, text: str) -> Edit | None:
        """Type a suggestion. It continues the text, so punctuation at its start attaches."""
        text = countable(text)
        if not text:
            return None
        return self._type(text if text[0] in ".,!?;:)" else self._gap() + text)

    def _gap(self) -> str:
        last = self._text[-1:]
        return " " if last and not last.isspace() and last not in NO_SPACE_AFTER else ""

    def _type(self, text: str, *, spelling: bool = False, swept: str = "") -> Edit:
        self._text += text
        self._spelling, self._swept = spelling, swept
        return Edit(text=text)
