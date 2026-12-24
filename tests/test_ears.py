import base64
import json
import re
import threading

from keymouse.ears import Ears, command


class Child:
    """A recogniser that says what it is told to, and then stays quiet until it is killed."""

    def __init__(self, *lines, dies=False):
        self.lines, self.dies = lines, dies
        self.killed = threading.Event()
        self.stdout = self._talk()

    def _talk(self):
        yield from (line + "\n" for line in self.lines)
        if not self.dies:
            self.killed.wait(5)

    def kill(self):
        self.killed.set()


def listen(child):
    heard, trouble, more = [], [], threading.Event()

    def on_phrase(text):
        heard.append(text)
        if text == "boom":
            raise RuntimeError("a bad callback")

    ears = Ears(["a"], on_phrase, lambda w: (trouble.append(w), more.set()), lambda *a, **k: child)
    if child.dies or any(line.startswith("error") for line in child.lines):
        assert more.wait(2)
    else:
        for _ in range(200):
            if len(heard) == sum(line.startswith("heard") for line in child.lines):
                break
            threading.Event().wait(0.01)
    ears.close()
    assert not ears._thread.is_alive() and child.killed.is_set()
    return heard, trouble


def test_phrases_arrive_and_a_bad_callback_does_not_deafen_it():
    child = Child("ready", "heard virtual keyboard", "heard boom", "heard hide keyboard")
    assert listen(child) == (["virtual keyboard", "boom", "hide keyboard"], [])


def test_trouble_is_mentioned_once():
    assert listen(Child("error no microphone")) == ([], ["voice is off: no microphone"])
    assert listen(Child("error no microphone", dies=True))[1] == ["voice is off: no microphone"]
    assert listen(Child("ready", dies=True))[1] == ["voice is off: the recogniser stopped"]


def test_phrases_are_data_and_never_code():
    nasty = "it's $(Remove-Item x) \"quoted\" '; exit"
    *_, encoded = command([nasty], 42)
    script = base64.b64decode(encoded).decode("utf-16-le")
    assert "Remove-Item" not in script
    job = json.loads(base64.b64decode(re.search(r"FromBase64String\('([^']+)'\)", script)[1]))
    assert job["phrases"] == [nasty] and job["parent"] == 42
