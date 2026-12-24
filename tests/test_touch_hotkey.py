import queue
import threading

import pytest

from keymouse.touch.hotkey import ALREADY_REGISTERED, NO_REPEAT, Hotkey


class FakeWindows:
    def __init__(self, error=0):
        self.error, self.log, self.messages = error, [], queue.Queue()

    def register(self, flags, key):
        self.log.append(("register", flags, key, threading.get_ident()))
        return self.error

    def unregister(self):
        self.log.append(("unregister", threading.get_ident()))

    def wait(self):
        return self.messages.get()

    def quit(self, thread_id):
        assert thread_id == self.log[0][3]
        self.messages.put(False)

    def press(self):
        self.messages.put(True)


def test_fires_and_unregisters_on_the_thread_that_registered():
    os, fired = FakeWindows(), threading.Semaphore(0)
    hotkey = Hotkey("ctrl+alt+q", fired.release, os)
    os.press()
    os.press()
    assert fired.acquire(timeout=1) and fired.acquire(timeout=1)
    hotkey.close()
    hotkey.close()
    (_, flags, key, owner), *rest = os.log
    assert (flags, key) == (NO_REPEAT | 1 | 2, ord("Q"))
    assert rest == [("unregister", owner)]


def test_survives_a_failing_callback(caplog):
    os, fired = FakeWindows(), threading.Semaphore(0)

    def callback():
        fired.release()
        raise RuntimeError("boom")

    hotkey = Hotkey("ctrl+alt+q", callback, os)
    os.press()
    os.press()
    assert fired.acquire(timeout=1) and fired.acquire(timeout=1)
    hotkey.close()
    assert "boom" in caplog.text


def test_can_be_closed_from_its_own_callback():
    os, done = FakeWindows(), threading.Event()
    hotkey = Hotkey("ctrl+alt+q", lambda: (hotkey.close(), done.set()), os)
    os.press()
    assert done.wait(1)
    hotkey.close()
    assert os.log[-1][0] == "unregister"


@pytest.mark.parametrize(
    ("error", "words"), [(ALREADY_REGISTERED, "already taken"), (5, "error 5")]
)
def test_refused_registration_is_a_readable_oserror(error, words):
    os = FakeWindows(error)
    with pytest.raises(OSError, match=words):
        Hotkey("ctrl+alt+q", lambda: None, os)
    assert len(os.log) == 1


@pytest.mark.parametrize("bad", ["q", "enter", "ctrl", "hyper+q"])
def test_bad_chords_never_reach_windows(bad):
    os = FakeWindows()
    with pytest.raises(ValueError):
        Hotkey(bad, lambda: None, os)
    assert os.log == []


def test_a_function_key_may_stand_alone():
    os = FakeWindows()
    Hotkey("f9", lambda: None, os).close()
    assert os.log[0][1:3] == (NO_REPEAT, 0x78)
