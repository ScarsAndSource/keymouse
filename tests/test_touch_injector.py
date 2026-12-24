import atexit
import ctypes
import threading

import pytest

from keymouse import config
from keymouse.touch import injector
from keymouse.touch.injector import KEYS, MODIFIERS, WHEEL, Key, Mouse, Touch, parse_chord

LEFT, RIGHT = "left", "right"


class FakeWindows:
    """Behaves like SendInput: applies events in order, may accept only the first few."""

    def __init__(self, size=(1600, 900)):
        self.size, self.is_swapped = size, False
        self.now = self.last = 1000
        self.calls = []
        self.accept = None  # accept at most this many per call
        self.denied = False
        self.before_send = lambda inputs: None
        self.down = set()
        self.text, self.pixel, self.wheel = "", None, 0
        self._units = b""

    def send(self, inputs):
        self.before_send(inputs)
        n = len(inputs) if self.accept is None else min(self.accept, len(inputs))
        self.calls.append(list(inputs[:n]))
        for item in inputs[:n]:
            self._apply(item)
        if n:
            self.last = self.now
        return n, self.denied

    def _apply(self, item):
        if isinstance(item, Key):
            name = (item.vk, item.unit)
            (self.down.discard if item.up else self.down.add)(name)
            if item.up:
                return
            if item.vk == KEYS["backspace"]:
                self.text = self.text[:-1]
            elif not item.vk:
                self._units += item.unit.to_bytes(2, "little")
                try:
                    self.text += self._units.decode("utf-16-le")
                    self._units = b""
                except UnicodeDecodeError:
                    pass
            return
        if item.flags & 1:
            assert item.flags & 0x8000
            self.pixel = tuple(v * s // 65536 for v, s in zip(item[1:3], self.size, strict=True))
        for flag, name, held in ((2, LEFT, 1), (4, LEFT, 0), (8, RIGHT, 1), (16, RIGHT, 0)):
            if item.flags & flag:
                (self.down.add if held else self.down.discard)(name)
        if item.flags & WHEEL:
            self.wheel += item.data

    def screen(self):
        return self.size

    def swapped(self):
        return self.is_swapped

    def ticks(self):
        return self.now & 0xFFFFFFFF

    def last_input(self):
        return self.last & 0xFFFFFFFF


@pytest.fixture
def os():
    return FakeWindows()


@pytest.fixture
def touch(os, monkeypatch):
    monkeypatch.setattr(atexit, "register", lambda f: setattr(os, "at_exit", f))
    t = Touch(os)
    t.arm()
    return t


# ---- arming -----------------------------------------------------------------


def test_starts_disarmed_and_every_call_is_a_silent_no_op(os):
    t = Touch(os)
    assert not t.armed
    t.move(1, 1), t.press(LEFT, 1, 1), t.release(LEFT, 1, 1), t.scroll(3)
    t.edit(2, "x"), t.type_text("x"), t.backspace(1), t.tap_key("enter"), t.chord("ctrl+z")
    t.release_all()
    assert os.calls == [] and not t.blocked


def test_kill_lifts_everything_and_refuses_until_armed(os, touch):
    touch.press(LEFT, 5, 5)
    touch.press(RIGHT, 5, 5)
    touch.kill()
    assert os.down == set() and not touch.armed
    sent = len(os.calls)
    assert not touch.press(LEFT, 5, 5) and not touch.type_text("no")
    touch.kill()
    assert len(os.calls) == sent
    touch.arm()
    assert touch.press(LEFT, 5, 5) and os.down == {LEFT}


def test_kill_stops_a_long_text_even_when_armed_again_at_once(os, touch):
    def kill_during_second_chunk(_):
        if len(os.calls) == 1:
            os.before_send = lambda _: None
            killer = threading.Thread(target=lambda: (touch.kill(), touch.arm()))
            killer.start()
            while touch.armed:  # kill() takes effect without waiting for this call to finish
                pass
            threads.append(killer)

    threads = []
    os.before_send = kill_during_second_chunk
    assert touch.type_text("a" * 5000) is False
    threads[0].join(1)
    assert touch.armed
    assert len(os.text) == 2 * injector.CHUNK
    assert os.down == set()


def test_exit_hook_lifts_what_is_held(os, touch):
    touch.press(LEFT, 5, 5)
    os.at_exit()
    assert os.down == set() and not touch.armed


# ---- mouse ------------------------------------------------------------------


@pytest.mark.parametrize(
    "size", [(1600, 900), (1920, 1080), (2560, 1600), (3840, 2160), (1366, 768)]
)
def test_every_pixel_is_reachable_exactly(size):
    os = FakeWindows(size)
    t = Touch(os)
    t.arm()
    for i in range(max(size)):
        want = min(i, size[0] - 1), min(i, size[1] - 1)
        t.move(*want)
        assert os.pixel == want


def test_moves_are_clamped_to_the_screen(os, touch):
    touch.move(-50, 99999)
    assert os.pixel == (0, 899)
    touch.move(10.9, 20.2)
    assert os.pixel == (10, 20)


def test_press_moves_first_in_the_same_call(os, touch):
    assert touch.press(LEFT, 30, 40)
    ((move, down),) = os.calls
    assert os.pixel == (30, 40) and move.flags & 1 and down == Mouse(injector.LEFT_DOWN)


def test_release_moves_before_it_lifts(os, touch):
    touch.press(LEFT, 1, 1)
    touch.release(LEFT, 70, 80)
    move, up = os.calls[-1]
    assert len(os.calls) == 2
    assert os.pixel == (70, 80) and move.flags & 1 and up == Mouse(injector.LEFT_UP)


def test_repeated_press_and_unmatched_release_are_ignored(os, touch):
    touch.release(LEFT, 1, 1)
    assert os.calls == []
    touch.press(LEFT, 1, 1)
    touch.press(LEFT, 9, 9)
    assert len(os.calls) == 1
    touch.release(RIGHT, 1, 1)
    assert os.down == {LEFT}


def test_release_all_is_idempotent(os, touch):
    touch.press(LEFT, 1, 1)
    touch.release_all()
    touch.release_all()
    assert len(os.calls) == 2 and os.down == set() and touch.armed


def test_left_handed_setting_is_undone_and_may_change_mid_drag(os, touch):
    os.is_swapped = True
    touch.press(LEFT, 1, 1)
    assert os.down == {RIGHT}
    os.is_swapped = False
    touch.release(LEFT, 1, 1)
    assert os.down == set()


def test_fractional_scroll_adds_up_without_loss(os, touch):
    for _ in range(1000):
        touch.scroll(0.0017)
    assert os.wheel == pytest.approx(204, abs=1)
    touch.release_all()
    before = os.wheel
    touch.scroll(-1.5)
    assert os.wheel == before - 180


# ---- keyboard ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["hello", "नमस्ते", "a😀b", "é ß 漢", ""])
def test_types_any_unicode(os, touch, text):
    assert touch.type_text(text)
    assert os.text == text and os.down == set()


def test_line_breaks_never_become_enter(os, touch):
    touch.type_text("hi\r\nyou\tthere\u2028x")
    assert os.text == "hi  you there x"
    assert all(k.vk == 0 for call in os.calls for k in call)


def test_lone_surrogate_does_not_raise(os, touch):
    assert touch.type_text("a\ud83d")
    assert os.text == "a?"


def test_edit_replaces_in_one_uninterruptible_call(os, touch):
    touch.type_text("say helo")
    touch.edit(4, "hello")
    assert os.text == "say hello" and len(os.calls) == 2


def test_clicks_wait_for_an_edit_but_moves_do_not(os, touch):
    order, started, moved = [], threading.Event(), threading.Event()

    def on_send(inputs):
        first = inputs[0]
        order.append("text" if isinstance(first, Key) else "click" if len(inputs) > 1 else "move")
        if len(order) == 1:
            started.set()

    os.before_send = on_send
    real_send = touch._send

    def slow_send(permit, inputs):
        ok = real_send(permit, inputs)
        if isinstance(inputs[0], Key) and order.count("text") == 1:
            assert moved.wait(1)  # between chunks: the move must get through
        return ok

    touch._send = slow_send
    typist = threading.Thread(target=touch.type_text, args=("a" * 100,))
    typist.start()
    assert started.wait(1)
    clicker = threading.Thread(target=touch.press, args=(LEFT, 1, 1))
    clicker.start()
    touch.move(2, 2)
    moved.set()
    typist.join(1), clicker.join(1)
    assert order == ["text", "move", "text", "text", "text", "click"]


def test_chord_is_one_call_released_in_reverse(os, touch):
    assert touch.chord("ctrl+shift+z")
    ctrl, shift, z = MODIFIERS["ctrl"], MODIFIERS["shift"], KEYS["z"]
    (call,) = os.calls
    assert [(k.vk, k.up) for k in call] == [
        (ctrl, False), (shift, False), (z, False), (z, True), (shift, True), (ctrl, True),
    ]  # fmt: skip


@pytest.mark.parametrize("n", range(1, 6))
def test_half_accepted_chord_leaves_nothing_down(os, touch, n):
    def recover(_):
        if os.calls:
            os.accept = None

    os.before_send = recover
    os.accept = n
    assert touch.chord("ctrl+shift+z") is False
    assert os.down == set()
    assert touch.blocked


def test_exception_in_the_middle_still_lifts_modifiers(os, touch):
    def fail_once(inputs):
        os.before_send = lambda _: None
        for item in inputs[:3]:
            os._apply(item)
        raise RuntimeError

    os.before_send = fail_once
    with pytest.raises(RuntimeError):
        touch.chord("ctrl+shift+z")
    assert os.down == set()
    assert [k.vk for k in os.calls[-1]][-1] == MODIFIERS["ctrl"]


def test_unknown_key_is_an_error(touch):
    with pytest.raises(ValueError, match="nope"):
        touch.tap_key("nope")


# ---- refusal ----------------------------------------------------------------


def test_refused_press_is_not_held(os, touch):
    os.accept = 0
    assert touch.press(LEFT, 1, 1) is False
    assert touch.blocked
    os.accept = None
    assert touch.press(LEFT, 1, 1) is True
    assert not touch.blocked and os.down == {LEFT}


def test_refused_release_is_retried_by_the_next_call(os, touch):
    touch.press(LEFT, 1, 1)
    os.accept = 0
    touch.release(LEFT, 1, 1)
    assert os.down == {LEFT}
    os.accept = None
    touch.move(5, 5)
    assert os.down == set()


def test_refused_kill_is_retried_by_release_all(os, touch):
    touch.press(LEFT, 1, 1)
    os.accept = 0
    touch.kill()
    os.accept = None
    touch.release_all()
    assert os.down == set()


def test_access_denied_with_full_count_is_blocked_but_still_released(os, touch):
    os.denied = True
    assert touch.press(LEFT, 1, 1) is False
    assert touch.blocked
    touch.release(LEFT, 1, 1)
    assert os.down == set()


def test_edit_stops_at_the_first_refusal(os, touch):
    os.accept = 3
    assert touch.type_text("a" * 200) is False
    os.accept = None
    touch.release_all()
    assert len(os.text) < injector.CHUNK and os.down == set()


# ---- foreign input ----------------------------------------------------------


@pytest.mark.parametrize("start", [1000, 0xFFFFFFFF - 5, 0xFFFFFFFF])
def test_foreign_input_across_the_clock_wrap(os, touch, start):
    os.now = start
    touch.move(1, 1)
    assert not touch.foreign_input()
    os.last = start + 16  # our own event, stamped a tick late
    assert not touch.foreign_input()
    os.last = start + 32
    assert touch.foreign_input()
    os.now = start + 40
    touch.move(2, 2)
    assert not touch.foreign_input()


def test_input_from_before_we_started_is_not_foreign(os):
    os.last = os.now - 500
    assert not Touch(os).foreign_input()


def test_unknown_last_input_counts_as_foreign(os, touch):
    os.last_input = lambda: None
    assert touch.foreign_input()


# ---- chords and the Windows struct ------------------------------------------


def test_every_shipped_chord_parses():
    cfg = config.load(config.DEFAULTS)
    for chord in [*cfg.spells.values(), cfg.safety.kill_switch]:
        parse_chord(chord)


def test_chords_ignore_case_and_spaces():
    assert parse_chord(" Ctrl + Alt+Q ") == ((0x11, 0x12), 0x51)
    assert parse_chord("f24").key == 0x87


@pytest.mark.parametrize(
    "bad", ["", "+", "ctrl", "ctrl+", "+z", "z+ctrl", "ctrl+ctrl+z", "a+b", "ctrl+ñ"]
)
def test_bad_chords_say_why(bad):
    with pytest.raises(ValueError, match="chord"):
        parse_chord(bad)


def test_native_layout():
    """Packing only: nothing is sent."""
    win = injector.Windows()
    assert ctypes.sizeof(injector._INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
    ki = win._pack(Key(0, 0xD83D, up=True)).u.ki
    assert (ki.wVk, ki.wScan, ki.dwFlags) == (0, 0xD83D, 0x4 | 0x2)
    ki = win._pack(Key(KEYS["print_screen"])).u.ki
    assert (ki.wScan, ki.dwFlags) == (0x37, 0x1)
    mi = win._pack(Mouse(WHEEL, data=-7)).u.mi
    assert mi.mouseData == 2**32 - 7
