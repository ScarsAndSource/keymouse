import threading
import time

import pytest

from keymouse.touch import guard
from keymouse.touch.guard import Field, Guard

EDIT = 50004
BOX = (10.0, 20.0, 300.0, 40.0)


def field(id=1, password=False, kind=EDIT, box=BOX):
    return Field(password, (42, id), kind, box)


class Desktop:
    """Stands in for UI Automation, the foreground window and the clock."""

    def __init__(self):
        self.window, self.now = 7, 0.0
        self.focus = field()
        self.hang = threading.Event()
        self.hang.set()
        self.closed = threading.Event()

    def __call__(self):  # the probe factory
        return self

    def focused(self):
        self.hang.wait()
        if isinstance(self.focus, Exception):
            raise self.focus
        return self.focus

    def close(self):
        self.closed.set()


@pytest.fixture
def desk():
    return Desktop()


@pytest.fixture
def make(desk, monkeypatch):
    monkeypatch.setattr(guard, "REFRESH_S", 1.0)  # a busy test machine is not a dead app
    made = []

    def make(probe=desk):
        # A minute between polls: only refresh() makes it look again.
        made.append(Guard(60_000, probe, lambda: desk.window, lambda: desk.now))
        return made[-1]

    yield make
    desk.hang.set()
    for g in made:
        g.close()


def test_plain_field_is_not_private(make):
    g = make()
    assert g.refresh() is False and g.private is False


def test_password_field_is_private(desk, make):
    desk.focus = field(password=True)
    assert make().refresh() is True


def test_private_until_the_first_check_completes(desk, make):
    desk.hang.clear()
    assert make().private


def test_private_when_the_check_fails_and_recovers(desk, make):
    g = make()
    g.refresh()
    desk.focus = OSError()
    assert g.refresh() is True and g.private
    desk.focus = field()
    assert g.refresh() is False


def test_private_while_automation_cannot_be_created(desk, make, caplog):
    broken = [True]

    def factory():
        if broken:
            raise OSError
        return desk

    g = make(factory)
    assert g.refresh() is True
    assert g.refresh() is True
    assert len(caplog.records) == 1
    broken.clear()
    assert g.refresh() is False


def test_old_answers_expire(desk, make):
    g = make()
    g.refresh()
    desk.now = 60 * guard.STALE_POLLS + 1
    assert g.private


def test_hung_app_makes_refresh_private_and_close_quick(desk, make, monkeypatch):
    monkeypatch.setattr(guard, "REFRESH_S", 0.02)
    g = make()
    while g.private:
        time.sleep(0.001)
    desk.hang.clear()
    start = time.perf_counter()
    assert g.refresh() is True
    g.close()
    assert time.perf_counter() - start < 0.5
    assert g.private


def test_switching_window_is_private_and_a_focus_change_at_once(desk, make):
    g = make()
    g.refresh()
    token = g.focus_token
    desk.window = 8  # no poll has happened since
    assert g.private and g.focus_token == token + 1
    desk.focus = field(id=2)
    assert g.refresh() is False
    assert g.focus_token == token + 1  # its first field is part of the same change


def test_no_foreground_window_is_private_but_not_a_focus_change(desk, make):
    g = make()
    g.refresh()
    token = g.focus_token
    desk.window = None
    assert g.private and g.refresh() is True
    desk.window = 7
    assert g.refresh() is False and g.focus_token == token


def test_answer_from_a_window_that_just_lost_focus_is_dropped(desk, make):
    g = make()
    g.refresh()
    real = desk.focused

    def switch_while_asking():
        desk.window = 8
        desk.focused = real
        return field()

    desk.focused = switch_while_asking
    assert g.refresh() is True


@pytest.mark.parametrize(
    ("new", "moved"),
    [
        (field(), False),
        (field(box=(10.0, 0.0, 300.0, 80.0)), False),  # same element, grew
        (field(id=2), False),  # rebuilt in place
        (field(id=2, box=(10.0, 0.0, 300.0, 60.0)), False),  # rebuilt while growing upwards
        (field(id=2, box=(10.0, 60.0, 300.0, 40.0)), True),  # the field below
        (field(id=2, box=(400.0, 20.0, 300.0, 40.0)), True),  # the field beside
        (field(id=2, kind=50000), True),
        (field(id=2, password=True), True),  # sign-in pages swap the password field in place
        (field(password=True), True),
    ],
)
def test_focus_token(desk, make, new, moved):
    g = make()
    g.refresh()
    token = g.focus_token
    desk.focus = new
    g.refresh()
    assert g.focus_token == token + moved
    g.refresh()
    assert g.focus_token == token + moved


def test_failed_check_does_not_hide_a_focus_change(desk, make):
    g = make()
    g.refresh()
    token = g.focus_token
    desk.focus = OSError()
    g.refresh()
    desk.focus = field(id=2, box=(0.0, 500.0, 50.0, 20.0))
    g.refresh()
    assert g.focus_token == token + 1


def test_close_is_idempotent_and_frees_the_probe(desk, make):
    g = make()
    g.refresh()
    g.close()
    g.close()
    assert desk.closed.is_set() and g.private and g.refresh() is True


def test_polls_on_its_own(desk):
    g = Guard(5, desk, lambda: desk.window)
    try:
        deadline = time.monotonic() + 2
        while g.private and time.monotonic() < deadline:
            time.sleep(0.002)
        assert not g.private
        desk.focus = field(password=True)
        while not g.private and time.monotonic() < deadline:
            time.sleep(0.002)
        assert g.private
    finally:
        g.close()
