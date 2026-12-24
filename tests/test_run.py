"""Starts the real app, all threads and the real halo, with only Windows and the webcam faked."""

import threading
import time

import pytest
from fakes import FakeGuard, FakeTouch

from keymouse import app, layout
from keymouse.contracts import Pose
from keymouse.eyes.landmarker import Look
from keymouse.tools import puppet


class Closable:
    made = []

    def __init__(self, *args):
        self.args, self.closed = args, False
        Closable.made.append(self)

    def close(self):
        self.closed = True


class Guard(Closable, FakeGuard):
    def __init__(self, poll_ms):
        Closable.__init__(self, poll_ms)
        FakeGuard.__init__(self)


def performance(cfg, asleep, stop):
    """Wake, bring the keys, sweep h-e-l-o, pinch enter, sleep, then quit from outside."""
    left, top, right, bottom = layout.REACH
    (x0, x1), (y0, y1) = cfg.reach.x, cfg.reach.y

    def key(p):
        u, v = (p[0] - left) / (right - left), (p[1] - top) / (bottom - top)
        return x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    def sweep(spots):
        yield from [dict(at=key(spots[0]))] * 12
        yield from [dict(at=key(spots[0]), pinch=1.0)] * 5
        for (ax, ay), (bx, by) in zip(spots, spots[1:], strict=False):
            for i in range(1, 9):
                p = ax + (bx - ax) * i / 8, ay + (by - ay) * i / 8
                yield dict(at=key(p), pinch=1.0)
        yield from [dict(at=key(spots[-1]), pinch=1.0)] * 8
        yield from [dict(at=key(spots[-1]))] * 6

    script = [
        *[dict(pose=Pose.PALM)] * 25,
        *[dict(pose=Pose.SHAKA)] * 20,
        *sweep([layout.KEYS[c] for c in "helo"]),
        *sweep([layout.SPECIALS[layout.ENTER]]),
        *[dict(pose=Pose.FIST)] * 25,
    ]
    for i, hand in enumerate(script):
        if stop.is_set():
            return
        t = 1000 + 33 * i
        yield Look(t, puppet.hand(t_ms=t, **hand), 12.0)
        time.sleep(0.004)


@pytest.fixture
def stage(monkeypatch):
    Closable.made = []
    touch = FakeTouch()
    touch.armed = False
    monkeypatch.setattr(app, "Touch", lambda: touch)
    monkeypatch.setattr(app, "Guard", Guard)
    monkeypatch.setattr(app, "Hotkey", Closable)
    monkeypatch.setattr(app, "Camera", Closable)
    monkeypatch.setattr(app.remote, "Remote", Closable)
    return touch


def test_the_whole_show(stage, cfg, monkeypatch, home):
    touch = stage

    def looks(camera, *args):
        yield from performance(*args)
        deadline = time.monotonic() + 10
        while not touch.sent and time.monotonic() < deadline:  # scribe may still be loading
            time.sleep(0.02)
        on_command = Closable.made[0].args[0]
        threading.Thread(target=on_command, args=("quit",)).start()

    # Strokes queued while the dictionary loads would be dropped by the final fist, so load first.
    built = app.Scribe(cfg.scribe)
    monkeypatch.setattr(app, "Scribe", lambda *a, **k: built)
    monkeypatch.setattr(app, "watch", looks)
    home.mkdir()
    assert app.run(cfg) == 0
    assert touch.sent == ["hello"]
    assert not touch.armed and not touch.held
    assert Closable.made and all(c.closed for c in Closable.made)
    assert not [t for t in threading.enumerate() if t.name in ("vision", "typist")]


def test_a_vision_crash_ends_the_app_with_an_error(stage, cfg, monkeypatch, home):
    def looks(*_):
        raise RuntimeError("no model")
        yield

    monkeypatch.setattr(app, "watch", looks)
    home.mkdir()
    assert app.run(cfg) == 1
    assert not stage.armed and all(c.closed for c in Closable.made)


def test_a_bad_spell_chord_stops_the_start(stage, cfg):
    cfg.spells["z"] = "ctrl+zz"
    with pytest.raises(ValueError, match="zz"):
        app.run(cfg)
    assert Closable.made == []


def test_commands_without_a_running_copy(monkeypatch, capsys):
    monkeypatch.setattr(app.remote, "send", lambda command: False)
    monkeypatch.setattr("sys.argv", ["keymouse", "sleep"])
    assert app.main() == 1
    assert "not running" in capsys.readouterr().err
