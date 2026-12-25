"""Starts the real app, all threads and the real halo, with only Windows and the webcam faked."""

import dataclasses
import threading
import time

import pytest
from fakes import FakeSpeller, FakeTouch

from keymouse import app, layout
from keymouse.contracts import Pose
from keymouse.eyes.landmarker import Look
from keymouse.reflex import poses
from keymouse.reflex.reach import keyboard_box
from keymouse.tools import puppet


class Closable:
    made = []

    def __init__(self, *args):
        self.args, self.closed = args, False
        Closable.made.append(self)

    def close(self):
        self.closed = True


class Guard(Closable):
    private, focus_token = False, 0

    def refresh(self):
        return False


class Finder(Closable):
    def cancel(self):
        pass


def performance(cfg, asleep, stop, both):
    """Wake, bring the keys, tap h-e-l-o, space and enter, sleep, then quit from outside."""
    left, top, right, bottom = layout.REACH
    palm = poses.size(poses.flat(puppet.hand().image, 1 / puppet.ASPECT))
    box = keyboard_box(cfg, palm)  # it is fitted to the hand
    (x0, x1), (y0, y1) = box.x, box.y

    def key(p):
        u, v = (p[0] - left) / (right - left), (p[1] - top) / (bottom - top)
        return x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    def tap(name):
        at = key(layout.PAD[name])
        yield from [dict(at=at)] * 14
        yield from [dict(at=at, tap=u) for u in (0.3, 0.8, 0.8, 0.3)]
        yield from [dict(at=at)] * 4

    script = [
        *[dict(pose=Pose.PALM)] * 25,
        *[dict(pose=Pose.SHAKA)] * 20,
        *[hand for name in (*"helo", layout.SPACE, layout.ENTER) for hand in tap(name)],
        *[dict(pose=Pose.FIST)] * 40,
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
    monkeypatch.setattr(app, "Speller", lambda *_: FakeSpeller())
    monkeypatch.setattr(app, "Finder", Finder)
    monkeypatch.setattr(app, "Ears", Closable)
    monkeypatch.setattr(app, "Hotkey", Closable)
    monkeypatch.setattr(app, "Camera", Closable)
    monkeypatch.setattr(app.remote, "Remote", Closable)
    return touch


def test_the_whole_show(stage, cfg, monkeypatch, home):
    touch = stage

    def looks(camera, *args):
        yield from performance(*args)
        on_command = Closable.made[0].args[0]
        threading.Thread(target=on_command, args=("quit",)).start()

    monkeypatch.setattr(app, "watch", looks)
    home.mkdir()
    assert app.run(cfg) == 0
    assert touch.sent == ["hello "]
    assert not touch.armed and not touch.held
    assert Closable.made and all(c.closed for c in Closable.made)
    left = {t.name for t in threading.enumerate()}
    assert not left & {"vision", "glide", "writer", "speller"}


def test_the_first_steps_leave_out_voice_and_finder(stage, cfg, monkeypatch, home):
    monkeypatch.setattr(app, "watch", lambda *_: iter(()))
    monkeypatch.setattr(app.QTimer, "start", lambda self, *a: None)
    timer = threading.Timer(0.3, lambda: Closable.made[0].args[0]("quit"))
    timer.start()
    home.mkdir()
    assert app.run(cfg, step=1) == 0
    assert len(Closable.made) == 4  # remote, kill switch, camera, guard


def test_a_vision_crash_ends_the_app_with_an_error(stage, cfg, monkeypatch, home):
    def looks(*_):
        raise RuntimeError("no model")
        yield

    monkeypatch.setattr(app, "watch", looks)
    home.mkdir()
    assert app.run(cfg) == 1
    assert not stage.armed and all(c.closed for c in Closable.made)


def test_a_bad_kill_switch_stops_the_start(stage, cfg):
    cfg = dataclasses.replace(cfg, safety=dataclasses.replace(cfg.safety, kill_switch="ctrl+zz"))
    with pytest.raises(ValueError, match="zz"):
        app.run(cfg)
    assert Closable.made == []


def test_commands_without_a_running_copy(monkeypatch, capsys):
    monkeypatch.setattr(app.remote, "send", lambda command: False)
    monkeypatch.setattr("sys.argv", ["keymouse", "sleep"])
    assert app.main() == 1
    assert "not running" in capsys.readouterr().err
