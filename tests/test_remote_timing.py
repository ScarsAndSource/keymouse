import threading
import uuid

import pytest

from keymouse import remote
from keymouse.timing import Timings


def test_commands_arrive_and_only_one_copy_runs():
    scope = f"keymouse-test-{uuid.uuid4().hex}"
    got, seen = [], threading.Event()

    def on_command(name):
        got.append(name)
        seen.set()

    assert remote.send("wake", scope) is False
    r = remote.Remote(on_command, scope)
    try:
        for name in ("wake", "sleep", "quit"):
            seen.clear()
            assert remote.send(name, scope)
            assert seen.wait(2)
        assert got == ["wake", "sleep", "quit"]
        with pytest.raises(remote.AlreadyRunning):
            remote.Remote(on_command, scope)
    finally:
        r.close()
    assert remote.send("wake", scope) is False
    assert got == ["wake", "sleep", "quit"]
    remote.Remote(on_command, scope).close()


def test_timings():
    t = Timings()
    for ms in range(101):
        t.add("eyes", ms)
    assert "p50   50.0" in t.summary() and "p95   95.0" in t.summary() and "n 101" in t.summary()
