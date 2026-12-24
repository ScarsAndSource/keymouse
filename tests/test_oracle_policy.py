import json
import threading
from datetime import date

import pytest

from keymouse import config
from keymouse.contracts import Candidate
from keymouse.oracle.policy import DailyCap, close_call


def scores(*values):
    return [Candidate(f"w{i}", v) for i, v in enumerate(values)]


@pytest.mark.parametrize(
    "values, expected",
    [((), False), ((1.0,), False), ((1.0, 0.6), True), ((1.0, 0.5), True), ((1.0, 0.4), False)],
)
def test_close_call(values, expected):
    assert close_call(scores(*values), 0.5) is expected


def test_cap_counts_across_restarts_and_announces_once(tmp_path):
    path = tmp_path / "sub" / "oracle.json"
    cap = DailyCap(2, path)
    assert cap.take() and not cap.announce()
    cap = DailyCap(2, path)
    assert cap.take() and not cap.take()
    assert cap.announce() and not cap.announce()
    assert not DailyCap(2, path).announce()
    assert [f.name for f in path.parent.iterdir()] == ["oracle.json"]


def test_cap_starts_over_at_midnight(tmp_path):
    day = [date(2026, 12, 31)]
    cap = DailyCap(1, tmp_path / "o.json", today=lambda: day[0])
    assert cap.take() and not cap.take() and cap.announce()
    day[0] = date(2027, 1, 1)
    assert not cap.announce() and cap.take() and not cap.take() and cap.announce()


@pytest.mark.parametrize(
    "junk",
    [
        b"",
        b"{",
        b"\xff\xfe",
        b"[1]",
        b"null",
        b'{"day": 3, "count": 1, "told": false}',
        b'{"day": "%s", "count": "9", "told": false}',
        b'{"day": "%s", "count": -5, "told": false}',
        b'{"day": "%s", "count": true, "told": false}',
        b"[" * 100_000,
    ],
)
def test_cap_survives_a_corrupt_file(tmp_path, junk):
    path = tmp_path / "o.json"
    path.write_bytes(junk.replace(b"%s", date.today().isoformat().encode()))
    cap = DailyCap(1, path)
    assert cap.take() and not cap.take()
    assert json.loads(path.read_text("utf-8"))["count"] == 1


def test_cap_holds_when_the_disk_does_not(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")
    cap = DailyCap(1, blocked / "o.json")
    assert cap.take() and not cap.take()


def test_cap_is_exact_under_threads(tmp_path):
    cap = DailyCap(25, tmp_path / "o.json")
    won = []
    threads = [
        threading.Thread(target=lambda: won.extend(cap.take() for _ in range(10))) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(won) == 25


def test_cap_lives_in_home_and_is_not_touched_before_use(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path / "home")
    cap = DailyCap(1)
    assert not (tmp_path / "home").exists()
    cap.take()
    assert (tmp_path / "home" / "oracle.json").exists()
