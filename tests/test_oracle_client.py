import json
import logging
import queue
import threading
import time
from dataclasses import replace

import pytest

from keymouse import config
from keymouse.contracts import Advice
from keymouse.oracle.client import (
    REST_S,
    KeyRejected,
    Oracle,
    Provider,
    Throttled,
    read_reply,
)
from keymouse.oracle.policy import DailyCap

SOON = 5  # generous: only a failing test ever waits this long


def until(condition):
    deadline = time.monotonic() + SOON
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def idle(oracle):
    """The worker has nothing left to do and waits on its condition."""
    with oracle._changed:
        return bool(oracle._changed._waiters)


def reply(word=None, following=""):
    return json.dumps({"word": word, "next": following})


class Fake:
    """A provider driven by the test: each call reports in, then follows the script."""

    def __init__(self, name, *script):
        self.name = name
        self.script = list(script)
        self.calls = []
        self.opened = 0

    def provider(self):
        def open_():
            self.opened += 1
            return self.send

        return Provider(self.name, open_)

    def send(self, text, words):
        self.calls.append((text, tuple(words)))
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if callable(step):
            step = step()
        if isinstance(step, Exception):
            raise step
        return step


class Gate:
    """A reply that is in flight until the test releases it."""

    def __init__(self, result):
        self.result = result
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self):
        self.started.set()
        assert self.release.wait(SOON)
        return self.result


class Rig:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.advice = queue.Queue()
        self.notices = queue.Queue()
        self.now = 0.0
        self.private = lambda: False
        self.oracle = None

    def start(self, *fakes, cap=1000, on_advice=None, **settings):
        cfg = replace(config.load(self.tmp_path / "none.toml").oracle, **settings)
        self.cfg = cfg
        self.connected = 0

        def connect(_cfg):
            self.connected += 1
            return [f.provider() for f in fakes]

        self.oracle = Oracle(
            cfg,
            on_advice or self.advice.put,
            self.notices.put,
            lambda: self.private(),
            connect=connect,
            cap=DailyCap(cap, self.tmp_path / "oracle.json"),
            clock=lambda: self.now,
        )
        return self.oracle

    def answer(self):
        return self.advice.get(timeout=SOON)


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    yield rig
    if rig.oracle:
        rig.oracle.close()


# --- replies are untrusted ------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        (reply("JELLO ", "is sweet"), ("jello", "is sweet")),
        (reply("goodbye", "x"), (None, "x")),
        ('{"word": ["hello"], "next": 7}', (None, "")),
        ("{}", (None, "")),
        (reply(None, "  a\nb\tc\r\n"), (None, "a b c")),
        (reply(None, "a\x00\x1b[31m \u202eb\u200b"), (None, "a[31m b")),
        (reply(None, "one two three four five six seven"), (None, "one two three four five six")),
        (reply(None, "x" * 61), (None, "")),
        (reply(None, " ".join(["y" * 25] * 3)), (None, " ".join(["y" * 25] * 2))),
        (reply(None, "say hello"), (None, "")),
        (reply(None, "Hello, how are you"), (None, "how are you")),
        (reply("jello", "jello is sweet"), ("jello", "is sweet")),
        (reply("jello", "I say hello jello is sweet"), ("jello", "is sweet")),
    ],
)
def test_read_reply(raw, expected):
    assert read_reply(raw, "I say hello", ["hello", "jello"]) == expected


def test_our_spelling_of_the_better_candidate_wins():
    assert read_reply(reply("us"), "", ["US", "us"])[0] == "US"


@pytest.mark.parametrize("raw", ["", "nope", "[]", '"hello"', "null", '{"word": "hel'])
def test_read_reply_refuses_junk(raw):
    with pytest.raises(ValueError):
        read_reply(raw, "", ["hello"])


# --- asking ---------------------------------------------------------------


def test_advice_reaches_the_listener(rig):
    groq = Fake("groq", reply("hello", "how are you"))
    rig.start(groq).ask(7, "oh", ["jello", "hello"])
    assert rig.answer() == Advice(7, "hello", "how are you", "groq")
    assert groq.calls == [("oh", ("jello", "hello"))]


def test_idle_question_has_no_candidates(rig):
    rig.start(Fake("groq", reply("hello", "there"))).ask(1, "hi", [])
    assert rig.answer() == Advice(1, None, "there", "groq")


def test_only_the_tail_of_the_text_is_sent(rig):
    groq = Fake("groq", reply(None, "ok"))
    rig.start(groq, context_chars=5).ask(1, "secret past tail!", [])
    rig.answer()
    assert groq.calls[0][0] == "tail!"


def test_zero_context_sends_no_text(rig):
    groq = Fake("groq", reply("a", ""))
    rig.start(groq, context_chars=0).ask(1, "secret", ["a", "b"])
    rig.answer()
    assert groq.calls[0][0] == ""


def test_reply_with_nothing_useful_is_not_delivered_nor_retried(rig):
    groq, gemini = Fake("groq", reply("other", ""), reply(None, "real")), Fake("gemini", "")
    rig.start(groq, gemini).ask(1, "hi", ["a"])
    until(lambda: idle(rig.oracle))
    rig.oracle.ask(2, "hi", [])
    assert rig.answer().seq == 2 and not gemini.calls


def test_disabled_means_no_worker_and_no_notice(rig):
    groq = Fake("groq", reply(None, "x"))
    rig.start(groq, enabled=False).ask(1, "hi", [])
    assert not rig.connected and not groq.calls and rig.notices.empty()


# --- voiding --------------------------------------------------------------


def test_newer_ask_voids_the_reply_in_flight_and_unsent_ones(rig):
    gate = Gate(reply(None, "old"))
    groq = Fake("groq", gate, reply(None, "new"))
    oracle = rig.start(groq)
    oracle.ask(1, "one", [])
    assert gate.started.wait(SOON)
    oracle.ask(2, "two", [])
    oracle.ask(3, "three", [])
    gate.release.set()
    assert rig.answer().seq == 3
    assert [c[0] for c in groq.calls] == ["one", "three"] and rig.advice.empty()


def test_cancel_voids_the_reply_and_skips_the_fallback(rig):
    gate = Gate(TimeoutError())
    groq, gemini = Fake("groq", gate, reply(None, "later")), Fake("gemini", reply(None, "late"))
    oracle = rig.start(groq, gemini)
    oracle.ask(1, "one", [])
    assert gate.started.wait(SOON)
    oracle.cancel()
    gate.release.set()
    oracle.ask(2, "two", [])
    assert rig.answer().seq == 2 and not gemini.calls


def test_cancel_waits_out_a_delivery_that_has_begun(rig):
    """So whatever the caller does after cancel() can never be overtaken by old advice."""
    began, finish, order = threading.Event(), threading.Event(), []

    def listen(advice):
        began.set()
        assert finish.wait(SOON)
        order.append("delivered")

    oracle = rig.start(Fake("groq", reply(None, "x")), on_advice=listen)
    oracle.ask(1, "hi", [])
    assert began.wait(SOON)
    caller = threading.Thread(target=lambda: (oracle.cancel(), order.append("cancelled")))
    caller.start()
    caller.join(0.03)
    assert caller.is_alive() and not order
    finish.set()
    caller.join(SOON)
    assert order == ["delivered", "cancelled"]


def test_listener_may_ask_again(rig):
    def listen(advice):
        rig.advice.put(advice)
        if advice.seq == 1:
            rig.oracle.ask(2, "again", [])

    rig.start(Fake("groq", reply(None, "x")), on_advice=listen).ask(1, "hi", [])
    assert [rig.answer().seq, rig.answer().seq] == [1, 2]


def test_close_does_not_wait_for_the_network(rig):
    gate = Gate(reply(None, "x"))
    oracle = rig.start(Fake("groq", gate))
    oracle.ask(1, "hi", [])
    assert gate.started.wait(SOON)
    closer = threading.Thread(target=oracle.close)
    closer.start()
    closer.join(1)  # the request is still held open here
    assert not closer.is_alive()
    gate.release.set()
    oracle.ask(2, "hi", [])
    worker = next((t for t in threading.enumerate() if t.name == "oracle"), None)
    if worker:
        worker.join(SOON)
        assert not worker.is_alive()
    assert rig.advice.empty()


# --- privacy --------------------------------------------------------------


def broken():
    raise OSError


@pytest.mark.parametrize("private", [lambda: True, broken])
def test_private_question_is_dropped_silently(rig, private):
    groq = Fake("groq", reply(None, "x"))
    oracle = rig.start(groq)
    rig.private = private
    oracle.ask(1, "hunter2", [])
    rig.private = lambda: False
    oracle.ask(2, "hi", [])
    assert rig.answer().seq == 2
    assert [c[0] for c in groq.calls] == ["hi"] and rig.notices.empty()


def test_privacy_is_checked_again_before_sending(rig):
    checks = []

    def private():
        checks.append(threading.current_thread().name)
        return len(checks) > 1

    groq = Fake("groq", reply(None, "x"))
    oracle = rig.start(groq)
    rig.private = private
    oracle.ask(1, "hunter2", [])
    until(lambda: len(checks) == 2)
    rig.private = lambda: False
    oracle.ask(2, "hi", [])
    assert rig.answer().seq == 2
    assert checks[1] == "oracle" and [c[0] for c in groq.calls] == ["hi"]


@pytest.mark.parametrize("result", [TimeoutError(), reply(None, "x")])
def test_going_private_mid_request_stops_fallback_and_delivery(rig, result):
    gate, gemini = Gate(result), Fake("gemini", reply(None, "bad"))
    oracle = rig.start(Fake("groq", gate), gemini)
    oracle.ask(1, "hi", [])
    assert gate.started.wait(SOON)
    rig.private = lambda: True
    gate.release.set()
    until(lambda: idle(oracle))
    assert rig.advice.empty() and not gemini.calls


# --- failures -------------------------------------------------------------


@pytest.mark.parametrize("bad", [OSError("offline"), "", "not json", "[]"])
def test_gemini_steps_in_once(rig, bad):
    groq, gemini = Fake("groq", bad), Fake("gemini", reply("a", "b"))
    rig.start(groq, gemini).ask(1, "hi", ["a"])
    assert rig.answer() == Advice(1, "a", "b", "gemini")
    assert len(groq.calls) == len(gemini.calls) == 1


def test_reply_after_the_budget_is_a_failure(rig):
    def slow():
        rig.now += rig.cfg.timeout_s + 0.01
        return reply(None, "late")

    groq, gemini = Fake("groq", slow), Fake("gemini", reply(None, "in time"))
    rig.start(groq, gemini).ask(1, "hi", [])
    assert rig.answer().source == "gemini"


def test_offline_rests_quietly_then_recovers(rig):
    groq, gemini = Fake("groq", OSError()), Fake("gemini", OSError())
    oracle = rig.start(groq, gemini)

    def ask():
        oracle.ask(1, "hi", [])
        until(lambda: idle(oracle))

    for _ in range(5):
        ask()
    assert len(groq.calls) == len(gemini.calls) == 3
    rig.now += REST_S
    ask()  # one probe is enough to know it is still offline
    ask()
    assert len(groq.calls) == len(gemini.calls) == 4
    rig.now += REST_S
    groq.script = [reply(None, "back")]
    ask()
    ask()
    assert rig.answer().next == rig.answer().next == "back"
    assert len(gemini.calls) == 4 and rig.notices.empty()


def test_rejected_key_is_not_tried_again(rig):
    groq, gemini = Fake("groq", KeyRejected()), Fake("gemini", reply(None, "x"))
    oracle = rig.start(groq, gemini)
    for seq in (1, 2):
        rig.now += 1e9
        oracle.ask(seq, "hi", [])
        assert rig.answer().source == "gemini"
    assert len(groq.calls) == 1
    assert rig.notices.get(timeout=SOON) == "groq key rejected" and rig.notices.empty()


def test_throttling_honours_the_cooldown(rig):
    groq = Fake("groq", Throttled(90), reply(None, "x"))
    oracle = rig.start(groq, Fake("gemini", reply(None, "x")))
    sources = []
    for now in (0, 89, 90):
        rig.now = now
        oracle.ask(1, "hi", [])
        sources.append(rig.answer().source)
    assert sources == ["gemini", "gemini", "groq"] and rig.notices.empty()


@pytest.mark.parametrize("given", [None, float("nan"), float("inf"), -3, 0])
def test_unusable_cooldown_falls_back(given):
    assert Throttled(given).retry_s == REST_S


def test_no_keys_is_one_notice(rig):
    oracle = rig.start()
    oracle.ask(1, "hi", [])
    assert "no API key" in rig.notices.get(timeout=SOON)
    oracle.ask(2, "hi", [])
    assert rig.connected == 1 and rig.notices.empty() and rig.advice.empty()


def test_cap_counts_the_fallback_and_tells_once(rig):
    groq, gemini = Fake("groq", OSError(), reply(None, "x")), Fake("gemini", reply(None, "x"))
    oracle = rig.start(groq, gemini, cap=3)
    oracle.ask(1, "hi", [])
    rig.answer()
    oracle.ask(2, "hi", [])
    rig.answer()
    oracle.ask(3, "hi", [])
    assert rig.notices.get(timeout=SOON) == "daily cap reached"
    oracle.ask(4, "hi", [])
    until(lambda: idle(oracle))
    assert rig.notices.empty() and rig.advice.empty()
    assert len(groq.calls) + len(gemini.calls) == 3


def test_providers_are_opened_once_and_only_when_needed(rig):
    groq, gemini = Fake("groq", reply(None, "x")), Fake("gemini", reply(None, "x"))
    oracle = rig.start(groq, gemini)
    assert not rig.connected
    for _ in range(3):
        oracle.ask(1, "hi", [])
        rig.answer()
    assert (rig.connected, groq.opened, gemini.opened) == (1, 1, 0)


def test_a_broken_listener_does_not_end_the_worker(rig):
    def listen(advice):
        rig.advice.put(advice)
        raise RuntimeError("hunter2")

    oracle = rig.start(Fake("groq", reply(None, "x")), on_advice=listen)
    for seq in (1, 2):
        oracle.ask(seq, "hi", [])
        assert rig.answer().seq == seq


def test_logs_never_hold_text_or_candidates(rig, caplog):
    caplog.set_level(logging.DEBUG)

    def listen(advice):
        rig.advice.put(advice)
        raise RuntimeError(advice.next)

    groq = Fake("groq", OSError("hunter2 zebra"), "hunter2")
    rig.start(groq, Fake("gemini", reply("zebra", "marble")), on_advice=listen)
    for seq in (1, 2):
        rig.oracle.ask(seq, "hunter2", ["zebra"])
        rig.answer()
    until(lambda: idle(rig.oracle))
    assert "groq failed" in caplog.text
    assert not any(secret in caplog.text for secret in ("hunter2", "zebra", "marble"))
