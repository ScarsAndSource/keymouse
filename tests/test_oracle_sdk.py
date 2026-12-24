"""The real SDK clients against a server on this machine: proves names, shapes and timeouts."""

import json
import logging
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import keyring
import pytest
from keyring.backend import KeyringBackend

from keymouse import config
from keymouse.oracle.client import KeyRejected, Throttled, connect

GOOD = '{"word": "hello", "next": "there"}'


class Vault(KeyringBackend):
    """Stands in for Windows Credential Manager. Nothing real is read or written."""

    priority = 1

    def __init__(self, **keys):
        super().__init__()
        self.keys = keys

    def get_password(self, service, username):
        assert service == "keymouse"
        return self.keys.get(username)

    def set_password(self, service, username, password):
        raise AssertionError("the oracle only reads keys")


@pytest.fixture
def vault(monkeypatch):
    def install(backend):
        monkeypatch.setattr(keyring.core, "_keyring_backend", backend)

    return install


@pytest.fixture
def server(monkeypatch):
    """Records requests; `server.answer` is (status, headers, body, delay_s)."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            http.requests.append((self.path, dict(self.headers), json.loads(body)))
            status, headers, answer, delay = http.answer
            http.hang_up.wait(delay)
            data = json.dumps(answer).encode()
            try:
                self.send_response(status)
                for name, value in {"Content-Type": "application/json", **headers}.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # the client gave up, as it should

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.daemon_threads = True
    http.requests, http.answer, http.hang_up = [], None, threading.Event()
    threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}"
    monkeypatch.setenv("GROQ_BASE_URL", url)
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield http
    http.hang_up.set()
    http.shutdown()
    http.server_close()


@pytest.fixture
def cfg(tmp_path):
    return config.load(tmp_path / "none.toml").oracle


@pytest.fixture
def send(server, vault, cfg):
    """send(name, text, words, **settings) through the real client of one provider."""

    def go(name, text="say hello", words=("hello", "jello"), **settings):
        vault(Vault(**{name: "test-key"}))
        (provider,) = connect(replace(cfg, **settings))
        assert provider.name == name
        return provider.open()(text, words)

    return go


def groq_says(content):
    message = {"role": "assistant", "content": content}
    choice = {"index": 0, "finish_reason": "stop", "message": message}
    return 200, {}, {"id": "1", "object": "chat.completion", "choices": [choice]}, 0


def gemini_says(content):
    parts = [{"text": content}] if content else []
    return 200, {}, {"candidates": [{"content": {"role": "model", "parts": parts}}]}, 0


def test_groq_request(send, server, cfg):
    server.answer = groq_says(GOOD)
    assert send("groq", text="नमस्ते hello") == GOOD
    ((path, headers, body),) = server.requests
    assert path.endswith("/chat/completions") and headers["Authorization"] == "Bearer test-key"
    system, user = body.pop("messages")
    assert body == {
        "model": cfg.model,
        "reasoning_effort": "low",
        "include_reasoning": False,
        "max_completion_tokens": 300,
        "response_format": {"type": "json_object"},
    }
    assert system["role"] == "system" and "JSON" in system["content"]
    assert user["role"] == "user"
    assert json.loads(user["content"]) == {
        "text": "नमस्ते hello",
        "candidates": ["hello", "jello"],
    }


def test_gemini_request(send, server, cfg, monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_API_KEY", "somebody-elses")
    server.answer = gemini_says(GOOD)
    assert send("gemini") == GOOD
    ((path, headers, body),) = server.requests
    headers = {k.lower(): v for k, v in headers.items()}
    assert path.endswith(f"/models/{cfg.fallback_model}:generateContent")
    assert headers["x-goog-api-key"] == "test-key"
    assert headers["x-server-timeout"] == "10"  # the service refuses less
    assert body["generationConfig"] == {
        "responseMimeType": "application/json",
        "maxOutputTokens": 300,
        "thinkingConfig": {"thinking_level": "MINIMAL"},  # Google's JSON takes either spelling
    }
    assert "JSON" in body["systemInstruction"]["parts"][0]["text"]
    (content,) = body["contents"]
    assert json.loads(content["parts"][0]["text"]) == {
        "text": "say hello",
        "candidates": ["hello", "jello"],
    }


@pytest.mark.parametrize("name, says", [("groq", groq_says), ("gemini", gemini_says)])
def test_empty_content_is_an_empty_string(send, server, name, says):
    server.answer = says(None)
    assert send(name) == ""


@pytest.mark.parametrize("name", ["groq", "gemini"])
def test_timeout_and_server_errors_are_not_retried(send, server, name):
    server.answer = (200, {}, {}, 30)
    began = time.monotonic()
    with pytest.raises(Exception) as caught:
        send(name, timeout_s=0.04)
    assert "timeout" in type(caught.value).__name__.lower()
    assert len(server.requests) == 1
    server.answer = (503, {}, {"error": {"message": "busy"}}, 0)
    with pytest.raises(Exception) as caught:
        send(name)
    assert not isinstance(caught.value, KeyRejected | Throttled)
    assert len(server.requests) == 2 and time.monotonic() - began < 20


BAD_GEMINI_KEY = {
    "error": {
        "code": 400,
        "status": "INVALID_ARGUMENT",
        "message": "API key not valid.",
        "details": [{"@type": "x/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
    }
}


@pytest.mark.parametrize(
    "name, status, body",
    [
        ("groq", 401, {"error": {"message": "Invalid API Key"}}),
        ("gemini", 400, BAD_GEMINI_KEY),
        ("gemini", 403, {"error": {"code": 403, "status": "PERMISSION_DENIED"}}),
    ],
)
def test_bad_key(send, server, name, status, body):
    server.answer = (status, {}, body, 0)
    with pytest.raises(KeyRejected):
        send(name)
    assert len(server.requests) == 1


def quota(details):
    return {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": details}}


@pytest.mark.parametrize(
    "name, headers, body, pause",
    [
        ("groq", {"retry-after": "7"}, {"error": {}}, 7),
        ("groq", {}, {"error": {}}, 60),
        ("groq", {"retry-after": "Fri, 25 Dec 2026 10:00:00 GMT"}, {"error": {}}, 60),
        ("gemini", {}, quota([{"reason": "x"}, {"retryDelay": "34.5s"}]), 34.5),
        ("gemini", {}, quota("odd"), 60),
        ("gemini", {}, {"error": {"code": 429}}, 60),
    ],
)
def test_rate_limit(send, server, name, headers, body, pause):
    server.answer = (429, headers, body, 0)
    with pytest.raises(Throttled) as caught:
        send(name)
    assert caught.value.retry_s == pause and len(server.requests) == 1


@pytest.mark.parametrize("name, says", [("groq", groq_says), ("gemini", gemini_says)])
def test_sdks_do_not_log_the_request(send, server, caplog, name, says):
    caplog.set_level(logging.DEBUG)
    server.answer = says(GOOD)
    send(name, text="hunter2", words=("zebra",))
    assert "hunter2" not in caplog.text and "zebra" not in caplog.text
    assert "test-key" not in caplog.text


def test_connect_orders_and_skips(vault, cfg):
    vault(Vault(groq="a", gemini="b"))
    assert [p.name for p in connect(cfg)] == ["groq", "gemini"]
    vault(Vault(gemini="b"))
    assert [p.name for p in connect(cfg)] == ["gemini"]
    vault(Vault(groq=""))
    assert connect(cfg) == []


def test_unreadable_vault_is_no_key(vault, cfg):
    vault(object())  # not a backend at all: every read blows up
    assert connect(cfg) == []
