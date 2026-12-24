"""The part that guesses ahead, and the only part that uses the network.

It is advice, never authority: whatever comes back is checked as untrusted data, and anything
late, odd or no longer wanted is dropped. Text, candidates and keys are never logged.
"""

import json
import logging
import math
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from keymouse.config import OracleCfg
from keymouse.contracts import Advice
from keymouse.oracle.policy import DailyCap

log = logging.getLogger(__name__)

KEYRING_SERVICE = "keymouse"  # Windows Credential Manager, filled by keymouse.tools.keys

MAX_NEXT_WORDS = 6
MAX_NEXT_CHARS = 60
MAX_REPLY_TOKENS = 300  # headroom: these models think first, and a cut-off reply is empty
FAILURES_TO_REST = 3
REST_S = 60.0  # also the cooldown after a 429 that names none

SYSTEM = (
    "You finish text that someone types by drawing words in the air. You get JSON with `text`, "
    "what they typed so far, and `candidates`, possible readings of the word they drew right "
    'after it. Reply in JSON only: {"word": the candidate that fits best, or null when there are '
    'none, "next": "up to 6 words likely to come next"}. `next` continues after `word`, or after '
    "`text` when there are no candidates, and repeats neither. Use the language and tone of `text`."
)


class KeyRejected(Exception):
    """The provider refuses this key. Asking again will not help."""


class Throttled(Exception):
    """The provider asks for a pause."""

    def __init__(self, retry_s: float | None):
        super().__init__("throttled")
        usable = retry_s is not None and math.isfinite(retry_s) and retry_s > 0
        self.retry_s = retry_s if usable else REST_S


Send = Callable[[str, Sequence[str]], str]  # (text, candidates) -> the raw JSON reply


@dataclass(frozen=True, slots=True)
class Provider:
    name: str
    open: Callable[[], Send]  # slow (imports an SDK); called once, on first use


def connect(cfg: OracleCfg) -> list[Provider]:
    """The providers we hold a key for, in the order to try them."""
    found = []
    for name, opener in (("groq", _open_groq), ("gemini", _open_gemini)):
        if key := _read_key(name):
            found.append(Provider(name, partial(opener, key, cfg)))
    return found


def _read_key(name: str) -> str | None:
    import keyring

    try:
        return keyring.get_password(KEYRING_SERVICE, name)
    except Exception as error:  # a locked or missing vault is the same as having no key
        log.warning("%s key unreadable (%s)", name, type(error).__name__)
        return None


def _open_groq(key: str, cfg: OracleCfg) -> Send:
    import groq

    _hush("groq", "httpx", "httpcore")
    client = groq.Groq(api_key=key, timeout=cfg.timeout_s, max_retries=0)

    def send(text: str, words: Sequence[str]) -> str:
        try:
            reply = client.chat.completions.create(
                model=cfg.model,
                reasoning_effort="low",
                include_reasoning=False,
                max_completion_tokens=MAX_REPLY_TOKENS,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": _question(text, words)},
                ],
            )
        except groq.AuthenticationError:
            raise KeyRejected from None
        except groq.RateLimitError as error:
            raise Throttled(_seconds(error.response.headers.get("retry-after"))) from None
        return reply.choices[0].message.content or ""

    return send


def _open_gemini(key: str, cfg: OracleCfg) -> Send:
    from google import genai
    from google.genai import errors, types

    _hush("google_genai", "httpx", "httpcore")
    client = genai.Client(
        api_key=key,
        vertexai=False,  # or an environment variable could send the text to another service
        http_options=types.HttpOptions(
            timeout=round(cfg.timeout_s * 1000),  # milliseconds
            # The SDK would copy our timeout into this header, and the service answers 400 to any
            # deadline under 10 s. We hang up on time ourselves.
            headers={"X-Server-Timeout": "10"},
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    settings = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        response_mime_type="application/json",
        max_output_tokens=MAX_REPLY_TOKENS,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
    )

    def send(text: str, words: Sequence[str]) -> str:
        try:
            reply = client.models.generate_content(
                model=cfg.fallback_model, contents=_question(text, words), config=settings
            )
        except errors.APIError as error:
            # A mistyped Gemini key is a 400, told apart only by its reason.
            if error.code in (401, 403) or "API_KEY_INVALID" in str(error.details):
                raise KeyRejected from None
            if error.code == 429:
                raise Throttled(_gemini_pause(error.details)) from None
            raise
        return reply.text or ""

    return send


def _hush(*loggers: str) -> None:
    """At debug level the SDKs log whole requests, and those hold the user's text."""
    for name in loggers:
        logging.getLogger(name).setLevel(logging.WARNING)


def _question(text: str, words: Sequence[str]) -> str:
    return json.dumps({"text": text, "candidates": list(words)}, ensure_ascii=False)


def _seconds(value: object) -> float | None:
    try:
        return float(str(value).removesuffix("s"))
    except ValueError:
        return None


def _gemini_pause(body: object) -> float | None:
    """The retryDelay ("34s") inside a Google error body."""
    try:
        return next(
            _seconds(d["retryDelay"]) for d in body["error"]["details"] if "retryDelay" in d
        )
    except (KeyError, TypeError, StopIteration):
        return None


def read_reply(raw: str, text: str, words: Sequence[str]) -> tuple[str | None, str]:
    """(word, next) from an untrusted reply. Raises ValueError when it is not a JSON object."""
    reply = json.loads(raw)
    if not isinstance(reply, dict):
        raise ValueError("not an object")
    word, following = reply.get("word"), reply.get("next")
    offered = {w.casefold(): w for w in reversed(words)}  # reversed: the better candidate wins
    word = offered.get(word.strip().casefold()) if isinstance(word, str) else None
    following = _clean(following) if isinstance(following, str) else []
    said = [*text.split(), word] if word else text.split()
    following = _drop_echo(following, said)[:MAX_NEXT_WORDS]
    while len(" ".join(following)) > MAX_NEXT_CHARS:
        following.pop()
    return word, " ".join(following)


def _clean(line: str) -> list[str]:
    """Its words, without line breaks, control or invisible characters: this may get typed."""
    kept = (
        " " if c.isspace() else c
        for c in line
        if c.isspace() or not unicodedata.category(c).startswith("C")
    )
    return "".join(kept).split()


def _drop_echo(following: list[str], said: list[str]) -> list[str]:
    """Models like to start by repeating the end of the text. Keep only what is new."""
    new, old = ([w.strip(".,!?;:").casefold() for w in ws] for ws in (following, said))
    for n in range(min(len(new), len(old)), 0, -1):
        if new[:n] == old[-n:]:
            return following[n:]
    return following


@dataclass(frozen=True, slots=True)
class _Ask:
    ticket: int
    seq: int
    text: str
    words: tuple[str, ...]


class _Link:
    """One provider and how it has been behaving."""

    def __init__(self, provider: Provider):
        self.provider = provider
        self.send: Send | None = None
        self.failures = 0
        self.rest_until = -math.inf


class Oracle:
    """One worker, one request at a time, and only the newest question matters.

    `on_advice` runs on the worker while the oracle's lock is held, which is what guarantees that
    nothing arrives after `cancel()` or a newer `ask()` has returned. So it must only hand the
    advice over (put it in a queue), never wait for the thread that asks.
    """

    def __init__(
        self,
        cfg: OracleCfg,
        on_advice: Callable[[Advice], None],
        on_notice: Callable[[str], None],
        private: Callable[[], bool],
        *,
        connect: Callable[[OracleCfg], list[Provider]] = connect,
        cap: DailyCap | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._cfg = cfg
        self._on_advice = on_advice
        self._on_notice = on_notice
        self._private = private
        self._connect = connect
        self._cap = DailyCap(cfg.daily_cap) if cap is None else cap
        self._clock = clock
        self._changed = threading.Condition(threading.RLock())
        self._ticket = 0  # of the only ask whose answer is still wanted
        self._waiting: _Ask | None = None
        self._closed = not cfg.enabled
        if cfg.enabled:
            threading.Thread(target=self._run, name="oracle", daemon=True).start()

    def ask(self, seq: int, text: str, words: list[str]) -> None:
        """Wonder how `text` goes on.

        `words` are the candidates for the word right after it, and the advice continues from the
        one it prefers. Leave them empty when only what comes next matters.
        """
        n = self._cfg.context_chars
        text = text[-n:] if n > 0 else ""
        askable = bool(text.strip() or words) and not self._is_private()
        with self._changed:
            self.cancel()
            if askable and not self._closed:
                self._waiting = _Ask(self._ticket, seq, text, tuple(words))
                self._changed.notify()

    def cancel(self) -> None:
        """Forget the current question. Once this returns, its answer will not arrive."""
        with self._changed:
            self._ticket += 1
            self._waiting = None

    def close(self) -> None:
        """Does not wait for a request in flight: the worker is a daemon and nobody hears it."""
        with self._changed:
            self.cancel()
            self._closed = True
            self._changed.notify()

    def _run(self) -> None:
        links: list[_Link] | None = None
        while ask := self._next():
            if links is None:
                links = [_Link(provider) for provider in self._connect(self._cfg)]
                if not links:
                    self.close()
                    self._notify("suggestions off: no API key")
                    return
            self._answer(ask, links)

    def _next(self) -> _Ask | None:
        with self._changed:
            self._changed.wait_for(lambda: self._waiting or self._closed)
            ask, self._waiting = self._waiting, None
            return ask

    def _answer(self, ask: _Ask, links: list[_Link]) -> None:
        for link in links:
            if self._clock() < link.rest_until:
                continue
            name = link.provider.name
            try:
                if link.send is None:
                    link.send = link.provider.open()
                if not self._wanted(ask):
                    return
                if not self._cap.take():
                    if self._cap.announce():
                        self._notify("daily cap reached")
                    return
                word, following = self._consult(link.send, ask)
            except KeyRejected:
                link.rest_until = math.inf
                self._notify(f"{name} key rejected")
            except Throttled as pause:
                link.rest_until = self._clock() + pause.retry_s
            except Exception as error:
                log.info("%s failed (%s)", name, type(error).__name__)
                link.failures += 1  # stays high while resting: one more failure rests it again
                if link.failures >= FAILURES_TO_REST:
                    link.rest_until = self._clock() + REST_S
            else:
                link.failures = 0
                if word or following:
                    self._deliver(ask, Advice(ask.seq, word, following, name))
                return

    def _consult(self, send: Send, ask: _Ask) -> tuple[str | None, str]:
        began = self._clock()
        raw = send(ask.text, ask.words)
        # SDK timeouts are per phase (connect, each read), so a slow drip can outlive them.
        if self._clock() - began > self._cfg.timeout_s:
            raise TimeoutError
        return read_reply(raw, ask.text, ask.words)

    def _wanted(self, ask: _Ask) -> bool:
        if self._is_private():
            return False
        with self._changed:
            return ask.ticket == self._ticket

    def _deliver(self, ask: _Ask, advice: Advice) -> None:
        if self._is_private():
            return
        with self._changed:
            if ask.ticket == self._ticket:
                self._call(self._on_advice, advice)

    def _notify(self, text: str) -> None:
        self._call(self._on_notice, text)

    def _call(self, callback: Callable, value: object) -> None:
        try:
            callback(value)
        except Exception as error:  # a listener's bug must not end the worker
            log.error("oracle listener failed (%s)", type(error).__name__)

    def _is_private(self) -> bool:
        try:
            return bool(self._private())
        except Exception:  # not knowing means private
            return True
