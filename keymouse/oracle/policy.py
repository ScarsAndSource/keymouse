"""When the oracle is worth asking, and how often it may be asked."""

import json
import logging
import os
import threading
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from keymouse import config
from keymouse.contracts import Candidate

log = logging.getLogger(__name__)


def close_call(candidates: Sequence[Candidate], margin: float) -> bool:
    """True when the runner-up (candidates come best first) is within `margin` of the winner."""
    return len(candidates) >= 2 and candidates[0].score - candidates[1].score <= margin


class DailyCap:
    """Counts requests per local day, across restarts. Touches the disk only once it is used."""

    def __init__(
        self,
        limit: int,
        path: Path | None = None,
        today: Callable[[], date] = date.today,
    ):
        self._limit = limit
        self._path = config.HOME / "oracle.json" if path is None else path
        self._today = today
        self._lock = threading.Lock()
        self._day: str | None = None
        self._count = 0
        self._told = False

    def take(self) -> bool:
        """Spend one request. False when today's are used up."""
        with self._lock:
            self._roll()
            if self._count >= self._limit:
                return False
            self._count += 1
            self._save()
            return True

    def announce(self) -> bool:
        """True exactly once per day, and only when the cap has been reached."""
        with self._lock:
            self._roll()
            if self._told or self._count < self._limit:
                return False
            self._told = True
            self._save()
            return True

    def _roll(self) -> None:
        today = self._today().isoformat()
        if self._day is None:
            self._load()
        if self._day != today:
            self._day, self._count, self._told = today, 0, False

    def _load(self) -> None:
        try:
            saved = json.loads(self._path.read_text("utf-8"))
            day, count, told = saved["day"], saved["count"], saved["told"]
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return
        if type(day) is str and type(count) is int and count >= 0 and type(told) is bool:
            self._day, self._count, self._told = day, count, told

    def _save(self) -> None:
        state = {"day": self._day, "count": self._count, "told": self._told}
        part = self._path.with_name(self._path.name + ".part")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps(state), "utf-8")
            os.replace(part, self._path)
        except OSError as error:  # still counted in memory
            log.warning("daily count not saved (%s)", type(error).__name__)
