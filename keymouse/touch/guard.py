"""Watches which field has the focus, and whether it is a password field.

It fails closed: whenever the answer is missing, old or in doubt, the field is private. It reads
the password flag, element ids, types and positions. Never text, never names.
"""

import ctypes
import logging
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from typing import NamedTuple

import comtypes  # here, not in the thread: importing it initialises COM where it is imported

log = logging.getLogger(__name__)

STALE_POLLS = 4  # an answer older than this many polls no longer counts
REFRESH_S = 0.04
UIA_TIMEOUT_MS = 1000  # by default a dead app can hold a call for much longer

RUNTIME_ID, BOX, CONTROL_TYPE, IS_PASSWORD = 30000, 30001, 30003, 30019


class Field(NamedTuple):
    password: bool
    id: tuple[int, ...]
    kind: int
    box: tuple[float, float, float, float]  # left, top, width, height

    def same_as(self, other: "Field") -> bool:
        """Is this the same field, although maybe rebuilt or grown?

        Browsers and web editors recreate elements while you type, with new ids. A field of the
        same kind, in the same columns and mostly the same rows, is still the one you were in.
        """
        if self.password != other.password:
            return False
        if self.id == other.id:
            return True
        left, top, width, height = self.box
        left2, top2, width2, height2 = other.box
        overlap = min(top + height, top2 + height2) - max(top, top2)
        return (
            self.kind == other.kind
            and (left, width) == (left2, width2)
            and overlap > min(height, height2) / 2
        )


class Uia:
    """Asks Windows UI Automation about the focused element. One thread only."""

    def __init__(self):
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)  # advised for UIA clients
        try:
            from comtypes.client import CreateObject, GetModule

            uia = GetModule("UIAutomationCore.dll")
            self._uia = CreateObject(uia.CUIAutomation8, interface=uia.IUIAutomation2)
            self._uia.ConnectionTimeout = UIA_TIMEOUT_MS
            self._uia.TransactionTimeout = UIA_TIMEOUT_MS
            # Everything in one cross-process call.
            self._wanted = self._uia.CreateCacheRequest()
            for prop in (RUNTIME_ID, BOX, CONTROL_TYPE, IS_PASSWORD):
                self._wanted.AddProperty(prop)
        except BaseException:
            self.close()
            raise

    def focused(self) -> Field:
        element = self._uia.GetFocusedElementBuildCache(self._wanted)
        if not element:
            raise LookupError("nothing has the focus")
        get = element.GetCachedPropertyValue
        return Field(
            password=get(IS_PASSWORD) is not False,
            id=tuple(get(RUNTIME_ID)),
            kind=get(CONTROL_TYPE),
            box=tuple(get(BOX)),
        )

    def close(self) -> None:
        self._uia = self._wanted = None  # COM objects must go before COM does
        comtypes.CoUninitialize()


_foreground = ctypes.WinDLL("user32").GetForegroundWindow
_foreground.argtypes = []
_foreground.restype = wintypes.HWND


class Guard:
    def __init__(
        self,
        poll_ms: int,
        probe: Callable = Uia,
        foreground: Callable[[], int | None] = _foreground,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._poll_s = poll_ms / 1000
        self._make_probe = probe
        self._foreground = foreground
        self._clock = clock
        self._changed = threading.Condition()  # guards everything below
        self._window = foreground()
        self._field: Field | None = None  # the last one seen in this window
        self._good_until: float | None = None  # None: the last check failed or never happened
        self._token = 0
        self._asked = self._answered = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="guard", daemon=True)
        self._thread.start()

    @property
    def private(self) -> bool:
        """True for a password field, and whenever we cannot be sure that it is not one."""
        with self._changed:
            self._see_window(self._foreground())
            return (
                self._closed
                or self._good_until is None
                or self._clock() > self._good_until
                or self._field is None
                or self._field.password
            )

    @property
    def focus_token(self) -> int:
        """Changes when the focus moves to another window or field."""
        with self._changed:
            self._see_window(self._foreground())
            return self._token

    def refresh(self) -> bool:
        """Check now rather than at the next poll. No answer in time means private."""
        with self._changed:
            self._asked += 1
            mine = self._asked
            self._changed.notify_all()
            answered = self._changed.wait_for(
                lambda: self._closed or self._answered >= mine, REFRESH_S
            )
            return not answered or self.private

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._thread.join(0.2)  # if it hangs in a dead app, leave it: it is a daemon

    def _run(self) -> None:
        probe = None
        warned = False
        while not self._closed:
            with self._changed:
                asked = self._asked
            field = None
            started = self._clock()
            window = self._foreground()
            try:
                probe = probe or self._make_probe()
                field = probe.focused()
            except Exception as error:  # any failure at all: private until a check succeeds
                if probe is None and not warned:
                    log.warning("password check unavailable: %s", type(error).__name__)
                    warned = True
            with self._changed:
                self._see_window(window)
                self._see_field(field if window and self._foreground() == window else None, started)
                self._answered = asked
                self._changed.notify_all()
                self._changed.wait_for(
                    lambda: self._closed or self._asked > self._answered, self._poll_s
                )
        if probe:
            probe.close()

    # Below here the caller holds _changed.

    def _see_window(self, window: int | None) -> None:
        if window == self._window:
            return
        self._good_until = None
        if window:  # it is briefly None while Windows switches, which is not yet a change
            self._window = window
            self._field = None
            self._token += 1

    def _see_field(self, field: Field | None, started: float) -> None:
        if field is None:
            self._good_until = None
            return
        if self._field and not field.same_as(self._field):
            self._token += 1
        self._field = field
        self._good_until = started + STALE_POLLS * self._poll_s
