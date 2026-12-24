"""Wake, sleep and quit from outside, and a guarantee of one running copy.

Named Windows events carry no data, so whoever signals them (Maruti, a shortcut) can
wake KEYMOUSE or put it to sleep and can do nothing else.
"""

import ctypes
import threading
from collections.abc import Callable
from ctypes import wintypes

COMMANDS = ("wake", "sleep", "quit")

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
_k32.CreateEventW.restype = wintypes.HANDLE
_k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
_k32.OpenEventW.restype = wintypes.HANDLE
_k32.SetEvent.argtypes = [wintypes.HANDLE]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.WaitForMultipleObjects.argtypes = [
    wintypes.DWORD,
    ctypes.POINTER(wintypes.HANDLE),
    wintypes.BOOL,
    wintypes.DWORD,
]
_k32.WaitForMultipleObjects.restype = wintypes.DWORD

_EVENT_MODIFY_STATE = 0x0002
_ALREADY_EXISTS = 183
_INFINITE = 0xFFFFFFFF


class AlreadyRunning(RuntimeError):
    pass


def _name(command: str, scope: str) -> str:
    return f"Local\\{scope}-{command}"


def send(command: str, scope: str = "keymouse") -> bool:
    """Signal the running copy. False when there is none."""
    handle = _k32.OpenEventW(_EVENT_MODIFY_STATE, False, _name(command, scope))
    if not handle:
        return False
    ok = bool(_k32.SetEvent(handle))
    _k32.CloseHandle(handle)
    return ok


class Remote:
    def __init__(self, on_command: Callable[[str], None], scope: str = "keymouse"):
        self._on_command = on_command
        self._closing = False
        self._handles = []
        for command in COMMANDS:
            handle = _k32.CreateEventW(None, False, False, _name(command, scope))
            taken = ctypes.get_last_error() == _ALREADY_EXISTS
            if handle:
                self._handles.append(handle)
            if not handle or taken:
                self._free()
                raise AlreadyRunning("KEYMOUSE is already running")
        self._thread = threading.Thread(target=self._run, name="remote", daemon=True)
        self._thread.start()

    def _run(self):
        handles = (wintypes.HANDLE * len(self._handles))(*self._handles)
        while True:
            i = _k32.WaitForMultipleObjects(len(handles), handles, False, _INFINITE)
            if self._closing or i >= len(COMMANDS):
                return
            self._on_command(COMMANDS[i])

    def _free(self):
        for handle in self._handles:
            _k32.CloseHandle(handle)
        self._handles = []

    def close(self):
        if not self._handles:
            return
        self._closing = True
        _k32.SetEvent(self._handles[0])
        self._thread.join(1)
        self._free()
