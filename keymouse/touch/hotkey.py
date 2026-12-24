"""One global hotkey: the kill switch. RegisterHotKey, not a hook, so we never see other keys."""

import ctypes
import logging
import threading
from collections.abc import Callable
from ctypes import wintypes

from keymouse.touch.injector import KEYS, MODIFIERS, parse_chord

log = logging.getLogger(__name__)

WM_QUIT, WM_HOTKEY = 0x0012, 0x0312
NO_REPEAT = 0x4000
MOD_FLAGS = {"alt": 1, "ctrl": 2, "shift": 4, "win": 8}
FLAG_OF = {MODIFIERS[name]: flag for name, flag in MOD_FLAGS.items()}
FUNCTION_KEYS = {KEYS[f"f{n}"] for n in range(1, 25)}
ALREADY_REGISTERED = 1409
ID = 1


class Windows:
    """The real thing. Every method but quit() must run on the thread that owns the hotkey."""

    def __init__(self):
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._register = user32.RegisterHotKey
        self._register.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        self._register.restype = wintypes.BOOL
        self._unregister = user32.UnregisterHotKey
        self._unregister.argtypes = [wintypes.HWND, ctypes.c_int]
        self._unregister.restype = wintypes.BOOL
        self._get = user32.GetMessageW
        self._get.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND] + [wintypes.UINT] * 2
        self._get.restype = ctypes.c_int  # -1 is an error, so not really a BOOL
        self._post = user32.PostThreadMessageW
        self._post.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self._post.restype = wintypes.BOOL

    def register(self, flags: int, key: int) -> int:
        """0, or the Windows error code."""
        return 0 if self._register(None, ID, flags, key) else ctypes.get_last_error() or -1

    def unregister(self) -> None:
        self._unregister(None, ID)

    def wait(self) -> bool:
        """Block until the hotkey fires (True) or quit() is called (False)."""
        msg = wintypes.MSG()
        while self._get(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                return True
        return False

    def quit(self, thread_id: int) -> None:
        self._post(thread_id, WM_QUIT, 0, 0)


class Hotkey:
    """Calls `callback` on its own thread each time the chord is pressed.

    Raises ValueError for a bad chord and OSError when Windows will not register it.
    """

    def __init__(self, chord: str, callback: Callable[[], None], os=None):
        mods, self._key = parse_chord(chord)
        if not mods and self._key not in FUNCTION_KEYS:
            raise ValueError(f"hotkey {chord!r}: needs a modifier, or that key stops typing")
        self._flags = NO_REPEAT | sum(FLAG_OF[m] for m in mods)
        self._callback = callback
        self._os = os or Windows()
        self._error = -1
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hotkey", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._error == ALREADY_REGISTERED:
            raise OSError(f"hotkey {chord!r} is already taken by another program")
        if self._error:
            raise OSError(f"hotkey {chord!r} could not be registered (error {self._error})")

    def close(self) -> None:
        if self._thread.is_alive():
            self._os.quit(self._thread.ident)
            if self._thread is not threading.current_thread():
                self._thread.join(1.0)

    def _run(self) -> None:
        # RegisterHotKey(NULL, ...) also creates this thread's message queue, which quit() needs.
        try:
            self._error = self._os.register(self._flags, self._key)
        finally:
            self._ready.set()
        if self._error:
            return
        try:
            while self._os.wait():
                try:
                    self._callback()
                except Exception:
                    log.exception("hotkey callback failed")
        finally:
            self._os.unregister()
