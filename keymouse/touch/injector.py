"""The only code that moves the mouse or types.

This talks to SendInput directly rather than through pynput, for four reasons: pynput moves the
cursor with SetCursorPos, which apps do not see as input, so drag and drop is unreliable; it drops
SendInput's return value, so refused input goes unnoticed; it truncates fractional scrolling; and
it sends one event per call, so real keystrokes can land in the middle of a chord or a word.
"""

import atexit
import ctypes
import threading
import unicodedata
from ctypes import wintypes
from itertools import batched
from typing import NamedTuple

MOVE, ABSOLUTE, WHEEL = 0x0001, 0x8000, 0x0800
LEFT_DOWN, LEFT_UP, RIGHT_DOWN, RIGHT_UP = 0x0002, 0x0004, 0x0008, 0x0010
UP_OF = {LEFT_DOWN: LEFT_UP, RIGHT_DOWN: RIGHT_UP}
WHEEL_DELTA = 120

MODIFIERS = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B}
KEYS = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "esc": 0x1B, "space": 0x20,
    "page_up": 0x21, "page_down": 0x22, "end": 0x23, "home": 0x24,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "print_screen": 0x2C, "insert": 0x2D, "delete": 0x2E,
    # The only punctuation whose key codes mean the same on every layout.
    "plus": 0xBB, "comma": 0xBC, "minus": 0xBD, "period": 0xBE,
    **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"},
    **{f"f{n}": 0x6F + n for n in range(1, 25)},
}  # fmt: skip
PRINT_SCREEN = KEYS["print_screen"]
EXTENDED = {MODIFIERS["win"], *range(0x21, 0x29), PRINT_SCREEN, 0x2D, 0x2E}

# Strokes per SendInput call. One call is atomic even against the real keyboard, but cannot be
# interrupted: this fits a normal word swap and still lets kill() in within a few milliseconds.
CHUNK = 32
TICK_MS = 16  # GetTickCount moves in steps of about this much


class Mouse(NamedTuple):
    flags: int
    x: int = 0  # 0..65535 across the primary monitor
    y: int = 0
    data: int = 0


class Key(NamedTuple):
    vk: int  # 0: type the UTF-16 unit instead
    unit: int = 0
    up: bool = False


class Chord(NamedTuple):
    modifiers: tuple[int, ...]
    key: int


def parse_chord(text: str) -> Chord:
    """ "ctrl+alt+q" -> virtual key codes. Raises ValueError with a readable reason."""
    *mods, key = [part.strip().lower() for part in text.split("+")]
    for mod in mods:
        if mod not in MODIFIERS:
            raise ValueError(f"chord {text!r}: {mod!r} is not one of {', '.join(MODIFIERS)}")
    if len(set(mods)) != len(mods):
        raise ValueError(f"chord {text!r}: repeated modifier")
    if key in MODIFIERS:
        raise ValueError(f"chord {text!r}: needs a key after the modifiers")
    if key not in KEYS:
        raise ValueError(f"chord {text!r}: unknown key {key!r}")
    return Chord(tuple(MODIFIERS[m] for m in mods), KEYS[key])


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


class Windows:
    """The real thing. Tests hand Touch a fake with these five methods."""

    def __init__(self):
        # Private library handles: argtypes set on ctypes.windll leak into every other module.
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._send = user32.SendInput
        self._send.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
        self._send.restype = wintypes.UINT
        self._metric = user32.GetSystemMetrics
        self._metric.argtypes = [ctypes.c_int]
        self._metric.restype = ctypes.c_int
        self._scan = user32.MapVirtualKeyW
        self._scan.argtypes = [wintypes.UINT, wintypes.UINT]
        self._scan.restype = wintypes.UINT
        self._last = user32.GetLastInputInfo
        self._last.argtypes = [ctypes.POINTER(_LASTINPUTINFO)]
        self._last.restype = wintypes.BOOL
        self.ticks = ctypes.WinDLL("kernel32").GetTickCount
        self.ticks.argtypes = []
        self.ticks.restype = wintypes.DWORD

    def send(self, inputs: list[Mouse | Key]) -> tuple[int, bool]:
        """(how many Windows accepted, whether it reported access denied).

        For an elevated window Windows may accept the events, drop them, and only set the error.
        """
        array = (_INPUT * len(inputs))(*map(self._pack, inputs))
        ctypes.set_last_error(0)
        accepted = self._send(len(inputs), array, ctypes.sizeof(_INPUT))
        return accepted, ctypes.get_last_error() == 5

    def _pack(self, item: Mouse | Key) -> _INPUT:
        if isinstance(item, Mouse):
            mi = _MOUSEINPUT(item.x, item.y, item.data & 0xFFFFFFFF, item.flags)
            return _INPUT(0, _INPUTUNION(mi=mi))
        if item.vk:
            # MapVirtualKey answers with Alt+PrintScreen's scan code for this one key.
            scan = 0x37 if item.vk == PRINT_SCREEN else self._scan(item.vk, 0)
            flags = 0x0001 if item.vk in EXTENDED else 0
        else:
            scan, flags = item.unit, 0x0004  # KEYEVENTF_UNICODE
        ki = _KEYBDINPUT(item.vk, scan, flags | (0x0002 if item.up else 0))
        return _INPUT(1, _INPUTUNION(ki=ki))

    def screen(self) -> tuple[int, int]:
        return self._metric(0), self._metric(1)

    def swapped(self) -> bool:
        """Left-handed mouse setting. Injected buttons are swapped by it too."""
        return bool(self._metric(23))

    def last_input(self) -> int | None:
        info = _LASTINPUTINFO(ctypes.sizeof(_LASTINPUTINFO), 0)
        return info.dwTime if self._last(ctypes.byref(info)) else None


# --------------------------------------------------------------------------
# Touch
# --------------------------------------------------------------------------


def _tap(vk: int) -> list[Key]:
    return [Key(vk), Key(vk, up=True)]


def _character(c: str) -> list[Key]:
    # A line break could send a half-written message, so control characters become spaces.
    # One for one: the caller counts characters to know how far to delete.
    if unicodedata.category(c) in ("Cc", "Zl", "Zp"):
        c = " "
    raw = c.encode("utf-16-le", errors="replace")
    units = [int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)]
    return [Key(0, unit, up) for unit in units for up in (False, True)]


class Touch:
    """Injects input. Starts disarmed; while disarmed every call is a silent no-op.

    Actions return True only when Windows accepted all of it. False from edit() or type_text()
    means an unknown part was typed: forget what you believe is on screen.
    """

    def __init__(self, os=None):
        self._os = os or Windows()
        # Two locks, always taken in this order. _turn is held for a whole edit, so a click cannot
        # move the caret in the middle of one. _lock is held for one SendInput call, so moving,
        # releasing and killing never wait for an edit.
        self._turn = threading.Lock()
        self._lock = threading.Lock()
        # A new object per arm(). Work that began before a kill() holds the old one and can never
        # resume, not even when arm() follows at once.
        self._permit: object | None = None
        self._held: dict[str, Mouse] = {}  # buttons the caller holds -> the event that lifts them
        # What Windows believes is down, as the events that lift it. Anything here that is not in
        # _held is owed a release, and every injection first tries to pay that.
        self._down: dict[Mouse | Key, None] = {}
        self._wheel = 0.0
        self._blocked = False
        self._ours = self._os.ticks()
        atexit.register(self.kill)

    @property
    def armed(self) -> bool:
        return self._permit is not None

    @property
    def blocked(self) -> bool:
        """The most recent injection was refused, for example by an elevated window."""
        return self._blocked

    def arm(self) -> None:
        with self._lock:
            if self._permit is None:
                self._permit = object()

    def kill(self) -> None:
        self._permit = None  # before the lock, so a long edit stops at its next chunk
        self.release_all()

    def release_all(self) -> None:
        with self._lock:
            self._held.clear()
            self._wheel = 0.0
            self._settle()

    def move(self, x: float, y: float) -> bool:
        return self._send(self._permit, [self._move(x, y)])

    def press(self, button: str, x: float, y: float) -> bool:
        permit = self._permit
        with self._turn, self._lock:
            if permit is None or permit is not self._permit or button in self._held:
                return False
            down = LEFT_DOWN if (button == "left") != self._os.swapped() else RIGHT_DOWN
            up = self._held[button] = Mouse(UP_OF[down])
            try:
                return self._inject([self._move(x, y), Mouse(down)])
            finally:
                if up not in self._down:
                    del self._held[button]

    def release(self, button: str, x: float, y: float) -> bool:
        with self._lock:
            if button not in self._held:
                return False
            try:
                return self._inject([self._move(x, y), self._held[button]])
            finally:
                del self._held[button]  # if refused, it is now owed

    def scroll(self, notches: float) -> bool:
        permit = self._permit
        with self._lock:
            if permit is None or permit is not self._permit:
                return False
            self._wheel += notches * WHEEL_DELTA
            whole = int(self._wheel)
            self._wheel -= whole
            return not whole or self._inject([Mouse(WHEEL, data=whole)])

    def edit(self, backspaces: int, text: str) -> bool:
        """Delete, then type, with none of our other clicks or keys in between."""
        return self._type([_tap(KEYS["backspace"])] * backspaces + [_character(c) for c in text])

    def type_text(self, text: str) -> bool:
        return self.edit(0, text)

    def backspace(self, n: int) -> bool:
        return self.edit(n, "")

    def tap_key(self, name: str) -> bool:
        if name not in KEYS:
            raise ValueError(f"unknown key {name!r}")
        return self._type([_tap(KEYS[name])])

    def chord(self, text: str) -> bool:
        mods, key = parse_chord(text)
        lift = [Key(m, up=True) for m in reversed(mods)]
        return self._type([[*map(Key, mods), *_tap(key), *lift]])

    def foreign_input(self) -> bool:
        """Someone used the real mouse or keyboard since our last injected input.

        Our own events may be stamped up to a tick after we read the clock, so anything that close
        counts as ours. A real key press is still caught: its key-up arrives later than that.
        """
        last = self._os.last_input()
        if last is None:
            return True
        # Modulo 2**32 the clock may wrap; the upper half means "before ours".
        return TICK_MS < (last - self._ours) & 0xFFFFFFFF < 1 << 31

    def _move(self, x: float, y: float) -> Mouse:
        # Windows turns n into the pixel floor(n * size / 65536). Aim for the middle of the pixel,
        # so that no rounding can push the cursor onto a neighbour. The size is read every time
        # because the resolution can change under us.
        def middle(v: float, size: int) -> int:
            size = max(size, 1)
            return (2 * min(max(int(v), 0), size - 1) + 1) * 32768 // size

        width, height = self._os.screen()
        return Mouse(MOVE | ABSOLUTE, middle(x, width), middle(y, height))

    def _type(self, strokes: list[list[Key]]) -> bool:
        permit = self._permit
        with self._turn:
            return permit is not None and all(
                self._send(permit, [key for stroke in chunk for key in stroke])
                for chunk in batched(strokes, CHUNK)
            )

    def _send(self, permit: object | None, inputs: list[Mouse | Key]) -> bool:
        with self._lock:
            if permit is None or permit is not self._permit:
                return False
            return self._inject(inputs)

    # Below here the caller holds _lock.

    def _inject(self, inputs: list[Mouse | Key]) -> bool:
        self._settle()
        try:
            return self._submit(inputs)
        finally:
            blocked = self._blocked
            self._settle()
            self._blocked |= blocked

    def _settle(self) -> None:
        """Lift, newest first, everything that is down without the caller holding it."""
        held = self._held.values()
        if owed := [up for up in reversed(self._down) if up not in held]:
            self._submit(owed)

    def _submit(self, inputs: list[Mouse | Key]) -> bool:
        try:
            accepted, denied = self._os.send(inputs)
        except BaseException:  # unknown what landed: assume every press did and no release
            self._down |= {up: None for up in map(self._lift, inputs) if up}
            self._blocked = True
            raise
        for item in inputs[:accepted]:
            if up := self._lift(item):
                self._down[up] = None
            else:
                self._down.pop(item, None)
        if accepted:
            self._ours = self._os.ticks()
        self._blocked = denied or accepted < len(inputs)
        return not self._blocked

    @staticmethod
    def _lift(item: Mouse | Key) -> Mouse | Key | None:
        """The event that undoes this press, or None if it is not a press."""
        if isinstance(item, Key):
            return None if item.up else item._replace(up=True)
        return Mouse(UP_OF[item.flags]) if item.flags in UP_OF else None
