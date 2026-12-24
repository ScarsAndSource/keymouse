"""Finds the text box you most likely mean, puts the caret in it and says where it is.

It asks Windows UI Automation for the kind, place and state of controls. Never text, never names.
"""

import ctypes
import logging
import queue
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from typing import NamedTuple

import comtypes

log = logging.getLogger(__name__)

TIMEOUT_MS = 2000
TRIES, PAUSE_S = 3, 0.35  # browsers build their accessibility tree only once somebody asks
FOCUS_S = 0.35

BOX, KIND, ENABLED, FOCUSABLE = 30001, 30003, 30010, 30009
OFFSCREEN, READ_ONLY = 30022, 30046
EDIT, DOCUMENT = 50004, 50030
DESCENDANTS = 4
ROOT = 2  # GetAncestor: the top-level window

Rect = tuple[float, float, float, float]  # left, top, width, height


class Box(NamedTuple):
    rect: Rect
    kind: int
    element: object


def distance(rect: Rect, p: tuple[float, float]) -> float:
    left, top, width, height = rect
    dx = max(left - p[0], 0.0, p[0] - left - width)
    dy = max(top - p[1], 0.0, p[1] - top - height)
    return (dx * dx + dy * dy) ** 0.5


def choose(boxes: list[Box], near: tuple[float, float] | None) -> Box | None:
    """The nearest to the cursor. Of boxes inside each other a field, then the smallest."""
    boxes = [b for b in boxes if b.rect[2] >= 8 and b.rect[3] >= 8]
    if not boxes:
        return None

    def rank(b: Box):
        area = b.rect[2] * b.rect[3]
        return (distance(b.rect, near) if near else 0.0, b.kind != EDIT, area)

    return min(boxes, key=rank)


class Uia:
    """One thread only."""

    def __init__(self):
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        from comtypes.client import CreateObject, GetModule

        lib = GetModule("UIAutomationCore.dll")
        self._uia = CreateObject(lib.CUIAutomation8, interface=lib.IUIAutomation2)
        self._uia.ConnectionTimeout = self._uia.TransactionTimeout = TIMEOUT_MS
        self._wanted = self._uia.CreateCacheRequest()
        for prop in (BOX, KIND, READ_ONLY):
            self._wanted.AddProperty(prop)
        where = self._uia.CreatePropertyCondition
        both = self._uia.CreateAndCondition
        writable = self._uia.CreateOrCondition(where(KIND, EDIT), where(KIND, DOCUMENT))
        usable = both(where(ENABLED, True), both(where(FOCUSABLE, True), where(OFFSCREEN, False)))
        self._boxes = both(writable, usable)
        user32 = ctypes.WinDLL("user32")
        self._foreground = user32.GetForegroundWindow
        self._foreground.restype = wintypes.HWND
        self._under = user32.WindowFromPoint
        self._under.argtypes, self._under.restype = [wintypes.POINT], wintypes.HWND
        self._ancestor = user32.GetAncestor
        self._ancestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self._ancestor.restype = wintypes.HWND

    def windows(self, near: tuple[float, float] | None) -> list[int]:
        """The window in front, then the one under the cursor."""
        found = [self._foreground()]
        if near:
            under = self._under(wintypes.POINT(round(near[0]), round(near[1])))
            found.append(self._ancestor(under, ROOT) if under else None)
        return list(dict.fromkeys(w for w in found if w))

    def boxes(self, window: int) -> list[Box]:
        root = self._uia.ElementFromHandle(window)
        found = root.FindAllBuildCache(DESCENDANTS, self._boxes, self._wanted)
        out = []
        for i in range(found.Length):
            element = found.GetElement(i)
            get = element.GetCachedPropertyValue
            if get(READ_ONLY) is not True:  # a web page is a document you cannot type into
                out.append(Box(tuple(get(BOX)), get(KIND), element))
        return out

    def focus(self, box: Box) -> bool:
        """Put the caret there. True once Windows says that it is there."""
        try:
            box.element.SetFocus()
        except comtypes.COMError:
            return False
        until = time.monotonic() + FOCUS_S
        while time.monotonic() < until:
            try:
                now = self._uia.GetFocusedElement()
                if now and self._uia.CompareElements(now, box.element):
                    return True
            except comtypes.COMError:
                pass
            time.sleep(0.03)
        return False


class Finder:
    """find() returns at once; the answer comes through the callbacks, on the finder's thread."""

    def __init__(
        self,
        on_found: Callable[[Rect], None],
        on_nothing: Callable[[], None],
        click: Callable[[float, float], None],
        probe: Callable = Uia,
        pause_s: float = PAUSE_S,
    ):
        self._on_found, self._on_nothing, self._click = on_found, on_nothing, click
        self._make_probe, self._pause_s = probe, pause_s
        self._asked: queue.SimpleQueue = queue.SimpleQueue()
        self._turn = 0  # cancel() moves it on: older questions are void
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="finder", daemon=True)
        self._thread.start()

    def find(self, near: tuple[float, float] | None) -> None:
        self._turn += 1
        self._asked.put((self._turn, near))

    def cancel(self) -> None:
        """Sleep or kill switch: whatever is still being looked for no longer matters."""
        self._turn += 1

    def close(self) -> None:
        self._closed = True
        self.cancel()
        self._asked.put(None)
        self._thread.join(0.5)  # if it hangs in a dead app, leave it: it is a daemon

    def _run(self) -> None:
        probe = None
        while (item := self._asked.get()) is not None:
            turn, near = item
            try:
                probe = probe or self._make_probe()
                self._look(probe, turn, near)
            except Exception as error:
                log.warning("looking for a text box failed: %s", type(error).__name__)
                if turn == self._turn:
                    self._on_nothing()

    def _look(self, probe, turn: int, near) -> None:
        for attempt in range(TRIES):
            for i, window in enumerate(probe.windows(near)):
                if turn != self._turn:
                    return
                box = choose(probe.boxes(window), near)
                if box is None or turn != self._turn:
                    continue
                # A window behind others comes forward only for a click.
                if i or not probe.focus(box):
                    if turn != self._turn:
                        return
                    left, top, width, height = box.rect
                    self._click(left + width / 2, top + height / 2)
                if turn == self._turn:
                    self._on_found(box.rect)
                return
            if attempt + 1 < TRIES:
                time.sleep(self._pause_s)
        if turn == self._turn:
            self._on_nothing()
