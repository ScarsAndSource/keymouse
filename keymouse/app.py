"""Wiring. Which thread runs what, and who is allowed to stop everything.

camera thread   overwrites one slot with the newest frame
vision thread   eyes -> reflex -> touch, one straight line, no queue
typist thread   sweeps -> words -> text, and the oracle's advice
oracle thread   the network, never waited for
main thread     Qt: draws the halo and nothing else
"""

import argparse
import logging
import math
import signal
import sys
import threading
import time
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from keymouse import __version__, config, remote
from keymouse import contracts as c
from keymouse.eyes.camera import Camera
from keymouse.eyes.landmarker import watch
from keymouse.halo.overlay import Halo
from keymouse.halo.theme import AURUM, FROST
from keymouse.oracle.client import Oracle
from keymouse.reflex.machine import Reflex
from keymouse.scribe.decoder import Scribe
from keymouse.scribe.ledger import Ledger
from keymouse.scribe.spells import Spellbook
from keymouse.timing import Timings
from keymouse.touch.guard import Guard
from keymouse.touch.hotkey import Hotkey
from keymouse.touch.injector import Touch, parse_chord
from keymouse.typist import Typist

log = logging.getLogger("keymouse")

NO_CAMERA_MS = 4000  # this long without a single frame is worth a word


class Pilot:
    """The vision thread: the only place where a hand turns into input."""

    def __init__(self, cfg, *, touch, halo, typist, timings, looks, on_crash=lambda: None):
        self.cfg, self.touch, self.halo, self.typist = cfg, touch, halo, typist
        self.timings, self._looks, self._on_crash = timings, looks, on_crash
        self.stop = threading.Event()
        self._killed = threading.Event()
        self._command: str | None = None
        self._screen = halo.screen_px
        self._dark_since: int | None = None
        self.reflex = Reflex(cfg, self._screen)
        self._thread = threading.Thread(target=self._run, name="vision", daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self.stop.set()
        self.touch.kill()
        if self._thread.is_alive():
            self._thread.join(3)

    # -- called from other threads -----------------------------------------

    def kill(self):
        """Works even if this thread is stuck: touch lets go first, reflex follows."""
        self._killed.set()
        self.touch.kill()

    def command(self, name: str):
        self._command = name

    # -- the thread --------------------------------------------------------

    def _run(self):
        try:
            for look in self._looks(self.cfg, lambda: self.reflex.mode is c.Mode.ASLEEP, self.stop):
                self.see(look)
        except Exception:
            log.exception("vision stopped")
            self._on_crash()
        finally:
            self.touch.kill()

    def see(self, look):
        """One hand frame, all the way to the mouse."""
        t0 = time.perf_counter()
        self._outside_orders()
        events, hud = self.reflex.update(look.t_ms, look.hand)
        self._dispatch(events)
        self.halo.push(hud)
        self.timings.add("reflex", (time.perf_counter() - t0) * 1e3)
        if look.hand is not None:
            self.timings.add("eyes", look.latency_ms)
        self._mind_the_camera(look)

    def _mind_the_camera(self, look):
        """Say once per outage that the camera gives us nothing."""
        if not math.isnan(look.latency_ms):
            self._dark_since = None
        elif self._dark_since is None:
            self._dark_since = look.t_ms
        elif 0 <= self._dark_since < look.t_ms - NO_CAMERA_MS:
            self._dark_since = -1
            self.halo.cue(c.Notice("no camera picture: is another app using it?"))

    def _outside_orders(self):
        if self._killed.is_set():
            self._dispatch(self.reflex.sleep("kill"))
            self.touch.kill()
            self._killed.clear()
            self._command = None
        command, self._command = self._command, None
        if command == "wake":
            self._dispatch(self.reflex.wake("remote"))
        elif command == "sleep":
            self._dispatch(self.reflex.sleep("remote"))
        if self.halo.screen_px != self._screen:  # resolution or scaling changed
            self._dispatch(self.reflex.sleep("kill"))
            self._screen = self.halo.screen_px
            self.reflex = Reflex(self.cfg, self._screen)

    def _dispatch(self, events):
        touch = self.touch
        for event in events:
            match event:
                case c.MoveTo(x, y):
                    if touch.foreign_input():  # our own move would hide it from the typist
                        self.typist.reset()
                    touch.move(x, y)
                case c.Press(button, x, y):
                    touch.press(button, x, y)
                    self.typist.reset()  # the caret may be anywhere now
                    self.halo.cue(c.Clicked(x, y, button))
                case c.Release(button, x, y):
                    touch.release(button, x, y)
                case c.ReleaseAll():
                    touch.release_all()
                case c.Scroll(notches):
                    touch.scroll(notches)
                case c.ModeChanged(old, new, _):
                    if new is c.Mode.ASLEEP:
                        touch.kill()
                        self.typist.reset()
                    elif old is c.Mode.ASLEEP and not self._killed.is_set():
                        touch.arm()
                case _:
                    self.typist.submit(event)


class _Bridge(QObject):
    """Other threads ask Qt to quit through here."""

    quit = Signal(int)


def tray_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill("transparent")
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(FROST, 6))
    p.drawEllipse(9, 9, 46, 46)
    p.setPen(QPen(AURUM, 16))
    p.drawPoint(32, 32)
    p.end()
    return QIcon(pix)


def make_tray(pilot: Pilot, quit_app) -> QSystemTrayIcon:
    tray = QSystemTrayIcon(tray_icon())
    tray.setToolTip("KEYMOUSE: open palm wakes, fist sleeps")
    menu = QMenu()
    for text, run in (
        ("Wake", lambda: pilot.command("wake")),
        ("Sleep", pilot.kill),
        ("Settings folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(config.HOME))),
        ("Quit", quit_app),
    ):
        action = QAction(text, menu)
        action.triggered.connect(lambda _=False, run=run: run())
        menu.addAction(action)
    tray.setContextMenu(menu)
    tray.menu = menu  # the tray does not own its menu
    tray.show()
    return tray


def setup_logging():
    config.HOME.mkdir(parents=True, exist_ok=True)
    handlers = [RotatingFileHandler(config.HOME / "keymouse.log", maxBytes=500_000, backupCount=1)]
    if sys.stderr:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(message)s", handlers=handlers
    )
    for chatty in ("httpx", "httpcore", "groq", "google_genai", "comtypes"):
        logging.getLogger(chatty).setLevel(logging.WARNING)


def run(cfg: config.Config) -> int:
    for chord in (*cfg.spells.values(), cfg.safety.kill_switch):
        parse_chord(chord)  # a typo should stop us here, not in the middle of a spell

    qt = QApplication.instance() or QApplication(sys.argv[:1])  # first: sets DPI awareness
    qt.setQuitOnLastWindowClosed(False)
    bridge = _Bridge()
    bridge.quit.connect(qt.exit)
    closing = []  # undone in reverse, whatever happens
    try:
        touch = Touch()
        closing.append(touch.kill)
        holder = {}

        def on_command(name):
            if name == "quit":
                bridge.quit.emit(0)
            elif pilot := holder.get("pilot"):
                pilot.command(name)

        def on_kill():
            touch.kill()
            if pilot := holder.get("pilot"):
                pilot.kill()

        closing.append(remote.Remote(on_command).close)
        closing.append(Hotkey(cfg.safety.kill_switch, on_kill).close)
        guard = Guard(cfg.safety.password_poll_ms)
        closing.append(guard.close)
        halo = Halo(cfg)
        timings = Timings()
        typist = Typist(
            cfg,
            touch=touch,
            guard=guard,
            ledger=Ledger(),
            make_scribe=lambda: Scribe(cfg.scribe, cache_dir=config.HOME / "cache"),
            spellbook=Spellbook(cfg),
            cue=halo.cue,
            blink=halo.blink,
            timed=timings.add,
        )
        if cfg.oracle.enabled:
            typist.oracle = Oracle(
                cfg.oracle,
                on_advice=typist.submit,
                on_notice=lambda text: halo.cue(c.Notice(text)),
                private=lambda: guard.private,
            )
            closing.append(typist.oracle.close)
        typist.start()
        closing.append(typist.close)

        camera = Camera(cfg.camera)
        closing.append(camera.close)
        pilot = holder["pilot"] = Pilot(
            cfg,
            touch=touch,
            halo=halo,
            typist=typist,
            timings=timings,
            looks=lambda *args: watch(camera, *args),
            on_crash=lambda: bridge.quit.emit(1),
        )
        pilot.start()
        closing.append(pilot.close)

        halo.show()
        tray = make_tray(pilot, qt.quit)
        closing.append(tray.hide)
        signal.signal(signal.SIGINT, lambda *_: qt.quit())
        heartbeat = QTimer()  # lets Python notice Ctrl+C while Qt is idle
        heartbeat.timeout.connect(lambda: None)
        heartbeat.start(250)

        kill_switch = cfg.safety.kill_switch.replace("+", " + ")
        log.info("ready, asleep. Hold up an open palm to wake. %s stops everything.", kill_switch)
        halo.cue(c.Notice("hold up an open palm"))
        code = qt.exec()
        if stats := timings.summary():
            log.info("timings\n%s", stats)
        return code
    finally:
        for undo in reversed(closing):
            try:
                undo()
            except Exception:
                log.exception("while closing")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="keymouse",
        description="One hand and a webcam become a mouse and a keyboard made of light.",
    )
    parser.add_argument("--version", action="version", version=f"keymouse {__version__}")
    parser.add_argument(
        "command", nargs="?", choices=remote.COMMANDS, help="tell the running copy what to do"
    )
    args = parser.parse_args()
    if args.command:
        if remote.send(args.command):
            return 0
        print("KEYMOUSE is not running", file=sys.stderr)
        return 1
    setup_logging()
    try:
        return run(config.load())
    except (remote.AlreadyRunning, ValueError, OSError) as e:
        log.error("%s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
