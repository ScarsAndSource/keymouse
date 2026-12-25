"""Wiring. Which thread runs what, and who is allowed to stop everything.

camera thread   overwrites one slot with the newest frame
vision thread   eyes -> reflex -> touch, one straight line, no queue
glide thread    moves the cursor evenly from one camera frame to the next
writer thread   taps -> text, in order, corrected and with suggestions
guard thread    watches the focus: another field? a password box?
ears thread     "virtual keyboard", heard by a child process
finder thread   looks for text boxes, never waited for
main thread     Qt: draws the halo and nothing else
"""

import argparse
import logging
import math
import queue
import signal
import sys
import threading
import time
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from keymouse import __version__, config, habits, remote
from keymouse import contracts as c
from keymouse.ears import Ears
from keymouse.eyes.camera import Camera
from keymouse.eyes.landmarker import watch
from keymouse.halo.overlay import Halo
from keymouse.halo.theme import AURUM, FROST
from keymouse.reflex.machine import Reflex
from keymouse.scribe.decoder import Scribe
from keymouse.scribe.speller import Speller
from keymouse.timing import Timings
from keymouse.touch.finder import Finder
from keymouse.touch.glide import Glide
from keymouse.touch.guard import Guard
from keymouse.touch.hotkey import Hotkey
from keymouse.touch.injector import Touch, parse_chord
from keymouse.trace import Trace
from keymouse.writer import Writer

log = logging.getLogger("keymouse")

NO_CAMERA_MS = 4000  # this long without a single frame is worth a word
STEPS = {
    1: "step 1: only the cursor moves",
    2: "step 2: cursor and keyboard, no clicks",
    3: "step 3: cursor, keyboard, click and scroll",
}
ALL_STEPS = 4


class Pilot:
    """The vision thread: the only place where a hand turns into input."""

    def __init__(
        self,
        cfg,
        *,
        touch,
        halo,
        timings,
        looks,
        writer,
        glide=None,
        habits=None,
        on_crash=lambda: None,
        step=ALL_STEPS,
        trace=None,
    ):
        """step: how much of the app is switched on, for trying it out piece by piece."""
        self.cfg, self.touch, self.halo = cfg, touch, halo
        self.timings, self._looks, self._on_crash = timings, looks, on_crash
        self.writer = writer  # turns taps into text on its own thread
        self._move_to = glide.to if glide else touch.move
        self._hold_still = glide.stop if glide else lambda: None
        self.finder = None  # set by the app: pilot and finder need each other
        self._step, self._trace = step, trace
        self.stop = threading.Event()
        self._killed = threading.Event()
        self._commands: queue.SimpleQueue = queue.SimpleQueue()
        self._screen = halo.screen_px
        self._dark_since: int | None = None
        self._habits = habits
        self.reflex = Reflex(cfg, self._screen, habits)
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
        self._let_go()
        if self.finder:
            self.finder.cancel()

    def _let_go(self):
        """Buttons up, cursor still, and whatever was still to be typed is void."""
        self.touch.kill()
        self._hold_still()
        self.writer.reset()

    def typing(self) -> bool:
        """Is the second hand of any use now?"""
        return self.reflex.mode is c.Mode.TYPE and self.cfg.typing.two_hands

    def command(self, name: str, reason: str = "remote"):
        """wake, sleep, show or hide (the keyboard)."""
        self._commands.put((name, reason))

    # -- the thread --------------------------------------------------------

    def _run(self):
        try:
            asleep = lambda: self.reflex.mode is c.Mode.ASLEEP  # noqa: E731
            for look in self._looks(self.cfg, asleep, self.stop, self.typing):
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
        events, hud = self.reflex.update(look.t_ms, look.hand, look.other)
        self._dispatch(events)
        self.halo.push(hud)
        if self._trace:
            self._trace.add(look, hud, events)
        self.timings.add("reflex", (time.perf_counter() - t0) * 1e3)
        if look.hand is not None:
            self.timings.add("eyes x2" if look.other else "eyes", look.latency_ms)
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
            while not self._commands.empty():
                self._commands.get()
            self._killed.clear()
        while not self._commands.empty():
            name, reason = self._commands.get()
            if name == "wake":
                self._dispatch(self.reflex.wake(reason))
            elif name == "sleep":
                self._dispatch(self.reflex.sleep(reason))
            else:
                self._dispatch(self.reflex.keyboard(name == "show", reason))
        if self.halo.screen_px != self._screen:  # resolution or scaling changed
            self._dispatch(self.reflex.sleep("kill"))
            self._screen = self.halo.screen_px
            self.reflex = Reflex(self.cfg, self._screen, self._habits)

    def _dispatch(self, events):
        touch = self.touch
        for event in events:
            match event:
                case c.MoveTo(x, y):
                    self._move_to(x, y)
                case c.KeyTap() if self._step >= 2:
                    self.writer.tap(event)
                case c.StrokeDone() if self._step >= 2:
                    self.writer.stroke(event)
                case c.Click(x, y, button) if self._step >= 3:
                    self._hold_still()  # or a late move would drag the cursor off the target
                    self.writer.reset()  # the caret may be anywhere now
                    if touch.press(button, x, y):
                        self.halo.cue(c.Clicked(x, y, button))
                    touch.release(button, x, y)
                case c.Scroll(notches) if self._step >= 3:
                    touch.scroll(notches)
                case c.FindBox(near) if self.finder:
                    self.halo.cue(c.Notice("looking for a text box"))
                    self.finder.find(near)
                case c.ModeChanged(old, new, _):
                    self.writer.reset()
                    if new is c.Mode.ASLEEP:
                        self._let_go()
                        if self.finder:
                            self.finder.cancel()
                    elif old is c.Mode.ASLEEP and not self._killed.is_set():
                        touch.arm()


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


def make_tray(pilot: Pilot, halo, quit_app) -> QSystemTrayIcon:
    tray = QSystemTrayIcon(tray_icon())
    tray.setToolTip("KEYMOUSE: open palm wakes, fist sleeps")
    menu = QMenu()
    for text, run in (
        ("Wake", lambda: pilot.command("wake")),
        ("Sleep", pilot.kill),
        ("Show gestures", halo.help),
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


def make_finder(pilot: Pilot, touch, halo) -> Finder:
    def click(x, y):
        touch.press("left", x, y)
        touch.release("left", x, y)

    def found(rect):
        halo.cue(c.BoxFound(*rect))  # first: it decides where the keyboard will hang
        pilot.command("show", "box")

    return Finder(found, lambda: halo.cue(c.Notice("no text box here")), click)


def make_ears(cfg: config.VoiceCfg, pilot: Pilot, halo) -> Ears:
    def heard(phrase):
        pilot.command("show" if phrase in cfg.show else "hide", "voice")

    return Ears((*cfg.show, *cfg.hide), heard, lambda why: halo.cue(c.Notice(why)))


def setup_logging():
    config.HOME.mkdir(parents=True, exist_ok=True)
    handlers = [RotatingFileHandler(config.HOME / "keymouse.log", maxBytes=500_000, backupCount=1)]
    if sys.stderr:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(message)s", handlers=handlers
    )
    logging.getLogger("comtypes").setLevel(logging.WARNING)


def run(cfg: config.Config, step: int = ALL_STEPS, trace: Trace | None = None) -> int:
    parse_chord(cfg.safety.kill_switch)  # a typo should stop us here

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
        halo = Halo(cfg)
        if trace:
            trace.screen = halo.screen_px
        timings = Timings()
        camera = Camera(cfg.camera)
        closing.append(camera.close)
        glide = Glide(touch.move, cfg.pointer.glide_ms) if cfg.pointer.glide_ms else None
        if glide:
            closing.append(glide.close)
        guard = Guard(cfg.safety.password_poll_ms)
        closing.append(guard.close)
        hands = habits.load()
        writer = Writer(
            cfg,
            touch=touch,
            guard=guard,
            make_speller=lambda: Speller(cfg.scribe, config.HOME / "cache"),
            make_scribe=lambda: Scribe(cfg.scribe, config.HOME / "cache"),
            habits=hands,
            cue=halo.cue,
            timed=timings.add,
        )
        writer.start()
        closing.append(writer.close)
        pilot = holder["pilot"] = Pilot(
            cfg,
            touch=touch,
            halo=halo,
            timings=timings,
            looks=lambda *args: watch(camera, *args),
            writer=writer,
            glide=glide,
            habits=hands,
            on_crash=lambda: bridge.quit.emit(1),
            step=step,
            trace=trace,
        )
        if step not in STEPS:
            pilot.finder = make_finder(pilot, touch, halo)
            closing.append(pilot.finder.close)
            if cfg.voice.enabled:
                closing.append(make_ears(cfg.voice, pilot, halo).close)
        pilot.start()
        closing.append(pilot.close)

        halo.show()
        tray = make_tray(pilot, halo, qt.quit)
        closing.append(tray.hide)
        signal.signal(signal.SIGINT, lambda *_: qt.quit())
        heartbeat = QTimer()  # lets Python notice Ctrl+C while Qt is idle
        heartbeat.timeout.connect(lambda: None)
        heartbeat.start(250)

        kill_switch = cfg.safety.kill_switch.replace("+", " + ")
        log.info("ready, asleep. Hold up an open palm to wake. %s stops everything.", kill_switch)
        if not hands.practised:
            log.info("two minutes teach it your fingers: python -m keymouse.tools.practice")
        halo.cue(c.Notice(STEPS.get(step, "hold up an open palm")))
        if step not in STEPS and not (config.HOME / "config.toml").exists():  # new here
            halo.help(True)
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
    parser.add_argument("--step", type=int, choices=STEPS, help="switch on only the first steps")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="save the 21 hand points (never the picture) to look into a problem",
    )
    args = parser.parse_args()
    if args.command:
        if remote.send(args.command):
            return 0
        print("KEYMOUSE is not running", file=sys.stderr)
        return 1
    setup_logging()
    trace = None
    try:
        cfg = config.load()
        trace = Trace(cfg=cfg) if args.trace else None
        return run(cfg, args.step or ALL_STEPS, trace)
    except (remote.AlreadyRunning, ValueError, OSError) as e:
        log.error("%s", e)
        return 1
    finally:
        if trace and (path := trace.save(config.HOME)):
            log.info("hand points saved to %s", path)


if __name__ == "__main__":
    sys.exit(main())
