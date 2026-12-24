"""A few very soft tones, made here with numpy. Sound may be missing; it may never be in the way."""

import contextlib
import logging
import queue
import threading
import wave
from pathlib import Path

import numpy as np

from keymouse import config

log = logging.getLogger(__name__)

RATE = 44100
# name: notes as (start in ms, hertz), decay in ms. All from one pentatonic scale, high and quiet.
TONES = {
    "wake": (((0, 587.3), (70, 880.0), (150, 1174.7)), 260),
    "sleep": (((0, 880.0), (90, 587.3)), 240),
    "summon": (((0, 1174.7), (35, 1318.5), (70, 1760.0)), 130),
    "tap": (((0, 1760.0),), 45),
    "word": (((0, 880.0), (45, 1318.5)), 170),
    "delete": (((0, 392.0), (30, 329.6)), 110),
    "accept": (((0, 880.0), (60, 1174.7), (120, 1760.0)), 230),
    "spell": (((0, 587.3), (40, 880.0), (80, 1318.5), (120, 1760.0)), 380),
}


def tone(name: str, volume: float) -> np.ndarray:
    """16 bit mono samples: a tap on glass, soft at both ends."""
    notes, decay = TONES[name]
    t = np.arange(int(RATE * (notes[-1][0] + decay * 5) / 1000)) / RATE
    out = np.zeros_like(t)
    for start, hertz in notes:
        s = np.maximum(t - start / 1000, 0)
        turn = 2 * np.pi * hertz * s
        ping = 0.18 * np.sin(2.76 * turn) * np.exp(-40 * s)  # the overtone of a struck bar
        attack = np.minimum(s / 0.006, 1)
        out += (np.sin(turn) + ping) * attack * np.exp(-s * 1000 / decay)
    out *= np.minimum((t[-1] - t) / 0.02, 1)
    out *= min(max(volume, 0.0), 1.0) * 0.5 / np.abs(out).max()
    return (out * 32767).astype("<i2")


def _write(name: str, volume: float, folder: Path) -> Path:
    file = folder / f"{name}.wav"
    with wave.open(str(file), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(tone(name, volume).tobytes())
    return file


def _play_file(file: Path) -> None:
    import winsound

    flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
    winsound.PlaySound(str(file), flags)


class Chimes:
    """play() only drops a name in a slot; one background thread talks to the audio device."""

    def __init__(self, cfg: config.HaloCfg, folder: Path | None = None, player=_play_file):
        self._volume, self._player = cfg.volume, player
        self._folder = folder or config.HOME / "sounds"
        self._next: queue.Queue[str] = queue.Queue(maxsize=1)
        self.on = cfg.sound and cfg.volume > 0
        if self.on:
            threading.Thread(target=self._run, name="chimes", daemon=True).start()

    def play(self, name: str) -> None:
        if self.on:
            with contextlib.suppress(queue.Full):  # a late chime is worse than none
                self._next.put_nowait(name)

    def _run(self) -> None:
        try:
            self._folder.mkdir(parents=True, exist_ok=True)
            files = {name: _write(name, self._volume, self._folder) for name in TONES}
            while True:
                self._player(files[self._next.get()])
        except Exception as e:  # no audio device, no permission: silence is fine
            self.on = False
            log.info("no sound: %s", e)
