"""Listens for a few fixed phrases, offline, with the speech recogniser built into Windows.

The recogniser lives in a small PowerShell child process, because .NET is where Windows exposes it
reliably. It knows only the phrases it is given and says which one it heard. Sound is never saved
and never leaves the computer.
"""

import base64
import json
import logging
import os
import subprocess
import threading
from collections.abc import Callable, Sequence

log = logging.getLogger(__name__)

CONFIDENCE = 0.5
NO_WINDOW = 0x08000000

# One line out per event: "ready", "heard <phrase>" or "error <why>". It ends when we do.
SCRIPT = r"""
$ErrorActionPreference = 'Stop'
try {
  $job = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('@JOB@')) | ConvertFrom-Json
  Add-Type -AssemblyName System.Speech
  $known = [Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()
  $english = $known | Where-Object { $_.Culture.TwoLetterISOLanguageName -eq 'en' }
  if (-not $english) { throw 'Windows has no English speech recogniser installed' }
  $ear = New-Object Speech.Recognition.SpeechRecognitionEngine(@($english)[0])
  $say = New-Object Speech.Recognition.GrammarBuilder
  $say.Culture = $ear.RecognizerInfo.Culture
  $say.Append((New-Object Speech.Recognition.Choices(,[string[]]$job.phrases)))
  $ear.LoadGrammar((New-Object Speech.Recognition.Grammar($say)))
  if ($job.wav) { $ear.SetInputToWaveFile($job.wav) } else { $ear.SetInputToDefaultAudioDevice() }
  [Console]::Out.WriteLine('ready')
  while (Get-Process -Id $job.parent -ErrorAction SilentlyContinue) {
    $heard = $ear.Recognize([TimeSpan]::FromSeconds(2))
    if ($heard -and $heard.Confidence -ge $job.confidence) {
      [Console]::Out.WriteLine('heard ' + $heard.Text)
    }
    if ($job.wav -and -not $heard) { break }
  }
} catch { [Console]::Out.WriteLine('error ' + $_.Exception.Message) }
"""


def command(phrases: Sequence[str], parent: int, wav: str | None = None) -> list[str]:
    """wav: listen to a file instead of the microphone, for measuring."""
    job = {"phrases": list(phrases), "parent": parent, "confidence": CONFIDENCE, "wav": wav}
    script = SCRIPT.replace("@JOB@", base64.b64encode(json.dumps(job).encode()).decode())
    encoded = base64.b64encode(script.encode("utf-16-le")).decode()
    return ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]


class Ears:
    """Calls on_phrase(text) from its own thread. No microphone, no recogniser: on_trouble, once."""

    def __init__(
        self,
        phrases: Sequence[str],
        on_phrase: Callable[[str], None],
        on_trouble: Callable[[str], None] = lambda why: None,
        start: Callable = subprocess.Popen,
    ):
        self._on_phrase, self._on_trouble = on_phrase, on_trouble
        self._closing = False
        self._child = start(
            command(phrases, os.getpid()),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=NO_WINDOW,
        )
        self._thread = threading.Thread(target=self._run, name="ears", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._closing = True
        self._child.kill()
        self._thread.join(2)

    def _run(self) -> None:
        told = False
        for line in self._child.stdout:
            what, _, rest = line.strip().partition(" ")
            if self._closing:
                return
            if what == "ready":
                log.info("listening for voice commands")
            elif what == "heard":
                try:
                    self._on_phrase(rest)
                except Exception:
                    log.exception("voice command")
            elif what == "error":
                told = True
                log.warning("voice is off: %s", rest)
                self._on_trouble("voice is off: " + rest)
        if not self._closing and not told:
            log.warning("voice is off: the recogniser stopped")
            self._on_trouble("voice is off: the recogniser stopped")
