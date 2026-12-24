import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from keymouse import config
from keymouse.halo.sound import TONES, Chimes, tone


@pytest.fixture
def halo_cfg():
    return replace(config.load(config.DEFAULTS).halo, sound=True, volume=0.25)


@pytest.mark.parametrize("name", TONES)
def test_tones_are_soft_and_end_in_silence(name):
    wave = tone(name, 0.25) / 32767
    assert 0.05 < np.abs(wave).max() <= 0.25
    assert abs(wave[0]) < 0.01 and abs(wave[-1]) < 0.01
    assert np.abs(tone(name, 0.0)).max() == 0


def test_plays_in_the_background(tmp_path, halo_cfg):
    heard, done = [], threading.Event()

    def player(file):
        heard.append(file.name)
        done.set()

    chimes = Chimes(halo_cfg, tmp_path / "sounds", player)
    chimes.play("wake")
    assert done.wait(5) and heard == ["wake.wav"]


def test_a_stuck_device_never_holds_up_the_caller(tmp_path, halo_cfg):
    release = threading.Event()
    chimes = Chimes(halo_cfg, tmp_path, lambda file: release.wait(5))
    began = time.perf_counter()
    for _ in range(100):
        chimes.play("tap")
    assert time.perf_counter() - began < 0.05
    release.set()


def test_no_audio_device_means_silence(tmp_path, halo_cfg):
    def player(file):
        raise RuntimeError("Failed to play sound")

    chimes = Chimes(halo_cfg, tmp_path, player)
    chimes.play("wake")
    for _ in range(500):
        if not chimes.on:
            break
        time.sleep(0.01)
    assert not chimes.on
    chimes.play("wake")


@pytest.mark.parametrize("change", [{"sound": False}, {"volume": 0.0}])
def test_can_be_switched_off(tmp_path, halo_cfg, change):
    chimes = Chimes(replace(halo_cfg, **change), tmp_path / "sounds")
    chimes.play("wake")
    assert not chimes.on and not (tmp_path / "sounds").exists()
