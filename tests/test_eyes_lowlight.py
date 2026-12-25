import dataclasses
import threading

import comtypes
import numpy as np
import pytest

from keymouse import config
from keymouse.eyes.camera import Camera, Webcam
from keymouse.eyes.lowlight import LOW_LIGHT, LowLight, camera_control

CFG = config.load(config.DEFAULTS).camera
NOT_OFFERED = comtypes.COMError(-2147023728, "Element not found", (None,) * 5)


class Driver:
    """A camera that remembers its settings. None: it has no such switch."""

    def __init__(self, value=1, default=1, broken=(), highest=1):
        self.highest = highest
        self.value, self.default, self.broken = value, default, broken
        self.sets = []
        self.threads = set()

    def _call(self, name, prop):
        assert prop == LOW_LIGHT  # automatic exposure is none of our business
        self.threads.add(threading.get_ident())
        if self.value is None or name in self.broken:
            raise NOT_OFFERED

    def GetRange(self, prop, *out):
        self._call("GetRange", prop)
        out[1]._obj.value = self.highest
        out[3]._obj.value = self.default

    def Get(self, prop, value, flags):
        self._call("Get", prop)
        value._obj.value = self.value

    def Set(self, prop, value, flags):
        self._call("Set", prop)
        self.value = value
        self.sets.append((value, flags))


def test_off_and_back():
    driver = Driver()
    low_light = LowLight(0, lambda index: driver)
    assert driver.value == 0
    low_light.restore()
    low_light.restore()
    assert driver.sets == [(0, 2), (1, 2)]


@pytest.mark.parametrize("default", [0, 1])
def test_found_off_it_goes_back_to_the_drivers_default(default):
    driver = Driver(value=0, default=default)
    LowLight(0, lambda index: driver).restore()
    assert driver.value == default


def missing(index):
    raise LookupError(index)


@pytest.mark.parametrize(
    "find", [missing, *(lambda i, d=d: d for d in (Driver(None), Driver(broken=("Set",))))]
)
def test_a_camera_without_the_switch_is_left_alone(find):
    LowLight(0, find).restore()


def test_unplugged_before_the_end():
    driver = Driver()
    low_light = LowLight(0, lambda index: driver)
    driver.value = None
    low_light.restore()


def test_com_is_left_as_it_was_found(monkeypatch):
    calls = []
    monkeypatch.setattr(comtypes, "CoInitialize", lambda: calls.append("in"))
    monkeypatch.setattr(comtypes, "CoUninitialize", lambda: calls.append("out"))
    LowLight(0, missing).restore()
    assert calls == ["in", "out"]

    def refuse():
        raise OSError("another apartment")

    monkeypatch.setattr(comtypes, "CoInitialize", refuse)
    driver = Driver()
    LowLight(0, lambda index: driver).restore()
    assert [value for value, _ in driver.sets] == [0, 1]  # the COM that is there will do
    assert calls == ["in", "out"]


def test_the_system_really_gets_asked_for_its_cameras():
    """Only counts them: nobody has a hundred, so no device is touched."""
    with pytest.raises(LookupError):
        camera_control(99)


class Device:
    """What cv2.VideoCapture is to Webcam. Without frames it fails on the first read."""

    def __init__(self, driver, opened=True, frames=True):
        self.driver, self.opened, self.frames = driver, opened, frames
        self.at_release = None

    def set(self, prop, value):
        return True

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.frames:
            raise RuntimeError("driver")
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.at_release = self.driver.value


def webcam(device, cfg=CFG):
    return Webcam(cfg, lambda *_: device, lambda index: LowLight(index, lambda _: device.driver))


def test_a_driver_that_reports_no_range_gets_it_switched_on_after_a_crash():
    driver = Driver(value=0, default=0, highest=0)
    LowLight(0, lambda _: driver).restore()
    assert driver.value == 1


def test_everything_is_asked_for_at_once_and_one_by_one_when_that_is_refused():
    asked = []

    def open_device(index, backend, wishes=None):
        asked.append(wishes)
        device = Device(Driver(), opened=wishes is None)
        device.set = lambda *wish: asked.append(wish)
        return device

    webcam_ = Webcam(CFG, open_device, lambda index: None)
    assert webcam_.isOpened()
    all_at_once, retried, *singly = asked
    assert retried is None and [x for wish in singly for x in wish] == all_at_once
    asked.clear()
    Webcam(CFG, lambda *a: asked.append(a) or Device(Driver()), lambda index: None)
    assert len(asked) == 1


def test_the_switch_is_off_exactly_while_the_webcam_is_ours():
    device = Device(Driver())
    cap = webcam(device)
    assert cap.isOpened() and cap.read()[0]
    assert device.driver.value == 0
    cap.release()
    cap.release()
    assert device.at_release == 1  # put back before the device was let go
    assert len(device.driver.sets) == 2


@pytest.mark.parametrize("steady, opened", [(False, True), (True, False)])
def test_the_switch_is_not_touched(steady, opened):
    driver = Driver()
    webcam(Device(driver, opened), dataclasses.replace(CFG, steady_fps=steady)).release()
    assert driver.sets == [] and driver.threads == set()


def test_reopening_after_an_error_restores_and_switches_off_again():
    driver = Driver()
    devices = [Device(driver, frames=False), Device(driver)]
    cam = Camera(CFG, lambda cfg: webcam(devices.pop(0)), (0.001, 0.004))
    try:
        assert cam.latest(5.0) is not None
        assert [value for value, _ in driver.sets] == [0, 1, 0]
    finally:
        cam.close()
    assert driver.value == 1
    assert len(driver.threads) == 1
