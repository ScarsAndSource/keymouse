"""Low-light compensation, the webcam's habit of halving its frame rate in dim light.

It exposes each frame for longer than a thirtieth of a second. Switched off, automatic exposure
goes on working within the frame time. OpenCV has no name for this switch, so DirectShow gets asked
directly. A camera without it, or any error, changes nothing.
"""

import contextlib
import logging
from ctypes import HRESULT, POINTER, byref, c_long, c_ulong

import comtypes  # here, not in the thread: importing it initialises COM where it is imported
from comtypes import COMMETHOD, GUID, IUnknown

LOW_LIGHT = 19  # KSPROPERTY_CAMERACONTROL_AUTO_EXPOSURE_PRIORITY
OFF, ON, MANUAL = 0, 1, 2

DEVICE_ENUM = GUID("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}")
VIDEO_INPUT = GUID("{860BB310-5D01-11d0-BD3B-00A0C911CE86}")
BASE_FILTER = GUID("{56a86895-0ad4-11ce-b03a-0020af0ba770}")

log = logging.getLogger(__name__)


def _method(name, *types):
    return COMMETHOD([], HRESULT, name, *[(["in"], t) for t in types])


class IMoniker(IUnknown):
    _iid_ = GUID("{0000000f-0000-0000-C000-000000000046}")
    _methods_ = [
        *map(_method, ("GetClassID", "IsDirty", "Load", "Save", "GetSizeMax")),  # never called
        _method(
            "BindToObject",
            POINTER(IUnknown),
            POINTER(IUnknown),
            POINTER(GUID),
            POINTER(POINTER(IUnknown)),
        ),
    ]


class IEnumMoniker(IUnknown):
    _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
    _methods_ = [_method("Next", c_ulong, POINTER(POINTER(IMoniker)), POINTER(c_ulong))]


class ICreateDevEnum(IUnknown):
    _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
    _methods_ = [
        _method("CreateClassEnumerator", POINTER(GUID), POINTER(POINTER(IEnumMoniker)), c_ulong)
    ]


class IAMCameraControl(IUnknown):
    _iid_ = GUID("{C6E13370-30AC-11d0-A18C-00A0C9118956}")
    _methods_ = [
        _method("GetRange", c_long, *[POINTER(c_long)] * 5),
        _method("Set", c_long, c_long, c_long),
        _method("Get", c_long, POINTER(c_long), POINTER(c_long)),
    ]


def camera_control(index: int):
    """The controls of the camera that OpenCV's CAP_DSHOW calls `index`.

    OpenCV walks the same system enumerator with the same flags and counts every entry.
    """
    devices = comtypes.CoCreateInstance(DEVICE_ENUM, ICreateDevEnum)
    entries = POINTER(IEnumMoniker)()
    devices.CreateClassEnumerator(byref(VIDEO_INPUT), byref(entries), 0)
    if not entries:  # no camera at all counts as success
        raise LookupError("no cameras")
    for _ in range(index + 1):
        entry = POINTER(IMoniker)()
        entries.Next(1, byref(entry), None)
        if not entry:
            raise LookupError(f"no camera {index}")
    device = POINTER(IUnknown)()
    entry.BindToObject(None, None, byref(BASE_FILTER), byref(device))
    return device.QueryInterface(IAMCameraControl)


class LowLight:
    """Switches it off until restore(). Both on the same thread, which owns the COM objects."""

    def __init__(self, index: int, find=camera_control):
        self._control = None
        self._before = OFF
        self._com = False
        # OpenCV has set COM up on this thread already. Should its kind differ from ours, it refuses
        # ours and its own will do: these interfaces work in either.
        with contextlib.suppress(OSError):
            comtypes.CoInitialize()
            self._com = True
        try:
            self._switch_off(find(index))
        except Exception as e:
            log.debug("low-light compensation left alone: %s", str(e))

    def _switch_off(self, control) -> None:
        value, flags = c_long(), c_long()
        control.Get(LOW_LIGHT, byref(value), byref(flags))
        self._before = value.value
        if self._before == OFF:
            # The driver remembers. A KEYMOUSE that crashed is likelier than a person who found
            # this switch, so what comes back at the end is the driver's own default.
            limits = [c_long() for _ in range(5)]
            control.GetRange(LOW_LIGHT, *map(byref, limits))
            low, high, _, default, _ = (x.value for x in limits)
            self._before = default if high > low else ON  # some report nothing but zeros
        else:
            control.Set(LOW_LIGHT, OFF, MANUAL)
        self._control = control

    def restore(self) -> None:
        try:
            if self._control and self._before != OFF:
                self._control.Set(LOW_LIGHT, self._before, MANUAL)
        except Exception as e:  # unplugged, most likely
            log.debug("low-light compensation not restored: %s", str(e))
        self._control = None  # released before COM goes away
        if self._com:
            self._com = False
            comtypes.CoUninitialize()
