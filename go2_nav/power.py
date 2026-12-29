"""Keep long runs at full speed while the screen is off on Windows."""

import ctypes
import sys

PROCESS_POWER_THROTTLING = 4
EXECUTION_SPEED = 1


class _ThrottlingState(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]


def disable_power_throttling():
    """Opt this process out of background throttling. Returns True if it was applied.

    Windows runs background programs slowly when the screen is off. This affects only the
    current process, ends with it and does not change any system setting.
    """
    if sys.platform != "win32":
        return False
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong,
    ]
    state = _ThrottlingState(1, EXECUTION_SPEED, 0)
    return bool(
        kernel.SetProcessInformation(
            kernel.GetCurrentProcess(), PROCESS_POWER_THROTTLING,
            ctypes.byref(state), ctypes.sizeof(state),
        )
    )
