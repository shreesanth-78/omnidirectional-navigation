"""Keep long runs at full speed while the screen is off on Windows."""

import ctypes
import sys

PROCESS_POWER_THROTTLING = 4
EXECUTION_SPEED = 1


class _ThrottlingState(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]


def keep_awake():
    """Ask Windows not to sleep when idle while this process runs.

    The request ends with the process and does not change any setting. Closing the lid or
    running on battery can still pause the computer.
    """
    if sys.platform != "win32":
        return False
    continuous, system_required = 0x80000000, 0x00000001
    set_state = ctypes.WinDLL("kernel32").SetThreadExecutionState
    set_state.argtypes, set_state.restype = [ctypes.c_uint], ctypes.c_uint
    return bool(set_state(continuous | system_required))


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
