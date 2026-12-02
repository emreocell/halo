"""Windows Job Object limits for the sandbox subprocess.

Windows has no `resource` module, so memory, CPU time and process-count limits are
applied from the parent through a Job Object. Terminating or closing the job kills
every process in it, which also reaps anything a candidate managed to spawn.
"""

import ctypes
import sys
from ctypes import wintypes

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
LIMIT_PROCESS_TIME = 0x00000002
LIMIT_ACTIVE_PROCESS = 0x00000008
LIMIT_PROCESS_MEMORY = 0x00000100
LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001
HUNDRED_NS_PER_SECOND = 10_000_000
KILLED_EXIT_CODE = 137


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
        ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class IoCounters(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimits),
        ("IoInfo", IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class JobObjectError(OSError):
    """Raised when the job cannot be created or the process cannot join it."""


def _load_kernel32():
    """Declare every signature used; without argtypes 64-bit handles are truncated to 32 bits."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


class JobObject:
    """A Job Object with a per-process memory cap, a CPU-time cap and a cap on live processes."""

    def __init__(self, memory_bytes: int, cpu_seconds: float, max_processes: int = 1):
        if sys.platform != "win32":
            raise JobObjectError("Job Objects exist only on Windows")
        self._kernel32 = _load_kernel32()
        self._handle = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise JobObjectError(f"CreateJobObjectW failed: {ctypes.get_last_error()}")
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = (
            LIMIT_PROCESS_TIME
            | LIMIT_ACTIVE_PROCESS
            | LIMIT_PROCESS_MEMORY
            | LIMIT_DIE_ON_UNHANDLED_EXCEPTION
            | LIMIT_KILL_ON_JOB_CLOSE
        )
        limits.BasicLimitInformation.PerProcessUserTimeLimit = int(cpu_seconds * HUNDRED_NS_PER_SECOND)
        limits.BasicLimitInformation.ActiveProcessLimit = max_processes
        limits.ProcessMemoryLimit = memory_bytes
        configured = self._kernel32.SetInformationJobObject(
            self._handle,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        )
        if not configured:
            error = ctypes.get_last_error()
            self.close()
            raise JobObjectError(f"SetInformationJobObject failed: {error}")

    def assign(self, pid: int) -> None:
        process = self._kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
        if not process:
            raise JobObjectError(f"OpenProcess failed: {ctypes.get_last_error()}")
        try:
            if not self._kernel32.AssignProcessToJobObject(self._handle, process):
                raise JobObjectError(f"AssignProcessToJobObject failed: {ctypes.get_last_error()}")
        finally:
            self._kernel32.CloseHandle(process)

    def terminate(self) -> None:
        """Kill every process in the job now; a no-op on a closed job."""
        if self._handle:
            self._kernel32.TerminateJobObject(self._handle, KILLED_EXIT_CODE)

    def close(self) -> None:
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None
