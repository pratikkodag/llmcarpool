"""Memory and CPU use of this process, with no third-party dependency."""

from __future__ import annotations

import os
import sys
import time


def rss_bytes() -> int | None:
    """Physical memory this process holds right now, or None if it cannot be read."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return int(counters.WorkingSetSize)
            return None
        if sys.platform.startswith("linux"):
            with open("/proc/self/statm", encoding="ascii") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes and only the peak; better than nothing.
        return int(peak) if sys.platform == "darwin" else int(peak) * 1024
    except Exception:
        return None


class CpuMeter:
    """Share of the machine's CPU this process used since the last reading, 0 to 100."""

    def __init__(self) -> None:
        self.cores = os.cpu_count() or 1
        self._wall = time.perf_counter()
        self._cpu = time.process_time()

    def read(self) -> float | None:
        wall, cpu = time.perf_counter(), time.process_time()
        elapsed = wall - self._wall
        if elapsed < 0.2:
            return None  # too short an interval to mean anything
        used = (cpu - self._cpu) / elapsed / self.cores * 100
        self._wall, self._cpu = wall, cpu
        return round(max(0.0, min(100.0, used)), 1)
