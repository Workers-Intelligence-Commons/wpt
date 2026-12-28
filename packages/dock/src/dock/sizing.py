"""How many transfers to and from a bucket may run at once: as many as the free
memory takes, measured before each new one.

A new transfer starts only while, once it is counted, the available memory
stays at or above a quarter of the memory, and the running transfers with the
new one take at most 75% of the memory the work has (what is available, plus
what they take). One transfer's memory is measured live, never given: how much
this process grew since no transfer ran, shared out between those running.
Until a first measure exists, transfers start one at a time. One started too
recently to show in the measures (SETTLE) counts as taking one transfer's
memory already. Running transfers are never stopped, so the work shrinks when
something else takes the memory and grows back when it leaves."""

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

SHARE = 0.75  # the share of the memory transfers may take; the rest stays free
SAMPLE = 0.1  # seconds: the shortest time between two measures of this process
POLL = 1.0  # seconds: how often a waiting transfer measures again
SETTLE = 2.0  # seconds: how long a started transfer counts as not yet showing in the measures


def memory():
    """(available, total) bytes of memory, or None when this machine does not
    say."""
    try:
        if sys.platform == "linux":
            fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
            return int(fields["MemAvailable"].split()[0]) * 1024, int(fields["MemTotal"].split()[0]) * 1024
        if sys.platform == "darwin":
            lines = _output("/usr/bin/vm_stat").splitlines()
            page = int(lines[0].split("page size of")[1].split()[0])
            pages = {name.strip(): int(count.strip(" .")) for name, count in (line.split(":", 1) for line in lines[1:])
                     if count.strip(" .").isdigit()}
            return (page * sum(pages[name] for name in ("Pages free", "Pages inactive", "Pages speculative")),
                    int(_output("/usr/sbin/sysctl", "-n", "hw.memsize")))
        if sys.platform == "win32":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            *((name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys",
                              "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                              "ullAvailExtendedVirtual"))]
            status = MemoryStatus(dwLength=ctypes.sizeof(MemoryStatus))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullAvailPhys, status.ullTotalPhys
    except (OSError, ValueError, IndexError, KeyError, subprocess.CalledProcessError):
        pass
    return None


def held() -> int | None:
    """The bytes of memory this process holds, or None when this machine does
    not say."""
    try:
        if sys.platform == "linux":
            return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        if sys.platform == "darwin":
            return int(_output("/bin/ps", "-o", "rss=", "-p", str(os.getpid()))) * 1024
        if sys.platform == "win32":
            class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                            *((name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
                              "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                              "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"))]
            kernel, counters = ctypes.windll.kernel32, Counters(cb=ctypes.sizeof(Counters))
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            if kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(counters),
                                              counters.cb):
                return counters.WorkingSetSize
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
        pass
    return None


def _output(*command) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


class Sizing:
    """The rule for the transfers one process runs in one direction, at most
    limit at once."""

    def __init__(self, limit):
        self.limit = limit
        self.item_memory = None  # what one running transfer was last measured taking
        self._idle = None  # the bytes this process held when no transfer ran last
        self._measured = None  # the monotonic time of the last measure

    def may_start(self, running, unseen=0) -> bool:
        """Whether one more transfer may start while running run, unseen of
        them started too recently to show in the measures. Always the first."""
        if unseen == 0 and (self._measured is None or time.monotonic() - self._measured >= SAMPLE):
            self._measured = time.monotonic()
            self._measure(running)
        if running == 0:
            return True
        if running >= self.limit or self.item_memory is None:
            return False
        found = memory()
        if found is None:
            return True
        available, total = found
        return (available - (1 + unseen) * self.item_memory >= total * (1 - SHARE)
                and self.item_memory * (running + 1) <= SHARE * (available + self.item_memory * (running - unseen)))

    def _measure(self, running):
        now = held()
        if now is None:
            return
        if self._idle is not None:
            self.item_memory = max(0, now - self._idle) / max(running, 1)
        if running == 0 or self._idle is None:
            self._idle = now
