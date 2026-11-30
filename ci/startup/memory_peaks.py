"""A pytest plugin that measures each test's peak memory: the most the test's
process and every program it starts held at once, from the test's setup to
its teardown, read every POLL seconds and at the test's end by
wic_utils.parallel.resident (what they share counted once where the system
says how). Its process's memory before the test counts too, as a worker holds
it while the test runs.

Each process that runs tests writes one JSON line per test, {"test": id,
"peak": bytes}, into a file of its own in the folder WPT_TEST_PEAKS names,
which ci/tests.py reads. Without that setting, or where the system does not
say what a process holds, the plugin does nothing.
"""

import json
import os
import threading
from pathlib import Path

import pytest
from wic_utils.parallel import resident

POLL = 0.5  # seconds between two readings of the memory, on top of one at each test's end


class Peak:
    """The most this process and its programs held since the last reset,
    read on a thread of its own."""

    def __init__(self):
        self.lock = threading.Lock()
        self.now = self.most = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        pause = threading.Event()  # never set: waits POLL whatever a test does to time.sleep
        while True:
            self.measure()
            pause.wait(POLL)

    def measure(self):
        found = resident([os.getpid()])
        if found is not None:
            with self.lock:
                self.now = found[os.getpid()]
                self.most = max(self.most, self.now)

    def reset(self):
        with self.lock:
            self.most = self.now

    def read(self) -> int:
        self.measure()
        with self.lock:
            return self.most


PEAK = None  # started by pytest_configure: importing this file starts nothing
OUT = None


def pytest_configure(config):
    global PEAK, OUT
    folder = os.environ.get("WPT_TEST_PEAKS")
    if not folder or resident([os.getpid()]) is None:
        return
    if "PYTEST_XDIST_WORKER" not in os.environ and getattr(config.option, "numprocesses", None):
        return  # pytest-xdist's controller: its workers run the tests, and each measures its own
    Path(folder).mkdir(parents=True, exist_ok=True)
    OUT = open(Path(folder) / f"{os.getpid()}.jsonl", "a", encoding="utf-8", newline="\n")
    PEAK = Peak()


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    if PEAK is None:
        return (yield)
    PEAK.reset()
    try:
        return (yield)
    finally:
        OUT.write(json.dumps({"test": item.nodeid, "peak": PEAK.read()}) + "\n")
        OUT.flush()


def pytest_unconfigure(config):
    if OUT is not None:
        OUT.close()

