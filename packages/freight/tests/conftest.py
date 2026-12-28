"""The fixtures of the freight's tests: a freight between its two stand-ins
(running.py, stand_ins.py), its depot holding one snapshot. The tests run in
the sandbox the machine offers: bwrap where it confines a program, else
none."""

# Known fault: three of these tests failed on Windows while they passed on Linux, and which ones was not recorded.
# A fix starts by running them there
import pytest

from freight import sandbox as sandboxes
from running import Freight


@pytest.fixture(scope="session")
def bwrap_confines() -> bool:
    """Whether bwrap runs and confines a program on this machine."""
    try:
        sandboxes.check(sandboxes.chosen(sandboxes.BWRAP))
        return True
    except sandboxes.SandboxUnavailable:
        return False


@pytest.fixture
def stopped(tmp_path, bwrap_confines):
    """A freight not started yet, its depot holding one snapshot of 6 plain texts (texts, their ids)."""
    freight = Freight(tmp_path, sandboxes.BWRAP if bwrap_confines else sandboxes.NONE)
    freight.bwrap = bwrap_confines
    freight.texts = freight.depot.add(*(f"story {n}: the fox ran. " * (2 + n) for n in range(6)))
    freight.snapshot = freight.depot.snapshot()
    yield freight
    freight.close()
    assert freight.depot.faults + freight.dock.faults == []


@pytest.fixture
def freight(stopped):
    """The same, started."""
    return stopped.start()
