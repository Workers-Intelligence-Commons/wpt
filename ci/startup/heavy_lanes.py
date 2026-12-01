"""A pytest plugin that runs the heavy tests in lanes, one test at a time in
each, so that no more of them run at once than ci/tests.py sized the
processes for.

The file WPT_TEST_LANES names holds {test id: lane}, which ci/tests.py
writes. Under `--dist loadgroup`, the scheduler of pytest-xdist sends every
test of one scope to one process, in order, and this plugin makes each lane
one scope: a lane is one process's queue. The other tests keep the scope
pytest-xdist gives them. The test ids stay as they are, so pytest-testmon and
memory_peaks.py see the same ids as in a run without lanes. pytest-xdist
sends the largest scopes first, so the lanes start at once, each in a process
of its own. The plugin extends LoadGroupScheduling._split_scope, an internal
of pytest-xdist, whose version the root pyproject.toml pins. Without that
setting, or under another --dist, it does nothing.
"""

import json
import os
from pathlib import Path

import pytest


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    named = os.environ.get("WPT_TEST_LANES")
    if not named or config.getvalue("dist") != "loadgroup":
        return None
    from xdist.scheduler import LoadGroupScheduling

    lanes = json.loads(Path(named).read_text(encoding="utf-8"))

    class InLanes(LoadGroupScheduling):
        def _split_scope(self, nodeid):
            return lanes.get(nodeid) or super()._split_scope(nodeid)

    return InLanes(config, log)
