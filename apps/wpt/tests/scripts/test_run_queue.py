"""scripts/run_queue.py: the queue runs its file's commands in order, goes on after each whatever happened to
it, stops a command that went silent and kills one that ignores the stop, with every process it started, and
records how each ended. The commands here train nothing: each is a few lines of Python.

Silence is not waited for. A silent command says it is ready by a file, written after its last output, and
the clock the queue reads jumps far ahead at its second reading after that file is there: the first reading
may be the one at which the queue sees that last output.
"""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
POLL = 0.02  # seconds between two looks of the queue at its command, and of a test at what it waits for
LIMIT = 60  # seconds a test waits for something that takes a moment

# ends well, after a line of output
OK = "print('fine')\n"
# ends with exit code 3
FAILS = "import sys\nprint('broken')\nsys.exit(3)\n"
# adds a command at the end of the queue's file: python added.py FILE COMMAND
ADDS = "import sys\nwith open(sys.argv[1], 'a', encoding='utf-8') as file:\n    file.write(sys.argv[2] + '\\n')\n"
# says it is ready, then prints nothing more; the stop signal ends it, as it ends any program that sets nothing
SILENT = """
import pathlib, sys, time
print('ready', flush=True)
(pathlib.Path(sys.argv[1]) / 'ready').touch()
while True:
    time.sleep(1)
"""
# ignores the stop signal, starts a child that ignores it too and holds a lock, then goes silent
DEAF = """
import pathlib, signal, subprocess, sys, time
for name in ('SIGTERM', 'SIGBREAK'):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), signal.SIG_IGN)
role, folder = sys.argv[1], pathlib.Path(sys.argv[2])
if role == 'parent':
    subprocess.Popen([sys.executable, __file__, 'child', str(folder)])
    while not (folder / 'child-ready').exists():
        time.sleep(0.01)
    print('ready', flush=True)
    (folder / 'ready').touch()
else:
    try:
        import fcntl
        held = open(folder / 'lock', 'w')
        fcntl.flock(held, fcntl.LOCK_EX)
    except ImportError:  # Windows: the test does not look for the child there
        pass
    (folder / 'child-ready').touch()
while True:
    time.sleep(1)
"""


@pytest.fixture(scope="module")
def queue():
    """The script as a module: it is no package, and its folder is not on the path."""
    spec = importlib.util.spec_from_file_location("run_queue", ROOT / "scripts" / "run_queue.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def place(tmp_path):
    """Where one test's queue lives: programs(name, source) writes a program and gives the command that runs
    it, with its arguments after; run(queue, lines, **options) writes the file of commands and runs the queue
    on it with a clock that jumps after `ready` is there (the module's docstring); record() reads how the commands ended."""
    file = tmp_path / "commands.txt"

    class Place:
        folder, commands = tmp_path, file

        @staticmethod
        def program(name, source, *arguments):
            path = tmp_path / name
            path.write_text(source, encoding="utf-8", newline="\n")
            return " ".join([sys.executable, str(path), *map(str, arguments)])

        @staticmethod
        def run(queue, lines=None, **options):
            if lines is not None:
                file.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
            ready, readings = tmp_path / "ready", []

            def clock():
                if ready.exists():
                    readings.append(1)
                return time.monotonic() + (10_000 if len(readings) > 1 else 0)

            options.setdefault("clock", clock)
            return queue.run(file, silence=600, poll=POLL, root=tmp_path, logs=tmp_path / "logs",
                             **{"deadline": 600, **options})

        @staticmethod
        def record():
            return [json.loads(line) for line in (tmp_path / "commands.txt.record").read_text("utf-8").splitlines()]

    return Place


def test_the_queue_goes_on_after_a_command_that_fails(queue, place):
    ok, fails = place.program("ok.py", OK), place.program("fails.py", FAILS)
    assert place.run(queue, ["# a comment", ok, "", fails, ok]) == 0
    found = place.record()
    assert [(one["number"], one["ended_as"], one["exit_code"]) for one in found] == [
        (1, "done", 0), (2, "failed", 3), (3, "done", 0)]
    assert [one["command"] for one in found] == [ok, fails, ok]
    logs = [Path(one["log"]).read_text(encoding="utf-8") for one in found]
    assert logs == ["fine\n", "broken\n", "fine\n"] and len({one["log"] for one in found}) == 3


def test_a_command_that_cannot_start_is_recorded_and_the_queue_goes_on(queue, place):
    assert place.run(queue, ["no-such-program-of-the-queue-test", place.program("ok.py", OK)]) == 0
    assert [(one["ended_as"], one["exit_code"]) for one in place.record()] == [("failed", None), ("done", 0)]


def test_a_silent_command_is_stopped_and_the_queue_goes_on(queue, place):
    silent = place.program("silent.py", SILENT, place.folder)
    assert place.run(queue, [silent, place.program("ok.py", OK)]) == 0
    found = place.record()
    assert [one["ended_as"] for one in found] == ["stopped", "done"]
    assert found[0]["exit_code"] != 0 and Path(found[0]["log"]).read_text(encoding="utf-8") == "ready\n"


def test_a_command_that_ignores_the_stop_is_killed_with_the_program_it_started(queue, place):
    deaf = place.program("deaf.py", DEAF, "parent", place.folder)
    assert place.run(queue, [deaf, place.program("ok.py", OK)], deadline=0.5) == 0
    assert [one["ended_as"] for one in place.record()] == ["killed", "done"]
    if os.name != "nt":  # the child held this lock for as long as it lived
        import fcntl
        with open(place.folder / "lock", "w") as lock:
            limit = time.monotonic() + LIMIT
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    assert time.monotonic() < limit, "the child the command started outlived the kill"
                    time.sleep(POLL)


def test_a_command_added_while_the_queue_runs_is_run(queue, place):
    ok = place.program("ok.py", OK)
    adds = place.program("adds.py", ADDS, place.commands, f"'{ok}'")
    assert place.run(queue, [adds]) == 0
    assert [(one["command"], one["ended_as"]) for one in place.record()] == [(adds, "done"), (ok, "done")]


def test_a_queue_started_again_skips_what_it_ran_and_runs_an_interrupted_command_again(queue, place):
    ok, silent = place.program("ok.py", OK), place.program("silent.py", SILENT, place.folder)
    ready = place.folder / "ready"
    # asked to stop once the second command is running: that command is stopped with the queue, the third never starts
    assert place.run(queue, [ok, silent, ok], asked=ready.exists, clock=time.monotonic) == 130
    assert [one["ended_as"] for one in place.record()] == ["done", "interrupted"]
    ready.unlink()
    assert place.run(queue) == 0
    assert [(one["number"], one["ended_as"]) for one in place.record()] == [
        (1, "done"), (2, "interrupted"), (2, "stopped"), (3, "done")]
    assert place.run(queue) == 0 and len(place.record()) == 4  # nothing left: nothing runs


def test_a_file_changed_above_the_commands_already_run_is_refused(queue, place):
    ok = place.program("ok.py", OK)
    assert place.run(queue, [ok]) == 0
    with pytest.raises(SystemExit, match="add commands at the end only"):
        place.run(queue, [place.program("fails.py", FAILS), ok])
