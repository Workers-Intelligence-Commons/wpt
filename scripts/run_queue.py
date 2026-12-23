"""Run the commands of a file one after another, and never stay behind one that hangs.

Usage, from the repository folder:
    scripts/detach.sh uv run scripts/run_queue.py FILE [--silence MINUTES] [--deadline SECONDS]

FILE holds one command per line, written as in a shell, without pipes or redirections: the line is cut into
its arguments and run as it is, from the repository folder. An empty line and a line that starts with # are
skipped. Each command's output goes to a log of its own under runs/logs/, named as scripts/detach.sh names
its own.

The queue guards on silence only, never on a result. A run that prints nothing for --silence minutes
(SILENCE by default) is asked to stop the way that lets it save, the stop signal a run finishes its update
on. A run that has not ended --deadline seconds later (DEADLINE by default) is killed. The stop and the
kill go to every process the command started, since a run is often a launcher and the program it started,
and a signal that only one of them obeys leaves the other holding the machine. Whatever happened, the queue
goes on to the next command. A training has been seen not to end on the stop, waiting on a lock with the GPU
idle, and not to obey a second stop signal either (cause unknown): the kill is what frees the machine then.

Commands are added at the end of FILE while the queue runs: it reads FILE again before each command, and
ends when none is left. The lines above the last command started are not to be changed: the queue refuses
to go on when they no longer match its record.

FILE.record keeps one JSON line per command, in order: its number, its text, its log, when it started and
ended, its exit code and how it ended, one of

    done                the command ended with exit code 0
    failed              it ended by itself with another exit code
    stopped             it went silent and ended within the deadline after the stop
    killed              it went silent, ignored the stop, and was killed
    interrupted         the queue itself was asked to stop, and stopped the command with it

Each of these also goes out as a line. A queue started again on the same FILE skips the commands its record
holds and runs an interrupted one again, so a queue of runs given --resume goes on where it stopped. A stop
signal to the queue stops the command it runs, in the same two steps, and ends the queue with exit code
130; otherwise the queue ends with 0, whatever its commands did, since the record says that.

What differs by system. On Linux and macOS a command runs in a process group of its own: the stop is
SIGTERM to the group, the kill SIGKILL to the group, and a command counts as ended only once its group is
empty. On Windows the stop is Ctrl+Break to the command's process group and the kill is `taskkill /T /F`,
which reaches the processes still tied to the command's first process: one whose parent already ended is
not found. A process that leaves its group, on any system, is out of reach.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from wic_utils.lines import INFO, WARNING, say

ROOT = Path(__file__).resolve().parent.parent
SILENCE = 20  # minutes without a new byte in the log before a run is asked to stop; more than a healthy run stays silent
DEADLINE = 600  # seconds a run gets to end after the stop, the manager's own default (WPT_STOP_DEADLINE)
POLL = 1.0  # seconds between two looks at a running command
REAPED = 10  # seconds a killed group gets to disappear before the queue goes on anyway
DONE, FAILED, STOPPED, KILLED, INTERRUPTED = "done", "failed", "stopped", "killed", "interrupted"
WINDOWS = os.name == "nt"


def commands(file: Path) -> list[str]:
    """The commands of the file, in order: its lines but the empty ones and those that start with #."""
    lines = (line.strip() for line in file.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def recorded(record: Path) -> list[dict]:
    """The record's entries, in order; none when the queue never ran on this file."""
    if not record.exists():
        return []
    return [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line]


def new_log(logs: Path) -> Path:
    """A log no other run has, named after this second, with -1, -2... when the second is taken."""
    logs.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    number = 0
    while True:
        path = logs / (f"{stamp}.log" if not number else f"{stamp}-{number}.log")
        try:
            path.open("x").close()
            return path
        except FileExistsError:
            number += 1


def start(command: str, log: Path, root: Path) -> subprocess.Popen:
    """The command running from root in a process group of its own, its output in log."""
    group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"process_group": 0}
    environ = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}  # as scripts/detach.sh
    with log.open("ab") as output:
        return subprocess.Popen(shlex.split(command, posix=not WINDOWS), cwd=root, stdout=output,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environ, **group)


def stop(process: subprocess.Popen):
    """Ask every process of the command to stop the way that lets a run save."""
    try:
        if WINDOWS:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, OSError):  # already gone
        pass


def kill(process: subprocess.Popen):
    """End every process of the command at once."""
    try:
        if WINDOWS:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass


def ended(process: subprocess.Popen) -> bool:
    """Whether the command's first process ended and, where the system can tell, every process of its group."""
    if process.poll() is None:
        return False
    if WINDOWS:
        return True
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # a process of the group changed its user: still there
        return False
    return False


def watch(process: subprocess.Popen, log: Path, silence: float, deadline: float, poll: float, asked, clock) -> str:
    """Wait for the command and return how it ended (the module's docstring). silence and deadline in seconds;
    asked(): whether the queue itself was asked to stop; clock(): seconds that only go forward."""
    size, heard = -1, clock()
    while process.poll() is None:
        now, found = clock(), log.stat().st_size
        if found != size:
            size, heard = found, now
        interrupted = asked()
        if interrupted or now - heard >= silence:
            stop(process)
            limit = clock() + deadline
            while not ended(process) and clock() < limit:
                time.sleep(poll)
            obeyed = ended(process)
            if not obeyed:
                kill(process)
                limit = time.monotonic() + REAPED
                while not ended(process) and time.monotonic() < limit:
                    time.sleep(poll)
                process.wait()
            return INTERRUPTED if interrupted else STOPPED if obeyed else KILLED
        time.sleep(poll)
    return DONE if process.returncode == 0 else FAILED


def run(file, silence=SILENCE * 60, deadline=DEADLINE, poll=POLL, root=ROOT, logs=None, asked=lambda: False,
        clock=time.monotonic) -> int:
    """Run the file's commands as the module's docstring says: 0 once none is left, 130 when asked() stopped
    the queue. silence and deadline in seconds; logs: the folder of the logs, root/runs/logs by default."""
    file = Path(file)
    record = file.with_name(file.name + ".record")
    logs = Path(logs) if logs is not None else Path(root) / "runs" / "logs"
    while not asked():
        listed = commands(file)
        before = [one for one in recorded(record) if one["ended_as"] != INTERRUPTED]
        if [one["command"] for one in before] != listed[:len(before)]:
            raise SystemExit(f"{file}: the lines above its last command started no longer match {record.name}; "
                             "add commands at the end only")
        if len(listed) == len(before):
            say(f"queue: no command left in {file}")
            return 0
        number, command = len(before) + 1, listed[len(before)]
        log = new_log(logs)
        started = datetime.now(UTC)
        say(f"queue: command {number} starts: {command} (log {log})")
        try:
            process = start(command, log, Path(root))
        except (OSError, ValueError) as error:  # no such program, or a line the shell rules cannot cut
            log.write_text(f"{error}\n", encoding="utf-8", newline="\n")
            ended_as, code = FAILED, None
        else:
            ended_as = watch(process, log, silence, deadline, poll, asked, clock)
            code = process.returncode
        entry = {"number": number, "command": command, "log": str(log), "started": f"{started:%Y-%m-%dT%H:%M:%SZ}",
                 "ended": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}", "exit_code": code, "ended_as": ended_as}
        with record.open("a", encoding="utf-8", newline="\n") as lines:
            lines.write(json.dumps(entry) + "\n")
        minutes = (datetime.now(UTC) - started).total_seconds() / 60
        said = {DONE: "done", FAILED: f"failed with exit code {code}" if code is not None else "could not start",
                STOPPED: "went silent and stopped when asked", KILLED: "went silent, ignored the stop and was killed",
                INTERRUPTED: "stopped with the queue"}[ended_as]
        say(f"queue: command {number} {said} after {minutes:.1f} min: {command} (log {log})",
            level=INFO if ended_as == DONE else WARNING)
    say("queue: asked to stop, no other command starts", level=WARNING)
    return 130


class Asked:
    """Whether a stop signal reached the queue: the first one is kept, and a second one acts as usual."""

    def __init__(self):
        self.asked = False
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) is not signal.SIG_IGN:
                signal.signal(getattr(signal, name), self._handle)

    def _handle(self, number, frame):
        self.asked = True
        signal.signal(number, signal.SIG_DFL)

    def __call__(self) -> bool:
        return self.asked


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("file", type=Path, help="the file of commands, one per line")
    parser.add_argument("--silence", type=float, default=SILENCE,
                        help=f"minutes without output before a run is asked to stop (default {SILENCE})")
    parser.add_argument("--deadline", type=float, default=DEADLINE,
                        help=f"seconds a run gets to end after the stop before it is killed (default {DEADLINE})")
    args = parser.parse_args()
    raise SystemExit(run(args.file, silence=args.silence * 60, deadline=args.deadline, asked=Asked()))


if __name__ == "__main__":
    main()
