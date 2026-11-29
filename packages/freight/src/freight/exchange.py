"""The exchange between the freight and a program it runs from the code of a
request: a child process started in the sandbox (freight.sandbox), which
it talks to through the program's standard input and output in the
messages of freight.messages (docs/api/preparation.md, docs/api/freight.md).

Program starts the code written in a folder from its entry, sends `start`
and reads the answer. Its messages go to the program from a thread of
their own, so the freight never waits on a full pipe while the program
waits on it. A `log` message goes to the job's log as it comes; a `failed`
message, a line that is no message, or a program that ends without its
last answer raise ProgramFailed.

Preparation is a part's preparation (`ready` the answer to start):

    weigh(items)        the weight of each (kind, content), in order
    take(item, content) send one item to prepare
    taken()             the next answer to a take; the files said before it wait in files
    end()               the result, once every file was said
    close()             stop the program, whatever it was doing
"""

import queue
import threading
from pathlib import Path

from wic_utils.lines import say

from . import messages, sandbox

_STOP = object()
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class ProgramFailed(Exception):
    """A program of the request could not do its part: the job fails with its reason."""


PreparationFailed = ProgramFailed  # a preparation's failure, as the queue and the job name it


class Program:
    """One run of code written in code_folder from its entry, in the sandbox: it reads the folders readable,
    writes the folders writable, and is called name in the job's log. carrying: the types of the program's
    messages that carry content."""

    def __init__(self, name: str, code_folder: Path, entry: str, box, readable=(), writable=(), log=say,
                 carrying=()):
        self.name, self.log, self.carrying = name, log, tuple(carrying)
        self.process = sandbox.start(box, sandbox.program_argv(code_folder, entry),
                                     [str(code_folder), *map(str, readable)], [str(one) for one in writable])
        # unbounded: a caller sends a batch before it reads the answers, which the program may write before it
        # reads the rest of the batch; the caller bounds what one batch holds
        self._waiting = queue.Queue()
        self._sender = threading.Thread(target=self._send_all, name=f"to-{name}", daemon=True)
        self._sender.start()

    def _send_all(self):
        stream = self.process.stdin
        try:
            while True:
                found = self._waiting.get()
                if found is _STOP:
                    break
                message, content = found
                messages.write(stream, message, content)
                if self._waiting.empty():
                    stream.flush()
            stream.close()
        except (OSError, ValueError):  # the program ended: the reader says why
            pass

    def send(self, message: dict, content: bytes | None = None):
        self._waiting.put((message, content))

    def next(self) -> tuple[dict, bytes | None]:
        """The next message of the program that is no log line, with its content (each log line written as it
        comes)."""
        while True:
            try:
                found = messages.read(self.process.stdout, self.carrying)
            except messages.BadMessage as error:
                self.close()
                raise ProgramFailed(f"{self.name} wrote {error}") from None
            if found is None:
                code = self.process.wait()
                raise ProgramFailed(f"{self.name} ended (exit code {code}) without saying it was done")
            message, content = found
            if message["type"] == "log":
                level = message.get("level") if message.get("level") in LEVELS else "INFO"
                self.log(f"{self.name}: {message.get('text', '')}", level)
                continue
            if message["type"] == "failed":
                self.close()
                raise ProgramFailed(f"{self.name}: {message.get('reason', 'no reason given')}")
            return message, content

    def finish(self):
        """No more messages to the program: wait for it to end."""
        self._waiting.put(_STOP)
        self.process.wait()

    def close(self):
        """Stop the program, whatever it was doing."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self._waiting.put(_STOP)
        try:
            self.process.stdout.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Preparation(Program):
    """One run of a part's preparation, from its code written in code_folder: started with its settings, its
    inputs ({name: local folder}), the folder out it writes into, the threads it may use and resume (the files a
    former run said, and the last item they hold) when it goes on. ready: its answer to start."""

    def __init__(self, name: str, code_folder: Path, entry: str, settings: dict, inputs: dict[str, str], out: Path,
                 threads: int, box, resume: dict | None = None, log=say):
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(name, code_folder, entry, box, readable=list(inputs.values()), writable=[out], log=log)
        self.files = []  # the file messages read and not yet handed out
        start = {"type": "start", "settings": settings, "inputs": inputs, "out": str(out), "threads": threads}
        if resume is not None:
            start["resume"] = resume
        self.send(start)
        ready, _ = self.next()
        if ready["type"] != "ready":
            self.close()
            raise ProgramFailed(f"{name} answered start with {ready['type']}, not ready")
        self.ready = ready

    def _answer(self, wanted: str) -> dict:
        """The next answer of that type, the file messages before it kept in files."""
        while True:
            message, _ = self.next()
            if message["type"] == "file":
                self.files.append(message)
                continue
            if message["type"] != wanted:
                self.close()
                raise ProgramFailed(f"{self.name} answered {message['type']} where {wanted} was due")
            return message

    def weigh(self, items: list[tuple[str, bytes]], first_ref: int) -> list[int]:
        """The weight of each (kind, content) of items, in order, asked with
        the refs first_ref, first_ref + 1, ...: the program answers them in
        any order."""
        for at, (kind, content) in enumerate(items):
            self.send({"type": "weigh", "ref": first_ref + at, "kind": kind}, content)
        found = {}
        while len(found) < len(items):
            message = self._answer("weight")
            found[message["ref"]] = message["weight"]
        return [found[first_ref + at] for at in range(len(items))]

    def take(self, item: dict, content: bytes):
        """Send one item to prepare: {ref, id, name, depot, piece, kind, pool}."""
        self.send({"type": "take", **item}, content)

    def taken(self) -> dict:
        """The next answer to a take: {ref, weight, at}."""
        return self._answer("taken")

    def end(self) -> dict:
        """Say there are no more items: the program's result, once its last file was said (in files)."""
        self.send({"type": "end"})
        done = self._answer("done")
        self.finish()
        return done.get("result") or {}
