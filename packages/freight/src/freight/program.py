"""The program a request's code makes, started in the sandbox
(freight.sandbox) and talked to on its standard input and output in the
messages of freight.messages (docs/api/freight.md, "The exchange with the
code").

The answers go to the program from a thread of their own, so the freight
never waits on a full pipe while the program waits on it. A `log` message
goes to the job's log as it comes. A line that is no message, or a program
that ends before it said `done` or `failed`, raises ProgramFailed.

    Program(code_folder, entry, box, readable, log)
        send(message, content)   an answer, with its bytes
        next()                   the program's next message that is no log line, with its bytes
        close()                  stop the program, whatever it was doing
"""

import queue
import threading
from pathlib import Path

from wic_utils.lines import say

from . import messages, sandbox

_STOP = object()
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class ProgramFailed(Exception):
    """The program failed, or the freight cannot go on with it: the job fails with this reason."""


class Program:
    """One run of the code written in code_folder from its entry, in the sandbox box: it reads the folders readable,
    and its log lines go to log."""

    def __init__(self, code_folder: Path, entry: str, box, readable=(), log=say):
        self.log = log
        self.process = sandbox.start(box, sandbox.program_argv(code_folder, entry),
                                     [str(code_folder), *map(str, readable)], [])
        # unbounded: the program may send several questions before it reads the answers
        self._waiting = queue.Queue()
        self._sender = threading.Thread(target=self._send_all, name="to-program", daemon=True)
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
        """The program's next message that is no log line, with its bytes (each log line written as it comes).
        ProgramFailed for a line that is no message, or a program that ended."""
        while True:
            try:
                found = messages.read(self.process.stdout)
            except messages.BadMessage as error:
                self.close()
                raise ProgramFailed(f"the program wrote {error}") from None
            if found is None:
                code = self.process.wait()
                raise ProgramFailed(f"the program ended (exit code {code}) before it said done or failed")
            message, content = found
            if message["type"] == "log":
                level = message.get("level") if message.get("level") in LEVELS else "INFO"
                self.log(f"the program: {message.get('text', '')}", level)
                continue
            return message, content

    def close(self):
        """Stop the program, whatever it was doing."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self._waiting.put(_STOP)
        for stream in (self.process.stdout, self.process.stdin):
            try:
                stream.close()
            except (OSError, ValueError):
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
