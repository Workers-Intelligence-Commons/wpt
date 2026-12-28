"""The program a request's code makes, started in the sandbox
(freight.sandbox) and talked to on its standard input and output in the
messages of freight.messages (docs/api/freight.md, "The exchange with the
code").

The answers go to the program from a thread of their own, and its
messages come from another, so the freight never waits on a full pipe
while the program waits on it, and sees whether the program asked more
while it prepares an answer. That thread reads one message ahead at most.
A `log` message goes to the job's log as it comes. A line that is no
message, or a program that ends before it said `done` or `failed`, raises
ProgramFailed.

    Program(code_folder, entry, box, packages, log)
        send(message, content)   an answer, with its bytes
        next(seconds)            the program's next message that is no log line, with its bytes; None past seconds
        close()                  stop the program, whatever it was doing
"""

import queue
import threading
from pathlib import Path

from . import messages, sandbox
from .lines import say
from .remote import Spooled

_STOP = object()
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class ProgramFailed(Exception):
    """The program failed, or the freight cannot go on with it: the job fails with this reason."""


class Program:
    """One run of the code written in code_folder from its entry, in the sandbox box: it imports the packages
    installed in the folder packages (None: none), and its log lines go to log."""

    def __init__(self, code_folder: Path, entry: str, box, packages: Path | None = None, log=say):
        self.log = log
        self.process = sandbox.start(box, sandbox.program_argv(code_folder, entry, packages),
                                     [str(one) for one in (code_folder, packages) if one is not None], [])
        # unbounded: the program may send several questions before it reads the answers
        self._waiting = queue.Queue()
        self._sender = threading.Thread(target=self._send_all, name="to-program", daemon=True)
        self._sender.start()
        self._asked = queue.Queue(maxsize=1)  # the program's messages read ahead: (message, bytes), or an error
        self._reader = threading.Thread(target=self._read_all, name="from-program", daemon=True)
        self._reader.start()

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

    def send(self, message: dict, content: bytes | Spooled | None = None):
        self._waiting.put((message, content))

    def _read_all(self):
        while True:
            try:
                found = self._read()
            except ProgramFailed as error:
                self._asked.put(error)
                return
            self._asked.put(found)

    def _read(self) -> tuple[dict, bytes | None]:
        while True:
            try:
                found = messages.read(self.process.stdout)
            except messages.BadMessage as error:
                self.close()
                raise ProgramFailed(f"the program wrote {error}") from None
            except (OSError, ValueError):  # closed by close()
                raise ProgramFailed("the program was stopped") from None
            if found is None:
                code = self.process.wait()
                raise ProgramFailed(f"the program ended (exit code {code}) before it said done or failed")
            message, content = found
            if message["type"] == "log":
                level = message.get("level") if message.get("level") in LEVELS else "INFO"
                self.log(f"the program: {message.get('text', '')}", level)
                continue
            return message, content

    def next(self, seconds: float | None = None) -> tuple[dict, bytes | None] | None:
        """The program's next message that is no log line, with its bytes (each log line written as it comes); None
        when it sent none within seconds (None: wait until it does). ProgramFailed for a line that is no message,
        or a program that ended."""
        try:
            found = self._asked.get(timeout=seconds)
        except queue.Empty:
            return None
        if isinstance(found, ProgramFailed):
            self._asked.put(found)  # every later call fails alike
            raise found
        return found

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
