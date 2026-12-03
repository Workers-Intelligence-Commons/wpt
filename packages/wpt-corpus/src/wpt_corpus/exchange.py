"""The job's end of its exchange with the freight (docs/api/freight.md,
"The exchange with the code"): the program the freight runs reads the
freight's answers on its standard input and asks on its standard output,
each message one line of JSON in UTF-8 ended by a line feed, a message
that carries bytes naming their length in `bytes`, exactly that many bytes
following the line.

    Freight(stdin, stdout)            read the freight's start: settings, snapshot, inputs, threads
    freight.depot(call, **args)       the answer of one of depot.api's read calls on the snapshot
    freight.listing(kinds, after)     every entry of the snapshot's listing of those kinds, in the depot's order
    freight.content(text, revision, piece, span)   the content of a text, of one of its pieces, or a span of it
    freight.contents(asked)           the content of each [id, revision, piece] asked, in order
    freight.contents_later(asked)     the same asked now, read once called: the freight reads on meanwhile
    freight.content_later(text, ...)  content asked now, read once called
    freight.depot_later(call, **args) depot asked now, read once called
    freight.credits(texts)            the credits of each [id, revision], in order
    freight.input(name, path)         the bytes of a file of an input
    freight.write(path, data)         a file of the delivery, in pieces when it is large
    freight.begin(path), append, end  a file of the delivery written as it is made, piece after piece
    freight.put(name, value), get     the job's store: a JSON value or bytes under a name
    freight.log(text, level)          a line of the job's log
    run(job)                          the program: job(freight), then done with what it returns, or failed

The answers' shapes are the contract's: `listing` answers {entries,
after}, `after` the place to ask after, null once the listing ended;
`contents` answers the length of each content, the contents following in
order; `input` and `get` answer with the bytes they carry.
"""

import json
import sys
from collections import deque

PAGE = 65_536  # the most entries one listing call gives
ASKED = 4_096  # the most entries one contents or credits call names
PIECE = 64 << 20  # a file larger than this is written in pieces of this size (open, append, close)
OWED = 256  # the most answers owed once an append is sent: past it, the first are read


class Broken(Exception):
    """The freight answered with something other than what the contract says."""


class Later:
    """An answer the freight owes, of the type wanted (None: any): result() reads the answers owed before it, then
    its own."""

    def __init__(self, freight: "Freight", wanted: str | None):
        self.freight, self.wanted, self.found = freight, wanted, None

    def result(self) -> tuple[dict, bytes | None]:
        while self.found is None:
            self.freight._take()
        return self.found


class Freight:
    """The exchange with the freight, on the byte streams given; its start read."""

    def __init__(self, stdin, stdout):
        self.stdin, self.stdout = stdin, stdout
        self._due = deque()  # the answers the freight owes, in the order asked (Later)
        start, _ = self._read("start")
        self.settings = start.get("settings") or {}
        self.snapshot = start["snapshot"]
        self.summary = self.snapshot.get("summary") or {}
        self.inputs = start.get("inputs") or {}
        self.threads = start.get("threads") or 1

    def _send(self, message: dict, data: bytes | None = None):
        if data is not None:
            message = {**message, "bytes": len(data)}
        self.stdout.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
        if data is not None:
            self.stdout.write(data)
        self.stdout.flush()

    def _read(self, wanted: str | None) -> tuple[dict, bytes | None]:
        """The next answer, with the bytes it carries; Broken when it is not of the type wanted (None: any)."""
        line = self.stdin.readline()
        if not line:
            raise Broken(f"the freight closed the exchange where {wanted or 'an answer'} was due")
        try:
            message = json.loads(line)
        except ValueError:
            raise Broken(f"a line that is no message: {line[:200]!r}") from None
        if not isinstance(message, dict) or (wanted is not None and message.get("type") != wanted):
            raise Broken(f"the freight answered {line[:200]!r} where {wanted} was due")
        size = message.get("bytes")
        if size is None:
            return message, None
        data = self.stdin.read(size)
        if len(data) != size:
            raise Broken(f"the freight's {message.get('type')} names {size} bytes and the stream ended after "
                         f"{len(data)}")
        return message, data

    def _ask(self, message: dict, wanted: str | None, data: bytes | None = None) -> tuple[dict, bytes | None]:
        return self._ask_later(message, wanted, data).result()

    def _ask_later(self, message: dict, wanted: str | None, data: bytes | None = None) -> "Later":
        """Send a question now: its answer, read once asked for, after the answers due before it."""
        self._send(message, data)
        later = Later(self, wanted)
        self._due.append(later)
        return later

    def _take(self):
        """Read the answer the freight owes first."""
        first = self._due.popleft()
        first.found = self._read(first.wanted)

    def depot(self, call: str, **args):
        """The answer of the read call of depot.api named call, its arguments those of depot.api but the depot and
        the snapshot."""
        return self.depot_later(call, **args)()

    def depot_later(self, call: str, **args):
        """depot(call, **args), asked now and read once called, as contents_later."""
        later = self._ask_later({"type": "depot", "call": call, "args": args}, "depot")
        return lambda: later.result()[0]["answer"]

    def listing(self, kinds=None, after=None):
        """Every entry of the snapshot's listing whose kind is one of kinds (None: every kind), in the depot's
        order, as depot.api.listing gives it, from the place after on (the start without one)."""
        while True:
            page = self.depot("listing", after=after, limit=PAGE)
            entries = page["entries"]
            for entry in entries:
                if kinds is None or entry["kind"] in kinds:
                    yield entry
            if not entries or page.get("after") is None:
                return
            after = page["after"]

    def content(self, text: str, revision: int, piece: int | None = None, span: list | None = None) -> bytes:
        """The content of the text at that revision: whole, its piece piece, or its characters span [start, end]."""
        return self.content_later(text, revision, piece, span)()

    def content_later(self, text: str, revision: int, piece: int | None = None, span: list | None = None):
        """content(text, revision, piece, span), asked now and read once called, as contents_later."""
        args = {"text": text, "revision": revision, "piece": piece, "span": span}
        later = self._ask_later({"type": "depot", "call": "content", "args": args}, "depot")
        return lambda: later.result()[1] or b""

    def contents(self, asked: list) -> list[bytes]:
        """The content of each [id, revision, piece] asked (piece None for a whole text), in order."""
        return self.contents_later(asked)()

    def contents_later(self, asked: list):
        """contents(asked), asked now and read once called: the freight reads it while the job goes on, and reads
        on side by side the contents asked later before this one is called (docs/api/freight.md, "Reading the
        snapshot"). Each answer the freight owes is read in the order asked, so an answer asked earlier is held in
        memory until it is called."""
        owed = [self._ask_later({"type": "depot", "call": "contents",
                                 "args": {"asked": [list(one) for one in asked[start:start + ASKED]]}}, "depot")
                for start in range(0, len(asked), ASKED)]

        def found() -> list[bytes]:
            contents = []
            for one in owed:
                message, data = one.result()
                at = 0
                for size in message["answer"]:
                    contents.append(data[at:at + size])
                    at += size
            return contents
        return found

    def credits(self, texts: list) -> list[dict]:
        """The credits of each [id, revision], in order, as depot.api.credits gives them."""
        found = []
        for start in range(0, len(texts), ASKED):
            found += self.depot("credits", texts=[list(one) for one in texts[start:start + ASKED]])
        return found

    def input(self, name: str, path: str) -> bytes:
        """The bytes of the file path of the input name."""
        return self._ask({"type": "input", "name": name, "path": path}, None)[1] or b""

    def write(self, path: str, data: bytes) -> str:
        """Write the file path of the delivery: its sha256. A file larger than PIECE goes in pieces."""
        if len(data) <= PIECE:
            return self._ask({"type": "write", "path": path}, "written", data)[0]["sha256"]
        self.begin(path)
        self.append(path, data)
        return self.end(path)

    def begin(self, path: str):
        """Open the file path of the delivery, empty, for append."""
        self._ask({"type": "open", "path": path}, "opened")

    def append(self, path: str, data: bytes):
        """Add data at the end of the open file path, in pieces of PIECE bytes at most. Its answers are read with the
        next answer the job waits for, so the job never waits on an append, nor makes the freight wait on it before
        reading the contents asked after it."""
        for start in range(0, len(data), PIECE):
            self._ask_later({"type": "append", "path": path}, "appended", data[start:start + PIECE])
        while len(self._due) > OWED:
            self._take()

    def end(self, path: str) -> str:
        """Close the open file path, which becomes part of the delivery: its sha256."""
        return self._ask({"type": "close", "path": path}, "written")[0]["sha256"]

    def put(self, name: str, value=None, data: bytes | None = None):
        """Keep in the store a JSON value, or bytes, under name."""
        self._ask({"type": "put", "name": name, **({} if data is not None else {"value": value})}, None, data)

    def get(self, name: str):
        """What the store keeps under name: a JSON value, bytes, or None."""
        message, data = self._ask({"type": "get", "name": name}, None)
        return data if data is not None else message.get("value")

    def log(self, text: str, level: str = "INFO"):
        self._send({"type": "log", "level": level, "text": text})

    def done(self, result: dict):
        self._send({"type": "done", "result": result})

    def failed(self, reason: str):
        self._send({"type": "failed", "reason": reason})


def run(job, stdin=None, stdout=None) -> int:
    """The program of a job: open the exchange, call job(freight), and say done with what it returns, or failed
    with the reason of the error it raised. The exit code."""
    freight = Freight(stdin or sys.stdin.buffer, stdout or sys.stdout.buffer)
    try:
        result = job(freight)
    except Exception as error:  # noqa: BLE001 every failure is told to the freight
        freight.failed(f"{type(error).__name__}: {error}")
        return 1
    freight.done(result or {})
    return 0
