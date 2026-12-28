"""One job: a request's code run on its snapshot, to a delivery on the dock
(docs/api/freight.md).

A job checks the request's snapshot against the depot and its inputs on
the dock (a snapshot named by its name alone, or not at all for the
depot's latest, is resolved first: resolve), writes the code and installs
its packages into its work folder (freight.packages), starts it in the
sandbox (freight.program, freight.sandbox), sends `start`, and answers each
message the program sends, in order:

- `depot`: a read of the snapshot (freight.snapshot), its revisions marked
  in the read log;
- `input`: bytes of a file of an input, fetched from the dock once into the
  work folder; the first read of an input joins its whole read log to the
  delivery's;
- `write`, or `open`, `append` and `close`: a file of the delivery, put on
  the dock under files/ once it is whole;
- `put` and `get`: the job's store, a file of the work folder;
- `done`: the read log, the code and the note put on the dock, the note
  last, once every file under files/ the note does not name is deleted;
  `failed`: the job fails with the code's reason.

With several readers (freight.readers), the exchange takes up the
program's messages as they come, TAKEN for each reader at most, and hands
each content read among them (freight.snapshot.AHEAD) to the readers at
once, checked. Every message is answered, a read's revisions marked and
its message counted, once every message before it was: so the answers,
the read log and the journal are those of one message at a time. With one
reader, it takes up one message at a time.

Every message and its answer are counted in the journal of the work folder,
as two SHA-256 each. A job started again (resume) runs the program again
from the start: each message must be the one the journal holds at its
place, and its answer the one given then, else the job fails; a file put
on the dock before is not put again. The store and the read log are made
again by the same messages. Once past the journal, the job goes on as if it
had never stopped.

A depot or a dock that does not answer is asked again for as long as its
patience (freight.remote); past it, Unavailable ends the run, its journal
written, and the job resumes later as after any other stop.

An erasure the depot carried out while the job ran is looked for once the
note is written, from the mark the queue saw before the job (since): when
it reached a text whose content the read log says was read, the
delivery's files are deleted and the note says so (freight.erasures.reach). The work folder keeps the mark
the job's first run started from (MARK) until the job ended, so a job
stopped between its note and that check checks again from that mark when
it resumes, even when another process moved the queue's mark past an
erasure meanwhile.

    Job(request, depot, dock, work, ...).run()     the delivery note
    resolve(request, depot)                        the request with its snapshot's change and digest said
    Journal(path)                                  the messages of a job, counted as it goes
"""

import hashlib
import json
import os
import shutil
import sqlite3
from collections import deque
from concurrent.futures import Future, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from . import code as codes
from . import deliveries, erasures
from . import packages as installed
from . import readers as readers_of
from . import sandbox as sandboxes
from .depot import Depot
from .dock import Dock
from .lines import say
from .program import Program, ProgramFailed
from .reads import Log
from .remote import Problem, Spooled, Unavailable, pieces
from .requests import FORMAT, Refused, canonical, delivery_key, fingerprint, origin, resolved_snapshot, shown
from .snapshot import AHEAD, Refusal, Snapshot

SHARE = 0.75  # the share of the cores the program may use
NONE = bytes(32)  # the answer's hash of a message that gets none
MARK = "since"  # the file of the work folder that keeps the erasure mark the job's first run started from
POLL = 0.002  # seconds the exchange waits for the program's next message while a read asked ahead goes on
TAKEN = 4  # the messages taken up and not yet answered, for each reader, when there are several


def threads(readers: int = 1) -> int:
    """How many threads the program may use: SHARE of the cores, but for the readers past the first
    (freight.readers), which the program's reads keep busy."""
    return max(1, int((os.cpu_count() or 1) * SHARE) - (readers - 1))


def _refused(kind: str, error: Exception) -> ProgramFailed:
    return ProgramFailed(f"the program sent a {kind} the freight does not answer: {error}")


class Taken(NamedTuple):
    """A message of the program taken up and not yet answered: its message and bytes; for a content read handed to
    the readers, the read (a Future of freight.snapshot.fetch) and finish, which makes the answer of what it read
    (freight.snapshot), else None and None."""
    message: dict
    content: bytes | None
    read: Future | None
    finish: object | None


def _hash(message: dict, content: bytes | Spooled | None) -> bytes:
    found = hashlib.sha256(json.dumps(message, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":")).encode("utf-8"))
    if content is not None:
        found.update(b"\n")
        for piece in pieces(content):
            found.update(piece)
    return found.digest()


class Journal:
    """The messages of a job and their answers, as (SHA-256 of the message, SHA-256 of the answer), in the file
    path: those a former run of the same job wrote are read first, and a run must make them again in order. Each is
    written at once, so a job whose process is killed loses none."""

    def __init__(self, path: Path):
        self.path = path
        data = path.read_bytes() if path.exists() else b""
        data = data[:len(data) - len(data) % 64]  # a record cut short by a stop was not made
        self.recorded = [(data[at:at + 32], data[at + 32:at + 64]) for at in range(0, len(data), 64)]
        self.at = 0
        self._file = open(path, "r+b" if path.exists() else "wb", buffering=0)
        self._file.truncate(len(data))
        self._file.seek(len(data))

    @property
    def replaying(self) -> bool:
        """Whether the next message is one the former run made."""
        return self.at < len(self.recorded)

    def step(self, message: bytes, answer: bytes):
        """Count one message and its answer. ProgramFailed when they differ from the former run's at this place."""
        if self.replaying:
            before = self.recorded[self.at]
            if before[0] != message:
                raise ProgramFailed(f"message {self.at + 1} differs from the one the job's former run sent there: "
                                    "the code does not make the same calls when it gets the same answers")
            if before[1] != answer:
                raise ProgramFailed(f"the answer to message {self.at + 1} differs from the one the job's former run "
                                    "got: the depot or an input changed since the job stopped")
        else:
            self._file.write(message + answer)
        self.at += 1

    def close(self):
        self._file.close()


class Store:
    """The job's store: values kept under names, in a file of the work folder, made empty when a run starts."""

    def __init__(self, path: Path):
        path.unlink(missing_ok=True)
        self.con = sqlite3.connect(path, isolation_level=None)
        self.con.execute("PRAGMA journal_mode = OFF")
        self.con.execute("PRAGMA synchronous = OFF")
        self.con.execute("CREATE TABLE store (name TEXT PRIMARY KEY, value TEXT, data BLOB) WITHOUT ROWID")

    def put(self, name: str, value, data: bytes | None):
        self.con.execute("INSERT OR REPLACE INTO store (name, value, data) VALUES (?, ?, ?)",
                         (name, None if data is not None else json.dumps(value), data))

    def get(self, name: str) -> tuple[object, bytes | None]:
        row = self.con.execute("SELECT value, data FROM store WHERE name = ?", (name,)).fetchone()
        if row is None:
            return None, None
        return (None, row[1]) if row[1] is not None else (json.loads(row[0]), None)

    def close(self):
        self.con.close()


def _path(path) -> str:
    """A path the code names for a file: relative and made of plain names (freight.code). ValueError otherwise."""
    if not codes.plain_path(path):
        raise ValueError(f"a file's path is relative, made of letters, digits, _, . and -: {path!r}")
    return path


def snapshot_row(request: dict, depot: Depot) -> dict:
    """The depot's row of the snapshot the request (canonical) names: by its name, else the depot's latest; once
    its change and digest are the request's when it says them. Refused otherwise, and without such a snapshot."""
    named = request["snapshot"]
    row = depot.snapshot(named["name"], named["owner"])
    if row is None:
        raise Refused("the depot has no snapshot" if named["name"] is None else
                      f"the depot holds no snapshot {named['name']}"
                      + (f" of {named['owner']}" if named["owner"] else ""))
    if resolved_snapshot(request) and (named["change"] != row["at_change"] or named["digest"] != row["digest"]):
        raise Refused(f"snapshot {row['name']} of depot {row['owner']} reads change {row['at_change']} with "
                      f"digest {row['digest']}; the request says {named['change']}, {named['digest']}")
    return row


def _said(row: dict) -> dict:
    """A snapshot row as a request names it."""
    return {"name": row["name"], "owner": row["owner"], "change": row["at_change"], "digest": row["digest"]}


def resolve(request: dict, depot: Depot) -> dict:
    """The request as given, origin kept, its snapshot {name, owner, change, digest} as the depot gives it
    (snapshot_row): its key can then be worked out. Refused for a request that cannot run or whose snapshot the
    depot does not hold as it says."""
    return {**request, "snapshot": _said(snapshot_row(canonical(request), depot))}


class Cancelled(Exception):
    """The job was cancelled before its delivery note was written: it wrote none."""


class Job:
    """One request run, as the module says. depot: the depot the job reads; dock: the dock it delivers on; work: its
    local folder; resume: whether a former run of the same job may have left its journal there; since: the erasure
    mark of the depot the queue saw before the job (None: none looked for after); box: the sandbox the code runs in
    (None: the one the settings name, freight.sandbox.configured); readers: how many threads read the content the
    code asks ahead (None: as the settings say, freight.readers.count);
    may_deliver: asked once, right before the delivery note is written, whether the job may write it: Cancelled when
    it may not."""

    def __init__(self, request: dict, depot: Depot, dock: Dock, work: Path, *, resume: bool = False,
                 since: int | None = None, log=say, box=None, readers: int | None = None, may_deliver=lambda: True):
        self.given, self.depot, self.dock, self.work = request, depot, dock, Path(work)
        self.resume, self.since, self.say, self.box = resume, since, log, box
        self.reading, self.may_deliver = readers, may_deliver
        self.request = canonical(request)

    def plan(self) -> str:
        """Check the snapshot against the depot, the inputs and the packages on the dock: the delivery key. A
        snapshot the request names by its name alone, or not at all, is resolved: given and request then say its
        change and digest. Refused for a request that cannot be met, which includes one whose delivery an erasure
        reached."""
        self.row = snapshot_row(self.request, self.depot)
        if not resolved_snapshot(self.request):
            self.given = {**self.given, "snapshot": _said(self.row)}
            self.request = {**self.request, "snapshot": _said(self.row)}
        self.inputs = {name: deliveries.usable(self.dock, key, name)
                       for name, key in self.request["inputs"].items()}
        self.key = delivery_key(self.request)
        self.folder = deliveries.folder_of(self.key)
        known = deliveries.of_key(self.dock, self.key)
        if known is not None and known.get("erasures"):
            raise Refused(f"an erasure reached the delivery {self.key} "
                          f"({', '.join(one['id'] for one in known['erasures'])}): a request on a newer snapshot "
                          "makes it again")
        self.known = known
        lacking = [] if known is not None else installed.missing(self.dock, self.request["code"].get("packages", []))
        if lacking:
            raise Refused(f"the dock does not hold the packages {', '.join(one['key'] for one in lacking)}")
        return self.key

    def run(self) -> dict:
        """The delivery note of the request: the one on the dock, else the one this job makes."""
        self.plan()
        marked = self.work / MARK
        if self.resume and marked.exists():  # the mark a former run of the job started from, the earliest
            kept = int(marked.read_text(encoding="utf-8"))
            self.since = kept if self.since is None else min(kept, self.since)
        if self.known is not None:
            if self.resume and marked.exists():  # a former run wrote the note, and may have stopped before its check
                return self._erased_while_made(self.known)
            self.say(f"delivery {self.key} of snapshot {self.row['name']} is on the dock already")
            return self.known
        if self.box is None:
            self.box = sandboxes.configured()
        if not self.resume and self.work.exists():
            shutil.rmtree(self.work)
        self.work.mkdir(parents=True, exist_ok=True)
        if self.since is not None:
            marked.write_text(str(self.since), encoding="utf-8")
        for old in ("files", "inputs"):
            shutil.rmtree(self.work / old, ignore_errors=True)
        self.snapshot = {"id": self.row["id"], "name": self.row["name"], "owner": self.row["owner"],
                         "change": self.row["at_change"], "digest": self.row["digest"]}
        self.log = Log()
        self.reader = Snapshot(self.depot, self.row, self.log.section(self.request["depot"], self.snapshot))
        self.files, self.open, self.joined = {}, {}, set()
        self.journal, self.store = Journal(self.work / "journal"), Store(self.work / "store.sqlite")
        self.readers = readers_of.Readers(self.depot, self.reading or readers_of.count(threads()))
        try:
            code_folder = self.work / "code"
            shutil.rmtree(code_folder, ignore_errors=True)
            codes.write(self.request["code"], code_folder)
            packages = self.request["code"].get("packages")
            packages = installed.install(self.dock, packages, self.work) if packages else None
            with Program(code_folder, self.request["code"]["entry"], self.box, packages, self.say) as program:
                self.program = program
                return self._talk()
        finally:
            self.readers.close()
            self.journal.close()
            self.store.close()

    # The exchange

    def _talk(self) -> dict:
        self.program.send({"type": "start", "settings": self.request["settings"],
                           "snapshot": {"name": self.row["name"], "owner": self.row["owner"],
                                        "at_change": self.row["at_change"], "digest": self.row["digest"],
                                        "summary": self.row.get("summary")},
                           "inputs": {name: {"key": note["key"],
                                             "files": [{"path": one["path"], "bytes": one["bytes"]}
                                                       for one in note.get("files") or []]}
                                      for name, note in self.inputs.items()},
                           "threads": threads(self.readers.count)})
        self.handlers = {"depot": self._depot, "input": self._input, "write": self._write, "open": self._open,
                         "append": self._append, "close": self._close, "put": self._put, "get": self._get}
        most = 1 if self.readers.count == 1 else TAKEN * self.readers.count
        pending = deque()  # the messages taken up and not yet answered, in order (Taken)
        while True:
            while pending and (pending[0].read is None or pending[0].read.done()):
                ended = self._settle(pending.popleft())
                if ended is not None:
                    return ended
            if len(pending) >= most:
                wait([pending[0].read])
                continue
            found = self.program.next(POLL if pending else None)
            if found is not None:
                pending.append(self._take_up(*found))

    def _take_up(self, message: dict, content: bytes | None) -> Taken:
        """A message of the program taken up: a content read is checked and handed to the readers at once."""
        if message["type"] == "depot" and message.get("call") in AHEAD:
            return self._ahead(message, content)
        return Taken(message, content, None, None)

    def _settle(self, taken: Taken) -> dict | None:
        """Answer a message taken up, once every one before it was: the delivery note once it says done."""
        if taken.read is not None:
            self._answer(taken)
            return None
        message, content = taken.message, taken.content
        kind = message["type"]
        if kind == "done":
            result = message.get("result")
            result = {} if result is None else result
            if not isinstance(result, dict):
                raise ProgramFailed(f"the program's result is an object: {result!r}")
            return self._finish(result)
        if kind == "failed":
            raise ProgramFailed(f"the code failed: {message.get('reason') or 'no reason given'}")
        handler = self.handlers.get(kind)
        if handler is None:
            raise ProgramFailed(f"the program sent {kind}, which the freight does not answer")
        try:
            answer, data = handler(message, content)
        except (Refusal, KeyError, TypeError, ValueError) as error:
            raise _refused(kind, error) from None
        self._step(message, content, answer, data)
        return None

    def _step(self, message: dict, content: bytes | None, answer: dict, data: bytes | Spooled | None):
        """Count a message and its answer in the journal, and send the answer."""
        self.journal.step(_hash(message, content), _hash(answer, data))
        self.program.send(answer, data)

    def _ahead(self, message: dict, content: bytes | None) -> Taken:
        """A content read of the program, checked and handed to the readers."""
        try:
            asked, finish = self.reader.prepared(message["call"], message.get("args") or {})
        except (Refusal, KeyError, TypeError, ValueError) as error:
            refused = Future()
            refused.set_exception(_refused("depot", error))
            return Taken(message, content, refused, None)
        except Problem as error:
            refused = Future()
            refused.set_exception(error)
            return Taken(message, content, refused, None)
        return Taken(message, content, self.readers.read(message["call"], asked), finish)

    def _answer(self, ahead: Taken):
        """Answer a content read asked ahead once it was read: the log marked, the journal counted, the answer sent.
        ProgramFailed for a read refused, by the freight or by the depot."""
        try:
            fetched = ahead.read.result()
        except (ProgramFailed, Unavailable):
            raise
        except Exception as error:  # noqa: BLE001 a read the depot refuses fails the job, with the depot's reason
            raise ProgramFailed(f"the depot call {ahead.message['call']} failed: {type(error).__name__}: {error}") \
                from None
        answer, data = ahead.finish(fetched)
        self._step(ahead.message, ahead.content, {"type": "depot", "answer": answer}, data)

    def _depot(self, message: dict, _content):
        try:
            answer, data = self.reader.answer(message["call"], message.get("args") or {})
        except (Refusal, KeyError, TypeError, ValueError, Unavailable):
            raise
        except Exception as error:  # noqa: BLE001 a read the depot refuses fails the job, with the depot's reason
            raise ProgramFailed(f"the depot call {message.get('call')} failed: {type(error).__name__}: {error}") \
                from None
        return {"type": "depot", "answer": answer}, data

    def _input(self, message: dict, _content):
        name, path, span = message["name"], message["path"], message.get("span")
        note = self.inputs.get(name)
        if note is None:
            raise ValueError(f"the request names no input {name!r}")
        files = {one["path"]: one for one in note.get("files") or []}
        if path not in files:
            raise ValueError(f"the input {name} has no file {path!r}")
        if name not in self.joined:
            self.log.join(deliveries.log(self.dock, note))
            self.joined.add(name)
        local = self.work / "inputs" / note["key"] / path
        if not local.exists():
            self.dock.fetch_into(files[path]["key"], files[path]["sha256"], local)
        size = files[path]["bytes"]
        start, end = (0, size) if span is None else span
        if not all(isinstance(one, int) and not isinstance(one, bool) for one in (start, end)) \
                or not 0 <= start <= end <= size:
            raise ValueError(f"a span of the input {name}'s {path} ({size:,} bytes) is [start, end]: {span!r}")
        with open(local, "rb") as held:
            held.seek(start)
            return {"type": "input"}, held.read(end - start)

    def _taken(self, path: str):
        if path in self.files or path in self.open:
            raise ValueError(f"the file {path} is written twice")

    def _deliver(self, path: str, local: Path | None, data: bytes | None, sha256: str, size: int) -> dict:
        """Put a file of the delivery on the dock, unless a former run of the job did: the answer."""
        key = f"{self.folder}/files/{path}"
        if not (self.journal.replaying and self.dock.holds(key)):
            stored = self.dock.put(key, data if local is None else local, sha256)
            if stored["sha256"] != sha256:
                raise ProgramFailed(f"the dock holds {path} with the sha256 {stored['sha256']}, not {sha256}")
        self.files[path] = {"path": path, "key": key, "sha256": sha256, "bytes": size}
        return {"type": "written", "sha256": sha256}

    def _write(self, message: dict, content: bytes | None):
        path = _path(message["path"])
        self._taken(path)
        content = content or b""
        return self._deliver(path, None, content, hashlib.sha256(content).hexdigest(), len(content)), None

    def _open(self, message: dict, _content):
        path = _path(message["path"])
        self._taken(path)
        local = self.work / "files" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        self.open[path] = (open(local, "wb"), local, hashlib.sha256())
        return {"type": "opened"}, None

    def _append(self, message: dict, content: bytes | None):
        path = message["path"]
        if path not in self.open:
            raise ValueError(f"the file {path!r} is not open")
        held, _, digest = self.open[path]
        held.write(content or b"")
        digest.update(content or b"")
        return {"type": "appended"}, None

    def _close(self, message: dict, _content):
        path = message["path"]
        if path not in self.open:
            raise ValueError(f"the file {path!r} is not open")
        held, local, digest = self.open.pop(path)
        held.close()
        answer = self._deliver(path, local, None, digest.hexdigest(), local.stat().st_size)
        local.unlink()
        return answer, None

    def _put(self, message: dict, content: bytes | None):
        if not isinstance(message["name"], str):
            raise ValueError(f"a value's name is text: {message['name']!r}")
        self.store.put(message["name"], message.get("value"), content)
        return {"type": "put"}, None

    def _get(self, message: dict, _content):
        if not isinstance(message["name"], str):
            raise ValueError(f"a value's name is text: {message['name']!r}")
        value, data = self.store.get(message["name"])
        return ({"type": "get"}, data) if data is not None else ({"type": "get", "value": value}, None)

    # The delivery

    def _finish(self, result: dict) -> dict:
        if self.open:
            raise ProgramFailed(f"the program said done with files still open: {', '.join(sorted(self.open))}")
        log = self.log.to_bytes()
        reads = self.dock.put(f"{self.folder}/reads", log, hashlib.sha256(log).hexdigest())
        code = json.dumps(self.request["code"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        code_file = self.dock.put(f"{self.folder}/code.json", code, hashlib.sha256(code).hexdigest())
        files = [self.files[path] for path in sorted(self.files)]
        deliveries.discard(self.dock, self.key, {one["key"] for one in files})
        note = {
            "key": self.key,
            "id": fingerprint({"key": self.key, "files": [[one["path"], one["sha256"]] for one in files],
                               "reads": reads["sha256"]}),
            "depot": self.request["depot"], "request": shown(self.request), "origin": origin(self.given),
            "snapshot": self.snapshot, "inputs": self.request["inputs"], "result": result, "files": files,
            "code": {"key": code_file["key"], "sha256": code_file["sha256"], "bytes": len(code)},
            "reads": {"key": reads["key"], "sha256": reads["sha256"], "bytes": len(log),
                      "revisions": self.log.revisions(), "credited": self.log.credited()},
            "erasures": [], "made_at": datetime.now(UTC).isoformat(), "format": FORMAT,
        }
        if not self.may_deliver():
            raise Cancelled(f"the job of the delivery {self.key} was cancelled")
        note = self._erased_while_made(self.dock.put_record(f"{self.folder}/{deliveries.NOTE}", note))
        self.say(f"delivery {self.key} of snapshot {self.row['name']}: {len(files)} files, "
                 f"{note['reads']['revisions']:,} text revisions read, id {note['id']}")
        return note

    def _erased_while_made(self, note: dict) -> dict:
        """The note once the erasures the depot carried out since the job's mark are applied to it; as it is
        without a mark."""
        if self.since is None:
            return note
        found = self.depot.erasures(self.since)["erasures"]
        if erasures.reach(self.dock, [note], found):
            note = deliveries.of_key(self.dock, self.key)
            self.say(f"delivery {self.key}: an erasure carried out while it was made reached a text it read; "
                     "its files are deleted")
        return note
