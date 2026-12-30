"""What WPT asks of the dock, over HTTP (peers/dock.yaml). Every call names
the dock by its address, as url() gives it. Bytes of any size are streamed,
and every file fetched is checked against the sha256 its caller knows it by.

    url(env_file, environ)                  the address DOCK gives; the token beside it goes with every later call
    ready(dock)                             the dock's version when it answers, else why not
    find(dock, prefix), folders(dock, prefix)
                                            the files under a prefix: [{key, bytes}]; the folders right under it
    has(dock, key)                          whether a file is there
    fetch(dock, key, sha256)                a file's bytes
    fetch_into(dock, key, path, sha256)     a file written into a local path: {key, sha256, bytes}
    put(dock, key, data), put_from(dock, key, path)
                                            bytes or a local file stored under key: {key, sha256, bytes}
    put_content(dock, data), put_content_from(dock, path), content_key(sha256)
                                            a file named by its sha256, sent only when the dock does not hold it
    delete(dock, key)                       a file or a record removed
    put_json(dock, key, record), get_json(dock, key)
                                            a record that holds the sha256 of its fields
    put_result, get_result                  a result kept under the fingerprint of what made it, and what made it
    write_record, append_record, flush_records, end_records, read_record, read_new, record_files,
    record_folders                          the records of runs
    unsent(dock, run)                       the lines of a run's files this process still holds: {file name: how many}
    patient, patience, stop_waiting, stopped
                                            those of wpt_services.remote, for a run that must outlive an outage

append_record gathers lines in this process, and flush_records sends them,
each request under a number of its own, so one that got no answer is sent
again as it was and the dock adds nothing twice. What was not sent is kept
in this process's memory, whatever the time the dock takes to answer again.

A process started by fork asks with connections of its own and sends none of
the lines its parent holds.
"""

import hashlib
import os
import secrets
import threading
from collections.abc import Iterator
from pathlib import Path

from . import settings
from .errors import (CorruptFile, DockError, DockSettingError, DockUnavailable, DockVersionError, MissingFile,
                     MixedRecord, Unauthorized)
from .names import NAME, as_record_name, check_name
from .peers.dock_client import AuthenticatedClient, Client, models
from .peers.dock_client.api.contents import head_content, put_content as put_content_
from .peers.dock_client.api.files import delete_file, get_file, head_file, list_files, list_folders, put_file
from .peers.dock_client.api.records import get_record, put_record
from .peers.dock_client.api.results import get_result as get_result_, put_result as put_result_
from .peers.dock_client.api.runs import (append_run_lines, end_run, list_run_files, list_runs, read_run_file,
                                         write_run_file)
from .peers.dock_client.types import UNSET, File
from .remote import BRISK, PIECE, Remote, nothing, patience, patient, read_bytes, read_json, stop_waiting, stopped, whole

__all__ = ["CorruptFile", "DockError", "DockSettingError", "DockUnavailable", "DockVersionError", "MissingFile",
           "MixedRecord", "NAME", "Unauthorized", "append_record", "as_record_name", "check_name", "content_key",
           "delete", "end_records", "fetch", "fetch_into", "find", "flush_records", "folders", "get_json",
           "get_result", "has", "patience", "patient", "put", "put_content", "put_content_from", "put_from",
           "put_json", "put_result", "read_new", "read_record", "ready", "record_files", "record_folders",
           "stop_waiting", "stopped", "unsent", "url", "write_record"]

PAGE = 10_000  # the files one page of a listing names
BATCH = 8 << 20  # bytes of lines one request adds, unless one append holds more
SENDS = 3  # times a file that arrived damaged is sent


class _NoToken(Unauthorized):
    """What a call that writes meets without a token the dock knows."""

    def __init__(self, said: str):
        super().__init__(f"{said}. The dock writes only for a token it knows: put it in .env as DOCK_TOKEN, its "
                         "sha256 being in the file the dock's DOCK_TOKENS names")


class _Damaged(DockError):
    """The dock received other bytes than those of the sha256 it was given."""


def _limit(what: str, to_do: str):
    """The error of a request past one of the dock's limits, which says what to do."""
    return lambda said: DockError(f"{said}. {what}: {to_do}")


REFUSALS = {None: DockError, "not_found": MissingFile, "corrupt": CorruptFile, "mixed_record": MixedRecord,
            "unauthorized": _NoToken, "digest_mismatch": _Damaged,
            "record_too_large": _limit("It is larger than the records this dock takes", "raise DOCK_MAX_RECORD_BYTES "
                                       "where the dock runs, and start it again"),
            "file_too_large": _limit("It is larger than the files this dock takes", "raise DOCK_MAX_FILE_BYTES where "
                                     "the dock runs, and start it again"),
            "headers_too_large": _limit("A key or a token is too long for it", "give the run or the model a shorter "
                                        "name, and check DOCK_TOKEN")}
PASSING = ("unavailable", "busy")  # what the dock answers when the same request may be sent again later
_opened = {}  # a dock's address: what this process asks it with
_tokens = {}  # a dock's address: the token url() found beside it
_lock = threading.Lock()


def _forget():
    global _lock
    _lock = threading.Lock()
    _opened.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget)


class _Dock:
    def __init__(self, address: str, token: str | None):
        client = AuthenticatedClient(base_url=address, token=token) if token else Client(base_url=address)
        self.remote = Remote("dock", client, REFUSALS, DockUnavailable, DockVersionError, PASSING)
        self.lines = _Lines(self.remote)


def _dock(address: str) -> _Dock:
    with _lock:
        if address not in _opened:
            if address not in _tokens:  # not url()'s: the token goes only to the dock DOCK names
                try:
                    known = settings.address("DOCK") == address
                except DockSettingError:
                    known = False
                _tokens[address] = settings.token("DOCK") if known else None
            _opened[address] = _Dock(address, _tokens[address])
        return _opened[address]


def _remote(address: str) -> Remote:
    return _dock(address).remote


def url(env_file=settings.ENV_FILE, environ=None) -> str:
    """The dock's address, which DOCK gives in environ (default: the process's environment), else in env_file.
    DockSettingError when neither gives one. Nothing is asked of the dock."""
    address = settings.address("DOCK", env_file, environ)
    token = settings.token("DOCK", env_file, environ)
    with _lock:
        if _tokens.get(address, token) != token:
            _opened.pop(address, None)
        _tokens[address] = token
    return address


def ready(dock: str) -> str:
    """The version of the dock, when it answers, and so does what it keeps its files on, with a version this WPT was made for;
    DockUnavailable or DockVersionError otherwise."""
    return _remote(dock).health()[0]


# Finding

def find(dock: str, prefix: str) -> list[dict]:
    """Every file of the dock whose key starts with prefix, in the order of their keys: {key, bytes}, bytes what it
    takes on the dock, compressed when the dock keeps it so."""
    found, after = [], UNSET
    while after is not None:
        page = _remote(dock).json(lambda: list_files._get_kwargs(prefix=prefix, after=after, limit=PAGE))
        found += [{"key": one["key"], "bytes": one["stored_bytes"]} for one in page["files"]]
        after = page["after"]
    return found


def folders(dock: str, prefix: str) -> list[str]:
    """The names of the folders right under prefix, a key ending in '/' (corpora/, models/), sorted."""
    return _remote(dock).json(lambda: list_folders._get_kwargs(prefix=prefix))


def _there(dock: str, request) -> bool:
    try:
        _remote(dock).call(request)
    except MissingFile:
        return False
    return True


def has(dock: str, key: str) -> bool:
    return _there(dock, lambda: head_file._get_kwargs(key=key))


# Fetching

def fetch(dock: str, key: str, sha256: str) -> bytes:
    """The bytes of the file under key. MissingFile when the dock holds no such file, CorruptFile when it is not the
    one of that sha256."""
    data = _remote(dock).call(lambda: get_file._get_kwargs(key=key), read_bytes)
    _checked(key, hashlib.sha256(data).hexdigest(), sha256)
    return data


def _checked(key: str, found: str, sha256: str):
    if found != sha256:
        raise CorruptFile(f"the dock's file {key} has the sha256 {found}, not {sha256}")


def fetch_into(dock: str, key: str, path, sha256: str) -> dict:
    """The file under key written into path, a local file replaced whole: one there before stays until the new one
    takes its place. {key, sha256, bytes}. MissingFile or CorruptFile, and path is as it was."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{secrets.token_hex(4)}.part")

    def read(answer) -> int:
        whole(answer)
        digest, length = hashlib.sha256(), 0
        with open(part, "wb") as out:
            for piece in answer.iter_bytes(PIECE):
                digest.update(piece)
                out.write(piece)
                length += len(piece)
        _checked(key, digest.hexdigest(), sha256)
        return length
    try:
        length = _remote(dock).call(lambda: get_file._get_kwargs(key=key), read)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return {"key": key, "sha256": sha256, "bytes": length}


# Putting

def _pieces(path: Path) -> Iterator[bytes]:
    with open(path, "rb") as held:
        while piece := held.read(PIECE):
            yield piece


def _digest(content: bytes | Path) -> tuple[str, int]:
    digest, length = hashlib.sha256(), 0
    for piece in _pieces(content) if isinstance(content, Path) else [content]:
        digest.update(piece)
        length += len(piece)
    return digest.hexdigest(), length


def _send(dock: str, content: bytes | Path, request, digest: str, length: int) -> dict:
    """The dock's answer to the request that carries content, sent again when it arrived damaged."""
    def carrying() -> dict:
        made = request(File(payload=_pieces(content) if isinstance(content, Path) else content))
        made["headers"]["Content-Length"] = str(length)
        return made
    for left in reversed(range(SENDS)):
        try:
            return _remote(dock).call(carrying, read_json)
        except _Damaged:
            if not left:
                raise


def _put(dock: str, key: str, content: bytes | Path) -> dict:
    digest, length = _digest(content)
    return _send(dock, content, lambda body: put_file._get_kwargs(key=key, sha256=digest, body=body), digest, length)


def put(dock: str, key: str, data: bytes) -> dict:
    """data stored under key, replacing any earlier file: {key, sha256, bytes}, the reference that fetches it back."""
    return _put(dock, key, bytes(data))


def put_from(dock: str, key: str, path) -> dict:
    """The local file at path, left as it is, stored as put stores bytes."""
    return _put(dock, key, Path(path))


def content_key(sha256: str) -> str:
    """The key of the file the dock keeps for the bytes of that sha256."""
    return f"cache/files/{sha256}"


def _put_content(dock: str, content: bytes | Path) -> dict:
    digest, length = _digest(content)
    if _there(dock, lambda: head_content._get_kwargs(sha256=digest)):
        return {"key": content_key(digest), "sha256": digest, "bytes": length}
    return _send(dock, content, lambda body: put_content_._get_kwargs(sha256=digest, body=body), digest, length)


def put_content(dock: str, data: bytes) -> dict:
    """data kept under the key its sha256 names (content_key), sent only when the dock does not hold it yet: {key,
    sha256, bytes}."""
    return _put_content(dock, bytes(data))


def put_content_from(dock: str, path) -> dict:
    """The local file at path kept as put_content keeps bytes."""
    return _put_content(dock, Path(path))


def delete(dock: str, key: str):
    """Remove the file or the record under key; nothing when there is none. Only for one that nothing else names."""
    _remote(dock).call(lambda: delete_file._get_kwargs(key=key))


# Records

def put_json(dock: str, key: str, record: dict) -> dict:
    """Store a record, a JSON object, under key, replacing any earlier one: the record as stored, with the sha256 of
    its fields in `check`."""
    return _remote(dock).json(lambda: put_record._get_kwargs(key=key, body=models.PutRecordBody.from_dict(record)))


def get_json(dock: str, key: str) -> dict | None:
    """The record under key, which the dock checks against its `check`; None without one."""
    try:
        return _remote(dock).json(lambda: get_record._get_kwargs(key=key))
    except MissingFile:
        return None


# Results

def put_result(dock: str, stage: str, fingerprint: str, data: bytes, made_by: str | None = None) -> str:
    """Keep a result under stage and fingerprint, replacing any earlier one; made_by, one word, says what made it.
    Its sha256."""
    data = bytes(data)
    digest, length = _digest(data)
    stored = _send(dock, data, lambda body: put_result_._get_kwargs(
        stage=stage, fingerprint=fingerprint, made_by=UNSET if made_by is None else made_by, body=body), digest, length)
    _checked(stored["key"], stored["sha256"], digest)
    return digest


def get_result(dock: str, stage: str, fingerprint: str) -> tuple[bytes, str | None] | None:
    """(a result's bytes, which the dock checks; what made it, None when it was not said); None when there is none."""
    try:
        return _remote(dock).call(lambda: get_result_._get_kwargs(stage=stage, fingerprint=fingerprint),
                                  lambda answer: (read_bytes(answer), answer.headers.get("made-by")))
    except MissingFile:
        return None


# The records of runs

class _File:
    """The lines this process holds for one run's file: those not sent yet, and the request sent last, which keeps
    its bytes and its number until the dock says it added them."""

    def __init__(self):
        self.waiting, self.sending, self.sequence = [], None, 1


class _Lines:
    """The lines this process adds to the runs' files of a dock."""

    def __init__(self, remote: Remote):
        self.remote, self.writer = remote, secrets.token_hex(8)
        self.files = {}  # (run, file name): _File
        self.whole = set()  # (run, file name) of the files this process wrote whole
        self.lock, self.sender = threading.Lock(), threading.Lock()  # the lines held; one flush at a time

    def add(self, run: str, name: str, data: bytes):
        check_name(name)
        with self.lock:
            if (run, name) in self.whole:
                raise MixedRecord(f"{run}/{name} was written whole: no line is added to it")
            if data:
                self.files.setdefault((run, name), _File()).waiting.append(data)

    def writes(self, run: str, name: str):
        """The file is about to be written whole."""
        with self.lock:
            if (run, name) in self.files:
                raise MixedRecord(f"{run}/{name} was added to line by line: it is not written whole")
            self.whole.add((run, name))

    def _next(self, file: _File) -> bytes | None:
        with self.lock:
            if file.sending is None and file.waiting:
                size = taken = 0
                while taken < len(file.waiting) and (not taken or size + len(file.waiting[taken]) <= BATCH):
                    size += len(file.waiting[taken])
                    taken += 1
                file.sending, file.waiting = b"".join(file.waiting[:taken]), file.waiting[taken:]
            return file.sending

    def held(self, run: str) -> dict[str, int]:
        with self.lock:
            counts = {name: sum(part.count(b"\n") for part in [file.sending or b"", *file.waiting])
                      for (of, name), file in self.files.items() if of == run}
        return {name: count for name, count in counts.items() if count}

    def flush(self, once: bool):
        with self.sender:
            with self.lock:
                files = list(self.files.items())
            for (run, name), file in files:
                while (body := self._next(file)) is not None:
                    self.remote.call(lambda: append_run_lines._get_kwargs(
                        run=run, name=name, writer=self.writer, sequence=file.sequence, body=File(payload=body)),
                        timeout=BRISK, once=once)
                    with self.lock:
                        file.sending = None
                        file.sequence += 1


def write_record(dock: str, run: str, name: str, data: bytes):
    """Write the file name of the run's record whole, replacing any earlier one; on the dock when it returns.
    MixedRecord for a file added to line by line."""
    held = _dock(dock)
    held.lines.writes(run, name)
    held.remote.call(lambda: write_run_file._get_kwargs(run=run, name=name, body=File(payload=bytes(data))), nothing)


def append_record(dock: str, run: str, name: str, data: bytes):
    """Add lines at the end of a file of the run's record, held in this process until flush_records. Several
    processes may add to one file. MixedRecord for a file this process wrote whole."""
    _dock(dock).lines.add(run, name, bytes(data))


def flush_records(dock: str, once: bool = False):
    """Send the lines append_record holds in this process: on the dock when it returns. The lines not sent are kept,
    to be sent again. once: the dock is asked one time even inside patient()."""
    _dock(dock).lines.flush(once)


def unsent(dock: str, run: str) -> dict[str, int]:
    """How many lines of each file of the run's record this process holds that the dock did not say it added."""
    return _dock(dock).lines.held(run)


def end_records(dock: str, run: str):
    """The run added its last line: its lines are sent, and the dock keeps its files in their final form."""
    flush_records(dock)
    _remote(dock).call(lambda: end_run._get_kwargs(run=run))


def read_record(dock: str, run: str, name: str) -> bytes:
    """A file of the run's record, every line in the order it was added. MissingFile when there is none."""
    return read_new(dock, run, name)[0]


def read_new(dock: str, run: str, name: str, cursor: str | None = None) -> tuple[bytes, str]:
    """The bytes added to a file of the run's record since cursor (None: since it began), and the cursor to give
    next time."""
    return _remote(dock).call(
        lambda: read_run_file._get_kwargs(run=run, name=name, cursor=UNSET if cursor is None else cursor),
        lambda answer: (read_bytes(answer), answer.headers["next-cursor"]))


def record_files(dock: str, run: str) -> list[str]:
    """The names of the run's record files, sorted; [] for no such run."""
    return _remote(dock).json(lambda: list_run_files._get_kwargs(run=run))


def record_folders(dock: str) -> list[str]:
    """Every run's name, oldest first."""
    return _remote(dock).json(list_runs._get_kwargs)
