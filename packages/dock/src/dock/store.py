"""What the dock's service does with files, over one kind (dock.kinds): find
them, read them as they were when found, and put each in place whole or not at
all.

A file is stored under its key, or compressed under its key and .zst when that
is smaller (dock.blocks). A key that itself ends in .zst is always kept
compressed, so the two never stand for one another. dock.api keeps one that
does not shrink as it is: it is told from a compressed file by its end."""

import contextlib
import errno
import hashlib
import heapq
import re
import shutil
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

from . import blocks, records
from .ahead import Ahead
from .errors import CorruptFile, DigestMismatch, DockSettingError, Invalid, MissingFile, Unavailable
from .files import lock_file, unlock_file
from .kinds import Absent, Changed
from .names import KEY, PLAIN_NAME
from .stored import PACKED, PIECE, Stored

CONTENTS = "cache/files/"  # where the files named by their content are
FRAMES_KEPT = 64  # original frames kept in memory for the ranges that follow (about 64 MB)
TABLES_KEPT = 1024
RESULT_HEAD = re.compile(rb"([0-9a-f]{64}) ([^\n]*)\n")
PREFIX = re.compile(f"({PLAIN_NAME}/)*({PLAIN_NAME})?")  # how a key may start


class Kept:
    """The last `size` values used by key, for several threads."""

    def __init__(self, size):
        self.size, self._values, self._lock = size, OrderedDict(), threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._values:
                self._values.move_to_end(key)
            return self._values.get(key)

    def put(self, key, value):
        with self._lock:
            self._values[key] = value
            self._values.move_to_end(key)
            while len(self._values) > self.size:
                self._values.popitem(last=False)

    def drop(self, test):
        with self._lock:
            for key in [key for key in self._values if test(key)]:
                del self._values[key]


class Gathered:
    """Bytes on their way to the dock, in files of its own folder: as they
    came (plain) and compressed (packed), or one of the two."""

    def __init__(self, folder, plain=True, packed=True):
        self.digest, self.bytes = hashlib.sha256(), 0
        self._files = {}
        try:
            for name, wanted in (("plain", plain), ("packed", packed)):
                if wanted:
                    self._files[name] = tempfile.NamedTemporaryFile(dir=folder, delete=False)
        except BaseException:
            self.discard()
            raise
        self._plain = self._files.get("plain")
        self._packed = blocks.Writer(self._files["packed"]) if packed else None

    def write(self, data):
        self.digest.update(data)
        self.bytes += len(data)
        if self._plain:
            self._plain.write(data)
        if self._packed:
            self._packed.write(data)

    def close(self) -> str:
        """No more bytes: the sha256 of those that came."""
        self.stored = self._packed.close()[1] if self._packed else None
        for file in self._files.values():
            file.close()
        return self.digest.hexdigest()

    def path(self, name) -> Path | None:
        return Path(self._files[name].name) if name in self._files else None

    def discard(self):
        for file in self._files.values():
            file.close()
            Path(file.name).unlink(missing_ok=True)


class Store:
    def __init__(self, kind, folder):
        """folder: one of this machine's own, where bytes are gathered. One
        service uses it at a time (open)."""
        self.kind, self.folder = kind, Path(folder)
        self._locks = [threading.Lock() for _ in range(256)]
        self._tables, self._frames, self._ahead = Kept(TABLES_KEPT), Kept(FRAMES_KEPT), Ahead()
        self._lock = None

    def open(self):
        """Take the store for this process, and remove what an earlier one
        was still gathering when it stopped."""
        self.kind.ready()
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = lock_file(self.folder.with_name(f"{self.folder.name}.lock"), wait=False)
        if self._lock is None:
            raise DockSettingError("another dock service already runs on this store")
        for left in self.folder.iterdir():
            left.unlink()

    def close(self):
        if self._lock is not None:
            unlock_file(self._lock)
            self._lock = None

    def ready(self):
        """Unavailable unless the files can be reached: a folder that is gone
        must not read as one that holds nothing."""
        try:
            self.kind.ready()
        except DockSettingError:
            raise Unavailable("the dock's files cannot be reached") from None

    # Finding

    def page(self, prefix, after, limit) -> tuple[list[dict], str | None]:
        """The first limit files whose key starts with prefix and sorts after
        `after`, and what the next page asks after."""
        found = []
        for key, size in self._keys(prefix, after) if PREFIX.fullmatch(prefix) else ():
            if len(found) == limit:
                return found, found[-1]["key"]
            found.append({"key": key, "stored_bytes": size})
        return found, None

    def _keys(self, prefix, after):
        """(key, stored size) in the order of the keys. The kind gives the
        names files are stored under in theirs, where a name's .zst can put
        it after longer ones: a.zst comes after a-b and a.json. A key waits
        here until no smaller one can still come: only a start of the name
        now read can be one."""
        waiting = []
        for name, size in self.kind.walk(prefix, after if KEY.fullmatch(after) else ""):
            smaller = [name[:i] for i, character in enumerate(name)
                       if character in "-." and name[:i] + PACKED >= name]
            while waiting and not any(start <= waiting[0][0] for start in smaller):
                yield self._next(waiting)
            key = name.removesuffix(PACKED)
            if KEY.fullmatch(key) and key.startswith(prefix) and key > after:
                heapq.heappush(waiting, (key, not name.endswith(PACKED), size))
        while waiting:
            yield self._next(waiting)

    @staticmethod
    def _next(waiting):
        key, _, size = heapq.heappop(waiting)
        while waiting and waiting[0][0] == key:  # both names, while a file is replaced: the compressed one is read
            heapq.heappop(waiting)
        return key, size

    def folders(self, prefix) -> list[str]:
        if not PREFIX.fullmatch(prefix):
            return []
        names = (key[len(prefix):-1] for key in self.kind.list(prefix, deep=False) if key.endswith("/"))
        # a bucket has no folder without a file; one on the disk is not there for a caller
        return sorted(name for name in names if re.fullmatch(PLAIN_NAME, name)
                      and (self.kind.ahead or next(self.kind.walk(f"{prefix}{name}/"), None)))

    def find(self, key) -> Stored:
        """The file under key now. MissingFile without one."""
        for _ in range(5):
            # the compressed name again after the plain one: a file replaced meanwhile may have gone from one to the
            # other
            names = (key + PACKED,) if key.endswith(PACKED) else (key + PACKED, key, key + PACKED)
            for name in names:
                try:
                    return self.named(name)
                except Absent:
                    continue
                except Changed:
                    break
            else:
                if key.endswith(PACKED) and (found := self._as_it_is(key)):
                    return found
                raise MissingFile(f"{key} is not on the dock")
        raise Unavailable(f"{key} is replaced again and again")

    def _as_it_is(self, key) -> Stored | None:
        """The file of a key ending in .zst that is stored under that very
        name, None when what is there is another key's compressed file."""
        try:
            found = Stored(self.kind, key, packed=False)
            Stored(self.kind, key).table
        except (Absent, Changed):
            return None
        except CorruptFile:
            return found
        return None

    def named(self, name) -> Stored:
        """The file stored under that very name. Absent, Changed."""
        stored = Stored(self.kind, name)
        if stored.packed:
            table = self._tables.get((name, stored.version))
            if table is None:
                self._tables.put((name, stored.version), stored.table)
            else:
                stored.table = table
        return stored

    def part(self, stored, start, end):
        """The original bytes of a file from start to end, for a reader that
        may ask for those that follow: the frames that hold them are kept a
        while, and those after them requested ahead from a kind that waits."""
        if not stored.packed:
            yield from stored.pieces(start, end)
            return
        for at in range(start, end, PIECE):
            yield self._framed(stored, at, min(PIECE, end - at))

    def _framed(self, stored, start, length) -> bytes:
        file, table = (stored.name, stored.version), stored.table
        wanted = table.frames(start, length)
        found = {i: self._frames.get((file, i)) for i in wanted}
        missing = [i for i in wanted if found[i] is None]
        if missing:
            first, last = missing[0], missing[-1]
            if stored.kind.ahead:
                first, last = self._ahead.cover(table, first, last)
                data = self._ahead.fetch(file, table, first, last, stored.raw)
            else:
                data = stored.raw(table.stored[first], table.stored[last + 1] - table.stored[first])
            for i in range(first, last + 1):
                if found.get(i) is None:
                    at = table.stored[i] - table.stored[first]
                    frame = stored.frame(i, data[at:at + table.sizes[i][0]])
                    self._frames.put((file, i), frame)
                    if i in found:
                        found[i] = frame
        elif stored.kind.ahead:
            self._ahead.reached(file, table, wanted[-1], stored.raw)
        at = start - table.original[wanted[0]]
        return b"".join(found[i] for i in wanted)[at:at + length]

    # Storing

    @contextlib.contextmanager
    def gather(self, **how):
        gathered = Gathered(self.folder, **how)
        try:
            yield gathered
        finally:
            gathered.discard()

    def keep(self, key, gathered, sha256=None) -> dict:
        """Put what was gathered in place under key: the reference that names
        it. DigestMismatch when it is not what sha256 says, and nothing
        changes."""
        found = gathered.close()
        if sha256 is not None and found != sha256:
            raise DigestMismatch(f"the {gathered.bytes} bytes received have the sha256 {found}, not {sha256}")
        packed = key.endswith(PACKED) or gathered.stored < gathered.bytes
        with self._locks[hash(key) % len(self._locks)]:  # two writers must not each remove the other's name
            self.place(key + (PACKED if packed else ""), gathered.path("packed" if packed else "plain"))
            if not key.endswith(PACKED):
                self.kind.delete(key if packed else key + PACKED)
            elif self._as_it_is(key):
                self.kind.delete(key)
        return {"key": key, "sha256": found, "bytes": gathered.bytes}

    def place(self, name, path):
        """The local file at path moved to the dock under that very name. It
        is on the disk, or held by S3, when this returns."""
        try:
            self.kind.write(name, path, move=True, durable=True)
        except (FileExistsError, NotADirectoryError, IsADirectoryError):
            raise Invalid(f"{name.removesuffix(PACKED)} cannot be a file: one of its folders is a file, or it is "
                          f"itself a folder") from None
        except OSError as error:
            if error.errno == errno.ENAMETOOLONG:
                raise Invalid(f"{name.removesuffix(PACKED)} is too long a name") from None
            raise

    def delete(self, key):
        with self._locks[hash(key) % len(self._locks)]:
            self.kind.delete(key + PACKED)
            if not key.endswith(PACKED) or self._as_it_is(key):
                self.kind.delete(key)

    # Records

    def put_record(self, key, record: dict) -> dict:
        record, data = records.sealed(record)
        with self.gather() as gathered:
            gathered.write(data)
            self.keep(key, gathered)
        return record

    def get_record(self, key) -> dict:
        for _ in range(5):
            try:
                return records.opened(key, b"".join(self.find(key).pieces()))
            except (Absent, Changed):
                continue  # replaced while it was read
        raise Unavailable(f"{key} is replaced again and again")

    # Results: a file whose first line gives the sha256 of the bytes after it and what made them

    def keep_result(self, key, gathered, made_by) -> dict:
        sha256 = gathered.close()
        with self.gather() as whole, open(gathered.path("plain"), "rb") as data:
            whole.write(f"{sha256} {made_by or ''}\n".encode())
            shutil.copyfileobj(data, whole, PIECE)
            self.keep(key, whole)
        return {"key": key, "sha256": sha256, "bytes": gathered.bytes}

    def result(self, key):
        """(a file open on the result's bytes, for the caller to close, their
        length, what made them), once they were checked against their
        sha256."""
        held = tempfile.TemporaryFile(dir=self.folder)
        try:
            for _ in range(5):
                try:
                    for piece in self.find(key).pieces():
                        held.write(piece)
                    break
                except (Absent, Changed):  # replaced while it was read
                    held.seek(0)
                    held.truncate()
            else:
                raise Unavailable(f"{key} is replaced again and again")
            held.seek(0)
            head = RESULT_HEAD.fullmatch(held.readline(1 << 20))
            if head is None:
                raise CorruptFile(f"{key} is not a result")
            start = held.tell()
            if hashlib.file_digest(held, "sha256").hexdigest() != head[1].decode():
                raise CorruptFile(f"{key} does not match its sha256")
            size = held.tell() - start
            held.seek(start)
            return held, size, head[2].decode("utf-8", "replace") or None
        except BaseException:
            held.close()
            raise
