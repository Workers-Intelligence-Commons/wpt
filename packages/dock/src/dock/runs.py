"""The logs of runs, runs/<run>/<name>, over a Store.

A file written whole is <name>.zst. A file that lines are added to is a folder
of parts, <name>/, each compressed. A part holds entries, each a line

    <time> <number> <length> <writer>

and length bytes. One request to add lines makes one part of one entry, its
number the request's sequence, so the part itself says which requests were
added, across a restart too. Parts are merged as they come and when the run
ends: a merged part, named <first time>-<last time>, starts with an empty entry
for each writer, holding its last number, then has one entry with the bytes of
all it replaces, whose parts are then removed. A part whose times lie within a
merged one's is what a stop left of that.

Only this service writes a store's runs, so it gives each entry a time later
than all those before it and the bytes of a file only ever grow at its end: a
place in them stays the same when parts are merged, and is what a cursor holds.

Files written by dock.api are read too: its entries leave the writer to the
part's name, <time>-<writer>-<number>, several writers' parts interleave by
time, and lines may still lie in one plain file, <name>.open, read after the
parts."""

import bisect
import contextlib
import hashlib
import logging
import re
import threading
import time
from compression import zstd

from .errors import CorruptFile, Invalid, MissingFile, MixedRecord, OutOfSequence
from .kinds import Absent, Changed
from .names import NAME
from .store import Kept
from .stored import PACKED, PIECE
from .transfers import downloads

RUNS = "runs/"
OPEN = ".open"
OPENED = "."  # stands for a plain file's lines where a writer is named, which no writer can be
MERGED = re.compile(r"\d{20}-\d{20}\.zst")
SMALL = 1 << 20  # stored bytes of a part read in one request, without its seek table
MERGE = 256  # parts of one request each, merged once there are so many
FILES_KEPT = 256  # files whose parts are known without listing them again
LINE = 4096  # bytes that hold an entry's first line
CURSOR = re.compile(r"(\d{1,18})(-[0-9a-f]{16})?")

log = logging.getLogger("dock")


class _Span:
    """Bytes of a file: length of them from offset in the original bytes of
    the part stored under name, or, without a name, a line's end."""

    __slots__ = ("length", "name", "offset", "small")

    def __init__(self, name, offset, length, small):
        self.name, self.offset, self.length, self.small = name, offset, length, small


class _File:
    """What a file that lines are added to is made of."""

    def __init__(self):
        self.spans, self.starts, self.size = [], [], 0
        self.last = {}  # each writer: the time and the number of its last request
        self.writer, self.cut = None, False  # who added last, and whether that ended without a line's end
        self.first = self.latest = None  # the first and the last time of its entries
        self.parts, self.left = [], []  # the names its bytes are in, and those a merge replaced and did not remove
        self.recent = []  # (name, time, writer, number) of the parts of one request added last

    def ends_a_line_first(self, writer) -> bool:
        """Whether a line another writer left cut is ended before writer's
        lines, so they start on their own."""
        return self.cut and writer != self.writer

    def seen(self, moment, writer, number):
        self.first = moment if self.first is None else min(self.first, moment)
        self.latest = moment if self.latest is None else max(self.latest, moment)
        self.last[writer] = max(self.last.get(writer, (0, 0)), (moment, number), key=lambda last: last[1])

    def add(self, writer, span, cut, whole=False):
        """whole: the bytes already hold the line's end they need first."""
        if span.length:
            if not whole and self.ends_a_line_first(writer):
                self._append(_Span(None, 0, 1, True))
            self._append(span)
            self.writer, self.cut = writer, cut

    def _append(self, span):
        self.spans.append(span)
        self.starts.append(self.size)
        self.size += span.length


class Runs:
    def __init__(self, store):
        self.store, self.kind = store, store.kind
        self._files = Kept(FILES_KEPT)
        self._locks = [threading.Lock() for _ in range(256)]

    def _lock(self, folder):
        return self._locks[hash(folder) % len(self._locks)]

    def forget(self, key):
        """The file under key was changed as a file, not as a run's."""
        if key.startswith(RUNS):
            self._files.drop(lambda folder: key.startswith(folder.removesuffix("/")))

    # Finding

    def names(self) -> list[str]:
        return self.store.folders(RUNS)

    def files(self, run) -> list[str]:
        prefix, found = f"{RUNS}{run}/", set()
        for key in self.kind.list(prefix, deep=False):
            name = key[len(prefix):]
            if name.endswith("/"):
                name = name[:-1]
            elif name.endswith(PACKED):
                name = name.removesuffix(PACKED)
            else:
                name = name.removesuffix(OPEN)
            if NAME.fullmatch(name):
                found.add(name)
        return sorted(found)

    # Reading

    def read(self, run, name, cursor=None):
        """(the bytes added since cursor as pieces, their length, the next
        cursor). A cursor is how many bytes were read; that of a file written
        whole also says which file it was, and another one is read anew."""
        parsed = None if cursor is None else CURSOR.fullmatch(cursor)
        if cursor is not None and parsed is None:
            raise Invalid(f"not a cursor: {cursor!r}")
        folder = f"{RUNS}{run}/{name}/"
        with self._lock(folder):
            file = self._file(folder)
            start = int(parsed[1]) if parsed else 0
            if file is not None:
                size, wanted = file.size, self._wanted(file, start, file.size)
        if file is None:
            try:
                stored = self.store.named(folder[:-1] + PACKED)
            except (Absent, Changed):
                raise MissingFile(f"run {run} has no file {name}") from None
            this = "-" + hashlib.sha256(stored.version.encode()).hexdigest()[:16]
            start = min(start, stored.size) if parsed and parsed[2] == this else 0
            return stored.pieces(start), stored.size - start, f"{stored.size}{this}"
        if start > size or (parsed and parsed[2]):
            raise Invalid(f"the cursor {cursor} is not one of this file")
        return _joined(self._pieces(folder, start, size, wanted)), size - start, str(size)

    def _pieces(self, folder, start, end, wanted):
        at = start
        while True:
            try:
                for data in self._fetched(wanted):
                    yield data
                    at += len(data)
                return
            except (Absent, Changed):  # merged meanwhile: the same bytes lie in another part
                with self._lock(folder):
                    self._files.drop(lambda kept: kept == folder)
                    file = self._file(folder)
                    if file is None or file.size < end:
                        raise CorruptFile(f"{folder[:-1]} was removed while it was read") from None
                    wanted = self._wanted(file, at, end)

    @staticmethod
    def _wanted(file, start, end) -> list:
        """(span, from where in it, how many bytes) of what holds the bytes
        from start to end."""
        wanted = []
        for i in range(max(0, bisect.bisect_right(file.starts, start) - 1), len(file.spans)):
            span, above = file.spans[i], file.starts[i]
            stop = min(end - above, span.length)
            for at in range(max(start - above, 0), stop, PIECE):
                wanted.append((span, at, min(PIECE, stop - at)))
            if above + span.length >= end:
                break
        return wanted

    def _fetched(self, wanted):
        if self.kind.ahead and len(wanted) > 1:
            return downloads().in_order(self._span, wanted)
        return map(self._span, wanted)

    def _span(self, wanted) -> bytes:
        span, at, length = wanted
        if span.name is None:
            return b"\n"
        data = self._part(span.name, span.small, span.offset + at, length)
        if len(data) != length:
            raise CorruptFile(f"{span.name}: ends before its lines do")
        return data

    def _part(self, name, small, start, length) -> bytes:
        """Original bytes of a part, fewer when it ends first."""
        if small:
            return self._whole(name)[start:start + length]
        stored = self.store.named(name)
        return b"".join(self.store.part(stored, min(start, stored.size), min(start + length, stored.size)))

    def _file(self, folder) -> _File | None:
        """What the file is made of, None when no line was added to it. Call
        it with the file's lock held."""
        file = self._files.get(folder)
        if file is None:
            file = self._load(folder)
            if file is not None and not any(name.endswith(OPEN) for name in file.parts):  # else dock.api may add to it
                self._files.put(folder, file)
        return file

    def _load(self, folder) -> _File | None:
        parts = [(name, size) for name, size in self.kind.walk(folder) if name.endswith(PACKED)]
        plain = folder[:-1] + OPEN
        try:
            plain_size, plain_version = self.kind.look(plain)
        except Absent:
            plain_size = None
        if not parts and plain_size is None:
            return None
        found = (downloads().in_order(self._entries, parts) if self.kind.ahead and len(parts) > 1
                 else map(self._entries, parts))
        file, entries = _File(), {}
        for (name, _), held in zip(parts, found):
            entries[name] = held
        ranges = {name: (min(entry[0] for entry in held), max(entry[0] for entry in held))
                  for name, held in entries.items() if held}
        merged = [name for name in ranges if MERGED.fullmatch(name.rsplit("/", 1)[1])]
        for name, (first, last) in ranges.items():
            if any(other != name and ranges[other][0] <= first and last <= ranges[other][1] for other in merged):
                file.left.append(name)
        ordered = sorted((entry, name) for name, held in entries.items() if name not in file.left for entry in held)
        added = set()
        for (moment, writer, number, span_at, length, cut, small), name in ordered:
            whole = MERGED.fullmatch(name.rsplit("/", 1)[1]) is not None
            if not whole and (writer, number) in added:
                continue  # sent twice: the first answer never came
            added.add((writer, number))
            file.seen(moment, writer, number)
            file.add(writer, _Span(name, span_at, length, small), cut, whole)
        file.parts = [name for name in entries if name not in file.left]
        if plain_size is not None:
            if file.last.get(OPENED, (0, 0))[1] == _number(plain_version):
                file.left.append(plain)  # merged already, and not removed
            else:
                small = plain_size <= SMALL
                cut = plain_size > 0 and self._part(plain, False, plain_size - 1, 1) != b"\n"
                file.add(OPENED, _Span(plain, 0, plain_size, small), cut)
                file.parts.append(plain)
                file.opened = _number(plain_version)
        return file

    def _entries(self, part) -> list:
        """(time, writer, number, where its bytes start, their length, whether
        they end without a line's end, whether the part is small) of each
        entry of a part."""
        name, stored = part
        small = stored <= SMALL
        if small:
            whole = self._whole(name)

            def read(start, length):
                return whole[start:start + length]
        else:
            def read(start, length):
                return self._part(name, False, start, length)
        named = name.rsplit("/", 1)[1].split("-")[1]
        entries, at = [], 0
        while line := read(at, LINE):
            head, end, _ = line.partition(b"\n")
            try:
                moment, number, length, *writer = head.decode().split(" ")
                moment, number, length = int(moment), int(number), int(length)
            except ValueError:
                end = b""
            if not end:
                raise CorruptFile(f"{name} is not on the dock's format")
            at += len(head) + 1
            cut = length > 0 and read(at + length - 1, 1) != b"\n"
            entries.append((moment, writer[0] if writer else named, number, at, length, cut, small))
            at += length
        return entries

    # Writing

    def write(self, run, name, gathered):
        """Put a file written whole in place."""
        gathered.close()
        folder = f"{RUNS}{run}/{name}/"
        with self._lock(folder):
            if self._file(folder) is not None:
                raise MixedRecord(f"lines were added to the file {name} of run {run}: it cannot be written whole")
            self.store.place(folder[:-1] + PACKED, gathered.path("packed"))

    def append(self, run, name, writer, sequence, gathered):
        """Add the lines gathered, unless this request of the writer's was
        added already."""
        gathered.close()
        folder = f"{RUNS}{run}/{name}/"
        with self._lock(folder):
            file = self._file(folder)
            if file is None:
                try:
                    self.kind.look(folder[:-1] + PACKED)
                except Absent:
                    file = _File()
                else:
                    raise MixedRecord(f"the file {name} of run {run} was written whole: no line can be added to it")
            last = file.last.get(writer, (0, 0))[1]
            if sequence <= last:
                return
            if sequence != last + 1:
                raise OutOfSequence(f"the last request of writer {writer} on this file is {last}, so {last + 1} comes "
                                    f"next, not {sequence}")
            if any(part.endswith(OPEN) for part in file.parts):
                file = self._merge(folder, file)  # its lines come before these
            moment = max(time.time_ns(), (file.latest or 0) + 1)
            part = f"{folder}{moment:020d}-{hashlib.sha256(writer.encode()).hexdigest()[:16]}-{sequence:010d}{PACKED}"
            with open(gathered.path("plain"), "rb") as lines, self.store.gather(plain=False) as entry:
                head = _head(moment, sequence, gathered.bytes, writer)
                entry.write(head)
                data = b""
                while more := lines.read(PIECE):
                    data = more
                    entry.write(data)
                entry.close()
                with self._changing(folder):
                    self.store.place(part, entry.path("packed"))
                file.seen(moment, writer, sequence)
                file.add(writer, _Span(part, len(head), gathered.bytes, entry.stored <= SMALL), data[-1:] != b"\n")
            file.parts.append(part)
            file.recent.append((part, moment, writer, sequence))
            self._files.put(folder, file)
            if len(file.recent) >= MERGE:
                try:
                    self._merge(folder, file, recent=True)
                except Exception:  # the lines are on the dock: a later request or the run's end merges them
                    log.exception("the parts of %s were not merged", folder[:-1])

    def end(self, run):
        """Merge the parts of each of the run's files into one."""
        prefix = f"{RUNS}{run}/"
        for name in self.files(run):
            folder = f"{prefix}{name}/"
            with self._lock(folder):
                file = self._file(folder)
                if file is None:
                    continue
                if len(file.parts) > 1 or file.parts[0].endswith(OPEN):
                    file = self._merge(folder, file)
                self._remove(folder, file)

    def _merge(self, folder, file, recent=False) -> _File:
        """The file, its parts (or its recent ones) merged into one."""
        if recent:
            replaced = [part for part, *_ in file.recent]
            start = next((i for i, span in enumerate(file.spans) if span.name in set(replaced)), len(file.spans))
            if start and start < len(file.spans) and file.spans[start - 1].name is None:
                start -= 1  # the line's end the first of them needs goes with them
            first, latest, last = file.recent[0][1], file.recent[-1][1], {}
            for _, moment, writer, number in file.recent:
                last[writer] = (moment, number)
        else:
            replaced, start = file.parts, 0
            first, latest, last = file.first, file.latest, dict(file.last)
            if replaced[-1].endswith(OPEN):
                latest = max(time.time_ns(), (latest or 0) + 1)
                first = latest if first is None else first
                last[OPENED] = (latest, file.opened)
        at = file.starts[start] if start < len(file.spans) else file.size
        name = f"{folder}{first:020d}-{latest:020d}{PACKED}"
        with self.store.gather(plain=False) as merged:
            for writer, (moment, number) in last.items():
                merged.write(_head(moment, number, 0, writer))
            merged.write(_head(first, 0, file.size - at, file.writer or OPENED))
            offset = merged.bytes
            for data in _joined(self._fetched(self._wanted(file, at, file.size))):
                merged.write(data)
            merged.close()
            with self._changing(folder):
                self.store.place(name, merged.path("packed"))
            small = merged.stored <= SMALL
        file.spans, file.starts = file.spans[:start], file.starts[:start]
        if file.size > at:
            file.spans.append(_Span(name, offset, file.size - at, small))
            file.starts.append(at)
        file.first, file.latest, file.last = file.first or first, latest, file.last | last
        file.parts = [part for part in file.parts if part not in set(replaced)] + [name]
        file.left += [part for part in replaced if part != name]
        file.recent = []
        self._files.put(folder, file)
        self._remove(folder, file)
        return file

    def _remove(self, folder, file):
        while file.left:
            self.kind.delete(file.left[-1])
            file.left.pop()

    @contextlib.contextmanager
    def _changing(self, folder):
        """What is known of a file is dropped when a write to it fails: the
        write may have been done all the same, and the store tells."""
        try:
            yield
        except BaseException:
            self._files.drop(lambda kept: kept == folder)
            raise

    def _whole(self, name) -> bytes:
        data = self.kind.read(name)[0]
        if not name.endswith(PACKED):
            return data
        try:
            return zstd.decompress(data)
        except zstd.ZstdError as error:
            raise CorruptFile(f"{name}: not zstd: {error}") from None


def _head(moment, number, length, writer) -> bytes:
    return f"{moment} {number} {length} {writer}\n".encode()


def _number(version) -> int:
    """A file's version as a number an entry can hold."""
    return int(hashlib.sha256(version.encode()).hexdigest()[:15], 16)


def _joined(pieces, least=1 << 20):
    """The same bytes in fewer pieces: a file has one part for each request
    that added lines."""
    held = bytearray()
    for piece in pieces:
        if not held and len(piece) >= least:
            yield piece
            continue
        held += piece
        if len(held) >= least:
            yield bytes(held)
            held.clear()
    if held:
        yield bytes(held)
