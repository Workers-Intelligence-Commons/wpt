"""One stored file, read as it was when it was found: a file replaced
meanwhile raises Changed, so a reader never gets bytes of two files."""

import functools
from compression import zstd

from . import blocks
from .errors import CorruptFile
from .kinds import Changed
from .transfers import downloads

PACKED = ".zst"  # the end of the key of a file kept compressed
TAIL = 64 << 10  # bytes read at a compressed file's end for its seek table: the whole table up to 8,000 frames
PART = 64 << 20  # bytes of one request to a kind whose requests wait, stored or original, whichever is more
PIECE = 8 << 20  # bytes a reader gets at once, and of one read of a kind that answers at once


class Stored:
    def __init__(self, kind, name, packed=None):
        """The file a kind holds under name now, compressed when packed, or
        when name says so. Absent, or CorruptFile when it is not in its
        format."""
        self.kind, self.name = kind, name
        self.packed = name.endswith(PACKED) if packed is None else packed
        self.stored, self.version = kind.look(name)
        self._end = b""  # the file's last bytes, once read for its seek table

    @functools.cached_property
    def table(self) -> blocks.SeekTable:
        try:
            self._end = self.raw(max(0, self.stored - TAIL), TAIL)
            table = blocks.SeekTable.parse(self._end)
            if isinstance(table, int):
                if table > self.stored:
                    raise blocks.BadTable("shorter than its seek table")
                table = blocks.SeekTable.parse(self.raw(self.stored - table, table))
        except blocks.BadTable as error:
            raise CorruptFile(f"{self.name}: {error}") from None
        return table

    @property
    def size(self) -> int:
        """The original bytes' length."""
        return self.table.size if self.packed else self.stored

    @property
    def framed(self) -> int:
        """The length of a compressed file without its seek table: as it is,
        what any zstd reader takes."""
        return self.table.stored[-1]

    def raw(self, start, length) -> bytes:
        """Stored bytes."""
        length = min(length, self.stored - start)
        if length <= 0:
            return b""
        if (held := start - (self.stored - len(self._end))) >= 0:
            return self._end[held:held + length]
        data, version = self.kind.read(self.name, start, length)
        if version != self.version:
            raise Changed(self.name)
        if len(data) != length:
            raise CorruptFile(f"{self.name}: ends before its {self.stored} bytes")
        return data

    def frames(self, first, last) -> bytes:
        """The original bytes of frames first to last."""
        starts = self.table.stored
        data = self.raw(starts[first], starts[last + 1] - starts[first])
        return b"".join(self.frame(i, data[starts[i] - starts[first]:starts[i + 1] - starts[first]])
                        for i in range(first, last + 1))

    def frame(self, number, data) -> bytes:
        """The original bytes of a frame whose stored bytes are data."""
        try:
            frame = zstd.decompress(data)
        except zstd.ZstdError as error:
            raise CorruptFile(f"{self.name}: frame {number} is not zstd: {error}") from None
        if len(frame) != self.table.sizes[number][1]:
            raise CorruptFile(f"{self.name}: frame {number} holds {len(frame)} bytes, "
                              f"not {self.table.sizes[number][1]}")
        return frame

    def pieces(self, start=0, end=None):
        """The original bytes from start to end (None: the last), in pieces of
        at most PIECE bytes."""
        end = self.size if end is None else end
        if not self.packed:
            yield from self.raw_pieces(start, end)
            return
        found = self.table.frames(start, end - start)
        groups, group, sizes = [], [], [0, 0]
        for i in found:
            group.append(i)
            sizes = [held + size for held, size in zip(sizes, self.table.sizes[i])]
            if max(sizes) >= self._part:
                groups.append((group[0], group[-1]))
                group, sizes = [], [0, 0]
        if group:
            groups.append((group[0], group[-1]))
        at = self.table.original[found[0]] if found else 0
        for data in self._fetched(lambda group: self.frames(*group), groups):
            yield from _cut(memoryview(data)[max(0, start - at):end - at])
            at += len(data)

    def raw_pieces(self, start, end):
        """Stored bytes from start to end, in pieces of at most PIECE bytes."""
        parts = [(at, min(self._part, end - at)) for at in range(start, end, self._part)]
        for data in self._fetched(lambda part: self.raw(*part), parts):
            yield from _cut(memoryview(data))

    @property
    def _part(self) -> int:
        return PART if self.kind.ahead else PIECE

    def _fetched(self, fetch, parts):
        """Several at once from a kind whose requests wait."""
        return downloads().in_order(fetch, parts) if self.kind.ahead and len(parts) > 1 else map(fetch, parts)


def _cut(data):
    for at in range(0, len(data), PIECE):
        yield data[at:at + PIECE]
