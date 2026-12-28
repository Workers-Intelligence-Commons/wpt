"""The read log of a delivery (docs/api/freight.md, "The read log"): for
each text revision the code read, bit flags that say which fields the
answers gave.

A log has a section for each snapshot it covers: the delivery's own, and
the snapshot of each input whose log joined it. A section names its depot
and its snapshot, and holds, for each depot whose numbering the texts' ids
are in (an id is that depot's name, a hyphen and a number), the revision
read and the flags at each text's number. A text of a snapshot has one
revision, so a number has one revision in a section.

In memory, a section keeps two arrays per numbering, indexed by the
number: the revision (0 where nothing was read) and the flags. Written, a
log is one line of JSON that names its sections and their numberings, then
for each numbering the numbers read (each the difference from the one
before), their revisions and their flags, as little-endian arrays, the
whole compressed with zstd. The numbers come in order, so a log that read
most of a snapshot holds runs of the same difference, which take about
nothing once compressed, and a log of a few reads holds only those. The
same reads of the same snapshot give the same bytes.

Only the reads of a text's content are credited and reached by an
erasure: the flags of CREDITED. The others are logged, and neither.

    FLAGS                         the flags, in the order of their bits
    CREDITED                      the flags of a content read
    Log()                         an empty log
        section(depot, snapshot)  the section of a snapshot, made when absent
        join(other)               another log's sections added to this one's
        reaches(texts)            whether a section read the content of one of the texts
        entries()                 every revision read: {depot, id, revision, flags, credited}
        page(start, limit)        some of them, from the one numbered start
        revisions()               how many revisions it holds, a revision once a section
        credited()                how many of them had their content read
        to_bytes(), from_bytes(data)
"""

import json
import re
from collections.abc import Iterator
from compression import zstd
from itertools import islice

import numpy as np

FORMAT = 1  # the layout of a written log
FLAGS = ("listed", "held", "content", "places", "quotes", "credits")
BIT = {name: 1 << at for at, name in enumerate(FLAGS)}
CREDITED = ("content", "places", "quotes")  # the text's content, where quotes match in it, the texts it quotes
CONTENT = sum(BIT[name] for name in CREDITED)
NUMBERED = re.compile(r"(.+)-([0-9]+)\Z")


class BadLog(ValueError):
    """Bytes that are no read log."""


def numbered(text: str) -> tuple[str, int]:
    """(the depot whose numbering the id is in, its number). ValueError for an id without one."""
    found = NUMBERED.fullmatch(text) if isinstance(text, str) else None
    if found is None:
        raise ValueError(f"{text!r} is no text's id")
    return found[1], int(found[2])


class Section:
    """What the code read of one snapshot of one depot."""

    def __init__(self, depot: str, snapshot: dict):
        self.depot, self.snapshot = depot, snapshot
        self.owners: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # owner: (revisions, flags), by number

    def _arrays(self, owner: str, number: int) -> tuple[np.ndarray, np.ndarray]:
        revisions, flags = self.owners.get(owner, (np.zeros(0, np.int64), np.zeros(0, np.uint8)))
        if number >= len(revisions):
            size = max(number + 1, 2 * len(revisions), 1024)
            revisions = np.concatenate([revisions, np.zeros(size - len(revisions), np.int64)])
            flags = np.concatenate([flags, np.zeros(size - len(flags), np.uint8)])
            self.owners[owner] = (revisions, flags)
        return revisions, flags

    def mark(self, text: str, revision: int, flag: str):
        """Set the flag of the text at that revision. ValueError for a revision other than the one marked before."""
        owner, number = numbered(text)
        revisions, flags = self._arrays(owner, number)
        if revisions[number] not in (0, revision):
            raise ValueError(f"{text} was read at revision {revisions[number]} and now at {revision}")
        revisions[number] = revision
        flags[number] |= BIT[flag]

    def revision(self, text: str) -> int | None:
        """The revision the section holds of the text, None when it holds none."""
        try:
            owner, number = numbered(text)
        except ValueError:
            return None
        revisions, _ = self.owners.get(owner, (None, None))
        if revisions is None or number >= len(revisions) or not revisions[number]:
            return None
        return int(revisions[number])

    def content_read(self, text: str) -> bool:
        """Whether the section read the content of the text: one of the flags of CREDITED is set."""
        try:
            owner, number = numbered(text)
        except ValueError:
            return False
        _, flags = self.owners.get(owner, (None, None))
        return flags is not None and number < len(flags) and bool(flags[number] & CONTENT)

    def join(self, other: "Section"):
        """Add what other read: its flags joined to this section's."""
        for owner, (revisions, flags) in other.owners.items():
            numbers = np.flatnonzero(flags)
            if not len(numbers):
                continue
            mine, held = self._arrays(owner, int(numbers[-1]))
            clash = numbers[(mine[numbers] != 0) & (mine[numbers] != revisions[numbers])]
            if len(clash):
                raise BadLog(f"{owner}-{clash[0]} is read at two revisions in the logs of one snapshot")
            mine[numbers] = revisions[numbers]
            held[numbers] |= flags[numbers]

    def read(self) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        """(owner, numbers, revisions, flags) of what was read, the owners sorted."""
        for owner in sorted(self.owners):
            revisions, flags = self.owners[owner]
            numbers = np.flatnonzero(flags)
            if len(numbers):
                yield owner, numbers, revisions[numbers], flags[numbers]


class Log:
    """A read log, its sections by (depot, snapshot id)."""

    def __init__(self):
        self.sections: dict[tuple[str, str], Section] = {}

    def section(self, depot: str, snapshot: dict) -> Section:
        """The section of the snapshot ({id, ...}) of that depot, made when the log has none."""
        key = (depot, snapshot["id"])
        if key not in self.sections:
            self.sections[key] = Section(depot, snapshot)
        return self.sections[key]

    def join(self, other: "Log"):
        """Add every section of other: one of the same snapshot joined to this log's."""
        for (depot, _), section in sorted(other.sections.items()):
            self.section(depot, section.snapshot).join(section)

    def reaches(self, texts) -> bool:
        """Whether a section read the content of one of the texts (ids): what an erasure of it reaches."""
        return any(section.content_read(text) for text in texts for section in self.sections.values())

    def entries(self) -> Iterator[dict]:
        """Every revision read, section after section: {depot, id, revision, flags (the names of those set),
        credited (whether its content was read)}."""
        yield from self._entries(0)

    def page(self, start: int, limit: int) -> list[dict]:
        """At most limit entries, from the one numbered start."""
        return list(islice(self._entries(start), limit))

    def _entries(self, start: int) -> Iterator[dict]:
        """The entries from the one numbered start."""
        for key in sorted(self.sections):
            section = self.sections[key]
            for owner, *arrays in section.read():
                skipped = min(start, len(arrays[0]))
                start -= skipped
                for number, revision, bits in zip(*(one[skipped:].tolist() for one in arrays)):
                    yield {"depot": section.depot, "id": f"{owner}-{number}", "revision": revision,
                           "flags": [name for name in FLAGS if bits & BIT[name]], "credited": bool(bits & CONTENT)}

    def revisions(self) -> int:
        """How many revisions the log holds, each once a section."""
        return sum(len(numbers) for section in self.sections.values() for _, numbers, _, _ in section.read())

    def credited(self) -> int:
        """How many revisions of the log had their content read, each once a section."""
        return sum(int(np.count_nonzero(flags & CONTENT)) for section in self.sections.values()
                   for _, _, _, flags in section.read())

    def to_bytes(self) -> bytes:
        """The log written, as the module says."""
        sections, arrays = [], []
        for key in sorted(self.sections):
            section = self.sections[key]
            owners = []
            for owner, numbers, revisions, flags in section.read():
                owners.append({"owner": owner, "count": len(numbers)})
                steps = np.diff(numbers.astype(np.int64), prepend=0)
                arrays += [steps.astype("<i8").tobytes(), revisions.astype("<i8").tobytes(),
                           flags.astype(np.uint8).tobytes()]
            sections.append({"depot": section.depot, "snapshot": section.snapshot, "owners": owners})
        head = json.dumps({"format": FORMAT, "flags": list(FLAGS), "sections": sections}, sort_keys=True,
                          ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return zstd.compress(b"".join([head, b"\n", *arrays]))

    @classmethod
    def from_bytes(cls, data: bytes) -> "Log":
        """The log those bytes hold. BadLog for bytes that are no log of this FORMAT."""
        try:
            raw = zstd.decompress(data)
            line, _, rest = raw.partition(b"\n")
            head = json.loads(line)
        except (zstd.ZstdError, ValueError):
            raise BadLog("bytes that are no read log") from None
        if not isinstance(head, dict) or head.get("format") != FORMAT or head.get("flags") != list(FLAGS):
            raise BadLog(f"a read log of another format: {line[:200]!r}")
        log, at = cls(), 0
        for found in head["sections"]:
            section = log.section(found["depot"], found["snapshot"])
            for one in found["owners"]:
                count = one["count"]
                steps = np.frombuffer(rest, "<i8", count, at)
                revisions = np.frombuffer(rest, "<i8", count, at + 8 * count)
                flags = np.frombuffer(rest, np.uint8, count, at + 16 * count)
                at += 17 * count
                numbers = np.cumsum(steps)
                mine, held = section._arrays(one["owner"], int(numbers[-1]) if count else 0)
                mine[numbers], held[numbers] = revisions, flags
        if at != len(rest):
            raise BadLog("a read log whose arrays do not match its head")
        return log
