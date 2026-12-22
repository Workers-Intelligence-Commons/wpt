"""The purity groups job (wpt_corpus.jobs): what to remove from every
plain text, from the deliveries of the purity job (wpt_corpus.purity_job)
on each slice, its inputs. Its module imports only what the job needs, so
the code a request sends for it, and the delivery key, covers that code
alone (wpt_corpus.code). Nothing it finds is written to the depot: the
removal is made later, as changes of the texts' content.

First, each piece of a repository whose slice did not find the file it
begins in gets it from the pieces before it (purity.openings): every later
step reads the inputs' lines as if their slice had found it. The paragraphs
of a patch found so take part in no step, as those of any patch.

Steps 1 to 4 group the near-duplicate paragraphs; 5 and 6 decide what
goes:

1. Exact: the paragraphs whose words are the same share an exact key;
   only each set's first paragraph (the least index) goes on, and the
   others, its copies, follow it into its group (step 4) at its
   similarity with the centre.
2. Buckets: the paragraphs that go on, by the value of each LSH band; a
   bucket of two or more makes the pairs to check (groups.bucket_pairs).
3. Check: each pair to check, once, its two paragraphs read again from the
   snapshot and the Jaccard similarity of their shingles measured; a pair
   at THRESHOLD or above is kept. No pair is kept on its signatures alone.
   The pairs join the paragraphs into parts (groups.components), packed
   into partitions of about SET_BYTES of shingles (groups.packed), so the
   two paragraphs of a pair always share a partition. Every text a pair
   needs is then read once, input after input: a whole text as the span of
   its one paragraph wanted, or whole for several; a piece whole. The
   passages its slice cut are blanked first, as the slice blanked them
   before signing (from the inputs' passages): a pair is measured on the
   text its paragraphs were signed on. The
   shingles of its paragraphs wanted are found on worker processes and put
   in the job's store by partition (groups.Sets); then each partition's
   shingles are read back at once and its pairs measured on worker
   processes, CHECK_PAIRS at a time. Where each paragraph lies is read from
   the inputs' locations, and kept in the job's store as numbers.
4. Groups around a centre (groups.centred): greedily, the paragraph with
   the most exact copies and partners not yet in a group (the least index
   among equal ones) becomes a centre and takes those partners, with their
   copies; then again among those left. So every member is at THRESHOLD or
   more with its centre (its exact copies at 1), and no chain of pairs
   joins paragraphs far apart. A paragraph whose partners all went to
   other groups, with no copy, is left in no group, and counted. Each
   group is named by its centre's index, and keeps one member: one of a
   file of a repository's last state first, then one of the oldest text
   (the least number of its id), then the longest, then the least index
   (_priority). Every other member goes, as `duplicate`.
5. Commits (wpt_corpus.purity.commits): of each file of a repository's
   last state, the block of the commit that last changed it is kept, with
   that commit's header, message and diffstat; the commit's blocks of
   other files, and the patch of every other commit, go as `history`.
   Every message stays.
6. Removal: each input's passages, history and locations read again side
   by side, entry by entry: what the rules cut goes under the rule's name,
   except inside a kept commit's patch, and each character goes once. A
   file of code is never cut in places, which would leave code that no
   longer works (_CodeFiles): it goes whole, as `duplicate`, when the
   paragraphs that go hold more than half of its paragraphs' characters,
   over every piece it spans, and none of them is the one its group keeps;
   it stays whole with its copies otherwise.

A paragraph's index is its place among the kept paragraphs of every
input, the inputs taken in the order of their names. Steps 1 and 2 sort
their rows a partition at a time, the partitions put in the job's store,
a file on the freight's disk (groups.Spill): so the memory the job takes
follows a partition's rows, and a partition's shingles (SET_BYTES), more
than the whole depot's. The pairs to check are kept the same way, by the
index of their first paragraph; the check holds every pair to check as
two 32-bit places.

Each long step tells how far it is in the job's log (_Progress), at most
every LOG_SECONDS: done and total, the rate, and when it should end. The
log alone hears of the clock: what the job asks and answers never does.

The job takes no setting. Its inputs must all be made with the same
parameters (paragraphs.parameters). It writes:

    members.jsonl     one line per paragraph in a group, in order of index: {group, index, id, revision, piece,
                      start, end, similarity}; group is the index of its centre, similarity the paragraph's with it
    pairs.jsonl       one line per kept pair whose two paragraphs are in one group, by group: {group, first, second,
                      similarity, exact}; first and second are indexes of members.jsonl, exact when their words
                      are the same
    remove.jsonl      one line per entry with something to remove, in the inputs' order: {id, revision, piece,
                      remove [[start, end, reason]]}, sorted, the characters from the start of the piece or text
    summary.json      {parameters, threshold, counts, genres}; genres: {genre: {characters, removed {reason:
                      characters}, kept}}
    summary.md        what stays of each genre, then the counts as tables
    samples.md        of each rule that cuts and each genre, passages drawn at random among every input's, with the
                      text around them (wpt_corpus.purity.samples): what to read before trusting the run

    groups        the program's entry
    groups_job    what the job answers
"""

import bisect
import io
import json
import math
import sys
import time
from collections import deque
from datetime import datetime, timedelta

import numpy as np

from . import exchange
from .duplicates import groups as grouping
from .duplicates.paragraphs import BANDS, COLUMNS, SIZES, THRESHOLD, empty_counts, parameters, wanted_shingles
from .noise.regions import merged as merged_spans
from .purity import commits as kept_commits
from .purity.openings import Openings
from .purity.samples import Samples
from .purity.slice import GENRES
from .purity_job import (COUNTS, HISTORY, LOCATIONS, PASSAGES, SAMPLES, SIGNATURES, SUMMARY,
                         _merged_paragraphs as merged)
from .slices import checked, items, worked

try:
    import resource
except ImportError:  # Windows: the peak memory goes unsaid
    resource = None

TABLE, MEMBERS, PAIRS, REMOVE, SAMPLES_TABLE = (
    "summary.md", "members.jsonl", "pairs.jsonl", "remove.jsonl", "samples.md")
PARTITION_BYTES = 256 << 20  # about the bytes of rows a partition holds, which the job sorts at once
BANDS_AT_ONCE = 4  # the bands whose rows are bucketed in one pass over the inputs
CHECK_PAIRS = 1 << 17  # the pairs one worker's item of the check measures, with the shingles of their paragraphs
SET_BYTES = 2 << 30  # about the bytes of shingles a partition of the check holds: a paragraph's, about its characters
LOG_SECONDS = 60.0  # the least seconds between two lines of a step's progress in the job's log
READ_AHEAD = 64  # the reads of the check asked before the first is read
SHOWN = 20  # the paragraphs read back with no shingle the log names
SIMILARITIES = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)  # the least similarity of each row of the checked pairs
GROUP_SIZES = (2, 3, 10, 100, 1000)  # the least paragraphs of each row of the groups' sizes
WRITE_PAIRS = 1 << 23  # the pairs, or members, counted at once when the groups are written
FILED = 1  # the flag of a paragraph of a file of a repository's last state
LENGTHS = (1 << 29) - 1  # the longest length a priority tells apart
REASONS = ("history", "duplicate")  # the reasons to remove a passage that are no rule's


def groups():
    """The purity groups job."""
    sys.exit(exchange.run(groups_job))


class _Inputs:
    """The slices' deliveries, in the order of their names: each one's kept paragraphs numbered from offsets[n]."""

    def __init__(self, freight):
        self.freight, self.names = freight, sorted(freight.inputs)
        if not self.names:
            raise ValueError("the groups job gathers the paragraphs of its inputs, and the request names none")
        self.summaries, self.parameters, self._indexed = [], None, set()
        self.genres = {name: [0, 0, 0] for name in GENRES}
        told = _Progress(freight, "inputs: summaries read", len(self.names), "inputs")
        for name in self.names:
            told.add()
            held = json.loads(freight.input(name, SUMMARY))
            made_with = held.get("parameters")
            if not isinstance(made_with, dict) or made_with != parameters(made_with.get("run_words")):
                raise ValueError(f"the input {name} was made with other parameters than this job's: make it again")
            if self.parameters not in (None, made_with):
                raise ValueError(f"the input {name} was made with other parameters than the inputs before it")
            self.parameters = made_with
            self.summaries.append(held["paragraphs"])
            for name_, tally in held["genres"].items():
                self.genres[name_] = [have + one for have, one in zip(self.genres[name_], tally)]
        told.end()
        self.offsets = np.concatenate([[0], np.cumsum([one["kept"] for one in self.summaries])]).astype(np.int64)
        self.total = int(self.offsets[-1])
        self.openings = Openings()
        self.crossing = []  # the parts of the files of code that go on over pieces, gathered by _where
        told = _Progress(freight, "openings: histories read", len(self.names), "inputs")
        for name in self.names:
            for line in io.BytesIO(freight.input(name, HISTORY)):  # line by line: no list of every line
                self.openings.add(json.loads(line))
            told.add()
        told.end()
        self.openings.settle()

    def apart(self) -> np.ndarray:
        """Whether each paragraph lies in a patch its slice did not know for one (purity.openings), once the
        locations of every input are read."""
        found = np.zeros(self.total, dtype=bool)
        told = _Progress(self.freight, "openings: locations read", len(self.names), "inputs")
        for at in range(len(self.names)):
            self._where(at)
            found[self.offsets[at]:self.offsets[at + 1]] = np.frombuffer(
                self.freight.get(f"where.{at}.apart"), dtype=bool)
            told.add()
        told.end()
        return found

    def signatures(self):
        """(the index of its first paragraph, its signature rows) of each input, in order."""
        for at, name in enumerate(self.names):
            rows = np.frombuffer(self.freight.input(name, SIGNATURES), dtype="<u8").reshape(-1, COLUMNS)
            if len(rows) != self.summaries[at]["kept"]:
                raise ValueError(f"the input {name} holds {len(rows)} signatures and says it kept "
                                 f"{self.summaries[at]['kept']}")
            yield int(self.offsets[at]), rows.astype(np.uint64)

    def _where(self, at: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, bytes, np.ndarray]:
        """(the entry of each paragraph of the input at, each one's start, each one's end, the entries as lines of
        JSON [id, revision, piece], where each line begins): read from its locations once, then kept in the job's
        store, so each later chunk of the check reads numbers, not JSON."""
        name = f"where.{at}"
        if at not in self._indexed:
            owner, spans, lines, flags, apart = [], [], [], [], []
            for number, line in enumerate(self.freight.input(self.names[at], LOCATIONS).decode("utf-8").splitlines()):
                held = self.openings.locations(json.loads(line))
                for part in held["code"]:
                    if part[5] or part[6]:
                        low, high = part[2:4] if part[2] >= 0 else (0, -1)
                        first = int(self.offsets[at]) + len(spans) + low
                        self.crossing.append((_entry_key(held), part, first, np.array(
                            [end - start for start, end in held["spans"][low:high + 1]], dtype=np.int64)))
                begin, stop = self.openings.patch(held) or (0, 0)
                apart += [begin <= start < stop for start, _ in held["spans"]]
                owner += [number] * len(held["spans"])
                spans += held["spans"]
                lines.append(json.dumps([held["id"], held["revision"], held["piece"]], ensure_ascii=False))
                flag = [GENRES.index(held["genre"]) << 1] * len(held["spans"])
                for first, last in held["files"]:
                    for place in range(first, last + 1):
                        flag[place] |= FILED
                flags += flag
            entries = [one.encode("utf-8") + b"\n" for one in lines]
            offsets = np.concatenate([[0], np.cumsum([len(one) for one in entries])]).astype("<i8")
            numbers = np.concatenate([[len(owner), len(entries)], owner, np.array(spans, dtype="<i8").reshape(-1, 2)
                                      .T.ravel() if spans else [], offsets]).astype("<i8")
            self.freight.put(name, data=numbers.tobytes())
            self.freight.put(name + ".entries", data=b"".join(entries))
            self.freight.put(name + ".flags", data=np.array(flags, dtype=np.uint8).tobytes())
            self.freight.put(name + ".apart", data=np.array(apart, dtype=bool).tobytes())
            self._indexed.add(at)
        numbers = np.frombuffer(self.freight.get(name), dtype="<i8")
        count, entries = int(numbers[0]), int(numbers[1])
        owner, starts, ends = (numbers[2 + part * count:2 + (part + 1) * count] for part in range(3))
        offsets = numbers[2 + 3 * count:2 + 3 * count + entries + 1]
        return owner, starts, ends, self.freight.get(name + ".entries"), offsets

    def flags(self, at: int) -> np.ndarray:
        """The flags of each paragraph of the input at: FILED for one of a repository's last state, and its genre's
        place in GENRES shifted by one."""
        self._where(at)
        return np.frombuffer(self.freight.get(f"where.{at}.flags"), dtype=np.uint8)

    def located(self, wanted: np.ndarray):
        """(index, (id, revision, piece), start, end) of each index of wanted (sorted, distinct), in order."""
        for at in range(len(self.names)):
            low, high = self.offsets[at], self.offsets[at + 1]
            begin, end = np.searchsorted(wanted, [low, high])
            if begin == end:
                continue
            owner, starts, ends, entries, offsets = self._where(at)
            local = (wanted[begin:end] - low).astype(np.int64)
            named = {}
            for number in np.unique(owner[local]).tolist():
                named[number] = tuple(json.loads(entries[offsets[number]:offsets[number + 1]]))
            for index, place in zip(wanted[begin:end].tolist(), local.tolist()):
                yield index, named[int(owner[place])], int(starts[place]), int(ends[place])


def _bits(rows: int, width: int) -> int:
    """The bits of a key that name its partition, for rows of width values: about PARTITION_BYTES a partition."""
    return max(0, math.ceil(math.log2(max(rows * width * 8 / PARTITION_BYTES, 1))))


def _index_type(total: int):
    """The narrowest unsigned type that holds every index of total paragraphs: what the grouping's arrays hold."""
    return np.uint32 if total <= 1 << 32 else np.uint64


def _partition(keys: np.ndarray, bits: int) -> np.ndarray:
    return (keys >> np.uint64(64 - bits)).astype(np.int64) if bits else np.zeros(len(keys), dtype=np.int64)


class _Steps:
    """How long each step took, and the most memory the job's own process held by its end (its workers' left out):
    told in the job's log, never in what it answers, which the same snapshot makes the same."""

    def __init__(self, freight):
        self.freight, self.last = freight, time.monotonic()

    def said(self, step: str, text: str):
        now = time.monotonic()
        peak = "" if resource is None else \
            f", peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f} MiB"  # KiB on Linux
        self.freight.log(f"{step}: {text} ({now - self.last:.1f} s{peak})")
        self.last = now


def _span(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds // 60 % 60:02d}"
    return f"{seconds // 60} min {seconds % 60:02d}"


class _Progress:
    """How far a long step is, told in the job's log at most every LOG_SECONDS and once at its end: done of total
    units, the rate since the line before, and when the step should end at that rate; also(), when given, adds its
    text. Told in the log alone: no call of the job depends on the clock."""

    def __init__(self, freight, step: str, total: int, unit: str, also=None):
        self.freight, self.step, self.total, self.unit, self.also = freight, step, total, unit, also
        self.done, self.began = 0, time.monotonic()
        self.last, self.last_done = self.began, 0

    def add(self, done: int = 1):
        self.done += done
        now = time.monotonic()
        if now - self.last >= LOG_SECONDS:
            self._said(now)

    def end(self):
        self._said(time.monotonic(), ended=True)

    def _said(self, now: float, ended: bool = False):
        share = f" ({self.done / self.total:.1%})" if self.total else ""
        text = f"{self.step}: {self.done:,} of {self.total:,} {self.unit}{share}"
        if ended:
            text += f", in {_span(now - self.began)}"
        else:
            rate = (self.done - self.last_done) / max(now - self.last, 1e-9)
            text += f", {rate:,.1f} {self.unit}/s"
            if rate > 0 and self.total > self.done:
                left = (self.total - self.done) / rate
                text += f", end about {datetime.now() + timedelta(seconds=left):%Y-%m-%d %H:%M} ({_span(left)} left)"
        if self.also is not None:
            text += f", {self.also()}"
        self.freight.log(text)
        self.last, self.last_done = now, self.done


def _exact(freight, inputs: _Inputs, counts: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(head, copy) of each exact copy, in order of copy, the head its set's first paragraph (the least index), both
    of the narrowest type that holds every index (_index_type), and whether each paragraph is one that does not go
    on (a copy, or one of a patch found late)."""
    dropped = inputs.apart()
    counts["set_apart"] = int(dropped.sum())
    bits = _bits(inputs.total, 3)
    spill = grouping.Spill(freight.put, freight.get, "exact", 1 << bits, 3)
    told = _Progress(freight, "exact: signatures read", len(inputs.names), "inputs")
    for offset, rows in inputs.signatures():
        going = ~dropped[offset:offset + len(rows)]
        index, rows = np.arange(offset, offset + len(rows), dtype=np.uint64)[going], rows[going]
        spill.add(_partition(rows[:, 0], bits), np.column_stack([rows[:, 0], rows[:, 1], index]))
        told.add()
    spill.flush()
    told.end()
    copies, heads = [], []
    sets = 0
    told = _Progress(freight, "exact: partitions sorted", spill.partitions, "partitions")
    for at in range(spill.partitions):
        told.add()
        rows = spill.read(at)
        rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
        begins, ends = grouping.runs(rows[:, :2])
        if not len(begins):
            continue
        sets += len(begins)  # a set's rows share a key, so they lie in one partition
        sizes = ends - begins
        places = np.repeat(begins + 1, sizes - 1) + np.arange(int((sizes - 1).sum())) - np.repeat(
            np.cumsum(sizes - 1) - (sizes - 1), sizes - 1)
        copies.append(rows[places, 2])
        heads.append(np.repeat(rows[begins, 2], sizes - 1))  # each set's first: the least index, so below its copies
        dropped[rows[places, 2].astype(np.int64)] = True
        del rows
    told.end()
    kind = _index_type(inputs.total)
    copies = np.concatenate(copies).astype(kind) if copies else np.zeros(0, dtype=kind)
    heads = np.concatenate(heads).astype(kind) if heads else np.zeros(0, dtype=kind)
    order = np.argsort(copies, kind="stable")
    copies, heads = copies[order], heads[order]
    del order
    counts["exact_sets"] = sets
    counts["exact_copies"] = len(copies)
    return heads, copies, dropped


def _candidates(freight, inputs: _Inputs, dropped: np.ndarray, counts: dict) -> grouping.Spill:
    """The pairs to check, each once in some partition of the Spill it returns, rows [first, second], the partition
    that of first's place among every index."""
    pair_bits = _bits(inputs.total * BANDS, 2)
    pairs = grouping.Spill(freight.put, freight.get, "pairs", 1 << pair_bits, 2)
    bits = _bits(inputs.total * BANDS_AT_ONCE, 2)
    spill = grouping.Spill(freight.put, freight.get, "band", 1 << bits, 2)
    buckets = 0
    for low in range(0, BANDS, BANDS_AT_ONCE):
        bands = f"bands {low + 1} to {min(low + BANDS_AT_ONCE, BANDS)} of {BANDS}"
        spill.reset()
        told = _Progress(freight, f"buckets, {bands}: signatures read", len(inputs.names), "inputs")
        for offset, rows in inputs.signatures():
            going = ~dropped[offset:offset + len(rows)]
            index = np.arange(offset, offset + len(rows), dtype=np.uint64)[going]
            for band in range(low, min(low + BANDS_AT_ONCE, BANDS)):
                keys = rows[going, 2 + band]
                spill.add(_partition(keys, bits), np.column_stack([keys, index]))
            told.add()
        spill.flush()
        told.end()
        told = _Progress(freight, f"buckets, {bands}: partitions sorted", spill.partitions, "partitions")
        for at in range(spill.partitions):
            told.add()
            rows = spill.read(at)
            rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
            begins, ends = grouping.runs(rows[:, 0])
            buckets += len(begins)
            first, second = grouping.bucket_pairs(rows[:, 1], begins, ends)
            if len(first):
                place = ((first * np.uint64(1 << pair_bits)) // np.uint64(max(inputs.total, 1))
                         if pair_bits else np.zeros(len(first), dtype=np.uint64))
                pairs.add(place.astype(np.int64), np.column_stack([first, second]))
        told.end()
    pairs.flush()
    counts["buckets"] = buckets
    return pairs


def _contents(freight, reads: list, spent: dict):
    """(its indexes, content, spans, cuts) of each read of reads, in order, READ_AHEAD reads asked before the first
    is read. A read is (entry, [(index, start, end)], cuts): a whole text with one paragraph wanted is read as that
    span alone, its span then its whole content and its cuts moved to it; a piece, or a whole text with several, is
    read whole once."""
    asked = deque()

    def given(entry, wanted, cuts, later):
        content = later()
        spent["bytes"] += len(content)
        if entry[2] is None and len(wanted) == 1:
            ((index, start, end),) = wanted
            inside = [(max(low, start) - start, min(high, end) - start) for low, high in cuts
                      if low < end and high > start]
            return (index,), content, [[0, end - start]], inside
        return tuple(index for index, _, _ in wanted), content, [[start, end] for _, start, end in wanted], cuts

    for entry, wanted, cuts in reads:
        spent["reads"] += 1
        if entry[2] is None and len(wanted) == 1:
            later = freight.content_later(entry[0], entry[1], span=[wanted[0][1], wanted[0][2]])
        else:
            later = freight.content_later(entry[0], entry[1], piece=entry[2])
        asked.append((entry, wanted, cuts, later))
        if len(asked) > READ_AHEAD:
            yield given(*asked.popleft())
    while asked:
        yield given(*asked.popleft())


def _gathered(freight, pairs: grouping.Spill, total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the paragraphs of the pairs to check, their indexes sorted and distinct; each pair's first and second as
    places among them), each pair once, in order of (first, second), of total paragraphs in all: the pairs' Spill
    read twice, once to find the paragraphs, then to place them."""
    told = _Progress(freight, "check: paragraphs of the pairs found", pairs.partitions, "partitions")
    seen = np.zeros(total, dtype=bool)
    for at in range(pairs.partitions):
        seen[pairs.read(at).ravel().astype(np.int64)] = True
        told.add()
    told.end()
    nodes = np.flatnonzero(seen).astype(np.int64)
    del seen
    small = np.int32 if len(nodes) < 2 ** 31 - 1 else np.int64
    told = _Progress(freight, "check: pairs placed", pairs.partitions, "partitions")
    firsts, seconds = [], []
    for at in range(pairs.partitions):
        rows = pairs.read(at)
        if len(rows):
            rows = np.unique(rows, axis=0)
            firsts.append(np.searchsorted(nodes, rows[:, 0].astype(np.int64)).astype(small))
            seconds.append(np.searchsorted(nodes, rows[:, 1].astype(np.int64)).astype(small))
        del rows
        told.add()
    told.end()
    if not firsts:
        return nodes, np.zeros(0, dtype=small), np.zeros(0, dtype=small)
    return nodes, np.concatenate(firsts), np.concatenate(seconds)


def _texts_of(inputs: _Inputs, nodes: np.ndarray, told: "_Progress | None" = None):
    """For each input, in order, that holds a paragraph of nodes (indexes, sorted): (its place among the inputs, the
    places among nodes of its paragraphs there, the start, end and entry number of each); told counts the inputs."""
    for at in range(len(inputs.names)):
        begin, end = np.searchsorted(nodes, inputs.offsets[at:at + 2])
        if begin < end:
            owner, starts, ends, entries, offsets = inputs._where(at)
            local = nodes[begin:end] - inputs.offsets[at]
            yield at, np.arange(begin, end), starts[local], ends[local], owner[local], entries, offsets
        if told is not None:
            told.add()


def _reads(freight, inputs: _Inputs, nodes: np.ndarray, told: "_Progress"):
    """Each read of the check, input after input, the entries of an input in order: (entry, [(index, start, end)],
    cuts), entry [id, revision, piece] as a tuple, of the paragraphs of nodes (indexes, sorted) it holds, cuts the
    passages of its slice's rules that cut (merged) that reach one of them: the check blanks them, as the slice did
    before signing; told counts the inputs."""
    for at, places, starts, ends, owner, entries, offsets in _texts_of(inputs, nodes, told):
        edges = np.concatenate([[0], np.flatnonzero(np.diff(owner)) + 1, [len(owner)]])  # owner is in order
        indexes, starts, ends = nodes[places].tolist(), starts.tolist(), ends.tolist()
        wanted = {}
        for low, high in zip(edges[:-1].tolist(), edges[1:].tolist()):
            number = int(owner[low])
            entry = tuple(json.loads(entries[offsets[number]:offsets[number + 1]]))
            wanted[entry] = list(zip(indexes[low:high], starts[low:high], ends[low:high]))
        cuts = _cuts(freight, inputs.names[at], wanted)
        for entry, paragraphs in wanted.items():
            yield entry, paragraphs, cuts.get(entry, [])


def _cuts(freight, name: str, wanted: dict) -> dict:
    """{entry: the passages its slice's rules cut (merged) that reach one of its paragraphs wanted}, of the entries
    of wanted ({entry: [(index, start, end)]}) of the input name, read line by line from its passages."""
    found = {}
    for line in io.BytesIO(freight.input(name, PASSAGES)):
        one = json.loads(line)
        paragraphs = wanted.get(_entry_key(one))
        if paragraphs is None:
            continue
        spans = sorted((start, end) for _, start, end in paragraphs)
        reach = [(start, end) for _, start, end in one["passages"] if _reaches(spans, start, end)]
        if reach:
            found[_entry_key(one)] = merged_spans(reach)
    return found


def _reaches(spans: list, start: int, end: int) -> bool:
    """Whether [start, end) meets one of spans (sorted by start, not overlapping)."""
    place = bisect.bisect_right(spans, (end,)) - 1  # the last span that begins before end
    return place >= 0 and spans[place][1] > start


def _measured(freight, sets: grouping.Sets, part: np.ndarray, component: np.ndarray, first: np.ndarray,
              second: np.ndarray):
    """(the places in first and second of some pairs, their similarities), until every pair is measured: partition
    after partition of sets, the shingles of a partition read back at once, its pairs taken part after part (component
    names each paragraph's) and measured on worker processes, CHECK_PAIRS pairs an item, each item with the shingles
    of its own paragraphs."""
    taken_of = deque()

    def batches():
        for at in range(sets.partitions):
            chosen = np.flatnonzero(part[first] == at)
            if not len(chosen):
                continue
            places, starts, ends, values = sets.read(at)
            chosen = chosen[np.argsort(component[first[chosen]], kind="stable")]  # a part's pairs together
            for low in range(0, len(chosen), CHECK_PAIRS):
                taken = chosen[low:low + CHECK_PAIRS]
                one, two = first[taken], second[taken]
                wanted, inverse = np.unique(np.concatenate([one, two]), return_inverse=True)
                held = np.searchsorted(places, wanted)
                sizes = ends[held] - starts[held]
                local = np.concatenate([[0], np.cumsum(sizes)])
                picked = np.repeat(starts[held] - local[:-1], sizes) + np.arange(local[-1])
                taken_of.append(taken)
                yield inverse[:len(one)], inverse[len(one):], local, values[picked]
            del places, starts, ends, values

    for measured in worked(grouping.similarities, batches(), freight.threads, "duplicates check workers"):
        yield taken_of.popleft(), measured


def _checked(freight, inputs: _Inputs, pairs: grouping.Spill, counts: dict) -> tuple:
    """(first, second, similarity) of the pairs to check whose similarity is THRESHOLD or above, in order of (first,
    second), first and second of the narrowest type that holds every index (_index_type); counts gets how many were
    checked and the rows of their similarities."""
    clock = time.monotonic()
    nodes, first, second = _gathered(freight, pairs, inputs.total)
    freight.log(f"check: {len(first):,} pairs of {len(nodes):,} paragraphs ({time.monotonic() - clock:.1f} s)")
    clock = time.monotonic()
    component = grouping.components(first, second, len(nodes))
    parts, component = np.unique(component, return_inverse=True)
    freight.log(f"check: {len(parts):,} parts joined by the pairs ({time.monotonic() - clock:.1f} s)")
    clock = time.monotonic()
    lengths = np.zeros(len(nodes), dtype=np.int64)
    told = _Progress(freight, "check: paragraphs measured", len(inputs.names), "inputs")
    reads = 0
    for _, places, starts, ends, owner, _, _ in _texts_of(inputs, nodes, told):
        lengths[places] = ends - starts
        reads += int(np.count_nonzero(np.diff(owner))) + 1
    told.end()
    part = grouping.packed(np.bincount(component, weights=lengths, minlength=len(parts)), SET_BYTES)
    partitions = int(part.max()) + 1 if len(part) else 0
    part = part[component].astype(np.int32)  # each paragraph's partition
    freight.log(f"check: {reads:,} texts to read, about {int(lengths.sum()):,} characters of paragraphs in "
                f"{partitions:,} partitions ({time.monotonic() - clock:.1f} s)")
    del lengths, parts
    sets = grouping.Sets(freight.put, freight.get, "sets", partitions)
    spent = {"reads": 0, "bytes": 0}
    told = _Progress(freight, "check: texts read", reads, "texts", lambda: (
        f"{spent['bytes'] / 1e9:,.1f} GB read, {spent['bytes'] / 1e6 / max(time.monotonic() - began, 1e-9):,.1f} "
        "MB/s on average"))
    began = time.monotonic()
    inputs_told = _Progress(freight, "check: inputs read", len(inputs.names), "inputs")
    shingleless, shown = 0, []  # paragraphs read back with no shingle, though signed with MIN_WORDS words or more
    for done in worked(wanted_shingles, items(_contents(freight, _reads(freight, inputs, nodes, inputs_told), spent)),
                       freight.threads, "duplicates check workers"):
        for indexes, found in done:
            places = np.searchsorted(nodes, np.array(indexes, dtype=np.int64))
            for place, one in zip(places.tolist(), found):
                sets.add(int(part[place]), place, one)
                if not len(one):
                    shingleless += 1
                    if len(shown) < SHOWN:
                        shown.append(int(nodes[place]))
            told.add()
    sets.flush()
    inputs_told.end()
    told.end()
    counts["shingleless"] = shingleless
    if shingleless:
        freight.log(f"check: {shingleless:,} paragraphs read back with no shingle, among them: " + "; ".join(
            f"{entry[0]} revision {entry[1]} piece {entry[2]} [{start}, {end}]"
            for _, entry, start, end in inputs.located(np.array(sorted(shown), dtype=np.int64))))
    rows_of = np.zeros(len(SIMILARITIES), dtype=np.int64)
    kept_first, kept_second, kept_similarity = [], [], []
    told = _Progress(freight, "check: pairs measured", len(first), "pairs")
    for taken, measured in _measured(freight, sets, part, component, first, second):
        rows_of += np.bincount(np.searchsorted(SIMILARITIES, measured, side="right") - 1, minlength=len(SIMILARITIES))
        kept = measured >= THRESHOLD
        kept_first.append(nodes[first[taken[kept]]].astype(_index_type(inputs.total)))
        kept_second.append(nodes[second[taken[kept]]].astype(_index_type(inputs.total)))
        kept_similarity.append(measured[kept])
        told.add(len(taken))
    told.end()
    counts["checked"], counts["similarities"] = len(first), [int(one) for one in rows_of]
    if not kept_first:
        kind = _index_type(inputs.total)
        return np.zeros(0, dtype=kind), np.zeros(0, dtype=kind), np.zeros(0)
    near_first, near_second = np.concatenate(kept_first), np.concatenate(kept_second)
    near_similarity = np.concatenate(kept_similarity)
    del kept_first, kept_second, kept_similarity
    order = np.lexsort((near_second, near_first))  # the order of the pairs to check
    return near_first[order], near_second[order], near_similarity[order]


def _lines(rows: list[dict]) -> bytes:
    return "".join(json.dumps(one, ensure_ascii=False, separators=(",", ":")) + "\n" for one in rows).encode("utf-8")


def _owners(paragraphs: np.ndarray, nodes, owner, alone, alone_owner) -> np.ndarray:
    """The text (a number) of each paragraph of a kept pair: a member's, or a paragraph left alone's."""
    place = np.minimum(np.searchsorted(nodes, paragraphs), max(len(nodes) - 1, 0))
    found = nodes[place] == paragraphs if len(nodes) else np.zeros(len(paragraphs), dtype=bool)
    texts = np.empty(len(paragraphs), dtype=np.int64)
    texts[found] = owner[place[found]]
    if (~found).any():
        texts[~found] = alone_owner[np.searchsorted(alone, paragraphs[~found])]
    return texts


def _written(freight, inputs: _Inputs, exact: tuple, near: tuple, counts: dict):
    """Write the members and the pairs of every group, and count them: exact (head, copy) the exact copies, near
    (first, second, similarity) the near pairs kept. Every array is a few values per paragraph or per pair; the
    pairs are sorted by group a partition at a time, in the job's store, and counted WRITE_PAIRS at a time."""
    head, copy = exact
    near_first, near_second, near_similarity = near
    told = _Progress(freight, "groups: paragraphs settled", 0, "paragraphs")

    def settled(done: int, total: int):
        told.total = total
        told.add(done)

    nodes, named, to_centre, alone = grouping.centred(near_first, near_second, near_similarity, copy, head, settled)
    told.end()
    lengths = np.zeros(len(nodes), dtype=np.uint32)  # a paragraph's characters: a run of a piece at most
    texts = {}  # each text, as a number
    owner = np.zeros(len(nodes), dtype=np.int32)  # each member's text
    flags = _node_flags(inputs, nodes)
    names = nodes[named == nodes]  # the centres, sorted: each names its group
    best = np.full(len(names), np.iinfo(np.uint64).max, dtype=np.uint64)  # each group's least priority
    freight.begin(MEMBERS)
    held, priorities, chunks = [], [], 0
    told = _Progress(freight, "groups: members written", len(nodes), "members")
    for place, (index, entry, start, end) in enumerate(inputs.located(nodes)):
        told.add()
        lengths[place] = end - start
        owner[place] = texts.setdefault(entry[0], len(texts))
        priorities.append(_priority(int(flags[place]), entry[0], end - start))
        held.append({"group": int(named[place]), "index": index, "id": entry[0], "revision": entry[1],
                     "piece": entry[2], "start": start, "end": end, "similarity": round(float(to_centre[place]), 4)})
        if len(held) >= 65_536:
            freight.append(MEMBERS, _lines(held))
            chunks = _bested(freight, best, names, named, priorities, chunks)
            held, priorities = [], []
    freight.append(MEMBERS, _lines(held))
    chunks = _bested(freight, best, names, named, priorities, chunks)
    freight.end(MEMBERS)
    told.end()
    del to_centre
    removed, keeping, duplicates = _removed(freight, inputs.total, nodes, named, names, best, flags, lengths,
                                            chunks)
    del flags, best
    grouped_texts = len(texts)
    alone_owner = np.zeros(len(alone), dtype=np.int32)
    alone_characters = 0
    told = _Progress(freight, "groups: paragraphs left alone placed", len(alone), "paragraphs")
    for place, (_, entry, start, end) in enumerate(inputs.located(alone)):
        told.add()
        alone_owner[place] = texts.setdefault(entry[0], len(texts))
        alone_characters += end - start
    kept = len(head) + len(near_first)
    bits = _bits(kept, 5)
    inside = grouping.Spill(freight.put, freight.get, "grouped", 1 << bits, 5)
    within, across_groups = 0, 0
    told = _Progress(freight, "groups: pairs sorted by group", kept, "pairs")
    for firsts, seconds, similarities, is_exact in ((head, copy, None, 1), (near_first, near_second, near_similarity,
                                                                            0)):
        for low in range(0, len(firsts), WRITE_PAIRS):
            first, second = firsts[low:low + WRITE_PAIRS], seconds[low:low + WRITE_PAIRS]
            within += int((_owners(first, nodes, owner, alone, alone_owner)
                           == _owners(second, nodes, owner, alone, alone_owner)).sum())
            place_first = np.minimum(np.searchsorted(nodes, first), max(len(nodes) - 1, 0))
            place_second = np.minimum(np.searchsorted(nodes, second), max(len(nodes) - 1, 0))
            if len(nodes):
                same = (nodes[place_first] == first) & (nodes[place_second] == second) & (
                    named[place_first] == named[place_second])
            else:
                same = np.zeros(len(first), dtype=bool)
            across_groups += len(first) - int(same.sum())
            group = named[place_first[same]]
            measured = (np.ones(int(same.sum())) if similarities is None
                        else similarities[low:low + WRITE_PAIRS][same].astype(np.float64))
            inside.add(_partition_of(group, inputs.total, bits),
                       np.column_stack([group, first[same], second[same], measured.view(np.uint64),
                                        np.full(len(group), is_exact, dtype=np.uint64)]))
            told.add(len(first))
    inside.flush()
    told.end()
    freight.begin(PAIRS)
    told = _Progress(freight, "groups: pairs written", inside.partitions, "partitions")
    for at in range(inside.partitions):
        told.add()
        rows = inside.read(at)
        rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
        measured = rows[:, 3].copy().view(np.float64)
        for low in range(0, len(rows), 65_536):
            freight.append(PAIRS, _lines([
                {"group": int(row[0]), "first": int(row[1]), "second": int(row[2]),
                 "similarity": round(float(value), 4), "exact": bool(row[4])}
                for row, value in zip(rows[low:low + 65_536].tolist(), measured[low:low + 65_536].tolist())]))
    freight.end(PAIRS)
    told.end()
    inside.reset()
    sizes = np.zeros(len(names), dtype=np.int64)
    total = np.zeros(len(names), dtype=np.int64)
    largest = np.zeros(len(names), dtype=np.int64)
    told = _Progress(freight, "groups: members counted", len(nodes), "members")
    for low in range(0, len(nodes), WRITE_PAIRS):
        slot = np.searchsorted(names, named[low:low + WRITE_PAIRS])
        np.add.at(sizes, slot, 1)
        np.add.at(total, slot, lengths[low:low + WRITE_PAIRS])
        np.maximum.at(largest, slot, lengths[low:low + WRITE_PAIRS])
        told.add(len(slot))
    told.end()
    counts.update({
        "kept_pairs": kept, "exact_pairs": len(head), "near_pairs": len(near_first),
        "pairs_within_a_text": within, "pairs_across_texts": kept - within, "pairs_across_groups": across_groups,
        "groups": len(names), "grouped_paragraphs": len(nodes), "grouped_characters": int(lengths.sum()),
        "removable_characters": int((total - largest).sum()), "largest_group": int(sizes.max()) if len(sizes) else 0,
        "left_alone": len(alone), "left_alone_characters": int(alone_characters),
        "group_sizes": [int(((sizes >= low) & (sizes < high)).sum())
                        for low, high in zip(GROUP_SIZES, [*GROUP_SIZES[1:], 1 << 62])],
        "texts_with_a_grouped_paragraph": grouped_texts, "duplicates_removed": duplicates})
    return removed, keeping


def _node_flags(inputs: _Inputs, nodes: np.ndarray) -> np.ndarray:
    """The flags (FILED, the genre) of each paragraph of nodes (sorted indexes)."""
    flags = np.zeros(len(nodes), dtype=np.uint8)
    for at in range(len(inputs.names)):
        begin, end = np.searchsorted(nodes, [inputs.offsets[at], inputs.offsets[at + 1]])
        if begin < end:
            flags[begin:end] = inputs.flags(at)[(nodes[begin:end] - inputs.offsets[at]).astype(np.int64)]
    return flags


def _priority(flag: int, text: str, length: int) -> int:
    """A member's place in the choice of the one its group keeps, the least kept: a paragraph of a repository's last
    state first, then the oldest text (the least number of its id), then the longest; its genre in the last bits."""
    number = int(text.rsplit("-", 1)[1]) if text.rsplit("-", 1)[-1].isdigit() else (1 << 32) - 1
    return (((0 if flag & FILED else 1) << 63) | (min(number, (1 << 32) - 1) << 31)
            | ((LENGTHS - min(length, LENGTHS)) << 2) | (flag >> 1))


def _bested(freight, best, names, named, priorities: list, chunks: int) -> int:
    """Lower each group's least priority by a chunk of members' (in order of index), put in the job's store as chunk
    number chunks: the number of the next."""
    if not priorities:
        return chunks
    held = np.array(priorities, dtype=np.uint64)
    start = chunks * 65_536
    slot = np.searchsorted(names, named[start:start + len(held)])
    np.minimum.at(best, slot, held)
    freight.put(f"priority.{chunks}", data=held.astype("<u8").tobytes())
    return chunks + 1


def _removed(freight, total: int, nodes, named, names, best, flags, lengths,
             chunks: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """(a bit for each paragraph of the inputs, set for one its group does not keep; a bit for each, set for the one
    its group keeps; the characters removed by genre): each group keeps its member of least priority, the least
    index among those of the same."""
    keeper = np.full(len(names), np.iinfo(np.int64).max, dtype=np.int64)
    for number in range(chunks):
        held = np.frombuffer(freight.get(f"priority.{number}"), dtype="<u8")
        start = number * 65_536
        slot = np.searchsorted(names, named[start:start + len(held)])
        least = held == best[slot]
        np.minimum.at(keeper, slot[least], nodes[start:start + len(held)][least].astype(np.int64))
    removed = np.zeros((total + 7) // 8, dtype=np.uint8)
    keeping = np.zeros((total + 7) // 8, dtype=np.uint8)
    duplicates = {name: 0 for name in GENRES}
    told = _Progress(freight, "groups: copies to remove marked", len(nodes), "members")
    for start in range(0, len(nodes), WRITE_PAIRS):
        part = nodes[start:start + WRITE_PAIRS].astype(np.int64)
        going = part != keeper[np.searchsorted(names, named[start:start + WRITE_PAIRS])]
        gone = part[going]
        np.bitwise_or.at(removed, gone >> 3, (1 << (gone & 7)).astype(np.uint8))
        held = part[~going]
        np.bitwise_or.at(keeping, held >> 3, (1 << (held & 7)).astype(np.uint8))
        genre = flags[start:start + WRITE_PAIRS][going] >> 1
        sizes = np.bincount(genre, weights=lengths[start:start + WRITE_PAIRS][going], minlength=len(GENRES))
        for at, name in enumerate(GENRES):
            duplicates[name] += int(sizes[at])
        told.add(len(part))
    told.end()
    return removed, keeping, duplicates


def _kept_commits(freight, inputs: _Inputs) -> tuple[np.ndarray, np.ndarray, int, int]:
    """(the keys of the commits kept, sorted; of their blocks kept, sorted; the characters of the patches kept; of
    every patch), from the history lines of every input (wpt_corpus.purity.commits)."""
    rows = kept_commits.Rows(freight.put, freight.get, sum(one["entries"] for one in inputs.summaries))
    told = _Progress(freight, "commits: histories read", len(inputs.names), "inputs")
    for name in inputs.names:
        for line in io.BytesIO(freight.input(name, HISTORY)):  # line by line: no list of every line
            rows.add(inputs.openings.history(json.loads(line)))
        told.add()
    rows.flush()
    told.end()
    told = _Progress(freight, "commits: chosen", rows.partitions, "partitions")
    found = kept_commits.kept(rows, told)
    told.end()
    rows.reset()
    return found


def _entry_key(line: dict) -> tuple:
    return line["id"], line["revision"], line["piece"]


def _inside(start: int, end: int, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The parts of [start, end) outside every span of spans (sorted, not overlapping)."""
    found = []
    for low, high in spans:
        if high <= start or low >= end:
            continue
        if low > start:
            found.append((start, low))
        start = max(start, high)
        if start >= end:
            return found
    if start < end:
        found.append((start, end))
    return found


def _copied(sizes, gone, keeps) -> bool:
    """Whether a file of code goes whole: the paragraphs that go as copies kept elsewhere hold more than half of its
    paragraphs' characters (sizes), and none of its paragraphs is the one its group keeps, so every group keeps a
    member."""
    return not any(keeps) and 2 * sum(size for size, out in zip(sizes, gone) if out) > sum(sizes)


class _CodeFiles:
    """The files of code of the entries, each removed whole or kept whole (_copied). A file that goes on over several
    pieces is decided once for all of them, at the start, since its pieces come in no order: crossing holds each of
    its parts, (entry's key, part, the index of its first paragraph, its paragraphs' characters). A file whose path
    is not known, or whose part before is missing, is kept."""

    def __init__(self, crossing: list, removed: np.ndarray, keeping: np.ndarray, counts: dict):
        self.counts, self.whole = counts, {}  # whole: {(entry's key, where the part starts): whether it goes}

        def bits(marks: np.ndarray, first: int, count: int) -> list[bool]:
            index = np.arange(first, first + count)
            return ((marks[index >> 3] >> (index & 7).astype(np.uint8)) & 1).astype(bool).tolist()

        files, before = [], None  # each file's parts, in order
        for one in sorted(crossing, key=lambda one: (*one[0], one[1][0])):
            (text, revision, piece), (_, _, _, _, path, continued, continues) = one[:2]
            if continued and path is not None and before == (text, revision, piece - 1, path):
                files[-1][1].append(one)
            else:
                files.append((path is not None and not continued, [one]))
            before = (text, revision, piece, path) if continues else None
        for known, parts in files:
            sizes, gone, keeps = [], [], []
            for _, _, first, held in parts:
                sizes += held.tolist()
                gone += bits(removed, first, len(held))
                keeps += bits(keeping, first, len(held))
            whole = known and _copied(sizes, gone, keeps)
            self._counted(whole, gone)
            for key, part, _, _ in parts:
                self.whole[(key, part[0])] = whole

    def _counted(self, whole: bool, gone: list):
        if whole:
            self.counts["code_files_removed"] += 1
        elif any(gone):
            self.counts["code_files_kept"] += 1

    def removed(self, key: tuple, parts: list, paragraphs: list, gone: list, keeps: list, spans: list) -> list:
        """The passages, as `duplicate`, of the files of code (parts) of an entry that go whole, outside the spans it
        loses already."""
        taken, found = sorted((low, high) for low, high, _ in spans), []
        for start, end, first, last, path, continued, continues in parts:
            places = range(first, last + 1) if first >= 0 else range(0)
            sizes = [paragraphs[place][1] - paragraphs[place][0] for place in places]
            out = [gone[place] for place in places]
            if continued or continues:
                whole = self.whole[(key, start)]
            else:
                whole = path is not None and _copied(sizes, out, [keeps[place] for place in places])
                self._counted(whole, out)
            if whole:
                found += [[low, high, "duplicate"] for low, high in _inside(start, end, taken)]
            else:
                self.counts["code_copies_kept"] += sum(size for size, copy in zip(sizes, out) if copy)
        return found


def _write_removal(freight, inputs: _Inputs, marks: tuple, kept: tuple, counts: dict) -> dict:
    """Write, for each entry of every input with something to remove, the passages it loses with their reasons: a
    rule's name, `history` for a patch whose commit is not kept and for a kept commit's block of a file it is not
    the last to change, `duplicate` for a paragraph its group does not keep, outside the files of code, and for a
    file of code most of whose paragraphs go (_CodeFiles), whole; marks (removed, keeping) are a bit per paragraph,
    for one its group does not keep and for the one it keeps; kept (the keys of the commits kept, of their blocks
    kept). No rule removes anything of a kept commit's patch. Gives {reason: characters} by genre; counts the files of code removed and
    kept whole, and the characters of the copies the kept ones hold."""
    from .purity.slice import genre as genre_of

    def within(keys: np.ndarray, one: int) -> bool:
        place = int(np.searchsorted(keys, np.uint64(one)))
        return place < len(keys) and int(keys[place]) == one

    kept, kept_blocks = kept

    removed, keeping = marks
    tally = {name: {} for name in GENRES}
    counts.update(code_files_removed=0, code_files_kept=0, code_copies_kept=0)
    code = _CodeFiles(inputs.crossing, removed, keeping, counts)
    held = []

    def written(key: tuple, tags: list, spans: list):
        if spans:
            spans.sort()
            genre = tally[genre_of(tags)]
            for start, end, reason in spans:
                genre[reason] = genre.get(reason, 0) + end - start
            text, revision, piece = key
            held.append({"id": text, "revision": revision, "piece": piece, "remove": spans})
        if len(held) >= 4096:
            freight.append(REMOVE, _lines(held))
            held.clear()

    freight.begin(REMOVE)
    told = _Progress(freight, "removal: inputs written", len(inputs.names), "inputs")
    for at, name in enumerate(inputs.names):
        streams = {one: iter(io.BytesIO(freight.input(name, one)))  # line by line: no list of every line
                   for one in (PASSAGES, HISTORY, LOCATIONS)}
        ahead = {one: next(streams[one], None) for one in streams}
        ahead = {one: (json.loads(line) if line is not None else None) for one, line in ahead.items()}
        index = int(inputs.offsets[at])
        for counted in io.BytesIO(freight.input(name, COUNTS)):
            entry = json.loads(counted)
            mine = {}
            for one in streams:
                if ahead[one] is not None and _entry_key(ahead[one]) == _entry_key(entry):
                    mine[one] = ahead[one]
                    line = next(streams[one], None)
                    ahead[one] = json.loads(line) if line is not None else None
            protected, blocks_gone = [], []
            commits = inputs.openings.history(mine[HISTORY])["commits"] if HISTORY in mine else []
            for sha, _, _, start, end, blocks in commits:
                commit = kept_commits.key(entry["id"], sha)
                if start is not None and within(kept, commit):
                    protected.append((start, end))
                    blocks_gone += [[low, high, "history"] for path, low, high in blocks
                                    if not within(kept_blocks, kept_commits.pair(commit,
                                                                                 kept_commits.key(entry["id"], path)))]
            protected.sort()
            passages = inputs.openings.passages(mine.get(PASSAGES, {**entry, "passages": []}))["passages"]
            spans = [[start, end, "history"] for rule, start, end in passages
                     if rule == "git-patch" and (start, end) not in protected] + blocks_gone
            taken = sorted([*protected, *((start, end) for start, end, _ in spans)])
            reach = 0  # the end of the rules' passages so far: two rules over the same characters remove them once
            for rule, start, end in passages:
                if rule == "git-patch":
                    continue
                for low, high in _inside(max(start, reach), end, taken):
                    spans.append([low, high, rule])
                reach = max(reach, end)
            located = (inputs.openings.locations(mine[LOCATIONS]) if LOCATIONS in mine
                       else {"spans": [], "code": []})
            paragraphs = [(start, end) for start, end in located["spans"]]
            gone, keeps = [], []
            for _ in paragraphs:
                gone.append(bool(removed[index >> 3] & (1 << (index & 7))))
                keeps.append(bool(keeping[index >> 3] & (1 << (index & 7))))
                index += 1
            in_code = {place for part in located["code"] if part[2] >= 0
                       for place in range(part[2], part[3] + 1)}
            spans += [[start, end, "duplicate"] for place, ((start, end), out) in enumerate(zip(paragraphs, gone))
                      if out and place not in in_code]
            spans += code.removed(_entry_key(entry), located["code"], paragraphs, gone, keeps, spans)
            written(_entry_key(entry), entry["tags"], spans)
        told.add()
    freight.append(REMOVE, _lines(held))
    freight.end(REMOVE)
    told.end()
    return tally


def _genres(inputs: _Inputs, counts: dict) -> dict:
    """For each genre: its characters, those removed by each reason, and those kept."""
    found = {}
    for name in GENRES:
        characters = inputs.genres[name][0]
        removed = counts["removed"][name]
        found[name] = {"characters": characters, "removed": removed,
                       "kept": characters - sum(removed.values())}
    return found


def purity_table(genres: dict) -> str:
    """What stays of each genre, and what goes by reason, as markdown tables: the share of each genre's characters
    kept and lost to history, to duplicates and to the rules together, then each rule's share in its own row."""
    rules = sorted({reason for one in genres.values() for reason in one["removed"]} - set(REASONS),
                   key=lambda reason: -sum(one["removed"].get(reason, 0) for one in genres.values()))
    every = {"characters": sum(one["characters"] for one in genres.values()),
             "kept": sum(one["kept"] for one in genres.values()),
             "removed": {reason: sum(one["removed"].get(reason, 0) for one in genres.values())
                         for reason in [*REASONS, *rules]}}
    columns = [*genres.items(), ("(all)", every)]

    def share(part, whole):
        return f"{part / whole:.2%}" if whole else "-"

    text = ("# Purity\n\nWhat stays of each genre once each passage to remove is removed, and what goes by reason, "
            "as shares of the genre's characters.\n\n| genre | characters | kept | kept share | history | duplicate "
            "| noise rules |\n|---|---:|---:|---:|---:|---:|---:|\n")
    for name, one in columns:
        noise = sum(value for reason, value in one["removed"].items() if reason not in REASONS)
        text += (f"| {name} | {one['characters']:,} | {one['kept']:,} | {share(one['kept'], one['characters'])} | "
                 + " | ".join(share(value, one["characters"]) for value in
                              (one["removed"].get("history", 0), one["removed"].get("duplicate", 0), noise)) + " |\n")
    text += "\n## Noise rules\n\n| rule | " + " | ".join(name for name, _ in columns) + " |\n|---|"
    text += "---:|" * len(columns) + "\n"
    for rule in rules:
        text += (f"| {rule} | " + " | ".join(share(one["removed"].get(rule, 0), one["characters"])
                                             for _, one in columns) + " |\n")
    return text

def _partition_of(group: np.ndarray, total: int, bits: int) -> np.ndarray:
    """The partition of each group, by its centre's place among every index: the partitions in order of group."""
    if not bits:
        return np.zeros(len(group), dtype=np.int64)
    return ((group.astype(np.uint64) * np.uint64(1 << bits)) // np.uint64(max(total, 1))).astype(np.int64)


def groups_job(freight) -> dict:
    """Gather the kept paragraphs of the inputs, each a paragraphs job's delivery, into groups of near-duplicates,
    and write them: what the job answers, {inputs, paragraphs, groups, parameters, threshold}."""
    checked(freight.settings, set(), "the groups job")
    steps = _Steps(freight)
    inputs = _Inputs(freight)
    counts = empty_counts()
    for one in inputs.summaries:
        merged(counts, one)
    counts["pieces_opened"], counts["pieces_unknown"] = len(inputs.openings), inputs.openings.unknown
    steps.said("inputs", f"{len(inputs.names)} inputs, {inputs.total:,} kept paragraphs, the file of "
                         f"{len(inputs.openings):,} pieces found in those before, {inputs.openings.unknown:,} not")
    first, second, dropped = _exact(freight, inputs, counts)
    steps.said("exact", f"{counts['exact_copies']:,} copies of {counts['exact_sets']:,} paragraphs")
    pairs = _candidates(freight, inputs, dropped, counts)
    del dropped  # a value per paragraph of the snapshot
    steps.said("buckets", f"{counts['buckets']:,} buckets")
    near_first, near_second, near_similarity = _checked(freight, inputs, pairs, counts)
    steps.said("check", f"{counts['checked']:,} pairs checked, {len(near_first):,} kept")
    removed, keeping = _written(freight, inputs, (first, second), (near_first, near_second, near_similarity), counts)
    del first, second, near_first, near_second, near_similarity
    steps.said("groups", f"{counts['groups']:,} groups of {counts['grouped_paragraphs']:,} paragraphs")
    kept, kept_blocks, counts["kept_patches"], counts["patches"] = _kept_commits(freight, inputs)
    counts["kept_commits"], counts["kept_blocks"] = len(kept), len(kept_blocks)
    steps.said("commits", f"{len(kept):,} commits kept with {len(kept_blocks):,} of their files' changes, "
                          f"{counts['kept_patches']:,} characters of patches of {counts['patches']:,}")
    counts["removed"] = _write_removal(freight, inputs, (removed, keeping), (kept, kept_blocks), counts)
    steps.said("removal", "the passages to remove written")
    genres = _genres(inputs, counts)
    freight.write(SUMMARY, json.dumps({"parameters": inputs.parameters, "threshold": THRESHOLD, "counts": counts,
                                       "genres": genres}, sort_keys=True).encode("utf-8"))
    freight.write(TABLE, (purity_table(genres) + "\n" + table(counts, inputs.parameters)).encode("utf-8"))
    drawn = Samples()
    for name in inputs.names:
        drawn.merge(json.loads(line) for line in io.BytesIO(freight.input(name, SAMPLES)))
    freight.write(SAMPLES_TABLE, drawn.markdown().encode("utf-8"))
    return {"inputs": inputs.names, "paragraphs": inputs.total, "groups": counts["groups"],
            "parameters": inputs.parameters, "threshold": THRESHOLD}


def table(counts: dict, made_with: dict) -> str:
    """The counts as markdown tables, of paragraphs cut and signed with the parameters made_with."""
    def share(part, whole):
        return f"{part / whole:.2%}" if whole else "-"

    rows = [("entries read (whole texts and pieces)", counts["entries"], ""),
            ("characters read", counts["characters"], ""),
            ("paragraphs", counts["paragraphs"], ""),
            ("paragraphs kept (enough words)", counts["kept"], share(counts["kept"], counts["paragraphs"])),
            ("characters of the kept paragraphs", counts["kept_characters"],
             share(counts["kept_characters"], counts["characters"])),
            ("exact copies (beyond each set's first)", counts["exact_copies"], share(counts["exact_copies"],
                                                                                     counts["kept"])),
            ("buckets of two or more", counts["buckets"], ""),
            ("pairs checked", counts["checked"], ""),
            ("pairs kept", counts["kept_pairs"], ""),
            ("of which exact", counts["exact_pairs"], ""),
            ("of which near", counts["near_pairs"], ""),
            ("pairs within a text", counts["pairs_within_a_text"], ""),
            ("pairs across texts", counts["pairs_across_texts"], ""),
            ("groups", counts["groups"], ""),
            ("paragraphs in a group", counts["grouped_paragraphs"], share(counts["grouped_paragraphs"],
                                                                         counts["kept"])),
            ("characters in a group", counts["grouped_characters"], share(counts["grouped_characters"],
                                                                          counts["characters"])),
            ("characters past each group's longest", counts["removable_characters"],
             share(counts["removable_characters"], counts["characters"])),
            ("largest group", counts["largest_group"], ""),
            ("paragraphs of a kept pair left in no group", counts["left_alone"], ""),
            ("characters of those", counts["left_alone_characters"], share(counts["left_alone_characters"],
                                                                         counts["characters"])),
            ("kept pairs across two groups", counts["pairs_across_groups"], ""),
            ("texts with a grouped paragraph", counts["texts_with_a_grouped_paragraph"], ""),
            ("pieces whose file was found in the pieces before", counts.get("pieces_opened", 0), ""),
            ("pieces whose file is not known", counts.get("pieces_unknown", 0), ""),
            ("paragraphs of the patches found so, set apart", counts.get("set_apart", 0), ""),
            ("files of code removed whole, most of them copies", counts.get("code_files_removed", 0), ""),
            ("files of code kept whole, holding a copy", counts.get("code_files_kept", 0), ""),
            ("characters of the copies those hold", counts.get("code_copies_kept", 0),
             share(counts.get("code_copies_kept", 0), counts["characters"]))]
    text = (f"# Near-duplicate paragraphs\n\nJaccard similarity of {made_with['shingle']}-word shingles at "
            f"{THRESHOLD} or above, paragraphs of {made_with['min_words']} words or more, long blocks cut into runs "
            f"of about {made_with['run_words']} words.\n\n"
            "| count | value | share |\n|---|---:|---:|\n")
    text += "".join(f"| {name} | {value:,} | {part} |\n" for name, value, part in rows)
    text += "\n## Paragraphs by words\n\n| words from | paragraphs | characters |\n|---:|---:|---:|\n"
    text += "".join(f"| {low:,} | {held[0]:,} | {held[1]:,} |\n" for low, held in zip(SIZES, counts["sizes"]))
    text += "\n## Pairs checked by similarity\n\n| similarity from | pairs |\n|---:|---:|\n"
    text += "".join(f"| {low} | {held:,} |\n" for low, held in zip(SIMILARITIES, counts["similarities"]))
    text += "\n## Groups by size\n\n| paragraphs from | groups |\n|---:|---:|\n"
    text += "".join(f"| {low:,} | {held:,} |\n" for low, held in zip(GROUP_SIZES, counts["group_sizes"]))
    return text
