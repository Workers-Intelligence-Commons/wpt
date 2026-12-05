"""The duplicates groups job (wpt_corpus.jobs): the groups of
near-duplicate paragraphs found among the deliveries of the paragraphs
job (wpt_corpus.duplicates_job), its inputs. Its module imports only what
the job needs, so the code a request sends for it, and the delivery key,
covers that code alone (wpt_corpus.code). Nothing it finds is written to
the depot:

1. Exact: the paragraphs whose words are the same share an exact key;
   only each set's first paragraph (the least index) goes on, and the
   others, its copies, follow it into its group (step 4) at its
   similarity with the centre.
2. Buckets: the paragraphs that go on, by the value of each LSH band; a
   bucket of two or more makes the pairs to check (groups.bucket_pairs).
3. Check: each pair to check, once, its two paragraphs read again from the
   snapshot and the Jaccard similarity of their shingles measured; a pair
   at THRESHOLD or above is kept. No pair is kept on its signatures alone.
   A chunk of CHECK_PAIRS pairs reads each text it needs once: a whole
   text as the span of its one paragraph wanted, or whole for several; a
   piece whole. Their shingles are found on worker processes. Where each
   paragraph lies is read from the inputs' locations once, and kept in the
   job's store as numbers.
4. Groups around a centre (groups.centred): greedily, the paragraph with
   the most exact copies and partners not yet in a group (the least index
   among equal ones) becomes a centre and takes those partners, with their
   copies; then again among those left. So every member is at THRESHOLD or
   more with its centre (its exact copies at 1), and no chain of pairs
   joins paragraphs far apart. A paragraph whose partners all went to
   other groups, with no copy, is left in no group, and counted. Each
   group is named by its centre's index.

A paragraph's index is its place among the kept paragraphs of every
input, the inputs taken in the order of their names. Steps 1 and 2 sort
their rows a partition at a time, the partitions put in the job's store,
a file on the freight's disk (groups.Spill): so the memory the job takes
follows a partition's rows, and those of the pairs it checks at once
(CHECK_PAIRS), more than the whole depot's. The pairs to check are kept
the same way, by the index of their first paragraph.

The job takes no setting. Its inputs must all be made with the same
parameters (paragraphs.parameters). It writes:

    members.jsonl     one line per paragraph in a group, in order of index: {group, index, id, revision, piece,
                      start, end, similarity}; group is the index of its centre, similarity the paragraph's with it
    pairs.jsonl       one line per kept pair whose two paragraphs are in one group, by group: {group, first, second,
                      similarity, exact}; first and second are indexes of members.jsonl, exact when their words
                      are the same
    summary.json      {parameters, threshold, counts}
    summary.md        the counts as tables

    groups        the program's entry
    groups_job    what the job answers
"""

import json
import math
import sys
import time
from collections import deque

import numpy as np

from . import exchange
from .duplicates import groups as grouping
from .duplicates.paragraphs import BANDS, COLUMNS, SIZES, THRESHOLD, parameters, similarity, wanted_shingles
from .duplicates_job import LOCATIONS, SIGNATURES, SUMMARY, empty_counts, merged
from .slices import checked, items, worked

try:
    import resource
except ImportError:  # Windows: the peak memory goes unsaid
    resource = None

TABLE, MEMBERS, PAIRS = "summary.md", "members.jsonl", "pairs.jsonl"
PARTITION_BYTES = 256 << 20  # about the bytes of rows a partition holds, which the job sorts at once
BANDS_AT_ONCE = 4  # the bands whose rows are bucketed in one pass over the inputs
CHECK_PAIRS = 1 << 20  # the pairs checked at once, whose paragraphs are read again together
READ_AHEAD = 64  # the reads of the check asked before the first is read
SIMILARITIES = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)  # the least similarity of each row of the checked pairs
GROUP_SIZES = (2, 3, 10, 100, 1000)  # the least paragraphs of each row of the groups' sizes
WRITE_PAIRS = 1 << 23  # the pairs, or members, counted at once when the groups are written


def groups():
    """The groups job."""
    sys.exit(exchange.run(groups_job))


class _Inputs:
    """The slices' deliveries, in the order of their names: each one's kept paragraphs numbered from offsets[n]."""

    def __init__(self, freight):
        self.freight, self.names = freight, sorted(freight.inputs)
        if not self.names:
            raise ValueError("the groups job gathers the paragraphs of its inputs, and the request names none")
        self.summaries, self.parameters, self._indexed = [], None, set()
        for name in self.names:
            held = json.loads(freight.input(name, SUMMARY))
            made_with = held.get("parameters")
            if not isinstance(made_with, dict) or made_with != parameters(made_with.get("run_words")):
                raise ValueError(f"the input {name} was made with other parameters than this job's: make it again")
            if self.parameters not in (None, made_with):
                raise ValueError(f"the input {name} was made with other parameters than the inputs before it")
            self.parameters = made_with
            self.summaries.append(held["counts"])
        self.offsets = np.concatenate([[0], np.cumsum([one["kept"] for one in self.summaries])]).astype(np.int64)
        self.total = int(self.offsets[-1])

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
            owner, spans, lines = [], [], []
            for number, line in enumerate(self.freight.input(self.names[at], LOCATIONS).decode("utf-8").splitlines()):
                held = json.loads(line)
                owner += [number] * len(held["spans"])
                spans += held["spans"]
                lines.append(json.dumps([held["id"], held["revision"], held["piece"]], ensure_ascii=False))
            entries = [one.encode("utf-8") + b"\n" for one in lines]
            offsets = np.concatenate([[0], np.cumsum([len(one) for one in entries])]).astype("<i8")
            numbers = np.concatenate([[len(owner), len(entries)], owner, np.array(spans, dtype="<i8").reshape(-1, 2)
                                      .T.ravel() if spans else [], offsets]).astype("<i8")
            self.freight.put(name, data=numbers.tobytes())
            self.freight.put(name + ".entries", data=b"".join(entries))
            self._indexed.add(at)
        numbers = np.frombuffer(self.freight.get(name), dtype="<i8")
        count, entries = int(numbers[0]), int(numbers[1])
        owner, starts, ends = (numbers[2 + part * count:2 + (part + 1) * count] for part in range(3))
        offsets = numbers[2 + 3 * count:2 + 3 * count + entries + 1]
        return owner, starts, ends, self.freight.get(name + ".entries"), offsets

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


def _exact(freight, inputs: _Inputs, counts: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(head, copy) of each exact copy, the head its set's first paragraph (the least index), and whether each
    paragraph is one that does not go on (a copy)."""
    bits = _bits(inputs.total, 3)
    spill = grouping.Spill(freight.put, freight.get, "exact", 1 << bits, 3)
    for offset, rows in inputs.signatures():
        index = np.arange(offset, offset + len(rows), dtype=np.uint64)
        spill.add(_partition(rows[:, 0], bits), np.column_stack([rows[:, 0], rows[:, 1], index]))
    spill.flush()
    copies, heads = [], []
    dropped = np.zeros(inputs.total, dtype=bool)
    sets = 0
    for at in range(spill.partitions):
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
    copies = np.concatenate(copies) if copies else np.zeros(0, dtype=np.uint64)
    heads = np.concatenate(heads) if heads else np.zeros(0, dtype=np.uint64)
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
        spill.reset()
        for offset, rows in inputs.signatures():
            going = ~dropped[offset:offset + len(rows)]
            index = np.arange(offset, offset + len(rows), dtype=np.uint64)[going]
            for band in range(low, min(low + BANDS_AT_ONCE, BANDS)):
                keys = rows[going, 2 + band]
                spill.add(_partition(keys, bits), np.column_stack([keys, index]))
        spill.flush()
        for at in range(spill.partitions):
            rows = spill.read(at)
            rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
            begins, ends = grouping.runs(rows[:, 0])
            buckets += len(begins)
            first, second = grouping.bucket_pairs(rows[:, 1], begins, ends)
            if len(first):
                place = ((first * np.uint64(1 << pair_bits)) // np.uint64(max(inputs.total, 1))
                         if pair_bits else np.zeros(len(first), dtype=np.uint64))
                pairs.add(place.astype(np.int64), np.column_stack([first, second]))
    pairs.flush()
    counts["buckets"] = buckets
    return pairs


def _contents(freight, reads: list, spent: dict):
    """(its indexes, content, spans) of each read of reads, in order, READ_AHEAD reads asked before the first is
    read. A read is (entry, [(index, start, end)]): a whole text with one paragraph wanted is read as that span
    alone, its span then its whole content; a piece, or a whole text with several, is read whole once."""
    asked = deque()

    def given(entry, wanted, later):
        content = later()
        spent["bytes"] += len(content)
        if entry[2] is None and len(wanted) == 1:
            ((index, start, end),) = wanted
            return (index,), content, [[0, end - start]]
        return tuple(index for index, _, _ in wanted), content, [[start, end] for _, start, end in wanted]

    for entry, wanted in reads:
        spent["reads"] += 1
        if entry[2] is None and len(wanted) == 1:
            later = freight.content_later(entry[0], entry[1], span=[wanted[0][1], wanted[0][2]])
        else:
            later = freight.content_later(entry[0], entry[1], piece=entry[2])
        asked.append((entry, wanted, later))
        if len(asked) > READ_AHEAD:
            yield given(*asked.popleft())
    while asked:
        yield given(*asked.popleft())


def _read_sets(freight, inputs: _Inputs, wanted: np.ndarray, spent: dict) -> dict[int, np.ndarray]:
    """{index: its shingles} of each paragraph of wanted (sorted, distinct), read again from the snapshot, each text
    once, the shingles found on the worker processes (wanted_shingles); spent gets the seconds of each part."""
    clock = time.monotonic()
    by_entry = {}
    for index, entry, start, end in inputs.located(wanted):
        by_entry.setdefault(entry, []).append((index, start, end))
    reads = sorted(by_entry.items(), key=lambda one: (one[0][0], -1 if one[0][2] is None else one[0][2]))
    spent["located"] += time.monotonic() - clock
    clock = time.monotonic()
    found = {}
    for done in worked(wanted_shingles, items(_contents(freight, reads, spent)), freight.threads,
                       "duplicates check workers"):
        for indexes, sets in done:
            found.update(zip(indexes, sets))
    spent["read"] += time.monotonic() - clock
    return found


def _checked(freight, inputs: _Inputs, pairs: grouping.Spill, counts: dict) -> tuple:
    """(first, second, similarity) of the pairs to check whose similarity is THRESHOLD or above; counts gets how
    many were checked and the rows of their similarities."""
    kept_first, kept_second, kept_similarity = [], [], []
    rows_of = [0] * len(SIMILARITIES)
    checked_, chunks = 0, 0
    spent = {"located": 0.0, "read": 0.0, "measured": 0.0, "reads": 0, "bytes": 0, "paragraphs": 0}
    for at in range(pairs.partitions):
        rows = pairs.read(at)
        if not len(rows):
            continue
        rows = np.unique(rows, axis=0)
        for begin in range(0, len(rows), CHECK_PAIRS):
            chunk = rows[begin:begin + CHECK_PAIRS]
            chunks += 1
            wanted = np.unique(chunk.ravel())
            spent["paragraphs"] += len(wanted)
            sets = _read_sets(freight, inputs, wanted, spent)
            clock = time.monotonic()
            measured = np.array([similarity(sets[one], sets[two]) for one, two in chunk.tolist()])
            spent["measured"] += time.monotonic() - clock
            checked_ += len(chunk)
            for row in np.searchsorted(SIMILARITIES, measured, side="right") - 1:
                rows_of[row] += 1
            kept = measured >= THRESHOLD
            kept_first.append(chunk[kept, 0])
            kept_second.append(chunk[kept, 1])
            kept_similarity.append(measured[kept])
    counts["checked"], counts["similarities"] = checked_, rows_of
    freight.log(f"check: located {spent['located']:.1f} s, read {spent['read']:.1f} s, measured "
                f"{spent['measured']:.1f} s, in {chunks} chunks: {spent['paragraphs']:,} paragraphs in "
                f"{spent['reads']:,} reads of {spent['bytes']:,} bytes")
    if not kept_first:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0)
    return np.concatenate(kept_first), np.concatenate(kept_second), np.concatenate(kept_similarity)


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
    nodes, named, to_centre, alone = grouping.centred(near_first, near_second, near_similarity, copy, head)
    lengths = np.zeros(len(nodes), dtype=np.int64)
    texts = {}  # each text, as a number
    owner = np.zeros(len(nodes), dtype=np.int32)  # each member's text
    freight.begin(MEMBERS)
    held = []
    for place, (index, entry, start, end) in enumerate(inputs.located(nodes)):
        lengths[place] = end - start
        owner[place] = texts.setdefault(entry[0], len(texts))
        held.append({"group": int(named[place]), "index": index, "id": entry[0], "revision": entry[1],
                     "piece": entry[2], "start": start, "end": end, "similarity": round(float(to_centre[place]), 4)})
        if len(held) >= 65_536:
            freight.append(MEMBERS, _lines(held))
            held = []
    freight.append(MEMBERS, _lines(held))
    freight.end(MEMBERS)
    del to_centre
    grouped_texts = len(texts)
    alone_owner = np.zeros(len(alone), dtype=np.int32)
    alone_characters = 0
    for place, (_, entry, start, end) in enumerate(inputs.located(alone)):
        alone_owner[place] = texts.setdefault(entry[0], len(texts))
        alone_characters += end - start
    kept = len(head) + len(near_first)
    bits = _bits(kept, 5)
    inside = grouping.Spill(freight.put, freight.get, "grouped", 1 << bits, 5)
    within, across_groups = 0, 0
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
    inside.flush()
    freight.begin(PAIRS)
    for at in range(inside.partitions):
        rows = inside.read(at)
        rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
        measured = rows[:, 3].copy().view(np.float64)
        for low in range(0, len(rows), 65_536):
            freight.append(PAIRS, _lines([
                {"group": int(row[0]), "first": int(row[1]), "second": int(row[2]),
                 "similarity": round(float(value), 4), "exact": bool(row[4])}
                for row, value in zip(rows[low:low + 65_536].tolist(), measured[low:low + 65_536].tolist())]))
    freight.end(PAIRS)
    inside.reset()
    names = nodes[named == nodes]  # the centres, sorted: each names its group
    sizes = np.zeros(len(names), dtype=np.int64)
    total = np.zeros(len(names), dtype=np.int64)
    largest = np.zeros(len(names), dtype=np.int64)
    for low in range(0, len(nodes), WRITE_PAIRS):
        slot = np.searchsorted(names, named[low:low + WRITE_PAIRS])
        np.add.at(sizes, slot, 1)
        np.add.at(total, slot, lengths[low:low + WRITE_PAIRS])
        np.maximum.at(largest, slot, lengths[low:low + WRITE_PAIRS])
    counts.update({
        "kept_pairs": kept, "exact_pairs": len(head), "near_pairs": len(near_first),
        "pairs_within_a_text": within, "pairs_across_texts": kept - within, "pairs_across_groups": across_groups,
        "groups": len(names), "grouped_paragraphs": len(nodes), "grouped_characters": int(lengths.sum()),
        "removable_characters": int((total - largest).sum()), "largest_group": int(sizes.max()) if len(sizes) else 0,
        "left_alone": len(alone), "left_alone_characters": int(alone_characters),
        "group_sizes": [int(((sizes >= low) & (sizes < high)).sum())
                        for low, high in zip(GROUP_SIZES, [*GROUP_SIZES[1:], 1 << 62])],
        "texts_with_a_grouped_paragraph": grouped_texts})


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
    steps.said("inputs", f"{len(inputs.names)} inputs, {inputs.total:,} kept paragraphs")
    first, second, dropped = _exact(freight, inputs, counts)
    steps.said("exact", f"{counts['exact_copies']:,} copies of {counts['exact_sets']:,} paragraphs")
    pairs = _candidates(freight, inputs, dropped, counts)
    del dropped  # a value per paragraph of the snapshot
    steps.said("buckets", f"{counts['buckets']:,} buckets")
    near_first, near_second, near_similarity = _checked(freight, inputs, pairs, counts)
    steps.said("check", f"{counts['checked']:,} pairs checked, {len(near_first):,} kept")
    _written(freight, inputs, (first, second), (near_first, near_second, near_similarity), counts)
    steps.said("groups", f"{counts['groups']:,} groups of {counts['grouped_paragraphs']:,} paragraphs")
    freight.write(SUMMARY, json.dumps({"parameters": inputs.parameters, "threshold": THRESHOLD, "counts": counts},
                                      sort_keys=True).encode("utf-8"))
    freight.write(TABLE, table(counts, inputs.parameters).encode("utf-8"))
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
            ("texts with a grouped paragraph", counts["texts_with_a_grouped_paragraph"], "")]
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
