"""The duplicates jobs (wpt_corpus.jobs): the signatures of the paragraphs
of a slice of a snapshot's plain texts (wpt_corpus.duplicates.paragraphs),
and the groups of near-duplicate paragraphs found among the slices'
deliveries. Its module imports only what the jobs need, so the code a
request sends for them, and the delivery key, covers that code alone
(wpt_corpus.code).

Two copies of a paragraph can lie in different slices, so a slice decides
nothing: it reads its texts (wpt_corpus.slices) and writes, for each kept
paragraph, where it lies and its signature. The groups job gathers them
all, and nothing it finds is written to the depot:

1. Exact: the paragraphs whose words are the same share an exact key;
   each such set becomes one group, its pairs of similarity 1, and only
   its first paragraph (the least index) goes on.
2. Buckets: the paragraphs that go on, by the value of each LSH band; a
   bucket of two or more makes the pairs to check (groups.bucket_pairs).
3. Check: each pair to check, once, its two paragraphs read again from the
   snapshot (their shingles found on worker processes) and the Jaccard
   similarity of their shingles measured; a pair at THRESHOLD or above is
   kept. No pair is kept on its signatures alone.
4. Groups: the paragraphs the kept pairs join (groups.components), each
   group named by its least index.

A paragraph's index is its place among the kept paragraphs of every
input, the inputs taken in the order of their names. Steps 1 and 2 sort
their rows a partition at a time, the partitions put in the job's store,
a file on the freight's disk (groups.Spill): so the memory the job takes
follows a partition's rows, and those of the pairs it checks at once
(CHECK_PAIRS), more than the whole depot's. The pairs to check are kept
the same way, by the index of their first paragraph.

The paragraphs job writes:

    locations.jsonl   one line per entry with a kept paragraph: {id, revision, piece, spans [[start, end], ...]}
    signatures.bin    one row per kept paragraph, in the order of the spans: paragraphs.COLUMNS 64-bit values
    summary.json      {parameters, counts}: what decides the signatures, and what the slice read

The groups job writes:

    members.jsonl     one line per paragraph in a group, in order of index: {group, index, id, revision, piece,
                      start, end}
    pairs.jsonl       one line per kept pair, by group: {group, first, second, similarity, exact}; first and second
                      are indexes of members.jsonl, exact when their words are the same
    summary.json      {parameters, threshold, counts}
    summary.md        the counts as tables

    paragraphs, groups              the programs' entries
    paragraphs_job, groups_job      what each job answers
"""

import json
import math
import sys
import time
from collections import deque

import numpy as np

from . import exchange
from .duplicates import groups as grouping
from .duplicates.paragraphs import BANDS, COLUMNS, PARAMETERS, SIZES, THRESHOLD, signed, similarity, sizes_table, \
    wanted_shingles
from .slices import checked, items, plain, worked

try:
    import resource
except ImportError:  # Windows: the peak memory goes unsaid
    resource = None

LOCATIONS, SIGNATURES, SUMMARY, TABLE = "locations.jsonl", "signatures.bin", "summary.json", "summary.md"
MEMBERS, PAIRS = "members.jsonl", "pairs.jsonl"
PARTITION_BYTES = 256 << 20  # about the bytes of rows a partition holds, which the job sorts at once
BANDS_AT_ONCE = 4  # the bands whose rows are bucketed in one pass over the inputs
CHECK_PAIRS = 1 << 19  # the pairs checked at once, whose paragraphs are read again together
READ_TEXTS = 256  # the entries one contents call of the check names
READ_AHEAD = 8  # the contents calls of the check asked before the first is read
SIMILARITIES = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)  # the least similarity of each row of the checked pairs
GROUP_SIZES = (2, 3, 10, 100, 1000)  # the least paragraphs of each row of the groups' sizes


def paragraphs():
    """The paragraphs job."""
    sys.exit(exchange.run(paragraphs_job))


def groups():
    """The groups job."""
    sys.exit(exchange.run(groups_job))


def _empty_counts() -> dict:
    return {"entries": 0, "characters": 0, "paragraphs": 0, "kept": 0, "kept_characters": 0, "sizes": sizes_table()}


def _merged(into: dict, counts: dict):
    for name in ("entries", "characters", "paragraphs", "kept", "kept_characters"):
        into[name] += counts[name]
    for row, (paragraphs_, characters) in enumerate(counts["sizes"]):
        into["sizes"][row][0] += paragraphs_
        into["sizes"][row][1] += characters


def paragraphs_job(freight) -> dict:
    """Write where each kept paragraph of the plain texts of the slice of the settings lies, and its signature: what
    the job answers, {slice, entries, paragraphs, kept, items, parameters}."""
    settings = freight.settings
    checked(settings, {"slice"}, "the paragraphs job")
    chosen = settings.get("slice", [0, 1])
    left, made = [0], _empty_counts()
    freight.begin(LOCATIONS)
    freight.begin(SIGNATURES)
    for lines, rows, counts in worked(signed, items(plain(freight, chosen, left)), freight.threads,
                                      "duplicates workers"):
        freight.append(LOCATIONS, lines)
        freight.append(SIGNATURES, rows)
        _merged(made, counts)
    freight.end(LOCATIONS)
    freight.end(SIGNATURES)
    freight.write(SUMMARY, json.dumps({"parameters": PARAMETERS, "counts": made}, sort_keys=True).encode("utf-8"))
    freight.log(f"slice {chosen}: {made['entries']:,} entries, {made['characters']:,} characters, "
                f"{made['paragraphs']:,} paragraphs of which {made['kept']:,} kept; {left[0]:,} items left out")
    return {"slice": chosen, "entries": made["entries"], "paragraphs": made["paragraphs"], "kept": made["kept"],
            "items": left[0], "parameters": PARAMETERS}


class _Inputs:
    """The slices' deliveries, in the order of their names: each one's kept paragraphs numbered from offsets[n]."""

    def __init__(self, freight):
        self.freight, self.names = freight, sorted(freight.inputs)
        if not self.names:
            raise ValueError("the groups job gathers the paragraphs of its inputs, and the request names none")
        self.summaries = []
        for name in self.names:
            held = json.loads(freight.input(name, SUMMARY))
            if held.get("parameters") != PARAMETERS:
                raise ValueError(f"the input {name} was made with other parameters than this job's: make it again")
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

    def located(self, wanted: np.ndarray):
        """(index, (id, revision, piece), start, end) of each index of wanted (sorted, distinct), in order."""
        for at, name in enumerate(self.names):
            low, high = self.offsets[at], self.offsets[at + 1]
            begin, end = np.searchsorted(wanted, [low, high])
            if begin == end:
                continue
            chosen, place, index = wanted[begin:end], 0, int(low)
            for line in self.freight.input(name, LOCATIONS).decode("utf-8").splitlines():
                held = json.loads(line)
                spans = held["spans"]
                upto = place
                while upto < len(chosen) and chosen[upto] < index + len(spans):
                    upto += 1
                for one in chosen[place:upto]:
                    start, stop = spans[int(one) - index]
                    yield int(one), (held["id"], held["revision"], held["piece"]), start, stop
                place, index = upto, index + len(spans)
                if place == len(chosen):
                    break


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
    """(first, second) of the pairs of paragraphs whose words are the same, second each set's first, and whether
    each paragraph is one that does not go on (not its set's first)."""
    bits = _bits(inputs.total, 3)
    spill = grouping.Spill(freight.put, freight.get, "exact", 1 << bits, 3)
    for offset, rows in inputs.signatures():
        index = np.arange(offset, offset + len(rows), dtype=np.uint64)
        spill.add(_partition(rows[:, 0], bits), np.column_stack([rows[:, 0], rows[:, 1], index]))
    spill.flush()
    first, second = [], []
    dropped = np.zeros(inputs.total, dtype=bool)
    for at in range(spill.partitions):
        rows = spill.read(at)
        rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
        begins, ends = grouping.runs(rows[:, :2])
        if not len(begins):
            continue
        sizes = ends - begins
        heads = np.repeat(rows[begins, 2], sizes - 1)
        places = np.repeat(begins + 1, sizes - 1) + np.arange(int((sizes - 1).sum())) - np.repeat(
            np.cumsum(sizes - 1) - (sizes - 1), sizes - 1)
        first.append(rows[places, 2])
        second.append(heads)
        dropped[rows[places, 2].astype(np.int64)] = True
    first = np.concatenate(first) if first else np.zeros(0, dtype=np.uint64)
    second = np.concatenate(second) if second else np.zeros(0, dtype=np.uint64)
    counts["exact_sets"] = len(np.unique(second))
    counts["exact_copies"] = len(first)
    return np.minimum(first, second), np.maximum(first, second), dropped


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


def _contents(freight, entries: list, by_entry: dict):
    """(entry, content, the starts of its paragraphs wanted) of each entry, in order, the contents of READ_AHEAD
    calls asked before the first is read."""
    asked = deque()
    for begin in range(0, len(entries), READ_TEXTS):
        batch = entries[begin:begin + READ_TEXTS]
        asked.append((batch, freight.contents_later([list(one) for one in batch])))
        if len(asked) > READ_AHEAD:
            batch, later = asked.popleft()
            yield from ((entry, content, [start for _, start in by_entry[entry]])
                        for entry, content in zip(batch, later()))
    while asked:
        batch, later = asked.popleft()
        yield from ((entry, content, [start for _, start in by_entry[entry]]) for entry, content in zip(batch, later()))


def _read_sets(freight, inputs: _Inputs, wanted: np.ndarray) -> dict[int, np.ndarray]:
    """{index: its shingles} of each paragraph of wanted (sorted, distinct), read again from the snapshot, the
    shingles found on the worker processes (wanted_shingles)."""
    by_entry = {}
    for index, entry, start, _ in inputs.located(wanted):
        by_entry.setdefault(entry, []).append((index, start))
    entries = sorted(by_entry, key=lambda one: (one[0], one[2] if one[2] is not None else -1))
    found = {}
    for done in worked(wanted_shingles, items(_contents(freight, entries, by_entry)), freight.threads,
                       "duplicates check workers"):
        for entry, sets in done:
            for index, start in by_entry[entry]:
                found[index] = sets[start]
    return found


def _checked(freight, inputs: _Inputs, pairs: grouping.Spill, counts: dict) -> tuple:
    """(first, second, similarity) of the pairs to check whose similarity is THRESHOLD or above; counts gets how
    many were checked and the rows of their similarities."""
    kept_first, kept_second, kept_similarity = [], [], []
    rows_of = [0] * len(SIMILARITIES)
    checked_ = 0
    for at in range(pairs.partitions):
        rows = pairs.read(at)
        if not len(rows):
            continue
        rows = np.unique(rows, axis=0)
        for begin in range(0, len(rows), CHECK_PAIRS):
            chunk = rows[begin:begin + CHECK_PAIRS]
            sets = _read_sets(freight, inputs, np.unique(chunk.ravel()))
            measured = np.array([similarity(sets[int(one)], sets[int(two)]) for one, two in chunk])
            checked_ += len(chunk)
            for row in np.searchsorted(SIMILARITIES, measured, side="right") - 1:
                rows_of[row] += 1
            kept = measured >= THRESHOLD
            kept_first.append(chunk[kept, 0])
            kept_second.append(chunk[kept, 1])
            kept_similarity.append(measured[kept])
    counts["checked"], counts["similarities"] = checked_, rows_of
    if not kept_first:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0)
    return np.concatenate(kept_first), np.concatenate(kept_second), np.concatenate(kept_similarity)


def _lines(rows: list[dict]) -> bytes:
    return "".join(json.dumps(one, ensure_ascii=False, separators=(",", ":")) + "\n" for one in rows).encode("utf-8")


def _written(freight, inputs: _Inputs, first, second, similarities, exact, counts: dict):
    """Write the members and the pairs of every group, and count them."""
    nodes, named = grouping.components(first, second) if len(first) else (np.zeros(0, np.uint64),) * 2
    lengths = np.zeros(len(nodes), dtype=np.int64)
    texts, owner = {}, np.zeros(len(nodes), dtype=np.int64)  # each node's text, as a number
    freight.begin(MEMBERS)
    held = []
    for place, (index, entry, start, end) in enumerate(inputs.located(nodes)):
        lengths[place] = end - start
        owner[place] = texts.setdefault(entry[0], len(texts))
        held.append({"group": int(named[place]), "index": index, "id": entry[0], "revision": entry[1],
                     "piece": entry[2], "start": start, "end": end})
        if len(held) >= 65_536:
            freight.append(MEMBERS, _lines(held))
            held = []
    freight.append(MEMBERS, _lines(held))
    freight.end(MEMBERS)
    left, right = np.searchsorted(nodes, first), np.searchsorted(nodes, second)
    group = named[left] if len(first) else np.zeros(0, dtype=np.uint64)
    order = np.lexsort((second, first, group))
    freight.begin(PAIRS)
    held = []
    for at in order:
        held.append({"group": int(group[at]), "first": int(first[at]), "second": int(second[at]),
                     "similarity": round(float(similarities[at]), 4), "exact": bool(exact[at])})
        if len(held) >= 65_536:
            freight.append(PAIRS, _lines(held))
            held = []
    freight.append(PAIRS, _lines(held))
    freight.end(PAIRS)
    names, sizes = np.unique(named, return_counts=True)
    total = np.zeros(len(names), dtype=np.int64)
    largest = np.zeros(len(names), dtype=np.int64)
    slot = np.searchsorted(names, named)
    np.add.at(total, slot, lengths)
    np.maximum.at(largest, slot, lengths)
    within = owner[left] == owner[right] if len(first) else np.zeros(0, dtype=bool)
    counts.update({
        "kept_pairs": len(first), "exact_pairs": int(exact.sum()), "near_pairs": int((~exact).sum()),
        "pairs_within_a_text": int(within.sum()), "pairs_across_texts": int((~within).sum()),
        "groups": len(names), "grouped_paragraphs": len(nodes), "grouped_characters": int(lengths.sum()),
        "removable_characters": int((total - largest).sum()), "largest_group": int(sizes.max()) if len(sizes) else 0,
        "group_sizes": [int(((sizes >= low) & (sizes < high)).sum())
                        for low, high in zip(GROUP_SIZES, [*GROUP_SIZES[1:], 1 << 62])],
        "texts_with_a_grouped_paragraph": len(texts)})


def groups_job(freight) -> dict:
    """Gather the kept paragraphs of the inputs, each a paragraphs job's delivery, into groups of near-duplicates,
    and write them: what the job answers, {inputs, paragraphs, groups, parameters, threshold}."""
    checked(freight.settings, set(), "the groups job")
    steps = _Steps(freight)
    inputs = _Inputs(freight)
    counts = _empty_counts()
    for one in inputs.summaries:
        _merged(counts, one)
    steps.said("inputs", f"{len(inputs.names)} inputs, {inputs.total:,} kept paragraphs")
    first, second, dropped = _exact(freight, inputs, counts)
    steps.said("exact", f"{counts['exact_copies']:,} copies of {counts['exact_sets']:,} paragraphs")
    pairs = _candidates(freight, inputs, dropped, counts)
    steps.said("buckets", f"{counts['buckets']:,} buckets")
    near_first, near_second, near_similarity = _checked(freight, inputs, pairs, counts)
    steps.said("check", f"{counts['checked']:,} pairs checked, {len(near_first):,} kept")
    exact = np.concatenate([np.ones(len(first), dtype=bool), np.zeros(len(near_first), dtype=bool)])
    _written(freight, inputs, np.concatenate([first, near_first]), np.concatenate([second, near_second]),
             np.concatenate([np.ones(len(first)), near_similarity]), exact, counts)
    steps.said("groups", f"{counts['groups']:,} groups of {counts['grouped_paragraphs']:,} paragraphs")
    freight.write(SUMMARY, json.dumps({"parameters": PARAMETERS, "threshold": THRESHOLD, "counts": counts},
                                      sort_keys=True).encode("utf-8"))
    freight.write(TABLE, table(counts).encode("utf-8"))
    return {"inputs": inputs.names, "paragraphs": inputs.total, "groups": counts["groups"],
            "parameters": PARAMETERS, "threshold": THRESHOLD}


def table(counts: dict) -> str:
    """The counts as markdown tables."""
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
            ("texts with a grouped paragraph", counts["texts_with_a_grouped_paragraph"], "")]
    text = (f"# Near-duplicate paragraphs\n\nJaccard similarity of {PARAMETERS['shingle']}-word shingles at "
            f"{THRESHOLD} or above, paragraphs of {PARAMETERS['min_words']} words or more.\n\n"
            "| count | value | share |\n|---|---:|---:|\n")
    text += "".join(f"| {name} | {value:,} | {part} |\n" for name, value, part in rows)
    text += "\n## Paragraphs by words\n\n| words from | paragraphs | characters |\n|---:|---:|---:|\n"
    text += "".join(f"| {low:,} | {held[0]:,} | {held[1]:,} |\n" for low, held in zip(SIZES, counts["sizes"]))
    text += "\n## Pairs checked by similarity\n\n| similarity from | pairs |\n|---:|---:|\n"
    text += "".join(f"| {low} | {held:,} |\n" for low, held in zip(SIMILARITIES, counts["similarities"]))
    text += "\n## Groups by size\n\n| paragraphs from | groups |\n|---:|---:|\n"
    text += "".join(f"| {low:,} | {held:,} |\n" for low, held in zip(GROUP_SIZES, counts["group_sizes"]))
    return text
