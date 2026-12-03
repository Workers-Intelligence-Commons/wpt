"""The noise jobs (wpt_corpus.jobs): the noise every rule finds in the
plain texts of a slice of a snapshot (wpt_corpus.noise), and the summary of
several slices' deliveries. Its module imports only what the jobs need, so
the code a request sends for them, and the delivery key, covers that code
alone (wpt_corpus.code).

A slice is a part of the listing's export keys, `slice: [start, end]`,
fractions of the whole range of keys from 0 to 1. The keys are hashes of
the texts' ids and pieces' names, so a slice holds about its share of the
texts and pieces, drawn evenly: a narrow slice is a sample, and slices that
cut [0, 1] together read every text once. A long run is sent as several
slices, each its own request and delivery: one that ended is found on the
dock again and never made twice, and a stopped one resumes alone.

A piece of a long repository text that begins inside a file is read with
its opening (wpt_corpus.noise.regions): the job reads the text before it,
about BACK pieces at most, back to the line that begins that file. It reads
it as spans of characters around where the piece begins, the listing saying
how long a piece is about, and finds the piece in them by its first
characters; where they are not found, or found at places whose openings
differ, it reads the pieces before it one at a time instead. The pieces of
one text come in no order in the listing, so nothing is carried from one to
the next.

The noise job writes:

    counts.jsonl        one line per plain text or piece read (wpt_corpus.noise.detect.counts)
    passages.jsonl      one line per text or piece that a rule that cuts found something in: its passages
    summary.json        {rules, summary}: each rule's name and action, the summary's state (wpt_corpus.noise.summary)
    summary.md          the summary as tables

The dock compresses each file as it stores it.

The summary job reads the summary.json of each of its inputs, deliveries
of the noise job made by the same rules, and writes the summary.json and
summary.md of them all.

    noise, summary            the programs' entries
    noise_job, summary_job    what each job answers
"""

import json
import math
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait

from wic_utils.parallel import POLL, SETTLE, Sizing, process_pool

from . import exchange
from .noise.detect import detected
from .noise.regions import FILE, GIT_PARTS, last_file
from .noise.rules import RULES, git_part
from .noise.summary import Summary
from .sampling import checked

PLAIN = "plain"
BATCH_TEXTS = 4096  # the most entries one batch reads, which is the most one contents call names
BATCH_BYTES = 64 << 20  # the most bytes of content of a batch, one entry alone past it
WORK_BYTES = 4 << 20  # the most bytes of content of one worker's item, one entry alone past it
AHEAD = 32  # the items read and handed to the workers before the first one's lines are written
KEYS = 1 << 64  # how many export keys there are, from -2**63 on
LAST = ["\U0010ffff", 1 << 62, 1 << 62]  # an owner, number and piece after every entry's of the same key
PAGE = 65_536  # the most entries one listing call gives
HEAD = 1024  # the characters of a long text read to tell whether it is a repository: its first `=== path` line
BACK = 8  # the most pieces read back to find the file a piece begins in
FOUND_BY = 4096  # the first characters of a piece by which it is found in the span read around it
COUNTS, PASSAGES, SUMMARY, TABLE = "counts.jsonl", "passages.jsonl", "summary.json", "summary.md"


def noise():
    """The noise job."""
    sys.exit(exchange.run(noise_job))


def summary():
    """The summary job."""
    sys.exit(exchange.run(summary_job))


def rules() -> list[dict]:
    return [{"name": one.name, "action": "cut" if one.cut else ("count" if one.noise else "measure")}
            for one in RULES]


def bounds(chosen) -> tuple[int, int]:
    """The export keys a slice [start, end] covers: from the first, up to the second excluded. ValueError for a
    slice that is no part of [0, 1]."""
    if (not isinstance(chosen, list) or len(chosen) != 2
            or not all(isinstance(one, int | float) and not isinstance(one, bool) for one in chosen)
            or not 0 <= chosen[0] < chosen[1] <= 1):
        raise ValueError(f"a slice is [start, end], 0 <= start < end <= 1: {chosen!r}")
    return -(1 << 63) + int(chosen[0] * KEYS), -(1 << 63) + int(chosen[1] * KEYS)


def _entries(freight, low: int, high: int, size: int, left: list):
    """The plain entries of the listing whose keys lie from low to high excluded, in order; left[0] counts the
    others (items). Each page asks for about the entries left before high, as many as the keys read so far say, or
    as the listing's size (its entries) says the first time: a slice reads few entries past its end, each logged by
    the freight."""
    after = None if low == -(1 << 63) else [str(low - 1), *LAST]
    read, last = 0, low
    while True:
        if read:
            ahead = read * (high - last) / max(last - low, 1)
        else:
            ahead = size * (high - low) / KEYS
        page = freight.depot("listing", after=after,
                             limit=max(1, min(PAGE, math.ceil(ahead + 3 * math.sqrt(ahead)) + 2)))
        for entry in page["entries"]:
            key = int(entry["key"])
            if key >= high:
                return
            read, last = read + 1, key
            if entry["kind"] != PLAIN:
                left[0] += 1
                continue
            yield entry
        if page["after"] is None:
            return
        after = page["after"]


def _begins_a_file(content: bytes) -> bool:
    end = content.find(b"\n")
    return FILE.match(content[:None if end < 0 else end].decode("utf-8", "replace")) is not None


def _openings(freight, batch: list, length: int | None) -> list:
    """The opening (wpt_corpus.noise.regions) of each (entry, content) of a batch: None but for a piece of a
    repository that begins inside a file. Its file is the last one that begins in the text before it, about BACK
    pieces back at most, and its part what that file holds up to the piece. A text is a repository when its first
    line begins a file. length: about how many characters a piece holds (None: unknown), as the listing says."""
    openings = [None] * len(batch)
    walking = {}  # the place in batch: [the piece to read next, the parts of the pieces read, nearest first]
    for at, (entry, content) in enumerate(batch):
        if entry["piece"] and not _begins_a_file(content) and _begins_a_file(
                freight.content(entry["id"], entry["revision"], span=[0, HEAD])):
            walking[at] = [entry["piece"] - 1, []]
    if length:
        for at in sorted(walking):
            found = _opening_around(freight, *batch[at], length)
            if found is not None:
                openings[at] = found
                del walking[at]
    for _ in range(BACK):
        if not walking:
            break
        order = sorted(walking)
        read = freight.contents([[batch[at][0]["id"], batch[at][0]["revision"], walking[at][0]] for at in order])
        for at, content in zip(order, read):
            text = content.decode("utf-8")
            piece, later = walking[at]
            found = last_file(text)
            if found is not None:
                openings[at] = [found[1], max([git_part(text[found[0]:]), *later], key=GIT_PARTS.index)]
                del walking[at]
            elif piece == 0:
                openings[at] = [None, None]
                del walking[at]
            else:
                walking[at] = [piece - 1, [*later, git_part(text)]]
    for at in walking:
        openings[at] = [None, None]
    return openings


def _opening_around(freight, entry: dict, content: bytes, length: int) -> list | None:
    """The opening of a piece that begins inside a repository's file, from the text around where it begins, read
    from about one piece before it, then from about BACK when no file begins there: [path, part], [None, None] when
    none does; None when the piece's first characters are not found in it, or are found at places whose openings
    differ (its own place among them unknown). The depot reads a span or a piece whole parts at a time, so a span
    reads each part once, where the pieces read one at a time read most parts twice or more."""
    first = content[:FOUND_BY * 4].decode("utf-8", "ignore")[:FOUND_BY]
    guess, sought = entry["piece"] * length, first.encode("utf-8")
    text, low = b"", guess + length + len(first)
    for reach in (1, BACK):
        if not first or low == 0:
            break
        start = max(0, guess - reach * length - 1)
        text = freight.content(entry["id"], entry["revision"], span=[start, low]) + text
        low = start
        # between two places of the same opening, every place has it: the file is the last that begins before a
        # place, and a file's part only goes on
        found = {_before(text, place, low > 0) for place in {text.find(sought), text.rfind(sought)} if place >= 0}
        if len(found) != 1:
            return None
        (found,) = found
        if found is not None:
            return [found[1], found[2]]
    return [None, None] if first else None


def _before(text: bytes, place: int, inside: bool) -> tuple | None:
    """(where it begins, path, part) of the last file of text (UTF-8 bytes) that begins before place, None without
    one. inside: text may begin inside a line, so the file's line is one that begins after its first line end."""
    skip = text.find(b"\n", 0, place) + 1 if inside else 0
    if inside and not skip:
        return None
    found = last_file(text, skip, place)
    return None if found is None else (found[0], found[1], git_part(text[found[0]:place].decode("utf-8")))


def _batches(freight, entries, length: int | None):
    """The entries with their contents and openings, BATCH_TEXTS or BATCH_BYTES at most a batch, read one batch at a
    time, in the order of the texts' numbers (which the depot most likely stores them in), given in the listing's.
    length: about how many characters a piece holds (None: unknown)."""
    batch, held = [], 0

    def read(batch):
        order = sorted(range(len(batch)),
                       key=lambda at: (batch[at]["owner"], batch[at]["number"], batch[at]["piece"] or 0))
        contents = [None] * len(batch)
        for at, content in zip(order, freight.contents([[batch[at]["id"], batch[at]["revision"], batch[at]["piece"]]
                                                       for at in order])):
            contents[at] = content
        found = list(zip(batch, contents))
        return [({key: one[key] for key in ("id", "revision", "piece", "tags")}, content, opening)
                for (one, content), opening in zip(found, _openings(freight, found, length))]
    for entry in entries:
        if batch and (len(batch) == BATCH_TEXTS or held + entry["bytes"] > BATCH_BYTES):
            yield read(batch)
            batch, held = [], 0
        batch.append(entry)
        held += entry["bytes"]
    if batch:
        yield read(batch)


def _items(batches):
    """The entries of the batches, in order, cut into the workers' items of WORK_BYTES at most."""
    item, held = [], 0
    for batch in batches:
        for one in batch:
            if item and held + len(one[1]) > WORK_BYTES:
                yield item
                item, held = [], 0
            item.append(one)
            held += len(one[1])
    if item:
        yield item


def _detected(items, threads: int):
    """detected of each item, in order, on worker processes when threads > 1. The lines of an item are given once
    AHEAD more were read, whatever the workers' pace: so the job's calls come in the same order in every run, as a
    resume needs, and the freight reads on while the workers work."""
    pending = deque()
    if threads <= 1:
        for item in items:
            pending.append(detected(item))
            while len(pending) > AHEAD:
                yield pending.popleft()
        yield from pending
        return
    sizing = Sizing("noise workers")
    count = min(sizing.limit, threads)
    pool, started = process_pool(sizing, count), {}
    try:
        for item in items:
            while True:  # one more running only as Sizing allows; behind count running, it waits its turn
                busy = [one for one in pending if not one.done()]
                unseen = sum(time.monotonic() - started[one] < SETTLE for one in busy)
                if len(busy) >= count or sizing.may_start(len(busy), unseen):
                    break
                wait(busy, timeout=POLL, return_when=FIRST_COMPLETED)
            future = pool.submit(detected, item)
            started[future] = time.monotonic()
            pending.append(future)
            while len(pending) > AHEAD:
                done = pending.popleft()
                del started[done]
                yield done.result()
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(cancel_futures=True)


def noise_job(freight) -> dict:
    """Run every rule on the plain texts of the slice of the settings, and write what they found: what the job
    answers, {slice, texts, long_texts, characters, items, rules}."""
    settings = freight.settings
    checked(settings, {"slice"}, "the noise job")
    chosen = settings.get("slice", [0, 1])
    low, high = bounds(chosen)
    left, made = [0], Summary()
    size = freight.depot("listing_size")
    freight.begin(COUNTS)
    freight.begin(PASSAGES)
    entries = _entries(freight, low, high, size["entries"], left)
    for counted, cut, state in _detected(_items(_batches(freight, entries, size.get("piece_characters"))),
                                         freight.threads):
        freight.append(COUNTS, counted)
        freight.append(PASSAGES, cut)
        made.merge(state)
    freight.end(COUNTS)
    freight.end(PASSAGES)
    every = made.groups.get("(all)", {"texts": 0, "pieced": set(), "characters": 0})
    _write_summary(freight, made)
    freight.log(f"slice {chosen}: {every['texts']:,} whole texts and pieces of {len(every['pieced']):,} long ones, "
                f"{every['characters']:,} characters; {left[0]:,} items left out")
    return {"slice": chosen, "texts": every["texts"], "long_texts": len(every["pieced"]),
            "characters": every["characters"], "items": left[0], "rules": rules()}


def _write_summary(freight, made: Summary):
    freight.write(SUMMARY, json.dumps({"rules": rules(), "summary": made.state()}, ensure_ascii=False,
                                      sort_keys=True).encode("utf-8"))
    freight.write(TABLE, made.table().encode("utf-8"))


def summary_job(freight) -> dict:
    """Add up the summaries of the inputs, each a noise job's delivery, and write them: what the job answers,
    {inputs, rules}. ValueError without an input, or for an input made by other rules."""
    checked(freight.settings, set(), "the summary job")
    if not freight.inputs:
        raise ValueError("the summary job adds up the summaries of its inputs, and the request names none")
    made = Summary()
    for name in sorted(freight.inputs):
        held = json.loads(freight.input(name, SUMMARY))
        if held["rules"] != rules():
            raise ValueError(f"the input {name} was made by other rules than this summary's: make it again")
        made.merge(held["summary"])
    _write_summary(freight, made)
    return {"inputs": sorted(freight.inputs), "rules": rules()}
