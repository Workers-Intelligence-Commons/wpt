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

The job never waits on the answer it asked last: it asks the next listing
page as soon as it read one, the contents of several batches before it
reads the first (BATCHES_AHEAD), and each round of a batch's openings one
batch before it reads it, so the freight reads side by side on its
readers. When it asks is fixed by what it read, never by how fast an
answer came, so the job makes the same calls in the same order in every
run, as a resume needs.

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
BATCH_BYTES = 8 << 20  # the most bytes of content of a batch, one entry alone past it
BATCHES_AHEAD = 8  # the batches whose contents are asked before the first of them is read: read side by side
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
    the freight. The next page is asked as soon as a page is read, before its entries are given, so the freight
    lists it while the job reads the contents of this one."""
    def ask(after, read, last):
        ahead = read * (high - last) / max(last - low, 1) if read else size * (high - low) / KEYS
        return freight.depot_later("listing", after=after,
                                   limit=max(1, min(PAGE, math.ceil(ahead + 3 * math.sqrt(ahead)) + 2)))

    read, last = 0, low
    later = ask(None if low == -(1 << 63) else [str(low - 1), *LAST], read, last)
    while later is not None:
        page = later()
        within = [entry for entry in page["entries"] if int(entry["key"]) < high]
        if within:
            read, last = read + len(within), int(within[-1]["key"])
        ended = page["after"] is None or len(within) < len(page["entries"])
        later = None if ended else ask(page["after"], read, last)
        for entry in within:
            if entry["kind"] != PLAIN:
                left[0] += 1
                continue
            yield entry


def _begins_a_file(content: bytes) -> bool:
    end = content.find(b"\n")
    return FILE.match(content[:None if end < 0 else end].decode("utf-8", "replace")) is not None


def _openings(freight, batch: list, repositories: dict, length: int | None):
    """The opening (wpt_corpus.noise.regions) of each (entry, content) of a batch, as a generator that asks the
    freight what it reads and yields before it reads the answers (_batches), then returns the openings: None but for
    a piece of a repository that begins inside a file. Its file is the last one that begins in the text before it,
    about BACK pieces back at most, and its part what that file holds up to the piece. A text is a repository when
    its first line begins a file: repositories gives, for the id of each long text of the batch, a function that
    says so (_Repository). length: about how many characters a piece holds (None: unknown), as the listing says."""
    openings = [None] * len(batch)
    walking = {}  # the place in batch: [the piece to read next, the parts of the pieces read, nearest first]
    for at, (entry, content) in enumerate(batch):
        if entry["piece"] and not _begins_a_file(content) and repositories[entry["id"]]():
            walking[at] = [entry["piece"] - 1, []]
    if length:
        around = {at: _opening_around(freight, *batch[at], length) for at in sorted(walking)}
        while around:  # a round further each, every round's spans asked before one of them is read
            for at, steps in list(around.items()):
                try:
                    next(steps)
                except StopIteration as ended:
                    del around[at]
                    if ended.value is not None:
                        openings[at] = ended.value
                        del walking[at]
            if around:
                yield
    for _ in range(BACK):
        if not walking:
            break
        order = sorted(walking)
        later = freight.contents_later([[batch[at][0]["id"], batch[at][0]["revision"], walking[at][0]]
                                        for at in order])
        yield
        for at, content in zip(order, later()):
            text = content.decode("utf-8")
            piece, parts = walking[at]
            found = last_file(text)
            if found is not None:
                openings[at] = [found[1], max([git_part(text[found[0]:]), *parts], key=GIT_PARTS.index)]
                del walking[at]
            elif piece == 0:
                openings[at] = [None, None]
                del walking[at]
            else:
                walking[at] = [piece - 1, [*parts, git_part(text)]]
    for at in walking:
        openings[at] = [None, None]
    return openings


class _Repository:
    """Whether a long text is a repository, from its first HEAD characters asked now (exchange.Freight.content_later)
    and read once called, only the answer kept: the job asks it once per long text."""

    def __init__(self, freight, entry: dict):
        self._later = freight.content_later(entry["id"], entry["revision"], span=[0, HEAD])
        self._found = None

    def __call__(self) -> bool:
        if self._found is None:
            self._found = _begins_a_file(self._later())
            self._later = None
        return self._found


def _opening_around(freight, entry: dict, content: bytes, length: int):
    """The opening of a piece that begins inside a repository's file, from the text around where it begins, read
    from about one piece before it, then from about BACK when no file begins there, as a generator that yields once
    it asked a span and returns the opening: [path, part], [None, None] when no file begins there; None when the
    piece's first characters are not found in it, or are found at places whose openings differ (its own place among
    them unknown). The depot reads a span or a piece whole parts at a time, so a span reads each part once, where the
    pieces read one at a time read most parts twice or more."""
    first = content[:FOUND_BY * 4].decode("utf-8", "ignore")[:FOUND_BY]
    guess, sought = entry["piece"] * length, first.encode("utf-8")
    text, low = b"", guess + length + len(first)
    for reach in (1, BACK):
        if not first or low == 0:
            break
        start = max(0, guess - reach * length - 1)
        later = freight.content_later(entry["id"], entry["revision"], span=[start, low])
        yield
        text = later() + text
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


def _grouped(entries):
    """The entries in batches of BATCH_TEXTS or BATCH_BYTES at most, in the listing's order."""
    batch, held = [], 0
    for entry in entries:
        if batch and (len(batch) == BATCH_TEXTS or held + entry["bytes"] > BATCH_BYTES):
            yield batch
            batch, held = [], 0
        batch.append(entry)
        held += entry["bytes"]
    if batch:
        yield batch


def _batches(freight, entries, length: int | None):
    """The entries with their contents and openings, a batch at a time (_grouped), each batch's contents asked in
    the order of the texts' numbers (which the depot most likely stores them in) and given in the listing's. The
    contents of BATCHES_AHEAD batches are asked before the first is read, so the freight reads them side by side.
    length: about how many characters a piece holds (None: unknown).

    The job never waits on the answer it asked last, so the freight always has reads to make side by side: the
    contents of a batch, and the head of each long text the job meets for the first time, are read BATCHES_AHEAD
    batches after they were asked; then each round of reads the openings of a batch ask (_openings) is read once one
    more batch was asked. A round goes with the next batch asked, never with how fast an answer came, so the calls
    are the same in every run. Whether a long text is a repository is asked once in the job (_Repository): its
    other pieces, which a large slice holds many of, ask nothing more."""
    asked, opening = deque(), deque()  # batches asked and not read; batches read, as [their steps, what they gave]
    repositories = {}  # the id of each long text met: _Repository

    def ask(batch):
        order = sorted(range(len(batch)),
                       key=lambda at: (batch[at]["owner"], batch[at]["number"], batch[at]["piece"] or 0))
        later = freight.contents_later([[batch[at]["id"], batch[at]["revision"], batch[at]["piece"]] for at in order])
        for one in batch:
            if one["piece"] and one["id"] not in repositories:
                repositories[one["id"]] = _Repository(freight, one)
        return batch, order, later

    def read(batch, order, later):
        contents = [None] * len(batch)
        for at, content in zip(order, later()):
            contents[at] = content
        for one in batch:  # the heads asked with the batch, read now: only what they say is kept
            if one["piece"]:
                repositories[one["id"]]()
        found = list(zip(batch, contents))
        openings = yield from _openings(freight, found, repositories, length)
        return [({key: one[key] for key in ("id", "revision", "piece", "tags")}, content, opening)
                for (one, content), opening in zip(found, openings)]

    def further(one):
        try:
            next(one[0])
        except StopIteration as ended:
            one[0], one[1] = None, ended.value

    def step(started):
        for one in opening:
            if one[0] is not None:
                further(one)
        if started is not None:
            opening.append([read(*started), None])
            further(opening[-1])

    for batch in _grouped(entries):
        asked.append(ask(batch))
        step(asked.popleft() if len(asked) > BATCHES_AHEAD else None)
        while opening and opening[0][0] is None:
            yield opening.popleft()[1]
    while asked or opening:
        step(asked.popleft() if asked else None)
        while opening and opening[0][0] is None:
            yield opening.popleft()[1]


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
    resume needs, and the freight reads on while the workers work. An item Sizing does not let start yet is held,
    and the job reads on: it waits for a worker only when the first of the AHEAD items it holds has not started."""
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
    pool, started = process_pool(sizing, count), {}  # started: each submitted item's future, when it was submitted
    held = deque()  # the items read and not yet submitted, in order: each a [None] in pending until it is

    def start():
        """Submit the held items, in order, while Sizing lets one more start; behind count running, each waits its
        turn in the pool."""
        while held:
            busy = [one for one in started if not one.done()]
            unseen = sum(time.monotonic() - started[one] < SETTLE for one in busy)
            if len(busy) < count and not sizing.may_start(len(busy), unseen):
                return
            place, item = held.popleft()
            place[0] = pool.submit(detected, item)
            started[place[0]] = time.monotonic()

    def first():
        """The lines of the first item, once it ran: it waits for a worker while Sizing holds it back."""
        place = pending.popleft()
        while place[0] is None:
            wait([one for one in started if not one.done()], timeout=POLL, return_when=FIRST_COMPLETED)
            start()
        del started[place[0]]
        return place[0].result()

    try:
        for item in items:
            place = [None]
            pending.append(place)
            held.append((place, item))
            start()
            while len(pending) > AHEAD:
                yield first()
        while pending:
            yield first()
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
