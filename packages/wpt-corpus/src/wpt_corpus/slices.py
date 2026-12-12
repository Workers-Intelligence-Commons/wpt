"""A slice of a snapshot's plain texts, read for a job that looks at each
text alone, and the work on them spread over worker processes.

A slice is a part of the listing's export keys, `slice: [start, end]`,
fractions of the whole range of keys from 0 to 1 (bounds). The keys are
hashes of the texts' ids and pieces' names, so a slice holds about its
share of the texts and pieces, drawn evenly: a narrow slice is a sample,
and slices that cut [0, 1] together read every text once.

The reading never waits on the answer it asked last: it asks the next
listing page as soon as it read one, and the contents of AHEAD batches
before it reads the first, so the freight reads side by side on its
readers. When it asks is fixed by what it read, never by how fast an
answer came, so a job makes the same calls in the same order in every run,
as a resume needs. The purity job (wpt_corpus.purity_job) reads its slices
the same way with code of its own, which also reads a piece's opening.

    checked(settings, allowed, what)    ValueError for a setting not allowed
    bounds(slice)                       the export keys a slice covers
    plain(freight, chosen, left)        each plain entry of the slice with its content, in the listing's order
    items(entries)                      the entries cut into the workers' items
    worked(work, items, threads, what)  work(item) of each item, in order, on worker processes
"""

import math
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait

from wic_utils.parallel import POLL, SETTLE, Sizing, process_pool

PLAIN = "plain"
BATCH_TEXTS = 4096  # the most entries one batch reads, which is the most one contents call names
BATCH_BYTES = 8 << 20  # the most bytes of content of a batch, one entry alone past it
AHEAD = 8  # the batches whose contents are asked before the first of them is read: read side by side
WORK_BYTES = 4 << 20  # the most bytes of content of one worker's item, one entry alone past it
HELD = 32  # the items handed to the workers before the first one's result is given
KEYS = 1 << 64  # how many export keys there are, from -2**63 on
LAST = ["\U0010ffff", 1 << 62, 1 << 62]  # an owner, number and piece after every entry's of the same key
PAGE = 65_536  # the most entries one listing call gives


def checked(settings: dict, allowed: set, what: str):
    """ValueError when settings name one not in allowed; what names the settings' owner in the error."""
    if set(settings) - allowed:
        raise ValueError(f"no setting {', '.join(sorted(set(settings) - allowed))}: {what} takes "
                         f"{', '.join(sorted(allowed))}")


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
    others. Each page asks for about the entries left before high, as many as the keys read so far say, or as the
    listing's size says the first time; the next page is asked as soon as a page is read."""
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


def _asked(freight, batch: list):
    """The batch, with its contents asked now in the order of the texts' numbers (which the depot most likely
    stores them in), read once called and given in the batch's order."""
    order = sorted(range(len(batch)), key=lambda at: (batch[at]["owner"], batch[at]["number"], batch[at]["piece"] or 0))
    later = freight.contents_later([[batch[at]["id"], batch[at]["revision"], batch[at]["piece"]] for at in order])

    def read():
        contents = [None] * len(batch)
        for at, content in zip(order, later()):
            contents[at] = content
        return contents
    return batch, read


def plain(freight, chosen, left: list):
    """Each plain entry of the slice chosen, with its content, in the listing's order: ({id, revision, piece, tags},
    content). left[0] counts the entries of other kinds. ValueError for a slice that is no part of [0, 1]."""
    low, high = bounds(chosen)
    size = freight.depot("listing_size")["entries"]
    asked = deque()
    for batch in _grouped(_entries(freight, low, high, size, left)):
        asked.append(_asked(freight, batch))
        if len(asked) > AHEAD:
            yield from _given(*asked.popleft())
    while asked:
        yield from _given(*asked.popleft())


def _given(batch: list, read):
    for entry, content in zip(batch, read()):
        yield {key: entry[key] for key in ("id", "revision", "piece", "tags")}, content


def items(entries):
    """The entries, in order, cut into the workers' items of WORK_BYTES of content at most."""
    item, held = [], 0
    for one in entries:
        if item and held + len(one[1]) > WORK_BYTES:
            yield item
            item, held = [], 0
        item.append(one)
        held += len(one[1])
    if item:
        yield item


def worked(work, items, threads: int, what: str):
    """work(item) of each item, in order, on worker processes when threads > 1 (work a function a worker process
    can import). The result of an item is given once HELD more were read, whatever the workers' pace: so the job's
    calls come in the same order in every run, and the freight reads on while the workers work. An item Sizing does
    not let start yet is held, and the reading goes on: it waits for a worker only when the first of the HELD items
    it holds has not started."""
    pending = deque()
    if threads <= 1:
        for item in items:
            pending.append(work(item))
            while len(pending) > HELD:
                yield pending.popleft()
        yield from pending
        return
    sizing = Sizing(what)
    count = min(sizing.limit, threads)
    pool, started = process_pool(sizing, count), {}  # started: each submitted item's future, when it was submitted
    held = deque()  # the items read and not yet submitted, in order: each a [None] in pending until it is

    def start():
        while held:
            busy = [one for one in started if not one.done()]
            unseen = sum(time.monotonic() - started[one] < SETTLE for one in busy)
            if len(busy) < count and not sizing.may_start(len(busy), unseen):
                return
            place, item = held.popleft()
            place[0] = pool.submit(work, item)
            started[place[0]] = time.monotonic()

    def first():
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
            while len(pending) > HELD:
                yield first()
        while pending:
            yield first()
    finally:
        pool.shutdown(cancel_futures=True)
