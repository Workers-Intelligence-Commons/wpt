"""The purity job (wpt_corpus.jobs): of a slice of a snapshot's plain
texts, what every rule of noise finds (wpt_corpus.noise), what each
repository's history says of its commits (wpt_corpus.purity.history), and
where each paragraph that stays once the rules that cut have cut lies,
with its signature (wpt_corpus.purity.slice). The purity groups job
(wpt_corpus.purity_groups_job) gathers the deliveries of every slice and
decides what to remove. Its module imports only what the job needs, so
the code a request sends for it, and the delivery key, covers that code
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

The job's settings are {slice, run_words}: run_words, about the words of
each run a long block is cut into (paragraphs.RUN_WORDS by default). It
writes:

    counts.jsonl        one line per plain text or piece read (wpt_corpus.noise.detect.counts)
    passages.jsonl      one line per text or piece that a rule that cuts found something in: its passages
    history.jsonl       one line per text or piece of a repository: {id, revision, piece, files, commits}
                        (wpt_corpus.purity.history.facts), and for a piece {ends, lost} (joins)
    locations.jsonl     one line per text or piece with a kept paragraph or a file of code that goes on in
                        another piece: {id, revision, piece, genre, spans [[start, end], ...], files [[first,
                        last], ...], code [[start, end, first, last, path, continued, continues], ...]}: files,
                        the runs of its paragraphs that begin in a file of a repository's last state; code, its
                        files of code and the places of their paragraphs (purity.slice._coded)
    samples.jsonl       of each rule that cuts and each genre, passages drawn at random with the text around them
                        (wpt_corpus.purity.samples)
    signatures.bin      one row per kept paragraph, in the order of the spans: paragraphs.COLUMNS 64-bit values
    summary.json        {rules, parameters, noise, paragraphs, genres}: each rule's name and action, what decides
                        the signatures, the noise summary's state (wpt_corpus.noise.summary), the paragraphs'
                        counts, and for each genre [characters, cut outside the patches, patches]

The dock compresses each file as it stores it. The lines of counts,
passages, history and locations come in the same order of entries.

    purity        the program's entry
    purity_job    what the job answers
"""

import json
import math
import sys
from collections import deque
from functools import partial

from . import exchange
from .duplicates.paragraphs import MIN_WORDS, RUN_WORDS, empty_counts, parameters
from .noise.regions import FILE, GIT_PARTS, last_file
from .noise.rules import RULES, git_part
from .noise.summary import Summary
from .purity.history import HISTORY as HISTORY_FILES, diffs
from .purity.samples import Samples
from .purity.slice import GENRES, purified
from .sampling import checked
from .slices import worked

PLAIN = "plain"
BATCH_TEXTS = 4096  # the most entries one batch reads, which is the most one contents call names
BATCH_BYTES = 8 << 20  # the most bytes of content of a batch, one entry alone past it
BATCHES_AHEAD = 8  # the batches whose contents are asked before the first of them is read: read side by side
WORK_BYTES = 4 << 20  # the most bytes of content of one worker's item, one entry alone past it
KEYS = 1 << 64  # how many export keys there are, from -2**63 on
LAST = ["\U0010ffff", 1 << 62, 1 << 62]  # an owner, number and piece after every entry's of the same key
PAGE = 65_536  # the most entries one listing call gives
HEAD = 1024  # the characters of a long text read to tell whether it is a repository: its first `=== path` line
BACK = 8  # the most pieces read back to find the file a piece begins in
FOUND_BY = 4096  # the first characters of a piece by which it is found in the span read around it
COUNTS, PASSAGES, HISTORY, LOCATIONS, SIGNATURES, SUMMARY, SAMPLES = (
    "counts.jsonl", "passages.jsonl", "history.jsonl", "locations.jsonl", "signatures.bin", "summary.json",
    "samples.jsonl")


def purity():
    """The purity job."""
    sys.exit(exchange.run(purity_job))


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
            walking[at] = [entry["piece"] - 1, [], None]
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
            piece, parts, block = walking[at]
            found = last_file(text)
            if found is not None:
                part = max([git_part(text[found[0]:]), *parts], key=GIT_PARTS.index)
                openings[at] = [found[1], part, _block(found[1], part, block, text, found[0])]
                del walking[at]
            elif piece == 0:
                openings[at] = [None, None, None]
                del walking[at]
            else:
                walking[at] = [piece - 1, [*parts, git_part(text)], block or _last_diff(text, 0, len(text))]
    for at in walking:
        openings[at] = [None, None, None]
    return openings


def _last_diff(text: str, start: int, end: int) -> str | None:
    found = diffs(text, start, end)
    return found[-1][0] if found else None


def _block(path: str, part: str, block: str | None, text: str, start: int) -> str | None:
    """The file of the patch's block a piece begins in: the last `diff --git` line before it, block when a piece
    between them holds one, else the last from start in text; None outside a history file's patch."""
    if part != "patch" or not path.startswith(HISTORY_FILES):
        return None
    return block or _last_diff(text, start, len(text))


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
    it asked a span and returns the opening: [path, part, block], [None, None, None] when no file begins there; None when the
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
            return [found[1], found[2], found[3]]
    return [None, None, None] if first else None


def _before(text: bytes, place: int, inside: bool) -> tuple | None:
    """(where it begins, path, part) of the last file of text (UTF-8 bytes) that begins before place, None without
    one. inside: text may begin inside a line, so the file's line is one that begins after its first line end."""
    skip = text.find(b"\n", 0, place) + 1 if inside else 0
    if inside and not skip:
        return None
    found = last_file(text, skip, place)
    if found is None:
        return None
    held = text[found[0]:place].decode("utf-8")
    part = git_part(held)
    return found[0], found[1], part, _block(found[1], part, None, held, 0)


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


def _merged_paragraphs(into: dict, counts: dict):
    for name in ("entries", "characters", "paragraphs", "kept", "kept_characters"):
        into[name] += counts[name]
    for row, (paragraphs_, characters) in enumerate(counts["sizes"]):
        into["sizes"][row][0] += paragraphs_
        into["sizes"][row][1] += characters


def purity_job(freight) -> dict:
    """Run every rule of noise, read each repository's history and sign each paragraph that stays, on the plain
    texts of the slice of the settings, and write what was found: what the job answers, {slice, texts, long_texts,
    characters, paragraphs, kept, items, rules, parameters}."""
    settings = freight.settings
    checked(settings, {"slice", "run_words"}, "the purity job")
    chosen = settings.get("slice", [0, 1])
    run_words = settings.get("run_words", RUN_WORDS)
    if not isinstance(run_words, int) or isinstance(run_words, bool) or run_words < MIN_WORDS:
        raise ValueError(f"run_words is a whole number of words, {MIN_WORDS} at least: {run_words!r}")
    made_with = parameters(run_words)
    low, high = bounds(chosen)
    left, noise, paragraphs, drawn = [0], Summary(), empty_counts(), Samples()
    genres = {name: [0, 0, 0] for name in GENRES}
    size = freight.depot("listing_size")
    names = (COUNTS, PASSAGES, HISTORY, LOCATIONS, SIGNATURES)
    for name in names:
        freight.begin(name)
    entries = _entries(freight, low, high, size["entries"], left)
    for *made, state in worked(partial(purified, run_words=run_words),
                               _items(_batches(freight, entries, size.get("piece_characters"))), freight.threads,
                               "purity workers"):
        for name, data in zip(names, made):
            freight.append(name, data)
        noise.merge(state["noise"])
        drawn.merge(state["samples"])
        _merged_paragraphs(paragraphs, state["paragraphs"])
        for name, tally in state["genres"].items():
            genres[name] = [held + one for held, one in zip(genres[name], tally)]
    for name in names:
        freight.end(name)
    freight.write(SAMPLES, drawn.lines())
    freight.write(SUMMARY, json.dumps({"rules": rules(), "parameters": made_with, "noise": noise.state(),
                                       "paragraphs": paragraphs, "genres": genres},
                                      ensure_ascii=False, sort_keys=True).encode("utf-8"))
    every = noise.groups.get("(all)", {"texts": 0, "pieced": set(), "characters": 0})
    freight.log(f"slice {chosen}: {every['texts']:,} whole texts and pieces of {len(every['pieced']):,} long ones, "
                f"{every['characters']:,} characters, {paragraphs['kept']:,} paragraphs kept; "
                f"{left[0]:,} items left out")
    return {"slice": chosen, "texts": every["texts"], "long_texts": len(every["pieced"]),
            "characters": every["characters"], "paragraphs": paragraphs["paragraphs"], "kept": paragraphs["kept"],
            "items": left[0], "rules": rules(), "parameters": made_with}
