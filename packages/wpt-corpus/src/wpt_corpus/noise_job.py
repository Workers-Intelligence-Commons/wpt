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
import sys

from wic_utils.parallel import Sizing, in_order, process_pool

from . import exchange
from .noise.detect import detected
from .noise.rules import RULES
from .noise.summary import Summary
from .sampling import checked

PLAIN = "plain"
BATCH_TEXTS = 4096  # the most entries one batch reads, which is the most one contents call names
BATCH_BYTES = 64 << 20  # the most bytes of content of a batch, one entry alone past it
KEYS = 1 << 64  # how many export keys there are, from -2**63 on
LAST = ["\U0010ffff", 1 << 62, 1 << 62]  # an owner, number and piece after every entry's of the same key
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


def _entries(freight, low: int, high: int, left: list):
    """The plain entries of the listing whose keys lie from low to high excluded, in order; left[0] counts the
    others (items)."""
    after = None if low == -(1 << 63) else [str(low - 1), *LAST]
    for entry in freight.listing(None, after):
        if int(entry["key"]) >= high:
            return
        if entry["kind"] != PLAIN:
            left[0] += 1
            continue
        yield entry


def _batches(freight, entries):
    """The entries with their contents, BATCH_TEXTS or BATCH_BYTES at most a batch, read one batch at a time."""
    batch, held = [], 0

    def read(batch):
        found = freight.contents([[one["id"], one["revision"], one["piece"]] for one in batch])
        return [({key: one[key] for key in ("id", "revision", "piece", "tags")}, content)
                for one, content in zip(batch, found)]
    for entry in entries:
        if batch and (len(batch) == BATCH_TEXTS or held + entry["bytes"] > BATCH_BYTES):
            yield read(batch)
            batch, held = [], 0
        batch.append(entry)
        held += entry["bytes"]
    if batch:
        yield read(batch)


def noise_job(freight) -> dict:
    """Run every rule on the plain texts of the slice of the settings, and write what they found: what the job
    answers, {slice, texts, long_texts, characters, items, rules}."""
    settings = freight.settings
    checked(settings, {"slice"}, "the noise job")
    chosen = settings.get("slice", [0, 1])
    low, high = bounds(chosen)
    left, made = [0], Summary()
    batches = _batches(freight, _entries(freight, low, high, left))
    if freight.threads > 1:
        sizing = Sizing("noise workers")
        pool = process_pool(sizing, min(sizing.limit, freight.threads))
        found = in_order(detected, batches, pool, sizing)
    else:
        pool, found = None, map(detected, batches)
    freight.begin(COUNTS)
    freight.begin(PASSAGES)
    try:
        for counted, cut, state in found:
            freight.append(COUNTS, counted)
            freight.append(PASSAGES, cut)
            made.merge(state)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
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
