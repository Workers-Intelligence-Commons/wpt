"""The duplicates paragraphs job (wpt_corpus.jobs): where each paragraph
of a slice of a snapshot's plain texts lies, and its signature
(wpt_corpus.duplicates.paragraphs). The groups job
(wpt_corpus.duplicate_groups_job) gathers the deliveries of every slice.
Its module imports only what the job needs, and no module of the groups
job, so the code a request sends for it, and the delivery key, covers
that code alone (wpt_corpus.code): a change of how the groups are made
leaves every slice's delivery valid.

Two copies of a paragraph can lie in different slices, so a slice decides
nothing: it reads its texts (wpt_corpus.slices) and writes, for each kept
paragraph, where it lies and its signature.

The job's settings are {slice, run_words}: run_words, about the words of
each run a long block is cut into (paragraphs.RUN_WORDS by default). It
writes:

    locations.jsonl   one line per entry with a kept paragraph: {id, revision, piece, spans [[start, end], ...]}
    signatures.bin    one row per kept paragraph, in the order of the spans: paragraphs.COLUMNS 64-bit values
    summary.json      {parameters, counts}: what decides the signatures, and what the slice read

    paragraphs        the program's entry
    paragraphs_job    what the job answers
    empty_counts, merged   a slice's counts, and two added up
"""

import json
import sys
from functools import partial

from . import exchange
from .duplicates.paragraphs import MIN_WORDS, RUN_WORDS, parameters, signed, sizes_table
from .slices import checked, items, plain, worked

LOCATIONS, SIGNATURES, SUMMARY = "locations.jsonl", "signatures.bin", "summary.json"


def paragraphs():
    """The paragraphs job."""
    sys.exit(exchange.run(paragraphs_job))


def empty_counts() -> dict:
    return {"entries": 0, "characters": 0, "paragraphs": 0, "kept": 0, "kept_characters": 0, "sizes": sizes_table()}


def merged(into: dict, counts: dict):
    """Add counts into into."""
    for name in ("entries", "characters", "paragraphs", "kept", "kept_characters"):
        into[name] += counts[name]
    for row, (paragraphs_, characters) in enumerate(counts["sizes"]):
        into["sizes"][row][0] += paragraphs_
        into["sizes"][row][1] += characters


def paragraphs_job(freight) -> dict:
    """Write where each kept paragraph of the plain texts of the slice of the settings lies, and its signature: what
    the job answers, {slice, entries, paragraphs, kept, items, parameters}."""
    settings = freight.settings
    checked(settings, {"slice", "run_words"}, "the paragraphs job")
    chosen = settings.get("slice", [0, 1])
    run_words = settings.get("run_words", RUN_WORDS)
    if not isinstance(run_words, int) or isinstance(run_words, bool) or run_words < MIN_WORDS:
        raise ValueError(f"run_words is a whole number of words, {MIN_WORDS} at least: {run_words!r}")
    made_with = parameters(run_words)
    left, made = [0], empty_counts()
    freight.begin(LOCATIONS)
    freight.begin(SIGNATURES)
    for lines, rows, counts in worked(partial(signed, run_words=run_words), items(plain(freight, chosen, left)),
                                      freight.threads, "duplicates workers"):
        freight.append(LOCATIONS, lines)
        freight.append(SIGNATURES, rows)
        merged(made, counts)
    freight.end(LOCATIONS)
    freight.end(SIGNATURES)
    freight.write(SUMMARY, json.dumps({"parameters": made_with, "counts": made}, sort_keys=True).encode("utf-8"))
    freight.log(f"slice {chosen}: {made['entries']:,} entries, {made['characters']:,} characters, "
                f"{made['paragraphs']:,} paragraphs of which {made['kept']:,} kept; {left[0]:,} items left out")
    return {"slice": chosen, "entries": made["entries"], "paragraphs": made["paragraphs"], "kept": made["kept"],
            "items": left[0], "parameters": made_with}
