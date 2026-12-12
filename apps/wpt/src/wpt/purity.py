"""wpt purity: ask the freight what to remove from each plain text of a
snapshot of the depot, and why (wpt_corpus.purity_job, purity_groups_job),
and print what stays of each genre.

    wpt purity [SNAPSHOT] [--part F] [--slices N] [--run-words W]

SNAPSHOT is the name of a snapshot of the depot the freight reads; without
it, the snapshot the depot made last. The freight resolves it once into
its change and digest (freight.api.resolve), and every request of the run
names those, so a snapshot made during a run never mixes into it. The
command reads the part F (1 by default; 0.001 for a sample of about a
thousandth of the texts) of the snapshot's listing, cut into N slices of
equal width (1 by default), each one request to the freight and one
delivery on the dock: the passages the noise rules cut, what each piece
of a repository says of its history, and the places and signatures of
the paragraphs left, a block longer than about W words (200 by default)
cut into runs of about W words (wpt_corpus.duplicates.paragraphs). A last
request, the groups job, gathers every slice's delivery: it keeps whole
the commit that last changed each file of a repository's last state,
groups the near-duplicate paragraphs and keeps one of each group, and
writes remove.jsonl, the passages each text loses with their reasons,
beside members.jsonl, pairs.jsonl, summary.json and summary.md. Two
copies, or two pieces of a repository, can lie in different slices, so
the groups job always runs, even after one slice. It prints each
delivery's key, then the tables.

A slice the dock holds already is not made again, and a job a stopped run
left queued or running is the one waited for, so running the same command
again resumes a long run where it stopped.

FREIGHT_HOME, DEPOT and DOCK are the freight's own settings. Exit codes:
0 done, 1 refused or failed.
"""

import argparse
import sys

from dock import api as dock_api
from freight import api
from wic_utils.lines import ERROR, say
from wpt_corpus import jobs
from wpt_corpus.code import code
from wpt_corpus.duplicates.paragraphs import RUN_WORDS
from wpt_corpus.purity_groups_job import TABLE
from .resources import asked


def slices(part: float, count: int) -> list[list[float]]:
    """count slices of equal width that together cut [0, part]."""
    return [[part * at / count, part * (at + 1) / count] for at in range(count)]


def requests(snapshot: str | None, part: float, count: int, run_words: int = RUN_WORDS) -> list[dict]:
    """The purity job's request for each slice, on the snapshot called snapshot (None: the depot's latest),
    resolved once by the freight."""
    sliced = [{"depot": api.settings_depot(None), "snapshot": None if snapshot is None else {"name": snapshot},
               "code": code(jobs.PURITY), "settings": {"slice": one, "run_words": run_words}, "inputs": {}}
              for one in slices(part, count)]
    resolved = api.resolve(sliced[0])["snapshot"]
    return [{**one, "snapshot": resolved} for one in sliced]


def groups_request(made: list[dict]) -> dict:
    """The groups job's request over the deliveries of made, the slices' requests and notes, in order."""
    first = made[0][0]
    return {**{key: first[key] for key in ("depot", "snapshot")}, "code": code(jobs.PURITY_GROUPS),
            "settings": {}, "inputs": {f"slice-{at:05d}": note["key"] for at, (_, note) in enumerate(made)}}


def run(snapshot: str | None, part: float, count: int, run_words: int = RUN_WORDS) -> str:
    """Send the requests on the snapshot called snapshot (None: the depot's latest), and wait for each: the
    tables."""
    if not 0 < part <= 1 or count < 1:
        raise ValueError(f"--part is above 0 and at most 1, --slices 1 at least: {part}, {count}")
    made = []
    sent = requests(snapshot, part, count, run_words)
    said = sent[0]["snapshot"]
    say(f"snapshot {said['name']}: change {said['change']}, digest {said['digest']}")
    for at, request in enumerate(sent):
        note = asked(request, api.key(request), f"slice {at + 1} of {count} {request['settings']['slice']}")
        say(f"slice {at + 1} of {count}: delivery {note['key']}")
        made.append((request, note))
    request = groups_request(made)
    note = asked(request, api.key(request), "groups")
    say(f"groups: delivery {note['key']}")
    (table,) = [one for one in note["files"] if one["path"] == TABLE]
    return dock_api.fetch(api.settings_dock(None), table["key"], table["sha256"]).decode("utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="wpt purity", description=__doc__.split("\n\n")[0])
    parser.add_argument("snapshot", nargs="?", help="the name of the snapshot read (the depot's latest by default)")
    parser.add_argument("--part", type=float, default=1.0, help="the part of the listing read, above 0 and at most 1 "
                                                                "(1: every text)")
    parser.add_argument("--slices", type=int, default=1, help="how many slices the part is cut into (1)")
    parser.add_argument("--run-words", type=int, default=RUN_WORDS,
                        help=f"about the words of each run a long block is cut into ({RUN_WORDS})")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        table = run(args.snapshot, args.part, args.slices, args.run_words)
    except Exception as error:  # noqa: BLE001 a refusal of the freight, the depot or the dock, said once
        say(f"wpt purity {args.snapshot or '(latest)'}: {type(error).__name__}: {error}", ERROR)
        return 1
    print(table)
    return 0
