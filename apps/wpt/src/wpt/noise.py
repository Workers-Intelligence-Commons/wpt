"""wpt noise: ask the freight for the noise of the plain texts of an
order's snapshot (wpt_corpus.noise_job), slice by slice, and print the
summary.

    wpt noise ORDER [--part F] [--slices N]

ORDER is FAMILY:SIZE, a size of a family file of data/orders/: its data
section names the depot, the snapshot and the snapshot's change and
digest, as for wpt build-resources, and the freight checks them against
the depot. The command reads the part F (1 by default; 0.001 for a sample
of about a thousandth of the texts) of the snapshot's listing, cut into N
slices of equal width (1 by default), each one request to the freight and
one delivery on the dock: counts.jsonl, passages.jsonl, summary.json and
summary.md. With several slices, a last request, the summary job, adds
their summaries up into a delivery of its own. It prints each delivery's
key, then the summary's tables.

A slice the dock holds already is not made again, and a slice's job a
stopped run left queued or running is the one waited for, so running the
same command again resumes a long run where it stopped.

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
from wpt_corpus.noise_job import TABLE
from wpt_orders import Orders

from .resources import asked


def slices(part: float, count: int) -> list[list[float]]:
    """count slices of equal width that together cut [0, part]."""
    return [[part * at / count, part * (at + 1) / count] for at in range(count)]


def requests(data: dict, part: float, count: int) -> list[dict]:
    """The noise job's request for each slice, on the snapshot an order's data section names."""
    return [{"depot": data["depot"],
             "snapshot": {"name": data["snapshot"], "change": data["change"], "digest": data["digest"]},
             "code": code(jobs.NOISE), "settings": {"slice": one}, "inputs": {}} for one in slices(part, count)]


def summary_request(made: list[dict]) -> dict:
    """The summary job's request over the deliveries of made, the slices' requests and notes, in order."""
    first = made[0][0]
    return {**{key: first[key] for key in ("depot", "snapshot")}, "code": code(jobs.NOISE_SUMMARY), "settings": {},
            "inputs": {f"slice-{at:05d}": note["key"] for at, (_, note) in enumerate(made)}}


def run(data: dict, part: float, count: int) -> str:
    """Send the requests on the snapshot of an order's data section, and wait for each: the summary's tables."""
    if not 0 < part <= 1 or count < 1:
        raise ValueError(f"--part is above 0 and at most 1, --slices 1 at least: {part}, {count}")
    made = []
    for at, request in enumerate(requests(data, part, count)):
        note = asked(request, api.key(request), f"slice {at + 1} of {count} {request['settings']['slice']}")
        say(f"slice {at + 1} of {count}: delivery {note['key']}")
        made.append((request, note))
    note = made[0][1]
    if count > 1:
        request = summary_request(made)
        note = asked(request, api.key(request), "summary")
        say(f"summary: delivery {note['key']}")
    (table,) = [one for one in note["files"] if one["path"] == TABLE]
    return dock_api.fetch(api.settings_dock(None), table["key"], table["sha256"]).decode("utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="wpt noise", description=__doc__.split("\n\n")[0])
    parser.add_argument("order", help="FAMILY:SIZE, a size of a family file of data/orders/, whose snapshot is read")
    parser.add_argument("--part", type=float, default=1.0, help="the part of the listing read, above 0 and at most 1 "
                                                                "(1: every text)")
    parser.add_argument("--slices", type=int, default=1, help="how many slices the part is cut into (1)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        table = run(Orders.find().data_part(args.order), args.part, args.slices)
    except Exception as error:  # noqa: BLE001 a refusal of the order, the freight or the dock, said once
        say(f"wpt noise {args.order}: {type(error).__name__}: {error}", ERROR)
        return 1
    print(table)
    return 0
