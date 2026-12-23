"""The fixed set each test reads (docs/evaluation.md, "Fixed sets"): a
test reads a fixed number of its items, picked once from every item it
could read in an order drawn from one seed, the same for every model.
Two models evaluated apart read the same items, so their scores compare
directly, and a comparison pairs them item by item. Nothing is drawn at
run time, and nothing of the model decides which items are read.

    pick(units, count, key)                  the ids of the set: the first count of order(units, key)
    order(units, key)                        the order the units are picked in
    read(context, units, measure, figures, count=None, key=None)
                                             the set measured and its scores, each with the items it read
    p_value(gap, error)                      the two-sided p-value of a paired gap
    published_spread(unit, kind, ...)        the seed spread docs/knowledge/run-to-run-spread.md gives a score
    described(summary)                       one line on the set read

Each test states in its docstring how many items it reads and why: enough
for an order of magnitude its error makes reliable. A score's error then
comes mostly from how much its items differ, which a larger set barely
shrinks, and two models are compared on the same set, where what an
item's difficulty adds to both cancels in the paired gap.
"""

import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import replace

from wpt_model.notice import EVALS_NAME

SEED = 0  # the order the items are picked in, the same for every model
LOSS_SPREAD = 0.01  # nats per token, the validation loss's seed spread (docs/knowledge/run-to-run-spread.md)
RIGHT_SPREAD = 0.02  # a share of right answers' seed spread (docs/knowledge/run-to-run-spread.md)


def published_spread(unit: str, kind: str, tokens_per_byte: float | None = None) -> float | None:
    """The seed spread docs/knowledge/run-to-run-spread.md gives a score: kind "loss", a mean loss per token in
    nats, or in bits per byte (tokens_per_byte converts); kind "right", a share of right answers; None
    otherwise."""
    if kind == "loss":
        if unit == "nats":
            return LOSS_SPREAD
        if unit == "bits per byte" and tokens_per_byte:
            return LOSS_SPREAD / math.log(2) * tokens_per_byte
        return None
    return RIGHT_SPREAD if kind == "right" else None


def order(units: list, key: str) -> list:
    """The ids of units [(id, stratum)] in the order they are picked in: one of each stratum first, then the rest
    spread so that every first part of the order holds each stratum in its share of the whole, each stratum's
    ids in an order drawn from key."""
    draw = random.Random(key)
    by = defaultdict(list)
    for id_, stratum in units:
        by[stratum].append(id_)
    firsts, rest = [], []
    for stratum in sorted(by, key=str):
        ids = sorted(by[stratum])
        draw.shuffle(ids)
        firsts.append(ids[0])
        rest += [((j + draw.random()) / len(ids), id_) for j, id_ in enumerate(ids[1:], start=1)]
    draw.shuffle(firsts)
    return firsts + [id_ for _, id_ in sorted(rest)]


def pick(units: list, count: int | None, key: str) -> list:
    """The ids of the fixed set: the first count units of order(units, key), every unit when count is None."""
    ids = order(units, f"{SEED}:{key}")
    return ids if count is None else ids[:count]


def p_value(gap: float, error: float | None) -> float | None:
    """The two-sided p-value of a paired gap and its standard error, from the normal distribution; None when the
    error is unknown."""
    if error is None:
        return None
    if error <= 0:
        return 0.0 if gap else 1.0
    return math.erfc(abs(gap / error) / math.sqrt(2))


def _record(folder, name) -> dict | None:
    """The result name of a model folder, None when it has none."""
    path = folder / EVALS_NAME / f"{name}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


class SeedRecordMissing(Exception):
    """The reference or a run of another seed (--seeds) has no record of the result being read."""


def spreads(context, name: str) -> dict:
    """{score name: its seed spread} measured from the reference and the runs of other seeds (--seeds), for the
    result name; empty without them. Raises SeedRecordMissing when one of those folders has no record of it."""
    if not context.seeds or context.reference is None:
        return {}
    folders = [context.reference, *context.seeds]
    records = {folder: _record(folder, name) for folder in folders}
    missing = [str(folder) for folder, record in records.items() if record is None]
    if missing:
        raise SeedRecordMissing(f"{name}: no record of this result in {', '.join(missing)}; evaluate those folders "
                                "with the same test first, so the seed spread is measured and not left out")
    values = defaultdict(list)
    for record in records.values():
        for one in record.get("scores") or []:
            if one.get("value") is not None:
                values[one["name"]].append(one["value"])
    return {key: statistics.stdev(found) for key, found in values.items() if len(found) > 1}


def read(context, units: list, measure, figures, count: int | None = None, key: str | None = None) -> tuple[list, dict]:
    """Read the fixed set of units [(id, stratum)]: pick(units, count, key), key defaulting to the result's name
    (tests that share one reading pass the same key). measure(ids) measures them, figures(ids) gives their
    scores. Returns (the scores, each with read, of, spread and spread_from in its record, and the set's summary
    for the result's data)."""
    name = context.name
    ids = pick(units, count, key or name)
    measure(ids)
    measured_spreads = spreads(context, name)
    annotated = []
    for score in figures(ids):
        spread, source = _spread_of(score, measured_spreads)
        annotated.append(replace(score, extra={**score.extra, "read": len(ids), "of": len(units),
                                               "spread": spread, "spread_from": source}))
    summary = {"seed": SEED, "order": key or name, "read": len(ids), "of": len(units),
               "strata": len({stratum for _, stratum in units})}
    return annotated, summary


def _spread_of(score, measured: dict) -> tuple[float | None, str | None]:
    if score.name in measured:
        return measured[score.name], "seeds"
    if score.spread is not None:
        return score.spread, "published"
    return None, None


def described(summary: dict) -> str:
    """One line on the fixed set a test read."""
    return (f"Read a fixed set of {summary['read']:,} of {summary['of']:,} items, picked in the order drawn from "
            f"seed {summary['seed']}.")
