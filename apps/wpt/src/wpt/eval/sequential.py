"""How many items a test reads: every test reads its items in one seeded
order. A model measured alone reads every item: that full measurement is
what a comparison pairs with. Beside a reference, it reads by batches,
and after each batch one rule says whether each gap is decided
(docs/evaluation.md, "How many items a test reads").

    read(context, units, measure, figures)   read units, alone all of them, beside a reference until the test's
                                             decisive gaps are decided; the scores, each with how many items it
                                             read, out of how many, and why it stopped
    order(units, key)                        the order the units are read in, the same for every model
    stopped(score, spread, reference)        why a score may stop now, or None
    width(n)                                 the half-width of the confidence sequence, in standard errors
    anytime_p(gap, error, n)                 a p-value that stays valid however often the gap was looked at
    published_spread(score)                  the seed spread docs/knowledge/run-to-run-spread.md gives the score

The rule, beside a reference (--reference), for each score that is no
diagnostic and whose seed spread s is known (measured from the runs of
other seeds named by --seeds, else the published figure): stop once the
gap paired on the items both read is decided, its confidence sequence
excluding 0 (significant) or lying within s of 0 (surely smaller than
what another seed gives). The reference's items, from its own result
files, bound what can be paired: a gap still undecided when they run out
stops there.

Before it, a floor: FLOOR items, so the standard error is itself known to
about 10% (the relative error of an estimated standard deviation is 1 /
sqrt(2 (n - 1))), and one item of every stratum (a family and language, a
share and language). At most, every item. A score whose seed spread is
unknown decides nothing: it is read as far as the test's decisive scores;
a test with none reads every item.

A model alone is not stopped early: its error, from the spread of its
items, stays far above the seed spread (bits per byte: 0.025 on every
chunk of a split against 0.0045), and the items' own spread cancels only
in a paired gap. Nor is a score at chance or at ceiling: the model may
yet be a reference, whose items a comparison pairs with.

The confidence sequence is the normal mixture one (Robbins; Waudby-Smith
et al., "Time-uniform central limit theory", 2021): with probability 1 -
ALPHA it holds the true value at every batch at once, so looking after
each batch is valid, which a z-test repeated after each batch is not.
Its mixture is tuned to be tightest at FLOOR items.
"""

import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import replace

from wpt_model.notice import EVALS_NAME

from .scores import paired

SEED = 0  # the order of the items; a model and its reference read the same items in the same order
FLOOR = 50  # items read before any rule may stop, at least
ALPHA = 0.05  # the confidence sequence's error rate
GROWTH = 1.25  # each batch makes the items read this many times more: at most a quarter more than needed
LOSS_SPREAD = 0.01  # nats per token, the validation loss's seed spread (docs/knowledge/run-to-run-spread.md)
RIGHT_SPREAD = 0.02  # a share of right answers' seed spread (docs/knowledge/run-to-run-spread.md)
EVERY = "every item read"
ALONE = "alone: every item read, the full measurement a comparison pairs with"
FOLLOWED = "read as far as the test's decisive scores"


def width(n: int, alpha: float = ALPHA, tuned: int = FLOOR) -> float:
    """The half-width of the normal mixture confidence sequence after n items, in standard errors of the mean."""
    rho2 = (-2 * math.log(alpha) + math.log(-2 * math.log(alpha) + 1)) / tuned
    v = n * rho2
    return math.sqrt(2 * (v + 1) / v * math.log(math.sqrt(v + 1) / alpha))


def anytime_p(gap: float, error: float | None, n: int, tuned: int = FLOOR) -> float | None:
    """The smallest error rate at which the confidence sequence after n items excludes 0: a p-value valid
    however often the gap was looked at. None when the error is unknown."""
    if error is None or n < 2:
        return None
    if error <= 0:
        return 0.0 if gap else 1.0
    rho2 = (-2 * math.log(ALPHA) + math.log(-2 * math.log(ALPHA) + 1)) / tuned
    v = n * rho2
    return min(1.0, math.sqrt(v + 1) * math.exp(-(gap / error) ** 2 * v / (2 * (v + 1))))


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
    """The ids of units [(id, stratum)] in the order they are read: one of each stratum first, then the rest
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


def stopped(score, spread: float | None, reference: dict | None = None, reference_read: int | None = None,
            read: int = 0) -> str | None:
    """Why the score may stop now beside its reference (the module's rule), or None. reference: the reference's
    record of this score; reference_read: the units the reference read; read: the units this model read."""
    if spread is None or reference is None or not score.items or not reference.get("items"):
        return None
    gap = paired(score.items, reference["items"])
    if gap is not None:
        w_gap = width(gap["items"]) * gap["error"]
        if abs(gap["gap"]) > w_gap:
            return "gap significant"
        if abs(gap["gap"]) + w_gap < spread:
            return "gap surely smaller than the seed spread"
    if reference_read is not None and read >= reference_read:
        return f"undecided: the reference read only {reference_read} items"
    return None


def _record(folder, name) -> dict | None:
    """The result name of a model folder, None when it has none."""
    path = folder / EVALS_NAME / f"{name}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def spreads(context, name: str) -> dict:
    """{score name: its seed spread} measured from the reference and the runs of other seeds (--seeds), for the
    result name; empty without them."""
    if not context.seeds or context.reference is None:
        return {}
    values = defaultdict(list)
    for folder in [context.reference, *context.seeds]:
        record = _record(folder, name) or {}
        for one in record.get("scores") or []:
            if one.get("value") is not None:
                values[one["name"]].append(one["value"])
    return {key: statistics.stdev(found) for key, found in values.items() if len(found) > 1}


def read(context, units: list, measure, figures, key: str | None = None) -> tuple[list, dict]:
    """Read units [(id, stratum)] in order(units, key) by batches: measure(ids) measures the batch's new ids,
    figures(ids read, in order) gives the scores of the items read so far; stop when every decisive score may
    stop (stopped), else at every item. key defaults to the result's name; tests that share one reading pass
    the same key. Returns (the scores, each with read, of, spread, spread_from and stop in its record, and the
    reading's summary for the result's data)."""
    name = context.name
    ids = order(units, f"{SEED}:{key or name}")
    strata = len({stratum for _, stratum in units})
    measured_spreads = spreads(context, name)
    reference = _record(context.reference, name) if context.reference is not None else None
    reference_scores = {one["name"]: one for one in (reference or {}).get("scores") or []}
    reference_read = _read_by(reference, key or name)
    done, scores, reasons = 0, [], {}
    target = min(len(ids), max(FLOOR, strata)) if context.reference is not None else len(ids)
    while True:
        measure(ids[done:target])
        done = target
        scores = figures(ids[:done])
        reasons, decisive = {}, 0
        for score in scores:
            spread, _ = _spread_of(score, measured_spreads)
            if score.diagnostic or spread is None:
                continue
            decisive += 1
            reason = stopped(score, spread, reference_scores.get(score.name), reference_read, done)
            if reason is not None:
                reasons[score.name] = reason
        if done >= len(ids) or (decisive and len(reasons) == decisive):
            break
        target = min(len(ids), max(done + 1, math.ceil(done * GROWTH)))
    annotated = []
    for score in scores:
        spread, source = _spread_of(score, measured_spreads)
        if context.reference is None:
            why = ALONE
        elif done >= len(ids):
            why = EVERY
        else:
            why = reasons.get(score.name, FOLLOWED)
        annotated.append(replace(score, extra={**score.extra, "read": done, "of": len(ids), "stop": why,
                                               "spread": spread, "spread_from": source}))
    summary = {"seed": SEED, "order": key or name, "read": done, "of": len(ids), "strata": strata,
               "decisive": sorted(reasons) if done < len(ids) else [],
               "why": ALONE if context.reference is None else "every decisive gap decided" if done < len(ids) else (
                   EVERY if any(not s.diagnostic and _spread_of(s, measured_spreads)[0] is not None for s in scores)
                   else "no score of the test has a known seed spread: every item read")}
    return annotated, summary


def _read_by(record, key: str) -> int | None:
    """The items the reading of that order key read, from a result's data, None when it holds none."""
    stack = [(record or {}).get("data")]
    while stack:
        one = stack.pop()
        if isinstance(one, dict):
            if one.get("order") == key and "read" in one:
                return one["read"]
            stack += list(one.values())
    return None


def _spread_of(score, measured: dict) -> tuple[float | None, str | None]:
    if score.name in measured:
        return measured[score.name], "seeds"
    if score.spread is not None:
        return score.spread, "published"
    return None, None


def described(summary: dict) -> str:
    """One line on how many items a reading read, out of how many, and why it stopped."""
    return (f"Read {summary['read']:,} of {summary['of']:,} items in the order drawn from seed {summary['seed']} "
            f"({summary['why']}).")
