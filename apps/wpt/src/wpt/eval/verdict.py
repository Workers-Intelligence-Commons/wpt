"""The verdict of a report: whether a model is better than its reference
over the whole battery (docs/evaluation.md, "The verdict").

    verdict(rows, scores, invalid)   the verdict of a report's rows (wpt.eval.report.rows), its cost-adjusted
                                     scores (report.adjusted) and whether its end note makes the comparison invalid
    line(found, model, reference)    the verdict as one line for people

The cost-adjusted score is the primary score: it counts what the model
costs to use and to train (wpt.eval.cost_adjusted). Every other score
that is no diagnostic and says which way is better is a guardrail. The
bits per byte the cost-adjusted score starts from is neither: the
cost-adjusted score stands for it. The scores are never summed into one
figure, so a loss on one test cannot hide behind a gain on another.

A score moves when its gap stands beyond its noise, which asks two
things. Over the items, the cost-adjusted gap has a p-value of ALPHA or
less, alone since it is named before any result is seen, and a guardrail
stays significant after the report's correction over every score
compared. Over the seeds, the gap is at least SPREADS seed spreads of a
difference of two runs, where the report knows the spread. A move whose
seed spread is unknown counts, and the verdict then says that it rests on
one seed. SPREADS takes the spread as known: estimated from a few runs, it
is often too small, and a change with no effect passes more often than 3
known spreads would let it, so a verdict is surer with about 10 runs of the
reference named.

    BETTER      a score gains and none loses
    TRADE_OFF   a score gains and another loses
    WORSE       a score loses and none gains
    NOT_SHOWN   no score moves beyond its noise
    NOT_JUDGED  the cost-adjusted score has no difference

Between models of other corpora or vocabularies the end note calls the
comparison invalid, and the report still compares the scores that hold
across them (the fixed texts, the cost-adjusted score). The verdict then
reads those scores alone, and says so.
"""

import math

from . import cost_adjusted

BETTER, TRADE_OFF, WORSE, NOT_SHOWN, NOT_JUDGED = "better", "trade-off", "worse", "not shown", "not judged"
ALPHA = 0.05   # the p-value at or under which the cost-adjusted gap stands beyond its items' noise
SPREADS = 3.0  # the seed spreads of a difference of two runs a gap must reach, where the spread is known
PRIMARY = "the cost-adjusted score"


def _move(gap, lower_is_better, over_items, spread) -> tuple[str | None, bool]:
    """(which way a gap moves: "gain", "loss" or None when it stays within its noise, whether its seed spread
    is known)."""
    if gap is None or not gap or not over_items:
        return None, spread is not None
    if spread and abs(gap) / (spread * math.sqrt(2)) < SPREADS:
        return None, True
    return ("gain" if (gap < 0) == lower_is_better else "loss"), bool(spread)


def verdict(rows: list, scores: dict, invalid: bool) -> dict:
    """{verdict, why, gains, losses, compared, one_seed, partial}: the verdict (module docstring); why, when it
    is NOT_JUDGED; gains and losses, the names of the scores that moved, the cost-adjusted score first; compared,
    how many scores could move; one_seed, whether a move counted without a known seed spread; partial, whether
    the end note calls the comparison invalid, so that only the scores that hold across it were read."""
    found = {"verdict": NOT_JUDGED, "why": None, "gains": [], "losses": [], "compared": 0, "one_seed": False,
             "partial": invalid}
    difference = scores.get("difference")
    if difference is None or difference["gap"] is None:
        return found | {"why": f"{PRIMARY} has no difference"
                        + ("" if difference is None else f": {difference['why_not']}")}
    quality = next(row for row in rows if (row["test"], row["name"]) == (cost_adjusted.TEST, cost_adjusted.SCORE))
    moves = [(PRIMARY, *_move(difference["gap"], True, difference["p"] is not None and difference["p"] <= ALPHA,
                              quality.get("seed_spread")))]
    for row in rows:
        if (row["diagnostic"] or not row.get("compared") or row["better"] not in ("higher", "lower")
                or (row["test"], row["name"]) == (cost_adjusted.TEST, cost_adjusted.SCORE)):
            continue
        moves.append((f"{row['test']} {row['name']}",
                      *_move(row.get("gap"), row["better"] == "lower", bool(row.get("significant")),
                             row.get("seed_spread"))))
    found["compared"] = len(moves)
    found["gains"] = [name for name, move, _ in moves if move == "gain"]
    found["losses"] = [name for name, move, _ in moves if move == "loss"]
    found["one_seed"] = any(move and not known for _, move, known in moves)
    found["verdict"] = (TRADE_OFF if found["gains"] and found["losses"] else BETTER if found["gains"]
                        else WORSE if found["losses"] else NOT_SHOWN)
    return found


def line(found: dict, model: str, reference: str) -> str:
    """The verdict as one line: the verdict, the scores that moved, and what it rests on."""
    if found["verdict"] == NOT_JUDGED:
        return f"Verdict: {model} is not judged against {reference}: {found['why']}."
    if found["verdict"] == NOT_SHOWN:
        return (f"Verdict: not shown. None of the {found['compared']} scores compared moves beyond its noise "
                f"between {model} and {reference}.")
    said = {BETTER: f"{model} is better than {reference}", WORSE: f"{model} is worse than {reference}",
            TRADE_OFF: f"{model} is a trade-off against {reference}"}[found["verdict"]]
    parts = [f"it gains on {', '.join(found['gains'])}"] if found["gains"] else []
    parts += [f"it loses on {', '.join(found['losses'])}"] if found["losses"] else []
    seeds = " This rests on one seed, to confirm with the seed spread (--seeds)." if found["one_seed"] else ""
    partial = (" Only the scores that hold across the two models' corpora and vocabularies were read: see the "
               "end note." if found["partial"] else "")
    return (f"Verdict: {said}, over {found['compared']} scores compared, each read beyond its noise: "
            f"{' and '.join(parts)}.{seeds}{partial}")
