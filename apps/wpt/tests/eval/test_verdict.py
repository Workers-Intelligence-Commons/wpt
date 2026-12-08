"""The verdict of a report (wpt.eval.verdict), on rows and cost-adjusted
scores written here as wpt.eval.report gives them."""

import math

import pytest

from wpt.eval import cost_adjusted
from wpt.eval.verdict import BETTER, NOT_JUDGED, NOT_SHOWN, PRIMARY, TRADE_OFF, WORSE, line, verdict


def row(test, gap, significant=True, better="higher", spread=None, **fields):
    return {"test": test, "name": "score", "diagnostic": False, "compared": True, "better": better, "gap": gap,
            "significant": significant, "seed_spread": spread, **fields}


def report(gap, p, *guardrails, spread=None):
    """(rows, scores) of a report whose cost-adjusted difference is gap with the p-value p."""
    quality = row(cost_adjusted.TEST, gap, better="lower", spread=spread) | {"name": cost_adjusted.SCORE}
    return [quality, *guardrails], {"difference": {"gap": gap, "p": p}}


@pytest.mark.parametrize("gap, p, guardrails, expected, gains, losses", [
    (-0.2, 0.001, [row("copying", +0.1)], BETTER, [PRIMARY, "copying score"], []),
    (-0.2, 0.001, [row("copying", -0.1)], TRADE_OFF, [PRIMARY], ["copying score"]),
    (+0.2, 0.001, [row("copying", +0.1)], TRADE_OFF, ["copying score"], [PRIMARY]),
    (+0.2, 0.001, [row("copying", +0.1, significant=False)], WORSE, [], [PRIMARY]),
    (-0.2, 0.3, [row("copying", +0.1)], BETTER, ["copying score"], []),  # the primary stays within its items' noise
    (-0.2, 0.3, [row("calibration", +0.1, better="lower")], WORSE, [], ["calibration score"]),
    (-0.2, 0.3, [row("copying", +0.1, significant=False)], NOT_SHOWN, [], []),
])
def test_a_model_is_better_when_a_score_gains_and_none_loses(gap, p, guardrails, expected, gains, losses):
    found = verdict(*report(gap, p, *guardrails), invalid=False)
    assert (found["verdict"], found["gains"], found["losses"]) == (expected, gains, losses)
    assert found["compared"] == 2 and found["one_seed"] is bool(gains or losses)


def test_a_score_that_decides_nothing_moves_nothing():
    # a diagnostic, a score not compared, one that names no better way, and the bits per byte the primary stands for
    silent = [row("probes", -5.0, diagnostic=True), row("recall", -5.0, compared=False),
              row("health", -5.0, better=None)]
    found = verdict(*report(-0.2, 0.001, *silent), invalid=False)
    assert (found["verdict"], found["gains"], found["compared"]) == (BETTER, [PRIMARY], 1)


def test_a_gap_under_three_seed_spreads_of_a_difference_does_not_move():
    # the spread of a difference of two runs is the spread times the square root of 2: 3 of them are 0.1 here
    spread = 0.1 / (3 * math.sqrt(2))
    under, over = report(-0.099, 0.001, spread=spread), report(-0.101, 0.001, spread=spread)
    assert verdict(*under, invalid=False)["verdict"] == NOT_SHOWN
    found = verdict(*over, invalid=False)
    assert (found["verdict"], found["one_seed"]) == (BETTER, False)
    assert "one seed" not in line(found, "a", "b") and "one seed" in line(verdict(*report(-0.2, 0.001), False), "a", "b")


def test_a_report_without_a_cost_adjusted_difference_is_not_judged():
    rows, _ = report(-0.2, 0.001)
    missing = verdict(rows, {"difference": {"gap": None, "why_not": "both models need a score"}}, invalid=False)
    assert missing["verdict"] == NOT_JUDGED and "both models need a score" in line(missing, "a", "b")


def test_between_other_corpora_the_verdict_reads_the_scores_that_still_compare_and_says_so():
    found = verdict(*report(-0.2, 0.001, row("recall", -5.0, compared=False)), invalid=True)
    assert (found["verdict"], found["compared"], found["partial"]) == (BETTER, 1, True)
    assert "Only the scores that hold across" in line(found, "a", "b")
