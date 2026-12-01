"""The arithmetic every score shares (wpt.eval.scores), on numbers small
enough to work out by hand: a ratio and its error, the mark against chance
and ceiling, the paired gap between two models, and the Benjamini-Hochberg
correction."""

import math

import pytest

from wpt.eval.scores import (AT_CEILING, AT_FLOOR, INFORMATIVE, NO_ERROR, Score, benjamini_hochberg, from_items, mark,
                             paired, ratio, uniform_choice, z_test)


def test_a_ratio_is_the_sum_of_its_numerators_over_the_sum_of_its_denominators_with_its_error():
    value, error = ratio({"a": [3.0, 2.0], "b": [3.0, 3.0], "c": [2.0, 1.0]})
    assert value == pytest.approx(8 / 6)
    # sqrt(((3 - 8/6 * 2)^2 + (3 - 8/6 * 3)^2 + (2 - 8/6 * 1)^2) / (3 * 2)) / (6 / 3)
    assert error == pytest.approx(math.sqrt((1 / 9 + 1 + 4 / 9) / 6) / 2)
    assert ratio({"a": [1.0, 2.0]}) == (0.5, None)  # one item: no error


@pytest.mark.parametrize("value, error, expected", [
    (0.26, 0.01, AT_FLOOR),     # 1 error from chance 0.25
    (0.30, 0.01, INFORMATIVE),  # 5 errors from chance, 70 from the ceiling
    (0.99, 0.01, AT_CEILING),
    (0.30, None, NO_ERROR),
])
def test_a_score_within_two_errors_of_chance_or_ceiling_is_marked_so(value, error, expected):
    assert mark(Score("x", value, error, chance=0.25, ceiling=1.0)) == expected


def test_a_score_with_neither_chance_nor_ceiling_is_informative():
    assert mark(Score("x", 3.0, None)) == INFORMATIVE


def test_a_paired_gap_cancels_what_the_items_share():
    # three items of very different difficulty, the model 0.1 better on each: unpaired, the spread of the items
    # would hide the gap; paired, it is exact
    reference = {"a": [1.0, 1.0], "b": [5.0, 1.0], "c": [9.0, 1.0]}
    model = {key: [a - 0.1, b] for key, (a, b) in reference.items()}
    gap = paired(model, reference)
    assert gap["gap"] == pytest.approx(-0.1) and gap["error"] == pytest.approx(0.0, abs=1e-12) and gap["items"] == 3
    assert from_items("x", model).error > 1  # the spread an unpaired error would carry


def test_a_paired_gap_reads_only_the_items_both_hold():
    gap = paired({"a": [1.0, 1.0], "b": [2.0, 1.0], "c": [100.0, 1.0]}, {"a": [1.0, 1.0], "b": [1.0, 1.0]})
    assert gap["items"] == 2 and gap["gap"] == pytest.approx(0.5)
    assert paired({"a": [1.0, 1.0]}, {"b": [1.0, 1.0]}) is None


def test_z_test_gives_the_two_sided_p_value_of_a_gap():
    assert z_test(1.96, 1.0) == pytest.approx(0.05, abs=1e-3)
    assert z_test(1.0, None) is None


def test_benjamini_hochberg_keeps_the_p_values_under_their_rank_s_share_of_the_rate():
    # m = 4 tested, rate 0.05: thresholds 0.0125, 0.025, 0.0375, 0.05; the largest k with p_(k) under its
    # threshold is 2 (0.02 <= 0.025), so the two smallest stay, whatever the third's 0.04 > 0.0375
    assert benjamini_hochberg([0.04, 0.001, None, 0.02, 0.9]) == [False, True, False, True, False]


@pytest.mark.parametrize("lengths, expected", [
    ([1, 3, 2], {"margin": 2.0, "chosen": 1.0}),   # the accepted one is the shortest: preferred by 2 tokens
    ([3, 1, 2], {"margin": -4.0, "chosen": 0.0}),  # a wrong one is shorter
    ([2, 2, 5], {"margin": 0.0, "chosen": 0.5}),   # a tie of the fewest tokens: one chance in two
])
def test_a_model_that_learned_nothing_prefers_the_candidate_of_fewest_tokens(lengths, expected):
    assert uniform_choice(lengths, 1, 2.0) == expected
