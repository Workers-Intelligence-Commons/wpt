"""How many items a test reads (wpt.eval.sequential): the order a model and
its reference share, the rule that stops a reading, and the confidence
sequence that lets the rule look after every batch."""

import json
import math
import random
from types import SimpleNamespace

import numpy as np

from wpt.eval import sequential
from wpt.eval.scores import from_values
from wpt.eval.sequential import FLOOR, order, read, width


def test_the_confidence_sequence_holds_the_mean_at_every_batch_at_once():
    # 2,000 streams of 3,000 items of mean 0, looked at after each batch of the reading's growth: the share of
    # streams whose interval ever leaves 0 out stays near the 5% it promises, where a z test repeated after each
    # batch leaves it out far more often
    rng = np.random.default_rng(0)
    looks, n = [], FLOOR
    while n < 3000:
        looks.append(n)
        n = max(n + 1, math.ceil(n * sequential.GROWTH))
    items = rng.standard_normal((2000, 3000))
    sums, squares = np.cumsum(items, axis=1), np.cumsum(items ** 2, axis=1)
    ever, ever_z = np.zeros(2000, bool), np.zeros(2000, bool)
    for look in looks:
        mean = sums[:, look - 1] / look
        error = np.sqrt((squares[:, look - 1] / look - mean ** 2) / (look - 1))
        ever |= np.abs(mean) > width(look) * error
        ever_z |= np.abs(mean) > 1.96 * error
    assert ever.mean() <= 0.06
    assert ever_z.mean() > 0.15


def test_a_model_and_its_reference_read_the_same_items_each_stratum_first_then_in_its_share():
    units = [(f"a{n}", "a") for n in range(600)] + [(f"b{n}", "b") for n in range(300)] + [("c0", "c")]
    first, second = order(units, "0:test"), order(list(reversed(units)), "0:test")
    assert first == second and sorted(first) == sorted(one for one, _ in units)
    assert {one[0] for one in first[:3]} == {"a", "b", "c"}
    for k in (30, 90, 300):
        assert abs(sum(one.startswith("a") for one in first[:k]) - 2 / 3 * k) <= 2


class Fake:
    """A test of items whose values are drawn once from a seed: the items it measured, in order."""

    def __init__(self, count, mean=0.5, sd=0.1, seed=0):
        draw = random.Random(seed)
        self.values = {f"i{n}": draw.gauss(mean, sd) for n in range(count)}
        self.measured = []

    def units(self):
        return [(key, "one") for key in self.values]

    def measure(self, ids):
        self.measured += ids

    def figures(self, spread, diagnostic=False):
        return lambda ids: [from_values("fake.value", {key: self.values[key] for key in ids}, spread=spread,
                                        diagnostic=diagnostic)]


def context(tmp_path, reference=None):
    return SimpleNamespace(name="fake", reference=reference, seeds=[])


def test_alone_a_score_is_read_until_its_error_is_a_third_of_its_seed_spread(tmp_path):
    test = Fake(5000)  # an item's spread 0.1: the error is 0.1 / sqrt(n), a third of 0.02 after 225 items
    scores, summary = read(context(tmp_path), test.units(), test.measure, test.figures(0.02))
    (score,) = scores
    assert score.error <= 0.02 / 3
    assert 190 <= summary["read"] <= 400  # the first batch past about 225, the error being itself estimated
    assert score.extra["stop"] == "error a third of the seed spread or less" and score.extra["of"] == 5000
    assert len(test.measured) == summary["read"] == len(set(test.measured))  # each item measured once


def test_a_test_whose_scores_have_no_known_seed_spread_reads_every_item(tmp_path):
    test = Fake(400)
    scores, summary = read(context(tmp_path), test.units(), test.measure, test.figures(None))
    assert summary["read"] == 400 and scores[0].extra["stop"] == sequential.EVERY
    test = Fake(400)  # a diagnostic decides nothing either
    _, summary = read(context(tmp_path), test.units(), test.measure, test.figures(0.5, diagnostic=True))
    assert summary["read"] == 400


def write_reference(folder, test, shift, read_count):
    """The record a reference folder keeps of the fake test: each item's value moved by shift, read_count items
    of the shared order read."""
    ids = order(test.units(), f"{sequential.SEED}:fake")[:read_count]
    items = {key: [test.values[key] + shift, 1.0] for key in ids}
    record = {"name": "fake", "scores": [{"name": "fake.value", "items": items}],
              "data": {"reading": {"order": "fake", "read": read_count}}}
    (folder / "evals").mkdir(parents=True)
    (folder / "evals" / "fake.json").write_text(json.dumps(record))


def test_beside_a_reference_a_clear_gap_is_decided_on_the_floor(tmp_path):
    test = Fake(5000)
    write_reference(tmp_path, test, -0.05, 5000)  # the model is 0.05 higher on every item
    scores, summary = read(context(tmp_path, tmp_path), test.units(), test.measure, test.figures(0.01))
    assert summary["read"] == FLOOR and scores[0].extra["stop"] == "gap significant"


def test_beside_a_reference_no_gap_is_decided_once_surely_smaller_than_the_seed_spread(tmp_path):
    test = Fake(5000)
    write_reference(tmp_path, test, 0.0, 5000)  # the same values: no gap, no error
    scores, summary = read(context(tmp_path, tmp_path), test.units(), test.measure, test.figures(0.01))
    assert summary["read"] == FLOOR and scores[0].extra["stop"] == "gap surely smaller than the seed spread"


def test_beside_a_reference_the_reference_s_items_bound_the_reading(tmp_path):
    test = Fake(5000)
    noise = random.Random(1)
    ids = order(test.units(), f"{sequential.SEED}:fake")[:120]
    record = {"name": "fake", "scores": [{"name": "fake.value",
                                          "items": {key: [test.values[key] + noise.gauss(0, 0.1), 1.0]
                                                    for key in ids}}],
              "data": {"reading": {"order": "fake", "read": 120}}}
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "fake.json").write_text(json.dumps(record))
    # a gap of 0 with an item's noise of 0.1, against a seed spread of 0.001: undecided at 120 items
    scores, summary = read(context(tmp_path, tmp_path), test.units(), test.measure, test.figures(0.001))
    assert 120 <= summary["read"] < 120 * sequential.GROWTH + 1
    assert scores[0].extra["stop"] == "undecided: the reference read only 120 items"
