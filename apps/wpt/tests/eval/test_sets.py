"""The fixed set each test reads (wpt.eval.sets): picked once, the same
for every model, and read whole."""

import math
from types import SimpleNamespace

from wpt.eval.scores import from_values
import json

import pytest

from wpt.eval.sets import EVALS_NAME, SeedRecordMissing, order, p_value, pick, read


def test_the_set_is_the_same_for_every_model_each_stratum_first_then_in_its_share():
    units = [(f"a{n}", "a") for n in range(600)] + [(f"b{n}", "b") for n in range(300)] + [("c0", "c")]
    first, second = order(units, "0:test"), order(list(reversed(units)), "0:test")
    assert first == second and sorted(first) == sorted(one for one, _ in units)
    assert {one[0] for one in first[:3]} == {"a", "b", "c"}
    for k in (30, 90, 300):
        assert abs(sum(one.startswith("a") for one in first[:k]) - 2 / 3 * k) <= 2
    assert pick(units, 90, "test") == first[:90] and pick(units, None, "test") == first


def test_a_test_reads_its_whole_fixed_set_once_whatever_a_reference_holds(tmp_path):
    units = [(f"i{n}", n % 3) for n in range(500)]
    values = {key: n / 500 for n, (key, _) in enumerate(units)}
    for reference in (None, tmp_path):
        measured = []
        scores, summary = read(SimpleNamespace(name="fake", reference=reference, seeds=[]), units, measured.extend,
                               lambda ids: [from_values("fake.value", {key: values[key] for key in ids}, spread=0.01)],
                               count=64)
        assert measured == pick(units, 64, "fake") and summary["read"] == 64 and summary["of"] == 500
        assert scores[0].extra["read"] == 64 and scores[0].extra["spread_from"] == "published"


def test_the_p_value_of_a_gap_is_two_sided():
    assert math.isclose(p_value(1.96, 1.0), 0.05, abs_tol=1e-3) and p_value(-1.96, 1.0) == p_value(1.96, 1.0)
    assert p_value(0.5, None) is None and p_value(0.0, 0.0) == 1.0 and p_value(0.1, 0.0) == 0.0


def test_a_seed_folder_without_the_result_is_refused_and_not_left_out(tmp_path):
    def evaluated(folder, value):
        (folder / EVALS_NAME).mkdir(parents=True)
        (folder / EVALS_NAME / "fake.json").write_text(json.dumps({"scores": [{"name": "fake.value", "value": value}]}))
        return folder
    reference, seed = evaluated(tmp_path / "reference", 1.0), evaluated(tmp_path / "seed1", 1.2)
    units = [(f"i{n}", 0) for n in range(10)]

    def reading(seeds):
        return read(SimpleNamespace(name="fake", reference=reference, seeds=seeds), units, lambda ids: None,
                    lambda ids: [from_values("fake.value", {key: 0.5 for key in ids}, spread=0.01)])
    assert reading([seed])[0][0].extra["spread_from"] == "seeds"
    with pytest.raises(SeedRecordMissing, match="seed2"):
        reading([seed, tmp_path / "seed2"])
