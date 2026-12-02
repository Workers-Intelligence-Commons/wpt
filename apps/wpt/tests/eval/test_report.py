"""The report of a model folder beside a reference (wpt.eval.report) and
its end note (wpt.eval.differences), on folders written here: two runs of
one order that differ in one thing, and the scores their tests left."""

import copy
import json
import math

import pytest

from wpt.eval.differences import differences
from wpt.eval.report import rows, write

MODEL = {"vocab_size": 300, "block_size": 16, "window_layers": 1, "sparse_groups": 1, "sparse_layers": 1,
         "d_model": 16, "attention_heads": 2, "attention_head_dim": 64, "n_experts": 4, "top_k": 2, "expert_width": 8,
         "latent_width": 8, "shared_width": 16, "engram_layers": [2], "engram_order": 3, "engram_heads": 2,
         "engram_dim": 4, "engram_table_size": 31, "residual_groups": 3, "loops": 0}
PROVENANCE = {
    "corpus": {"id": "c" * 64, "snapshot": {"digest": "d" * 64}}, "vocabulary": {"sha256": "v" * 64},
    "repository_commit": "a" * 40, "repository_dirty": False, "device": "cuda:0 (a GPU)", "tools": {"torch": "2"},
    "options": {"out": "here", "kernels": None}, "order": {"seed": 1337}, "model": MODEL, "learned": {"plain": 128},
    "steps": [{"step": {"name": "read-text", "file_sha256": "s"}, "method": {"file_sha256": "m"},
               "environment": {"file_sha256": "e"},
               "optimizer": {"name": "by-part", "file_sha256": "o", "settings": {"lr": 0.004}},
               "settings": {"prefix_tokens": 128}, "learned": {"plain": 128},
               "stages": [{"block_size": 16, "batch_size": 4, "steps": 2, "first_step": 1}]}]}
HELD_OUT = {"kind": "held-out part", "delivery": "k" * 64, "start": None, "named": False}


def score(name, items, chance=0.0, **fields):
    total = sum(a for a, _ in items.values()) / sum(b for _, b in items.values())
    return {"name": name, "value": total, "error": 0.01, "chance": chance, "ceiling": None, "human": None,
            "better": "higher", "unit": "", "diagnostic": False, "about": "", "mark": "informative", "items": items,
            **fields}


def folder(tmp_path, name, change=None, scores=(), file_sha256="t" * 64, held_out=HELD_OUT):
    """A model folder: PROVENANCE changed by change, a training log, and a probes result holding scores."""
    path = tmp_path / name
    (path / "evals").mkdir(parents=True)
    provenance = copy.deepcopy(PROVENANCE)
    if change:
        change(provenance)
    (path / "provenance.json").write_text(json.dumps(provenance))
    (path / "train.log").write_text("".join(f"update {n} | train loss {5 - n / 10:.2f}\n" for n in range(1, 3)))
    (path / "evals" / "probes.json").write_text(json.dumps({
        "name": "probes", "test": "probes", "file": "wpt/eval/evals/probes.py", "file_sha256": file_sha256,
        "held_out": held_out, "device": "cpu", "kernels": None, "data": {}, "scores": list(scores)}))
    return path


def looped(provenance):
    provenance["model"]["loops"] = 2


def test_two_runs_of_one_order_that_differ_in_their_loops_are_told_apart_by_that_alone(tmp_path):
    a, b = folder(tmp_path, "looped", looped), folder(tmp_path, "plain")
    note = differences(a, b)
    kinds = [entry["kind"] for entry in note]
    assert set(kinds) == {"architecture", "budget", "learning_rate", "seed"}
    assert not any(entry["invalid"] for entry in note)
    assert next(entry["text"] for entry in note if entry["kind"] == "architecture") == "Architecture: loops: 0 → 2."
    # three passes of the looped layers: more compute per token, the parameters the same
    budget = [entry["text"] for entry in note if entry["kind"] == "budget"]
    assert len(budget) == 2 and all(text.startswith("Training FLOPs") for text in budget)
    assert any("not tuned again" in entry["text"] for entry in note)
    assert any("run-to-run spread is not measured" in entry["text"] for entry in note)


@pytest.mark.parametrize("change, kind", [
    (lambda provenance: provenance["corpus"].update(id="x" * 64), "corpus"),
    (lambda provenance: provenance["vocabulary"].update(sha256="x" * 64), "vocabulary"),
])
def test_another_corpus_or_vocabulary_makes_the_comparison_invalid(tmp_path, change, kind):
    note = differences(folder(tmp_path, "a", change), folder(tmp_path, "b"))
    assert [entry["kind"] for entry in note if entry["invalid"]] == [kind]


def test_a_model_that_read_fewer_tokens_than_its_stages_ask_for_is_named(tmp_path):
    def short(provenance):
        provenance["steps"][0]["learned"]["plain"] = 64

    note = differences(folder(tmp_path, "a", short), folder(tmp_path, "b"))
    assert any(entry["kind"] == "tokens" and "read 64 plain tokens of the 128" in entry["text"] for entry in note)


def test_the_report_pairs_each_score_on_the_items_both_models_hold(tmp_path):
    # the model is 0.5 better on each of 20 items of varied difficulty: the paired gap is exact and significant;
    # on the other score it is no better
    reference_items = {f"p{n}": [float(n % 7), 1.0] for n in range(20)}
    better = {key: [a + 0.5, b] for key, (a, b) in reference_items.items()}
    same = {key: [a + (0.1 if n % 2 else -0.1), b] for n, (key, (a, b)) in enumerate(reference_items.items())}
    a = folder(tmp_path, "a", looped, [score("probes.margin", better), score("probes.accuracy", same)])
    b = folder(tmp_path, "b", None, [score("probes.margin", reference_items), score("probes.accuracy", reference_items)])
    found = {row["name"]: row for row in rows(a, b)}
    assert found["probes.margin"]["gap"] == pytest.approx(0.5) and found["probes.margin"]["paired_items"] == 20
    assert found["probes.margin"]["significant"] and not found["probes.accuracy"]["significant"]
    assert found["probes.margin"]["seed_spread"] is None  # no other seed given: unknown
    markdown, data = write(a, b)
    assert markdown == a / "evals" / "report" / "report.md" and data == a / "evals" / "report" / "report.json"
    text = markdown.read_text()
    assert "## What differs without being controlled" in text and "Architecture: loops: 0 → 2." in text
    assert "| probes | probes.margin |" in text and "unknown" in text
    assert json.loads(data.read_text())["invalid"] is False


def test_a_score_of_another_test_file_is_shown_and_not_compared(tmp_path):
    items = {f"p{n}": [float(n), 1.0] for n in range(5)}
    a = folder(tmp_path, "a", None, [score("probes.margin", items)], file_sha256="1" * 64)
    b = folder(tmp_path, "b", None, [score("probes.margin", items)], file_sha256="2" * 64)
    row = rows(a, b)[0]
    assert row["compared"] is False and row["why_not"] == "another test file" and "gap" not in row
    assert any(entry["kind"] == "test" for entry in differences(a, b))


def test_two_models_are_compared_only_on_the_held_out_part_of_one_corpus(tmp_path):
    # the same corpus's held-out part compares, however each model came to read it; another corpus's does not
    items = {f"p{n}": [float(n), 1.0] for n in range(5)}
    pocket = {"model": "pocket", "sha256": "p" * 64}
    a = folder(tmp_path, "a", None, [score("probes.margin", items)], held_out={**HELD_OUT, "start": pocket})
    b = folder(tmp_path, "b", None, [score("probes.margin", items)], held_out={**HELD_OUT, "named": True})
    c = folder(tmp_path, "c", None, [score("probes.margin", items)], held_out={**HELD_OUT, "delivery": "m" * 64})
    assert rows(a, b)[0]["compared"] is True
    row = rows(a, c)[0]
    assert row["compared"] is False and row["why_not"] == "other held-out texts"


def test_the_seed_spread_of_a_score_comes_from_the_runs_of_other_seeds(tmp_path):
    items = {f"p{n}": [float(n), 1.0] for n in range(4)}
    # the reference and two other seeds of its order: 0, 0.2 and 0.4 above the items; the model 1 above them
    shifted = [{key: [a + shift, b] for key, (a, b) in items.items()} for shift in (0.0, 0.2, 0.4)]
    reference, *seeds = [folder(tmp_path, f"s{n}", None, [score("probes.margin", one)])
                         for n, one in enumerate(shifted)]
    model = folder(tmp_path, "m", None, [score("probes.margin", {k: [a + 1, b] for k, (a, b) in items.items()})])
    row = rows(model, reference, seeds)[0]
    assert row["seed_spread"] == pytest.approx(0.2) and row["spread_from"] == "seeds"
    assert row["z_seeds"] == pytest.approx(1.0 / (0.2 * math.sqrt(2)))
    assert not any("not measured" in entry["text"] for entry in differences(model, reference, seeds_known=True))


def test_a_folder_with_no_scores_has_a_report_that_says_so(tmp_path):
    a = folder(tmp_path, "a")
    assert rows(a) == [] and "No test left a score." in write(a)[0].read_text()


def test_the_report_and_its_end_note_name_the_tests_a_model_was_not_measured_on(tmp_path):
    items = {f"p{n}": [float(n), 1.0] for n in range(5)}
    a, b = (folder(tmp_path, name, None, [score("probes.margin", items)]) for name in ("a", "b"))
    reason = "no held-out part in this corpus (the model learned from corpus c, which has no held-out part)"
    for name in ("bits_per_byte", "recall"):
        (a / "evals" / f"{name}.json").write_text(json.dumps({
            "name": name, "test": name, "file": f"wpt/eval/evals/{name}.py",
            "file_sha256": "b" * 64, "held_out": None, "device": "cpu", "kernels": None,
            "data": {"measured": False, "reason": reason}, "scores": []}))
    text = write(a, b)[0].read_text()
    assert f"- a: **bits_per_byte, recall not measured**: {reason}." in text
    assert text.index("## Not measured") < text.index("## Scores")
    assert any(entry["kind"] == "not_measured" and "bits_per_byte, recall" in entry["text"]
               for entry in differences(a, b))
