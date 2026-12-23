"""The cost-adjusted score (wpt.eval.cost_adjusted): its arithmetic on
known numbers, the usage footprint of a mixture-of-experts model, and the
training compute counted through a start model."""

import copy
import json

import pytest

from wpt_orders import counts
from wpt_model import precision
from wpt.eval.cost_adjusted import (FOOTPRINT_WEIGHT, STORAGE_RATE, STORE, combined, of_folder, training_compute,
                                   usage_footprint)

MODEL = {"vocab_size": 300, "block_size": 16, "window_layers": 1, "sparse_groups": 1, "sparse_layers": 1,
         "d_model": 16, "attention_heads": 2, "attention_head_dim": 64, "n_experts": 4, "top_k": 2, "expert_width": 8,
         "latent_width": 8, "shared_width": 16, "engram_layers": [2], "engram_order": 3, "engram_heads": 2,
         "engram_dim": 4, "engram_table_size": 31, "residual_groups": 3, "loops": 0}


def test_the_score_adds_a_tenth_of_a_bit_per_doubling_of_the_footprint_and_a_fiftieth_per_doubling_of_compute():
    # 1.5 bits per byte, a footprint of 2^20 parameters and 2^40 FLOPs: 1.5 + 0.1 x 20 + 0.02 x 40
    found = combined(1.5, 2 ** 20, 2 ** 40)
    assert found["score"] == pytest.approx(4.3)
    assert (found["bits_per_byte"], found["footprint_term"], found["compute_term"]) == pytest.approx((1.5, 2.0, 0.8))
    # twice the footprint and four times the compute pay for a gain of 0.14 bits per byte, and no more
    bigger = combined(1.5 - 0.14, 2 ** 21, 2 ** 42)
    assert bigger["score"] == pytest.approx(found["score"])


def with_(**changes):
    return {**copy.deepcopy(MODEL), **changes}


def test_the_footprint_counts_every_expert_in_memory_and_only_the_routed_ones_per_token():
    base, more_experts, more_routed = (usage_footprint(one) for one in (
        MODEL, with_(n_experts=8), with_(n_experts=8, top_k=4)))
    # four more experts: each token reads only the router's d_model more weights for each, two bytes each, in
    # every layer whose experts are routed rather than hashed
    routed_layers = counts.layer_count(MODEL) - counts.HASH_LAYERS
    assert more_experts["active"] - base["active"] == routed_layers * 4 * 16 * 2
    assert more_experts["held"] - base["held"] > 10 * (more_experts["active"] - base["active"])
    assert more_routed["held"] == more_experts["held"] and more_routed["active"] > more_experts["active"]
    # Engram's tables are held, never computed with
    bigger_tables = usage_footprint(with_(engram_table_size=97))
    assert bigger_tables["held"] > base["held"] and bigger_tables["active"] == base["active"]
    # every token reads the output head, d_model weights a vocabulary entry
    wider = usage_footprint(with_(vocab_size=600))
    assert wider["active"] - base["active"] == 300 * 16 * 2
    # the geometric mean: doubling both doubles it
    assert base["footprint"] == pytest.approx((base["held"] * base["active"]) ** 0.5)


def stage(block_size, batch_size, steps, first_step, last_step):
    return {"block_size": block_size, "batch_size": batch_size, "steps": steps, "first_step": first_step,
            "last_step": last_step}


def test_the_training_compute_counts_the_start_model_s_and_each_update_run_once():
    per_token = counts.compute_per_token(MODEL, 300, 16)
    # the start model recorded its FLOPs; the model's first step ran updates 1-4 of a schedule of 6 (the stage of
    # 32-token windows never reached), and its second continues it with updates 5-6
    start = {"model": MODEL, "steps": [{"flops": 1_000_000, "stages": []}]}
    schedule = [stage(16, 4, 6, 1, 4), stage(32, 2, 3, 7, None)]
    second = [stage(16, 4, 6, 1, 6), stage(32, 2, 3, 7, None)]
    provenance = {"model": MODEL, "start": {"model": "pocket", "sha256": "p" * 64, "provenance": start},
                  "steps": [{"updates": 4, "continues": False, "stages": schedule},
                            {"updates": 6, "continues": True, "stages": second}]}
    assert training_compute(provenance) == (1_000_000 + 6 * 4 * 16 * per_token, None)
    # a step that records neither its FLOPs nor text windows leaves the compute unknown
    start["steps"][0] = {"stages": [{"block_size": None, "batch_size": 8, "steps": 2, "first_step": 1,
                                     "last_step": 2}], "updates": 2}
    flops, why = training_compute(provenance)
    assert flops is None and "step 1 of its start model pocket" in why
    # a start model made with no training step, such as by a script, is not free: its cost is not known
    start["steps"] = []
    flops, why = training_compute(provenance)
    assert flops is None and "its start model pocket records no training step" in why


def test_a_store_counts_its_bytes_among_the_bytes_held_at_the_storage_rate_and_none_per_token(tmp_path):
    # a store of 2 MB on disk: held grows by its bytes x STORAGE_RATE, active not at all
    base, stored = usage_footprint(MODEL), usage_footprint(MODEL, 2_000_000)
    assert stored["held"] - base["held"] == pytest.approx(2_000_000 * STORAGE_RATE)
    assert stored["active"] == base["active"] and stored["stored"] == 2_000_000
    # of_folder reads the bytes of the folder's store
    folder = tmp_path / "model"
    (folder / "evals").mkdir(parents=True)
    (folder / STORE / "part").mkdir(parents=True)
    (folder / STORE / "part" / "table.bin").write_bytes(b"x" * 1000)
    (folder / "config.json").write_text(json.dumps(MODEL), encoding="utf-8")
    (folder / "provenance.json").write_text(json.dumps({"steps": [{"flops": 10 ** 12}], "model": MODEL}),
                                            encoding="utf-8")
    (folder / "evals" / "fixed_written_texts.json").write_text(
        json.dumps({"scores": [{"name": "bits_per_byte", "value": 2.0, "error": 0.01}]}), encoding="utf-8")
    assert of_folder(folder)["footprint"] == usage_footprint(MODEL, 1000)


def test_between_models_at_16_bits_the_footprint_term_is_the_one_counted_in_parameters():
    # two bytes a parameter everywhere: the bytes are the parameters times two, and a store's bytes counted at
    # STORAGE_RATE are its parameter-equivalents at two bytes each, so every difference stays what it was
    def in_parameters(model, stored=0):
        held = counts.parameters(model, model["vocab_size"])[1] + stored * STORAGE_RATE / 2
        active = counts.active_parameters(model) + model["vocab_size"] * model["d_model"]
        return (held * active) ** 0.5

    import math
    pairs = [((MODEL, 0), (with_(n_experts=8), 0)), ((MODEL, 0), (MODEL, 3_000_000)),
             ((with_(vocab_size=600), 50_000), (with_(d_model=32), 0))]
    for (one, a), (other, b) in pairs:
        in_bytes = math.log2(usage_footprint(one, a)["footprint"] / usage_footprint(other, b)["footprint"])
        assert FOOTPRINT_WEIGHT * in_bytes == pytest.approx(
            FOOTPRINT_WEIGHT * math.log2(in_parameters(one, a) / in_parameters(other, b)), abs=1e-12)


def test_a_body_at_8_bits_holds_half_the_bytes_of_its_body_and_a_folder_s_record_is_read(tmp_path):
    without, every = counts.parameters(MODEL, MODEL["vocab_size"])
    full, eight = usage_footprint(MODEL), usage_footprint(MODEL, precision={"body": 8, "tables": 16})
    assert full["held"] - eight["held"] == pytest.approx(without * 1)  # two bytes a body parameter, then one
    assert eight["held"] == pytest.approx(without * 1 + (every - without) * 2)
    assert full["active"] - eight["active"] == pytest.approx(counts.active_parameters(MODEL))
    four = usage_footprint(MODEL, precision={"body": 4, "tables": 4})
    assert four["held"] == pytest.approx(full["held"] / 4) and four["active"] == pytest.approx(full["active"] / 4)
    folder = tmp_path / "model"
    (folder / "evals").mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(MODEL), encoding="utf-8")
    (folder / "provenance.json").write_text(json.dumps({"steps": [{"flops": 10 ** 12}], "model": MODEL}),
                                            encoding="utf-8")
    (folder / "evals" / "fixed_written_texts.json").write_text(
        json.dumps({"scores": [{"name": "bits_per_byte", "value": 2.0, "error": 0.01}]}), encoding="utf-8")
    (folder / precision.FILE).write_text(json.dumps({"body": 8}), encoding="utf-8")
    assert of_folder(folder)["footprint"] == eight
