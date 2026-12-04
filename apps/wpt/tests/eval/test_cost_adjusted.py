"""The cost-adjusted score (wpt.eval.cost_adjusted): its arithmetic on
known numbers, the usage footprint of a mixture-of-experts model, and the
training compute counted through a start model."""

import copy

import pytest

from wpt_orders import counts
from wpt.eval.cost_adjusted import combined, training_compute, usage_footprint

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
    # four more experts: each token computes only the router's d_model more weights for each, in every layer
    # whose experts are routed rather than hashed
    routed_layers = counts.layer_count(MODEL) - counts.HASH_LAYERS
    assert more_experts["active"] - base["active"] == routed_layers * 4 * 16
    assert more_experts["held"] - base["held"] > 10 * (more_experts["active"] - base["active"])
    assert more_routed["held"] == more_experts["held"] and more_routed["active"] > more_experts["active"]
    # Engram's tables are held, never computed with
    bigger_tables = usage_footprint(with_(engram_table_size=97))
    assert bigger_tables["held"] > base["held"] and bigger_tables["active"] == base["active"]
    # every token reads the output head, d_model weights a vocabulary entry
    wider = usage_footprint(with_(vocab_size=600))
    assert wider["active"] - base["active"] == 300 * 16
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
