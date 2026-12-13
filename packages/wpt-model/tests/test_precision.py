"""The precision a model ships at (wpt_model.precision): what its folder
may record, and its weights rounded to it."""

import json

import pytest
import torch

from wpt_model import WPT, ModelConfig, precision

CONFIG = ModelConfig(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=32,
                     attention_heads=4, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
                     shared_width=16, engram_layers=[], engram_order=3, engram_heads=2, engram_dim=4,
                     engram_table_size=31, residual_groups=3)


def test_a_folder_without_a_record_ships_at_16_bits_and_a_wrong_record_is_refused(tmp_path):
    assert precision.read(tmp_path) == {"body": 16, "tables": 16}
    (tmp_path / precision.FILE).write_text(json.dumps({"body": 4}), encoding="utf-8")
    assert precision.read(tmp_path) == {"body": 4, "tables": 16}
    for wrong in ({"layers": 8}, {"body": 7}, {"tables": 32}):
        (tmp_path / precision.FILE).write_text(json.dumps(wrong), encoding="utf-8")
        with pytest.raises(ValueError):
            precision.read(tmp_path)


def test_weights_at_4_bits_hold_15_steps_a_row_and_the_vectors_and_tables_at_16_bits_do_not_move():
    torch.manual_seed(0)
    model = WPT(CONFIG)
    before = {name: weight.clone() for name, weight in model.named_parameters()}
    tables = precision.tables(model)
    assert tables and all(CONFIG.vocab_size in before[name].shape for name in tables)
    precision.quantized(model, {"body": 4})
    moved = 0
    for name, weight in model.named_parameters():
        if name in tables or weight.dim() < 2:
            assert torch.equal(weight, before[name]), name
            continue
        rows = weight.reshape(weight.shape[0], -1)
        assert all(len(row.unique()) <= 15 for row in rows), name  # 7 steps on each side of zero, and zero
        scale = before[name].reshape(weight.shape[0], -1).abs().amax(1, keepdim=True) / 7
        assert ((rows - before[name].reshape(rows.shape)).abs() <= scale / 2 + 1e-6).all(), name
        moved += not torch.equal(weight, before[name])
    assert moved


def test_a_model_at_16_bits_is_left_as_it_is():
    model = WPT(CONFIG)
    before = [weight.clone() for weight in model.parameters()]
    precision.quantized(model, {})
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), before))
