"""Weight Scale Rebalancing (rebalance.py): off, the model is as before it
existed; on, a rebalancing pins each pair's factors to their start norm and
moves the norm into the scales between them, the attention's function kept,
and merging folds the scales into plain weights."""

import math

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model import rebalance
from wpt_model.optimizer import UPDATE_RMS

TINY = dict(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=32,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3, hash_layers=1)
IDS = torch.randint(50, (2, 16), generator=torch.Generator().manual_seed(0))


def built(**settings):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**TINY, **settings}))


def scales(model):
    return {name: b for name, b in model.named_buffers() if name.endswith("_scale")}


def start_norm(weight, along_rows):
    """The norm rebalancing pins a row (along_rows) or a column of weight at: its start draw's RMS times its length."""
    return math.sqrt(weight.shape[-1] if along_rows else weight.shape[-2]) / math.sqrt(3 * weight.shape[-1])


def test_off_the_model_is_built_and_described_as_before_rebalance_existed():
    plain, off = built(), built(rebalance=False)
    assert "rebalance" not in off.config.numbers() and not scales(off)
    assert off.optimizer_scales() is None
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), off.state_dict().values()))


def test_on_it_adds_scales_but_no_parameter():
    plain, on = built(), built(rebalance=True)
    assert on.config.numbers()["rebalance"] is True
    assert sum(p.numel() for p in on.parameters()) == sum(p.numel() for p in plain.parameters())
    # each attention's heads (2 x 64), each feed-forward block's gate and up (shared experts and the MTP
    # block's: 16 and 32 units), each routed expert's (4 x 8)
    found = scales(on)
    assert found["layers.0.attention.out_scale"].shape == (128,) and "layers.0.attention.v" not in found
    assert found["layers.0.experts.shared.0.gate_scale"].shape == (16,)
    assert found["layers.0.experts.gate_scale"].shape == (4, 8)
    assert found["mtp.feed_forward.up_scale"].shape == (32,)
    assert len(found) == 5 * 7 + 3  # per layer: attention, routed gate and up, 2 shared gate and up; the MTP block's


@pytest.mark.parametrize("change", ["differential", "value_residual", "loop_kv"])
def test_parts_whose_values_a_scale_cannot_follow_are_refused(change):
    settings = {"loops": 1} if change == "loop_kv" else {}
    with pytest.raises(ValueError, match=f"rebalance rescales each attention's values.*{change}"):
        ModelConfig(**{**TINY, **settings, change: True, "rebalance": True})


def drifted(model):
    """model with every matrix moved off its pinned norm, as updates move it."""
    torch.manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.mul_(1 + torch.rand_like(p))
    return model


def test_rebalancing_pins_each_factor_and_moves_its_norm_into_the_scales():
    model = drifted(built(rebalance=True)).eval()
    layer, exact, sparse = model.layers[0], model.layers[3].attention, model.layers[4].attention  # window, exact, window, exact, sparse
    shared = layer.experts.shared[0]
    gate_before = shared.gate.weight * shared.gate_scale[:, None]
    routed_before = layer.experts.w_up * layer.experts.up_scale[..., None]
    attention_before = model.layers[0].attention.out.weight * model.layers[0].attention.out_scale
    model.rebalance()
    # the gate's rows, the down projection's columns, the values' rows, the output's columns: each at its norm
    for weight, rows in ((shared.gate.weight, True), (shared.down.weight, False), (layer.experts.w_up, True),
                         (layer.experts.w_down, False), (exact.v.weight, True), (sparse.out.weight, False)):
        norms = weight.norm(dim=-1 if rows else -2)
        assert torch.allclose(norms, torch.full_like(norms, start_norm(weight, rows)), rtol=1e-5)
    # what the gate and the routed up projections compute, scale and weight together, is unchanged
    assert torch.allclose(shared.gate.weight * shared.gate_scale[:, None], gate_before, rtol=1e-5)
    assert torch.allclose(layer.experts.w_up * layer.experts.up_scale[..., None], routed_before, rtol=1e-5)
    # the output's scale took its columns' norm and the values' rows' norm, which its heads read
    assert not torch.allclose(model.layers[0].attention.out.weight * model.layers[0].attention.out_scale,
                              attention_before)


WITH_MULTIPLIERS = [{}, {"multipliers": "vector"}]  # the scales of the pairs follow the multipliers' scaled matrices


@pytest.mark.parametrize("settings", WITH_MULTIPLIERS)
def test_rebalancing_the_attention_keeps_what_the_model_computes(settings):
    # values and output only (the feed-forward blocks drop their down projection's scale): the same scores,
    # an exact layer's value scales reaching the sparse layer that reads its values
    model = built(rebalance=True, **settings).eval()
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("attention.v.weight", "attention.out.weight")) or ".multipliers." in name:
                p.mul_(1 + torch.rand_like(p))
        before = model(IDS)
        model.rebalance()
        after = model(IDS)
    assert (after - before).abs().max() <= 1e-5 * before.abs().max()


def test_a_pair_a_step_locks_is_not_rebalanced():
    model = drifted(built(rebalance=True))
    exact, sparse = model.layers[3].attention, model.layers[4].attention  # the sparse layer reads the exact's values
    sparse.out.weight.requires_grad_(False)
    v, scale = exact.v.weight.detach().clone(), exact.out_scale.clone()
    model.rebalance()
    assert torch.equal(exact.v.weight, v) and torch.equal(exact.out_scale, scale)


@pytest.mark.parametrize("settings", WITH_MULTIPLIERS)
def test_merging_folds_the_scales_into_plain_weights(settings):
    model = drifted(built(rebalance=True, **settings)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".multipliers." in name:
                p.mul_(1 + torch.rand_like(p))
    model.rebalance()
    with torch.no_grad():
        before = model(IDS)
        model.merge_scales()
        after = model(IDS)
    assert not scales(model) and not model.config.rebalance
    assert (after - before).abs().max() <= 1e-5 * before.abs().max()
    plain = WPT(model.config)  # the merged weights are a plain model's
    plain.load_state_dict(model.state_dict())


def test_the_rate_rule_and_the_doubled_decay_of_the_feed_forward_factors():
    model = built(rebalance=True)
    lr, C = 0.004, 0.0217
    found = model.optimizer_scales(C, lr)
    shared, attention = model.layers[0].experts.shared[0], model.layers[0].attention
    # C ||W||_F / d, NorMuon's update matched to AdamW's: the gate (16 x 32) at its start RMS 1 / sqrt(3 x 32)
    rms = 1 / math.sqrt(3 * 32)
    assert found[id(shared.gate.weight)] == pytest.approx(
        (0.2 / UPDATE_RMS * C * rms * math.sqrt(16 * 32) / 32 / lr, 2.0, 1.0))
    assert found[id(shared.down.weight)][1:] == (1.0, 1.0)
    assert found[id(attention.v.weight)][1] == 1.0 and found[id(attention.out.weight)][1] == 1.0
    assert found[id(model.layers[0].attention.q.weight)] == (1.0, 1.0, 1.0)  # outside every pair
    at_order = model.optimizer_scales(0.0, lr)
    assert at_order[id(shared.gate.weight)] == (1.0, 2.0, 1.0)


def test_with_complete_the_factors_are_pinned_at_their_scaled_start_and_the_rule_replaces_the_rate():
    model = drifted(built(rebalance=True, parametrization="complete", base_width=16))
    model.rebalance()
    down = model.layers[0].experts.shared[0].down.weight  # 32 x 16: its start times min(1, sqrt(32 / 16)) = 1
    gate = model.layers[0].experts.shared[0].gate.weight  # 16 x 32: times sqrt(16 / 32)
    assert torch.allclose(down.norm(dim=0), torch.full((16,), start_norm(down, False)), rtol=1e-5)
    assert torch.allclose(gate.norm(dim=1), torch.full((16,), math.sqrt(0.5) * start_norm(gate, True)), rtol=1e-5)
    found = model.optimizer_scales(0.0217, 0.004)
    assert found[id(gate)][0] == pytest.approx(0.2 / UPDATE_RMS * 0.0217 * math.sqrt(0.5) / math.sqrt(96)
                                               * math.sqrt(16 * 32) / 32 / 0.004)
    assert found[id(model.layers[0].attention.q.weight)][0] == pytest.approx(0.5 ** 0.5)  # complete's own


def test_a_pool_of_experts_carries_the_scales_of_the_experts_it_holds():
    model = drifted(built(rebalance=True, hash_layers=0, expert_pool=2, window_layers=1, sparse_layers=2))
    pool = model.pools[0]
    assert pool.gate_scale.shape == (8, 8) and getattr(model.layers[0].experts, "gate_scale", None) is None
    model.rebalance()
    norms = pool.w_gate.norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, start_norm(pool.w_gate, True)), rtol=1e-5)
    with torch.no_grad():
        model.eval()(IDS)
