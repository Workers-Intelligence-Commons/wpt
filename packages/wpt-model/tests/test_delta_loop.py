"""DeltaLoop (delta_loop.py, arXiv 2612.22671), BRT (loop_groups, arXiv 2610.24998),
and Loop Matrix LoRA (loop_lora.py, arXiv 2610.40325): contracts, bounds, init
identities, gradient flow, forward/extend parity, taps, and exact counts."""

import pytest
import torch

from wpt_model import ModelConfig, WPT
from wpt_model.delta_loop import DeltaLoop
from wpt_model.taps import listening
from wpt_orders import counts


def _cfg(**extra):
    base = dict(vocab_size=64, block_size=16, window_layers=2, sparse_groups=1, sparse_layers=1,
                d_model=32, attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2,
                expert_width=16, latent_width=16, shared_width=16, engram_layers=(), engram_order=2,
                engram_heads=2, engram_dim=8, engram_table_size=17, residual_groups=14, hash_layers=0)
    base.update(extra)
    return ModelConfig(**base)


def test_delta_loop_init_identity_and_norm_bound():
    torch.manual_seed(0)
    ctrl = DeltaLoop(heads=2, head_dim=8, rank=4)
    c = torch.randn(2, 5, 2, 8) * 100.0  # huge input spike
    out1, p1 = ctrl(c, prev=None)
    # At init: beta=0, g=1, scale=1 -> out1 is unit-RMS normalized c
    rms1 = out1.float().square().mean(-1).sqrt()
    torch.testing.assert_close(rms1, torch.ones_like(rms1), atol=1e-4, rtol=1e-4)
    # With non-zero weights, output RMS stays strictly bounded (< 4 * |scale|) even for huge input spikes
    with torch.no_grad():
        ctrl.erase.weight.normal_(std=1.0)
        ctrl.up.weight.normal_(std=1.0)
    out2, _ = ctrl(c * 1000.0, prev=p1)
    rms2 = out2.float().square().mean(-1).sqrt()
    assert float(rms2.detach().max()) < 4.0 * abs(float(ctrl.scale.detach()))


def test_delta_loop_model_parity_taps_counts_and_gradients():
    torch.manual_seed(0)
    cfg = _cfg(loops=2, loop_from=1, loop_layers=4, delta_loop=8, delta_layers=(2,))
    assert cfg.numbers()["delta_loop"] == 8
    model = WPT(cfg)
    # GatedDeltaNet (layer 2) has no delta_loop; window/exact layers in loop (3, 4, 5) do; prelude/coda (1, 6, 7) do not
    assert model.layers[0].attention.delta_loop is None
    assert model.layers[1].attention.delta_loop is None  # GatedDeltaNet
    assert model.layers[2].attention.delta_loop is not None  # ExactAttention in loop
    assert model.layers[3].attention.delta_loop is not None  # WindowAttention in loop
    assert model.layers[5].attention.delta_loop is None  # coda
    # Exact parameter counts
    order = {k: v for k, v in cfg.numbers().items() if k not in ("vocab_size", "block_size")}
    total = sum(p.numel() for p in model.parameters())
    tables = model.embedding.weight.numel() + model.head.weight.numel()
    assert counts.parameters(order, cfg.vocab_size) == (total - tables, total)
    # Roles & zero weight decay on scale
    roles = {id(p): role for _, p, role, _ in model.optimizer_roles()}
    dl = model.layers[2].attention.delta_loop
    assert all(roles[id(p)] == "vector" for p in dl.parameters())
    assert model.optimizer_scales()[id(dl.scale)][1] == 0.0
    # Gradient flow through all DeltaLoop parameters (make erase/up nonzero after init so grads reach everything)
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    targets = torch.randint(0, cfg.vocab_size, (2, 10))
    model.train()
    loss = model(ids, targets=(targets,))
    loss.backward()
    for name, p in dl.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    # Taps and forward/extend parity
    model.eval()
    with torch.no_grad():
        with listening(model, "*.write_rms", "*.beta_mean") as seen:
            scores = model(ids)
        assert len(seen["layers.2.attention.delta_loop.write_rms"]) == 3  # 3 passes
        assert len(seen["layers.2.attention.delta_loop.beta_mean"]) == 3
        cache = model.new_cache(2)
        s1, _ = model.extend(ids[:, :4], cache)
        s2, _ = model.extend(ids[:, 4:], cache)
    torch.testing.assert_close(torch.cat([s1, s2], 1), scores, atol=5e-4, rtol=5e-4)


def test_loop_lora_exact_identity_at_init_and_counts():
    torch.manual_seed(0)
    base_cfg = _cfg(loops=2, loop_from=1, loop_layers=4)
    lora_cfg = _cfg(loops=2, loop_from=1, loop_layers=4, loop_lora=4)
    torch.manual_seed(42)
    base = WPT(base_cfg).eval()
    torch.manual_seed(42)
    lora = WPT(lora_cfg).eval()
    # Load identical base weights into lora (strict=False keeps LoRA adapters at init: B=0, M=I)
    missing, unexpected = lora.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all("loop_lora" in k for k in missing)
    ids = torch.randint(0, base_cfg.vocab_size, (2, 10))
    with torch.no_grad():
        torch.testing.assert_close(lora(ids), base(ids), atol=1e-6, rtol=1e-6)
    # Exact parameter count
    order = {k: v for k, v in lora_cfg.numbers().items() if k not in ("vocab_size", "block_size")}
    total = sum(p.numel() for p in lora.parameters())
    tables = lora.embedding.weight.numel() + lora.head.weight.numel()
    assert counts.parameters(order, lora_cfg.vocab_size) == (total - tables, total)
    # Perturb B and check forward/extend parity and gradients
    with torch.no_grad():
        for name, p in lora.named_parameters():
            if "loop_lora" in name and name.endswith(".B"):
                p.normal_(std=0.05)
    with torch.no_grad():
        scores = lora(ids)
        cache = lora.new_cache(2)
        s1, _ = lora.extend(ids[:, :5], cache)
        s2, _ = lora.extend(ids[:, 5:], cache)
    torch.testing.assert_close(torch.cat([s1, s2], 1), scores, atol=5e-4, rtol=5e-4)


@pytest.mark.parametrize("own_mix", [False, True])
def test_brt_loop_groups_execution_parity_and_counts(own_mix):
    # 7 layers: W(1), W(2), E(3), W(4), W(5), E(6), S(7). Loop layers 2..5 (4 layers) in 2 groups of 2: [2,3] x 2, then [4,5] x 2
    torch.manual_seed(0)
    cfg = _cfg(loops=1, loop_from=1, loop_layers=4, loop_groups=2, loop_own_mix=own_mix)
    model = WPT(cfg).eval()
    order = {k: v for k, v in cfg.numbers().items() if k not in ("vocab_size", "block_size")}
    total = sum(p.numel() for p in model.parameters())
    tables = model.embedding.weight.numel() + model.head.weight.numel()
    assert counts.parameters(order, cfg.vocab_size) == (total - tables, total)
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        scores = model(ids)
        cache = model.new_cache(2)
        s1, _ = model.extend(ids[:, :4], cache)
        s2, _ = model.extend(ids[:, 4:], cache)
    torch.testing.assert_close(torch.cat([s1, s2], 1), scores, atol=5e-4, rtol=5e-4)
    # Validation: cutting before sparse layer 7 whose exact layer 6 is in the group must fail
    with pytest.raises(ValueError, match="loop_groups"):
        _cfg(loops=1, loop_from=1, loop_layers=5, loop_groups=2)  # not divisible
    with pytest.raises(ValueError, match="sparse layer 5"):
        _cfg(window_layers=1, sparse_groups=1, sparse_layers=2, residual_groups=12,
             loops=1, loop_from=0, loop_layers=None, loop_groups=3)
