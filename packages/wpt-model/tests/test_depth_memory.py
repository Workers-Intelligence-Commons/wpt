"""Linear Depth Memory (depth_memory.py, arXiv 2610.18809): exact delta and
RLS recurrence against direct formulas, gradient flow, model forward/extend
parity, optimizer roles/scales, config validation, and counts parity."""

import pytest
import torch

from wpt_model import ModelConfig, WPT
from wpt_model.depth_memory import DepthMemory
from wpt_orders import counts


def _small_config(**extra):
    base = dict(vocab_size=64, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1,
                d_model=32, attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2,
                expert_width=16, latent_width=16, shared_width=16, engram_layers=(), engram_order=2,
                engram_heads=2, engram_dim=8, engram_table_size=17, residual_groups=10, hash_layers=0)
    base.update(extra)
    return ModelConfig(**base)


@pytest.mark.parametrize("mode", ["delta", "rls"])
@pytest.mark.parametrize("forget, weight", [(False, False), (True, True)])
def test_depth_memory_forward_and_gradients(mode, forget, weight):
    torch.manual_seed(0)
    dm = DepthMemory(width=16, sublayers=4, mode=mode, groups=4, key_dim=4, hidden=8, forget=forget, weight=weight)
    emb = torch.randn(2, 5, 16, requires_grad=True)
    sublayers = [torch.nn.Linear(16, 16, bias=False) for _ in range(4)]
    sources = dm.start(emb)
    for j, sub in enumerate(sublayers):
        h = sources.input(j)
        assert h.shape == emb.shape and torch.isfinite(h).all()
        sources.output(j, sub(h))
    out = sources.end()
    assert out.shape == emb.shape and torch.isfinite(out).all()
    loss = out.square().mean()
    loss.backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
    for name, p in dm.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_rls_matches_exact_ridge_regression_for_fixed_lambda_and_omega():
    # With lambda=1, omega=1, alpha=1, M_l must equal V K^T (I + K K^T)^-1 = V (K^T K + I)^-1 K^T
    torch.manual_seed(1)
    G, Dv, Dk = 2, 4, 3
    dm = DepthMemory(width=G * Dv, sublayers=3, mode="rls", groups=G, key_dim=Dk, hidden=6, forget=False, weight=False)
    emb = torch.randn(1, 2, G * Dv)
    deltas = [torch.randn(1, 2, G * Dv) for _ in range(3)]
    sources = dm.start(emb)
    xs = [emb]
    vs = [emb]
    for j, d in enumerate(deltas):
        _ = sources.input(j)
        sources.output(j, d)
        xs.append(xs[-1] + d)
        vs.append(d)
    # Recompute exact normal equations per (b, t, g)
    ks = [dm.writes[s](xs[s])[0] for s in range(4)]  # each (1, 2, G, Dk)
    K = torch.stack(ks, dim=-1)  # (1, 2, G, Dk, 4)
    V = torch.stack([v.unflatten(-1, (G, Dv)) for v in vs], dim=-1)  # (1, 2, G, Dv, 4)
    eye = torch.eye(Dk).view(1, 1, 1, Dk, Dk)
    M_exact = torch.matmul(torch.matmul(V, K.mT), torch.linalg.inv(eye + torch.matmul(K, K.mT)))
    torch.testing.assert_close(sources.M, M_exact, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["delta", "rls"])
def test_model_with_depth_memory_parity_counts_and_roles(mode):
    torch.manual_seed(0)
    cfg = _small_config(depth_memory=mode, depth_memory_groups=4, depth_memory_key_dim=4,
                        depth_memory_hidden=8, depth_memory_forget=(mode == "rls"),
                        depth_memory_weight=(mode == "delta"))
    assert "depth_memory" in cfg.numbers()
    model = WPT(cfg)
    model.eval()
    # Parameter counts must match wpt_orders.counts exactly
    order = {k: v for k, v in cfg.numbers().items() if k not in ("vocab_size", "block_size")}
    total = sum(p.numel() for p in model.parameters())
    tables = model.embedding.weight.numel() + model.head.weight.numel()
    assert counts.parameters(order, cfg.vocab_size) == (total - tables, total)
    # All DepthMemory parameters live in "residuals" part and "vector" optimizer role
    parts = model.parts()
    dm_ids = {id(p) for p in model.residuals.parameters()}
    assert dm_ids <= {id(p) for p in parts["residuals"]}
    roles = {id(p): role for _, p, role, _ in model.optimizer_roles()}
    assert all(roles[pid] == "vector" for pid in dm_ids)
    # Gain, gate bias, and forget logit get weight decay 0 even under standard parametrization
    scales = model.optimizer_scales()
    assert scales is not None
    assert scales[id(model.residuals.reads[0].gain)][1] == 0.0
    assert scales[id(model.residuals.reads[0].gate.bias)][1] == 0.0
    if mode == "rls":
        assert scales[id(model.residuals.writes[0].forget_logit)][1] == 0.0
    # Forward vs extend parity (whole and chunked)
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        scores = model(ids)
        cache = model.new_cache(2)
        s1, _ = model.extend(ids[:, :4], cache)
        s2, _ = model.extend(ids[:, 4:], cache)
    torch.testing.assert_close(torch.cat([s1, s2], 1), scores, atol=1e-4, rtol=1e-4)


def test_depth_memory_off_omitted_from_numbers_and_validated():
    cfg = _small_config()
    assert not any(k.startswith("depth_memory") for k in cfg.numbers())
    with pytest.raises(ValueError, match="depth_memory"):
        _small_config(depth_memory="invalid")
    with pytest.raises(ValueError, match="depth_memory_groups"):
        _small_config(depth_memory_groups=4)  # off but non-default
    with pytest.raises(ValueError, match="divide d_model"):
        _small_config(depth_memory="delta", depth_memory_groups=3)
    with pytest.raises(ValueError, match="residual_streams"):
        _small_config(depth_memory="delta", depth_memory_groups=4, residual_streams=2)
