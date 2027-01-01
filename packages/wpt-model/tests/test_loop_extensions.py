"""Contract tests for the opt-in loop extensions:
- loop_mixture_coda ("each" vs "last")
- loop_own_router (LOOM per-pass MoE routers & Quantile Balancing)
- loop_clr (OmegaLoop Cross-Loop Residual)
- loop_fern_anchor (FERN Zero-Homogeneous State Anchor)
- loop_srp (OmegaLoop Shift-Residual Parallel with Tail(1) carry & cache parity)
- Drafter mix_passes / negative earlier-pass feature indices
"""

import pytest
import torch
import torch.nn.functional as F

from wpt_model import WPT, Drafter, DrafterConfig, ModelConfig, Routes, transfer
from wpt_model.loop_ops import CrossLoopResidual, FernAnchor, LoopConnection, ShiftResidualParallel
from wpt_model.model import part_of
from wpt_orders import counts


BASE = dict(
    vocab_size=64, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1,
    d_model=32, attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2,
    expert_width=16, latent_width=16, shared_width=16, engram_layers=(), engram_order=2,
    engram_heads=2, engram_dim=8, engram_table_size=17, residual_groups=10, hash_layers=1,
    ttt=False,
)


def _cfg(**overrides):
    return ModelConfig(**{**BASE, **overrides})


def _check_counts_match(cfg: ModelConfig):
    with torch.device("meta"):
        model = WPT(cfg)
    raw = {k: v for k, v in cfg.numbers().items() if k not in ("vocab_size", "block_size")}
    parts = model.parts()
    tables = sum(p.numel() for p in parts["embedding"]) + model.head.weight.numel()
    total = sum(p.numel() for p in model.parameters())
    assert counts.parameters(raw, cfg.vocab_size) == (total - tables, total)


def test_default_off_omits_all_new_keys_and_validates_conflicts():
    cfg = _cfg(loops=1, loop_from=1, loop_layers=2)
    nums = cfg.numbers()
    for key in ("loop_mixture_coda", "loop_own_router", "loop_clr", "loop_fern_anchor", "loop_srp"):
        assert key not in nums

    with pytest.raises(ValueError, match="loop_mixture_coda"):
        _cfg(loops=1, loop_from=1, loop_layers=2, loop_mixture_coda="last")
    with pytest.raises(ValueError, match="loop_mixture_coda"):
        _cfg(loops=1, loop_from=1, loop_layers=2, loop_mixture=2, loop_mixture_coda="never")
    with pytest.raises(ValueError, match="at most one"):
        _cfg(loops=1, loop_from=1, loop_layers=2, loop_clr=True, loop_fern_anchor=True)
    with pytest.raises(ValueError, match="at most one"):
        _cfg(loops=1, loop_from=1, loop_layers=2, loop_clr=True, loop_srp=True)
    with pytest.raises(ValueError, match="delta_loop"):
        _cfg(loops=1, loop_from=1, loop_layers=2, loop_srp=True, delta_loop=8)
    with pytest.raises(ValueError, match="loop_own_router"):
        _cfg(loops=1, loop_kv=True, loop_own_router=True)


def test_loop_mixture_coda_last_runs_coda_once_and_matches_extend():
    torch.manual_seed(0)
    # 5 layers total: layer 1 prelude, layers 2..3 looped core, layers 4..5 coda
    cfg_each = _cfg(loops=1, loop_from=1, loop_layers=2, loop_mixture=2, loop_mixture_coda="each")
    cfg_last = _cfg(loops=1, loop_from=1, loop_layers=2, loop_mixture=2, loop_mixture_coda="last")
    assert "loop_mixture_coda" not in cfg_each.numbers()
    assert cfg_last.numbers()["loop_mixture_coda"] == "last"

    raw_each = {k: v for k, v in cfg_each.numbers().items() if k not in ("vocab_size", "block_size")}
    raw_last = {k: v for k, v in cfg_last.numbers().items() if k not in ("vocab_size", "block_size")}
    assert counts.layers_compute_per_token(raw_last, 16) < counts.layers_compute_per_token(raw_each, 16)

    torch.manual_seed(7)
    m_last = WPT(cfg_last)
    coda_calls = []
    orig_pass = m_last._pass

    def spy_pass(*args, **kwargs):
        if kwargs.get("coda"):
            coda_calls.append(kwargs.get("loop", args[7] if len(args) > 7 else None))
        return orig_pass(*args, **kwargs)

    m_last._pass = spy_pass
    idx = torch.randint(0, 64, (2, 10))
    tgt = torch.randint(0, 64, (2, 10))
    loss = m_last(idx, targets=(tgt,))
    loss.backward()
    assert coda_calls == [1]  # coda ran on final pass only

    m_last.eval()
    m_last._pass = orig_pass
    with torch.no_grad():
        scores_full = m_last(idx)
        cache = m_last.new_cache(2)
        s1, _ = m_last.extend(idx[:, :4], cache)
        s2, _ = m_last.extend(idx[:, 4:], cache)
    assert torch.allclose(torch.cat([s1, s2], 1), scores_full, atol=1e-4, rtol=1e-4)

    # also works with loop_losses
    cfg_losses = _cfg(loops=1, loop_from=1, loop_layers=2, loop_losses=(0.5, 0.5), loop_mixture_coda="last")
    m_losses = WPT(cfg_losses)
    loss_l, by_pass = m_losses(idx, targets=(tgt,), by_pass=True)
    loss_l.backward()
    assert by_pass.shape == (2,)


def test_loop_own_router_independent_routers_balancing_and_routes():
    torch.manual_seed(1)
    cfg = _cfg(loops=2, loop_from=1, loop_layers=2, loop_own_router=True, hash_layers=1)
    _check_counts_match(cfg)
    model = WPT(cfg)

    # layer 1 is prelude & hashed; layers 2 and 3 are looped and own_router; layers 4..5 are coda (single router)
    assert not model.layers[0].experts.own_router
    assert model.layers[1].experts.own_router and len(model.layers[1].experts.routers) == 3
    assert model.layers[2].experts.own_router and len(model.layers[2].experts.routers) == 3
    assert not model.layers[3].experts.own_router

    # check part_of and transfer.kinds recognize per-pass routers
    kinds = transfer.kinds(model)
    for name, p in model.named_parameters():
        if ".experts.routers." in name:
            assert part_of(name) == "routers"
            assert kinds[id(p)] == "router"

    idx = torch.randint(0, 64, (2, 12))
    tgt = torch.randint(0, 64, (2, 12))
    loss = model(idx, targets=(tgt,))
    loss.backward()
    for p in model.layers[1].experts.routers.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0

    # Quantile Balancing updates each pass's bias independently via the unified histogram tensor
    hist = model.layers[1].experts.histogram
    assert hist is not None and hist.shape[:2] == (3, 4)
    assert all(hist[p].sum().item() > 0 for p in range(3))
    model.after_update(lambda t, op: t)
    assert model.layers[1].experts.histogram is None
    assert model.layers[1].experts.bias.shape == (3, 4)
    assert not torch.allclose(model.layers[1].experts.bias[0], model.layers[1].experts.bias[1])

    # Unrun passes keep their bias unchanged when balancing
    saved_bias = model.layers[1].experts.bias.clone()
    model.layers[1].experts.histogram = torch.zeros_like(hist)
    model.layers[1].experts.histogram[0] = hist[0]
    model.after_update(lambda t, op: t)
    assert torch.equal(model.layers[1].experts.bias[1], saved_bias[1])
    assert torch.equal(model.layers[1].experts.bias[2], saved_bias[2])

    # Routes record & replay work per pass
    model.eval()
    seq = idx[:1]
    routes = Routes()
    with torch.no_grad():
        s_rec = model(seq, record=routes)
        s_rep = model(seq, replay=routes)
    assert torch.allclose(s_rec, s_rep, atol=1e-6)
    for p in range(3):
        assert (model.layers[1].experts, p) in routes.chosen


def test_loop_clr_forward_backward_tbptt_and_extend():
    torch.manual_seed(2)
    cfg = _cfg(loops=2, loop_from=1, loop_layers=2, loop_clr=True, loop_mixture=2)
    _check_counts_match(cfg)
    model = WPT(cfg)
    assert isinstance(model.loop_clr, CrossLoopResidual)
    assert part_of("loop_clr.weight") == "residuals"

    idx = torch.randint(0, 64, (2, 10))
    tgt = torch.randint(0, 64, (2, 10))
    loss = model(idx, targets=(tgt,))
    loss.backward()
    assert model.loop_clr.weight.grad is not None and model.loop_clr.weight.grad.abs().sum() > 0

    # TBPTT boundary with CLR
    cfg_tb = _cfg(loops=2, loop_from=1, loop_layers=2, loop_clr=True, loop_tbptt=1)
    m_tb = WPT(cfg_tb)
    m_tb(idx, targets=(tgt,)).backward()
    assert m_tb.loop_clr.weight.grad is not None

    # forward == chunked extend
    model.eval()
    with torch.no_grad():
        full = model(idx)
        cache = model.new_cache(2)
        a, _ = model.extend(idx[:, :5], cache)
        b, _ = model.extend(idx[:, 5:], cache)
    assert torch.allclose(torch.cat([a, b], 1), full, atol=1e-4, rtol=1e-4)


def test_fern_anchor_zero_homogeneity_detached_rms_and_model():
    torch.manual_seed(3)
    fern = FernAnchor(width=32)
    x0 = torch.randn(2, 8, 32, requires_grad=True)
    h = torch.randn(2, 8, 32, requires_grad=True)

    # Exact zero-homogeneity in h: fern(x0, alpha * h) == fern(x0, h) for alpha > 0
    y1 = fern(x0, h)
    y2 = fern(x0, h * 3.7)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)

    # Detached RMS(x0): gradient w.r.t. x0 is strictly the upstream gradient dout
    dout = torch.randn_like(y1)
    (y1 * dout).sum().backward()
    assert torch.allclose(x0.grad, dout, atol=1e-6, rtol=1e-6)
    assert h.grad is not None and fern.proj.weight.grad is not None

    cfg = _cfg(loops=2, loop_from=1, loop_layers=2, loop_fern_anchor=True, loop_mixture=2, loop_mixture_coda="last")
    _check_counts_match(cfg)
    model = WPT(cfg)
    roles = {name: role for name, _, role, _ in model.optimizer_roles()}
    assert roles["loop_fern.proj.weight"] == "vector"
    assert part_of("loop_fern.proj.weight") == "residuals"

    idx = torch.randint(0, 64, (2, 10))
    tgt = torch.randint(0, 64, (2, 10))
    model(idx, targets=(tgt,)).backward()
    assert model.loop_fern.proj.weight.grad is not None and model.loop_fern.proj.weight.grad.abs().sum() > 0


def test_loop_srp_forward_extend_undo_select_and_carried_parity():
    torch.manual_seed(4)
    cfg = _cfg(loops=2, loop_from=1, loop_layers=2, loop_srp=True, loop_mixture=2, loop_mixture_coda="last")
    _check_counts_match(cfg)
    model = WPT(cfg)
    assert isinstance(model.loop_srp, ShiftResidualParallel)
    assert part_of("loop_srp.weight") == "residuals"

    idx = torch.randint(0, 64, (2, 10))
    tgt = torch.randint(0, 64, (2, 10))
    model(idx, targets=(tgt,)).backward()
    assert model.loop_srp.weight.grad is not None and model.loop_srp.weight.grad.abs().sum() > 0

    model.eval()
    with torch.no_grad():
        full = model(idx)

        # Chunked extend parity
        cache = model.new_cache(2)
        c1, _ = model.extend(idx[:, :3], cache)
        c2, _ = model.extend(idx[:, 3:7], cache)
        c3, _ = model.extend(idx[:, 7:], cache)
        assert torch.allclose(torch.cat([c1, c2, c3], 1), full, atol=1e-4, rtol=1e-4)

        # Token-by-token extend parity
        cache_tok = model.new_cache(2)
        parts = [model.extend(idx[:, i:i + 1], cache_tok)[0] for i in range(10)]
        assert torch.allclose(torch.cat(parts, 1), full, atol=1e-4, rtol=1e-4)

        # Undo + re-extend parity
        cache_u = model.new_cache(2)
        s_pre, _ = model.extend(idx[:, :4], cache_u)
        _, _ = model.extend(idx[:, 4:8], cache_u, undoable=True)
        model.undo(cache_u, [1, 2])  # row 0 keeps 5 tokens, row 1 keeps 6 tokens
        # re-read remaining tokens per row via cache.select
        sub0 = cache_u.select([0])
        sub1 = cache_u.select([1])
        r0, _ = model.extend(idx[:1, 5:], sub0)
        r1, _ = model.extend(idx[1:2, 6:], sub1)
        assert torch.allclose(r0, full[:1, 5:], atol=1e-4, rtol=1e-4)
        assert torch.allclose(r1, full[1:2, 6:], atol=1e-4, rtol=1e-4)

        # Carried segment parity
        carried = {}
        seg1 = WPT.carried(0, carried, collect=False)
        o1 = model(idx[:, :4], sequence=seg1)
        seg2 = WPT.carried(4, {**seg1.passed, **seg1.added}, collect=False)
        o2 = model(idx[:, 4:], sequence=seg2)
        assert torch.allclose(torch.cat([o1, o2], 1), full, atol=1e-4, rtol=1e-4)


def test_drafter_mix_passes_negative_feature_and_roundtrip(tmp_path):
    torch.manual_seed(5)
    cfg = _cfg(loops=1, loop_from=1, loop_layers=2, loop_mixture=2, loop_mixture_coda="last")
    dcfg_plain = DrafterConfig.for_model(cfg)
    dcfg_mix = DrafterConfig.for_model(cfg, mix_passes=True)
    assert -1 not in dcfg_plain.features
    assert dcfg_mix.features == (*dcfg_plain.features, -1)

    with pytest.raises(ValueError, match="features"):
        DrafterConfig.for_model(cfg, features=(2, -2))  # only -1 valid for loop_mixture=2
    with pytest.raises(ValueError, match="features"):
        DrafterConfig.for_model(_cfg(loops=1, loop_from=1, loop_layers=2), features=(2, -1))

    model = WPT(cfg).eval()
    drafter = Drafter(cfg, dcfg_mix)
    idx = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        scores, feats = model(idx, features=dcfg_mix.features)
        assert feats.shape == (2, 10, len(dcfg_mix.features) * cfg.d_model)
        cache = model.new_cache(2)
        s1, _, f1 = model.extend(idx[:, :4], cache, features=dcfg_mix.features)
        s2, _, f2 = model.extend(idx[:, 4:], cache, features=dcfg_mix.features)
        assert torch.allclose(torch.cat([s1, s2], 1), scores, atol=1e-4, rtol=1e-4)
        assert torch.allclose(torch.cat([f1, f2], 1), feats, atol=1e-4, rtol=1e-4)

    # Backbone + losses + draft run cleanly with the negative pass feature
    h, U = drafter.backbone(model, feats[:, :6], torch.tensor([6, 6]), idx[:, 6], 3)
    assert h.shape == (2, 3, cfg.d_model) and U.shape == (2, 3, cfg.vocab_size)
    gen = torch.Generator().manual_seed(0)
    toks, dists, confs = drafter.draft(model, [idx[0, :7].tolist(), idx[1, :7].tolist()],
                                       (feats[:, :6], torch.tensor([6, 6])), 3,
                                       lambda z: F.softmax(z, -1), gen)
    assert toks.shape == (2, 3) and dists.shape == (2, 3, cfg.vocab_size) and confs.shape == (2, 3)

    # Config save/load roundtrip preserves negative pass feature
    cfg_path = tmp_path / "drafter.json"
    dcfg_mix.save(cfg_path)
    assert DrafterConfig.load(cfg_path) == dcfg_mix


def test_sparse_layers_zero_allows_pure_exact_looped_core():
    torch.manual_seed(7)
    cfg = _cfg(window_layers=1, sparse_groups=3, sparse_layers=0, residual_groups=12,
               loops=1, loop_from=1, loop_layers=4, delta_loop=4, loop_mixture=2, loop_own_mix=True)
    assert cfg.kinds == ("window", "exact", "window", "exact", "exact", "exact")
    _check_counts_match(cfg)
    model = WPT(cfg)
    idx = torch.randint(0, 64, (2, 10))
    tgt = torch.randint(0, 64, (2, 10))
    model(idx, targets=(tgt,)).backward()
    model.eval()
    with torch.no_grad():
        full = model(idx)
        cache = model.new_cache(2)
        a, _ = model.extend(idx[:, :4], cache)
        b, _ = model.extend(idx[:, 4:], cache)
    assert torch.allclose(torch.cat([a, b], 1), full, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="sparse_layers"):
        _cfg(sparse_layers=-1)


def test_loop_connection_init_identity_grad_counts_and_extend_parity():
    for bad in (dict(loop_kv=True), dict(loop_srp=True), dict(loop_groups=2)):
        with pytest.raises(ValueError, match="loop_connection"):
            _cfg(loops=1, loop_from=1, loop_layers=2, loop_connection=True, **bad)

    cfg_off = _cfg(loops=2, loop_from=1, loop_layers=2, delta_loop=4, loop_mixture=2, loop_own_mix=True)
    cfg_on = _cfg(loops=2, loop_from=1, loop_layers=2, delta_loop=4, loop_mixture=2, loop_own_mix=True,
                  loop_connection=True)
    _check_counts_match(cfg_on)

    torch.manual_seed(11)
    m_off = WPT(cfg_off)
    torch.manual_seed(11)
    m_on = WPT(cfg_on)
    assert isinstance(m_on.loop_connection, LoopConnection)
    assert m_on.loop_connection.alpha.shape == (4,)
    assert part_of("loop_connection.alpha") == "residuals"
    roles_by_name = {name: role for name, _, role, _ in m_on.optimizer_roles()}
    assert roles_by_name["loop_connection.alpha"] == "vector"

    # At initialization (alpha == 0), forward and logits match loop_connection=False bit for bit
    idx = torch.randint(0, 64, (2, 10))
    tgt = torch.randint(0, 64, (2, 10))
    m_off.eval()
    m_on.eval()
    with torch.no_grad():
        assert torch.equal(m_off(idx), m_on(idx))

    # Backward produces non-zero gradients on all transition alphas
    m_on.train()
    m_on(idx, targets=(tgt,)).backward()
    g = m_on.loop_connection.alpha.grad
    assert g is not None and g.abs().min() > 0

    # Non-zero signed alphas (e.g., negative erasure and positive momentum) preserve full vs extend parity
    with torch.no_grad():
        m_on.loop_connection.alpha.copy_(torch.tensor([-0.9, -0.5, 0.3, -1.0]))
    m_on.eval()
    with torch.no_grad():
        full = m_on(idx)
        assert not torch.allclose(full, m_off(idx), atol=1e-4)
        cache = m_on.new_cache(2)
        c1, _ = m_on.extend(idx[:, :4], cache)
        c2, _ = m_on.extend(idx[:, 4:], cache)
        assert torch.allclose(torch.cat([c1, c2], 1), full, atol=1e-4, rtol=1e-4)
        cache_tok = m_on.new_cache(2)
        parts = [m_on.extend(idx[:, i:i + 1], cache_tok)[0] for i in range(10)]
        assert torch.allclose(torch.cat(parts, 1), full, atol=1e-4, rtol=1e-4)
