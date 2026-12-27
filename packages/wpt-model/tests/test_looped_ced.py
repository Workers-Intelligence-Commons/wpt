"""Looped CED (arXiv 2611.13378): loop_tbptt (truncated BPTT over trailing
passes) and loop_last_kv (shared constant-memory KV cache committing only on
the final loop pass)."""

import pytest
import torch

from wpt_model import ModelConfig, WPT
from wpt_orders import counts


def _cfg(**extra):
    base = dict(vocab_size=64, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1,
                d_model=16, attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2,
                expert_width=8, latent_width=8, shared_width=16, engram_layers=(), engram_order=2,
                engram_heads=2, engram_dim=4, engram_table_size=17, residual_groups=10, hash_layers=0)
    base.update(extra)
    return ModelConfig(**base)


def test_loop_tbptt_truncates_early_pass_gradients_and_matches_full_bptt_when_ge_passes():
    # With loop_own_mix=True, pass_residuals[0] is used on pass 1 (index 1) and residuals on pass 0 (index 0).
    # With loops=2 (3 passes: 0, 1, 2) and loop_tbptt=1 (grad only on pass 2):
    # - residuals (used only on pass 0) gets NO gradient!
    # - pass_residuals[0] (used only on pass 1) gets NO gradient!
    # - pass_residuals[1] (used on pass 2) GETS gradient!
    torch.manual_seed(0)
    cfg_trunc = _cfg(loops=2, loop_layers=3, loop_own_mix=True, loop_tbptt=1)
    cfg_full = _cfg(loops=2, loop_layers=3, loop_own_mix=True, loop_tbptt=0)
    cfg_all = _cfg(loops=2, loop_layers=3, loop_own_mix=True, loop_tbptt=3)
    m_trunc = WPT(cfg_trunc).train()
    m_full = WPT(cfg_full).train()
    m_all = WPT(cfg_all).train()
    m_full.load_state_dict(m_trunc.state_dict())
    m_all.load_state_dict(m_trunc.state_dict())
    ids = torch.randint(0, cfg_trunc.vocab_size, (2, 10))
    tgt = torch.randint(0, cfg_trunc.vocab_size, (2, 10))
    m_trunc(ids, targets=(tgt,)).backward()
    assert all(p.grad is None for p in m_trunc.residuals.parameters())
    assert all(p.grad is None for p in m_trunc.pass_residuals[0].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m_trunc.pass_residuals[1].parameters())
    # When loop_tbptt >= passes (3 >= 3), gradients match full BPTT identically
    m_full(ids, targets=(tgt,)).backward()
    m_all(ids, targets=(tgt,)).backward()
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_all.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-6)
    # FLOPs count decreases with loop_tbptt < passes
    o_full = {k: v for k, v in cfg_full.numbers().items() if k not in ("vocab_size", "block_size")}
    o_trunc = {k: v for k, v in cfg_trunc.numbers().items() if k not in ("vocab_size", "block_size")}
    assert counts.layers_compute_per_token(o_trunc, 16) < counts.layers_compute_per_token(o_full, 16)


def test_loop_last_kv_keeps_constant_cache_memory_and_supports_undo_and_select():
    # KV cache byte size with loop_last_kv=True must be identical for loops=1 and loops=4
    torch.manual_seed(0)
    m1 = WPT(_cfg(loops=1, loop_layers=3, loop_last_kv=True)).eval()
    m4 = WPT(_cfg(loops=4, loop_layers=3, loop_last_kv=True)).eval()
    m4.load_state_dict(m1.state_dict())
    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        c1, c4 = m1.new_cache(2), m4.new_cache(2)
        m1.extend(ids[:, :6], c1)
        m1.extend(ids[:, 6:], c1)
        m4.extend(ids[:, :6], c4)
        m4.extend(ids[:, 6:], c4)
        bytes1 = sum(v.numel() * v.element_size() for v in c1.text.values.values())
        bytes4 = sum(v.numel() * v.element_size() for v in c4.text.values.values())
        assert bytes1 == bytes4
        assert {key[2] for key in c4.text.values} == {0}  # single shared KV slot
        # Single-call prefill matches forward exactly (no prior tokens yet)
        c_full = m4.new_cache(2)
        s_ext, _ = m4.extend(ids, c_full)
        torch.testing.assert_close(s_ext, m4(ids), atol=1e-4, rtol=1e-4)
        # Undo restores exact state: extend(6:10) + undo(keep 2) + extend(8:10) == extend(6:8) + extend(8:10)
        cu, cref = m4.new_cache(2), m4.new_cache(2)
        m4.extend(ids[:, :6], cu)
        m4.extend(ids[:, :6], cref)
        m4.extend(ids[:, 6:10], cu, undoable=True)
        m4.undo(cu, [2, 2])
        m4.extend(ids[:, 6:8], cref)
        s_after, _ = m4.extend(ids[:, 8:10], cu)
        s_ref, _ = m4.extend(ids[:, 8:10], cref)
        torch.testing.assert_close(s_after, s_ref, atol=1e-4, rtol=1e-4)
        # Select copies row cleanly
        cs = cu.select([1])
        s_sel, _ = m4.extend(ids[1:2, 10:], cs)
        s_both, _ = m4.extend(ids[:, 10:], cu)
        torch.testing.assert_close(s_sel, s_both[1:2], atol=1e-4, rtol=1e-4)
