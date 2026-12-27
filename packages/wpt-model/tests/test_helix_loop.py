"""Wave 2 mechanisms: HelixLoop Local (helix_loop.py, arXiv 2612.24497) and
sequential probability mixture loss (loop_mixture, Polyphase Eq. 5,
arXiv 2612.39608)."""

import math

import pytest
import torch
import torch.nn.functional as F

from wpt_model import ModelConfig, WPT
from wpt_model.model import RESIDUALS, part_of
from wpt_orders import counts


def _cfg(**extra):
    base = dict(vocab_size=64, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1,
                d_model=32, attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2,
                expert_width=16, latent_width=16, shared_width=16, engram_layers=(), engram_order=2,
                engram_heads=2, engram_dim=8, engram_table_size=17, residual_groups=10, hash_layers=0)
    base.update(extra)
    return ModelConfig(**base)


def test_helix_loop_local_exact_identity_at_init_gradients_counts_and_extend_parity():
    torch.manual_seed(0)
    base_cfg = _cfg(loops=2, loop_from=1, loop_layers=2)
    helix_cfg = _cfg(loops=2, loop_from=1, loop_layers=2, loop_transition="local")
    assert helix_cfg.numbers()["loop_transition"] == "local"
    base = WPT(base_cfg).eval()
    helix = WPT(helix_cfg).eval()
    missing, unexpected = helix.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all("loop_transitions" in k for k in missing)
    assert {part_of(k) for k in missing} == {RESIDUALS}
    ids = torch.randint(0, base_cfg.vocab_size, (2, 10))
    # Zero-init readout -> exact identity at step 0
    with torch.no_grad():
        torch.testing.assert_close(helix(ids), base(ids), atol=1e-5, rtol=1e-5)
    # Exact parameter count
    order = {k: v for k, v in helix_cfg.numbers().items() if k not in ("vocab_size", "block_size")}
    total = sum(p.numel() for p in helix.parameters())
    tables = helix.embedding.weight.numel() + helix.head.weight.numel()
    assert counts.parameters(order, helix_cfg.vocab_size) == (total - tables, total)
    # Gradients flow through transition blocks when non-zero readout is perturbed
    with torch.no_grad():
        for tr in helix.loop_transitions:
            tr.w_u.weight.normal_(std=0.05)
            tr.w_g.weight.normal_(std=0.05)
    helix.train()
    tgt = torch.randint(0, helix_cfg.vocab_size, (2, 10))
    helix(ids, targets=(tgt,)).backward()
    for tr in helix.loop_transitions:
        for name, p in tr.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    # Forward vs chunked extend parity
    helix.eval()
    with torch.no_grad():
        scores = helix(ids)
        cache = helix.new_cache(2)
        s1, _ = helix.extend(ids[:, :4], cache)
        s2, _ = helix.extend(ids[:, 4:], cache)
    torch.testing.assert_close(torch.cat([s1, s2], 1), scores, atol=1e-4, rtol=1e-4)


def test_loop_mixture_matches_probability_mixture_nll_and_extend_parity():
    # Polyphase Eq. 5: -log((1/K) sum_k p_k(y)) strictly <= average cross-entropy (Jensen)
    torch.manual_seed(0)
    cfg = _cfg(loops=2, loop_layers=3, loop_mixture=2)
    assert cfg.numbers()["loop_mixture"] == 2
    model = WPT(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    tgt = torch.randint(0, cfg.vocab_size, (2, 10))
    tgt[0, -1] = -100  # verify IGNORED target handling
    with torch.no_grad():
        mix_scores = model(ids)
        expected_nll = F.cross_entropy(mix_scores.flatten(0, 1), tgt.flatten(), reduction="sum", ignore_index=-100)
        got_nll, each = model(ids, targets=(tgt,), by_pass=True)
        torch.testing.assert_close(got_nll, expected_nll, atol=1e-4, rtol=1e-4)
        assert each.shape == (2,)
        assert float(got_nll) <= float(each.mean()) + 1e-4  # Jensen's inequality
        # Chunked extend returns the same mixture log-probabilities
        cache = model.new_cache(2)
        s1, _ = model.extend(ids[:, :4], cache)
        s2, _ = model.extend(ids[:, 4:], cache)
        torch.testing.assert_close(torch.cat([s1, s2], 1), mix_scores, atol=1e-4, rtol=1e-4)
    # Gradients flow cleanly through both trailing passes
    model.train()
    loss = model(ids, targets=(tgt,))
    loss.backward()
    assert model.head.weight.grad is not None and torch.isfinite(model.head.weight.grad).all()
    # Validation checks
    with pytest.raises(ValueError, match="loop_mixture"):
        _cfg(loops=2, loop_mixture=1)
    with pytest.raises(ValueError, match="exceeds"):
        _cfg(loops=1, loop_mixture=3)
    with pytest.raises(ValueError, match="loop_losses"):
        _cfg(loops=2, loop_mixture=2, loop_losses=(0, 1, 1))
