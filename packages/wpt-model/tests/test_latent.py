"""Latent steps (latent.py; Pretraining with Token-Level Adaptive Latent
CoT, arXiv 2602.08220): each token runs latent_steps more passes of every
layer, each from the step before's output, its attention layers reading
every step so far of the tokens so far; the head reads the mixture of the
steps a router weighs, and the training loss adds the halting penalty. At
0 nothing of them remains. A text read through the cache, in any number of
calls, gives what the forward pass gives."""

import json

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model import attention, pytorch_kernels, transfer, ttt
from wpt_model.attention import WINDOW, interleave, query_rows, stepped_window_attention
from wpt_model.latent import exits
from wpt_model.model import ROUTERS, part_of
from wpt_model.sequence import WHOLE, Carried

CONFIG = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
              attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
              shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
              residual_groups=10)


@pytest.fixture(autouse=True)
def few_chosen(monkeypatch):
    """Exact layers pick 16 tokens, and In-Place TTT's chunks hold 32, so
    that both matter within the texts here."""
    monkeypatch.setattr(attention, "TOP_K", 16)
    monkeypatch.setattr(ttt, "CHUNK", 32)


def model(steps, **rules):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**CONFIG, latent_steps=steps, **rules)).eval()
    with torch.no_grad():  # the parameters that start at zero (sinks, convolutions, queries) made to count
        for p in found.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    return found


def text(T=150):
    ids = torch.randint(256, (2, T), generator=torch.Generator().manual_seed(1))
    ids[:, 70] = ttt.END_OF_DOCUMENT
    return ids


def test_a_window_layer_at_step_k_reads_every_step_so_far_of_its_last_window_tokens():
    # the paper's Eq. 2: step k of token t reads step k' <= k of token t' <= t, here within the window; 200 tokens
    # after m = 40 earlier ones, so the window crosses its blocks, and the query of step 3 of token t sits at row
    # 3 t + 2 of the interleaved table. The kernels' contract of rows (pytorch_kernels' sparse_attention, which the
    # GPU runs) gives the same
    generator = torch.Generator().manual_seed(4)
    B, T, H, c, m, steps = 1, 200, 2, 8, 40, 3
    q = torch.randn(B, T, H, c, generator=generator, dtype=torch.float64)
    tables = [torch.randn(B, m + T, 2 * c, generator=generator, dtype=torch.float64) for _ in range(steps)]
    sink = torch.randn(H, generator=generator, dtype=torch.float64)
    positions = torch.arange(T) + 30  # 30 tokens of the text before the table's first: 10 table rows before it
    table = interleave(tables)
    got = stepped_window_attention(q, table[..., :c], table[..., c:], sink, positions, c ** -0.5, steps, m)
    for t in (0, 5, 127, 128, 199):
        here = m + t  # the token's place in the tables
        seen = [j for j in range(here - WINDOW + 1, here + 1) if j >= 0 and positions[t] - (here - j) >= 0]
        keys = torch.stack([tables[k][0, j, :c] for j in seen for k in range(steps)])
        values = torch.stack([tables[k][0, j, c:] for j in seen for k in range(steps)])
        z = q[0, t] @ keys.T * c ** -0.5
        expected = (z.exp() / (z.exp().sum(-1) + sink.exp())[:, None]) @ values
        assert torch.allclose(got[0, t], expected, atol=1e-10)
    # without rows before the text, the rows' contract reads the same rows
    plain = interleave([one[:, m:] for one in tables])
    start = torch.arange(T)
    rows = query_rows(start, steps)[None]
    kernel = pytorch_kernels.sparse_attention(q.float(), plain[..., :c].float(), plain[..., c:].float(), sink.float(),
                                              torch.empty(B, T, 0, dtype=torch.long), rows, c ** -0.5,
                                              steps * WINDOW, None)
    direct = stepped_window_attention(q, plain[..., :c], plain[..., c:], sink, start, c ** -0.5, steps, 0)
    assert torch.allclose(kernel.double(), direct, atol=1e-5)


def test_step_1_is_the_plain_model_s_pass_and_the_head_reads_the_router_s_mixture():
    plain, thinking = model(0), model(2)
    thinking.load_state_dict({**thinking.state_dict(), **plain.state_dict()})
    ids = text()
    with torch.no_grad():
        hidden, _, thoughts = thinking._hidden(ids, None, None, WHOLE, (), True)
        first, _, _ = plain._hidden(ids, None, None, WHOLE, ())
        assert torch.allclose(thoughts.states[0], first, atol=1e-5)
        weights = exits(thoughts.gates)
        assert torch.allclose(weights.sum(0), torch.ones(2, 150))
        mixed = sum(w[..., None] * h for w, h in zip(weights, thoughts.states))
        assert torch.allclose(thinking(ids), thinking.head(thinking.final_norm(mixed)), atol=1e-5)
        # a router that never goes on reads step 1 alone: the plain model; one that always does, the last step
        thinking.latent_router.linear.bias.fill_(-60)
        assert torch.allclose(thinking(ids), plain(ids), atol=1e-5)
        thinking.latent_router.linear.bias.fill_(60)
        last = thinking.head(thinking.final_norm(thoughts.states[-1]))
        assert torch.allclose(thinking(ids), last, atol=1e-5)
        assert not torch.allclose(last, plain(ids), atol=1e-3)


def test_later_tokens_change_nothing_before_them():
    thinking, ids = model(2), text()
    changed = ids.clone()
    changed[:, 100:] = torch.randint(256, (2, 50), generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        assert torch.equal(thinking(ids)[:, :100], thinking(changed)[:, :100])


@pytest.mark.parametrize("rules", [{}, dict(canon_layers=True, token_matching=True), dict(value_residual=True),
                                   dict(delta_layers=[1], differential=True)])
def test_a_text_read_through_the_cache_in_pieces_gives_the_forward_pass(rules, routing):
    # each generated token runs its latent steps, which read every step the cache keeps of the tokens before; the
    # routes may differ at near ties only, so a row is compared before the first position that went to other experts.
    # Three passes deep, FP32 rounding moves a score by up to 2e-4 (measured: the forward pass over the first 100
    # tokens alone differs from the whole text's that much at one token), so within 1e-3
    thinking, ids = model(2, **rules), text()
    with torch.no_grad():
        whole = thinking(ids)
        cache = thinking.new_cache(2, routes=True)
        pieces = torch.cat([thinking.extend(ids[:, a:b], cache)[0] for a, b in ((0, 100), (100, 101), (101, 102),
                                                                                 (102, 150))], 1)
    compared = []
    for row in range(2):
        first = routing.first_difference(thinking, ids[row].tolist(), cache.routes[row])
        compared.append(150 if first is None else first)
        assert torch.allclose(pieces[row, :compared[-1]], whole[row, :compared[-1]], atol=1e-3)
    assert max(compared) > 102
    assert {loop for _, _, loop in cache.text.values} == {0, 1, 2}  # every step keeps its own values


def test_a_window_in_segments_gives_the_whole_window():
    thinking, ids = model(1), text(256)
    with torch.no_grad():
        whole = thinking(ids)
        first = Carried(0, {})
        a = thinking(ids[:, :128], sequence=first)
        handed = {**first.passed, **first.added}
        b = thinking(ids[:, 128:], sequence=Carried(128, handed))
    assert torch.allclose(torch.cat([a, b], 1), whole, atol=1e-4)


def test_the_training_loss_adds_the_halting_penalty_and_a_validation_loss_does_not():
    # Eq. 10: latent_weight x sum over tokens and steps but the last of g sg(p_target)^latent_power
    thinking, ids = model(2, latent_weight=0.5, latent_power=0.5), text()[:, :66]
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    with torch.no_grad():
        validation = thinking(x, targets=(y,))
        training, _ = thinking(x, next_tokens=y, targets=(y, after))
        _, _, thoughts = thinking._hidden(x, None, None, WHOLE, (), True)
        penalty = 0
        for h, g in zip(thoughts.states, thoughts.gates):
            p = torch.softmax(thinking.head(thinking.final_norm(h)).float(), -1).gather(-1, y[..., None])[..., 0]
            penalty = penalty + (g * p ** 0.5).sum()
    assert penalty > 1 and torch.allclose(training - validation, 0.5 * penalty, atol=1e-3)


def trained(steps, updates=12, recompute=False):
    """The losses of a tiny model on one batch of windows over a few updates of AdamW, and its router's gradient."""
    torch.manual_seed(0)
    found = WPT(ModelConfig(**CONFIG, latent_steps=steps)).train()
    found.recompute = recompute
    optimizer = torch.optim.AdamW(found.parameters(), lr=3e-3)
    ids = torch.randint(256, (4, 66), generator=torch.Generator().manual_seed(2))
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    losses, router = [], None
    for _ in range(updates):
        next_sum, ahead_sum = found(x, next_tokens=y, targets=(y, after))
        loss = next_sum / y.numel() + 0.3 * ahead_sum / after.numel()
        optimizer.zero_grad()
        loss.backward()
        if router is None and steps:
            router = found.latent_router.linear.weight.grad.clone()
        optimizer.step()
        losses.append(loss.item())
    return losses, router


def test_a_model_with_latent_steps_learns_and_its_router_with_it():
    losses, router = trained(2)
    assert losses[-1] < losses[0] - 0.1
    assert router.abs().sum() > 0


def test_recomputing_the_layers_gives_the_same_training():
    plain, recomputed = trained(2, updates=2), trained(2, updates=2, recompute=True)
    assert torch.allclose(torch.tensor(plain[0]), torch.tensor(recomputed[0]), rtol=1e-5)
    assert torch.allclose(plain[1], recomputed[1], rtol=1e-4, atol=1e-7)


def test_the_router_is_the_one_weight_latent_steps_add_and_belongs_to_the_routers():
    plain, thinking = model(0), model(3)
    shapes = [{name: p.shape for name, p in one.named_parameters()} for one in (thinking, plain)]
    added = shapes[0].items() - shapes[1].items()
    assert dict(added) == {"latent_router.linear.weight": (1, 16), "latent_router.linear.bias": (1,)}
    assert {part_of(name) for name, _ in added} == {ROUTERS}


def test_a_config_without_latent_steps_is_saved_as_before_they_existed(tmp_path):
    ModelConfig(**CONFIG).save(tmp_path / "config.json")
    assert not any(key.startswith("latent_steps") or key in ("latent_weight", "latent_power")
                   for key in json.loads((tmp_path / "config.json").read_text()))
    ModelConfig(**CONFIG, latent_steps=3, latent_power=5).save(tmp_path / "thinking.json")
    saved = json.loads((tmp_path / "thinking.json").read_text())
    assert saved["latent_steps"] == 3 and saved["latent_power"] == 5 and "latent_weight" not in saved
    assert ModelConfig.load(tmp_path / "thinking.json") == ModelConfig(**CONFIG, latent_steps=3, latent_power=5)


@pytest.mark.parametrize("rules, problem", [
    (dict(latent_steps=-1), "latent_steps must be at least 0"),
    (dict(latent_weight=0.2), "latent_weight shapes the latent steps, and latent_steps is 0"),
    (dict(latent_steps=2, latent_power=0), "latent_power above 0"),
    (dict(latent_steps=2, loops=1), "a loop runs them again"),
    (dict(latent_steps=2, layer_losses=0.1), "layer_losses reads each layer of one pass"),
])
def test_latent_steps_that_cannot_hold_are_refused(rules, problem):
    with pytest.raises(ValueError, match=problem):
        ModelConfig(**CONFIG, **rules)


def test_under_parametrization_complete_the_router_scales_as_the_experts_routers_do():
    thinking = WPT(ModelConfig(**CONFIG, latent_steps=1, parametrization="complete", base_width=8))
    assert transfer.kinds(thinking)[id(thinking.latent_router.linear.weight)] == "router"
