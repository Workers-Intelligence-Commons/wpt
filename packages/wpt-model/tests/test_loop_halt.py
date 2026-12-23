"""Halting in the loop (loop_halt.py): after each pass a router gives each
token the probability of going on, and what follows the loop reads the
mixture of the passes' outputs those probabilities weigh. At 0 nothing of it
remains."""

import json
import math

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model import attention, ttt
from wpt_model.loop_halt import exits
from wpt_model.model import ROUTERS, part_of
from wpt_model.sequence import WHOLE
from wpt_model.taps import listening

CONFIG = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
              attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
              shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
              residual_groups=10)


@pytest.fixture(autouse=True)
def few_chosen(monkeypatch):
    monkeypatch.setattr(attention, "TOP_K", 16)
    monkeypatch.setattr(ttt, "CHUNK", 32)


def model(loops=2, halt=True, **rules):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**{**CONFIG, "loops": loops, **({"loop_halt": True} if halt else {}), **rules})).eval()
    with torch.no_grad():  # the parameters that start at zero (sinks, convolutions, queries) made to count
        for p in found.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    return found


def text(T=40):
    return torch.randint(256, (2, T), generator=torch.Generator().manual_seed(1))


def copied(halting, loops=None, **rules):
    """A model without halting (as many loops as the halting one unless told) with the halting model's weights."""
    plain = model(halting.config.loops if loops is None else loops, halt=False, **rules)
    plain.load_state_dict({k: v for k, v in halting.state_dict().items() if not k.startswith("loop_router")})
    return plain


def forced(found, g):
    """The router's output forced to g (a number) at every token."""
    found.loop_router.forward = lambda h: torch.full(h.shape[:-1], float(g), device=h.device)


def test_with_every_gate_at_1_the_last_pass_alone_is_read_and_the_model_is_the_loop_without_halting():
    halting = model()
    forced(halting, 1.0)
    x, y = text(), text().flip(1)
    with torch.no_grad():
        assert torch.equal(halting(x), copied(halting)(x))
        assert torch.equal(halting(x, targets=(y,)), copied(halting)(x, targets=(y,)))


def test_with_the_gate_at_0_after_the_first_pass_the_model_is_one_pass_of_the_same_layers():
    # p_exit = (1, 0, 0) and the mixture is the first pass's output times 1 plus the others' times 0: exact in FP32
    halting = model()
    forced(halting, 0.0)
    x = text()
    with torch.no_grad():
        assert torch.equal(halting(x), copied(halting, loops=0)(x))


def test_the_taps_give_the_router_s_gate_after_each_pass_but_the_last_and_the_exits_follow_from_them():
    halting = model(3)
    x = text()
    with torch.no_grad():
        plain = halting(x)
        with listening(halting, "pass_out", "pass_halt") as heard:
            listened = halting(x)
    assert torch.equal(plain, listened)  # a tap changes nothing
    assert len(heard["pass_out"]) == 4 and len(heard["pass_halt"]) == 3
    for out, g in zip(heard["pass_out"], heard["pass_halt"]):
        assert g.shape == (2, 40) and g.dtype == torch.float32 and ((0 < g) & (g < 1)).all()
        with torch.no_grad():
            assert torch.equal(g, halting.loop_router(out))
    p = exits(heard["pass_halt"])
    assert p.shape == (4, 2, 40) and torch.allclose(p.sum(0), torch.ones(2, 40))
    first = heard["pass_halt"][0]  # the router starts at the prior's probability of going on, 1 - 0.3, plus its weights' noise
    assert (p[0] == 1 - first).all()


def test_the_training_loss_adds_the_kl_to_the_truncated_geometric_prior_and_a_validation_loss_does_not():
    halting = model(2, loop_halt_weight=0.5, loop_halt_prior=0.4)
    ids = torch.randint(256, (2, 42), generator=torch.Generator().manual_seed(3))
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    with torch.no_grad():
        validation = halting(x, targets=(y,))
        training, _ = halting(x, next_tokens=y, targets=(y, after))
        with listening(halting, "pass_halt") as heard:
            halting(x)
    p = exits(heard["pass_halt"]).double()
    prior = torch.tensor([0.4, 0.6 * 0.4, 0.6 ** 2], dtype=torch.double)  # stop after a pass: 0.4; the rest on the last
    kl = (p * (p / prior[:, None, None]).log()).sum()
    assert kl > 0 and torch.allclose(training - validation, 0.5 * kl.float(), rtol=1e-4)
    halting.train()  # a model in training mode adds it to the next-token loss alone too
    with torch.no_grad():
        assert torch.allclose(halting(x, targets=(y,)) - validation, 0.5 * kl.float(), rtol=1e-4)
    halting.eval()
    with pytest.raises(ValueError, match="halting loop's passes are mixed"):
        halting(x, targets=(y,), pass_targets=y[None])


def test_a_gate_that_saturates_gives_a_finite_penalty_and_gradient():
    halting = model(2).train()
    with torch.no_grad():
        halting.loop_router.linear.bias.fill_(100.0)  # g = 1 exactly in FP32: p_exit = 0 for the first passes
    ids = torch.randint(256, (2, 42), generator=torch.Generator().manual_seed(3))
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    loss = sum(halting(x, next_tokens=y, targets=(y, after)))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in halting.parameters() if p.grad is not None)


def trained(updates=2):
    """The losses of a tiny halting model on one batch over a few updates of AdamW, and its router's first gradient."""
    found = model(2, loop_halt_weight=0.05).train()
    optimizer = torch.optim.AdamW(found.parameters(), lr=3e-3)
    ids = torch.randint(256, (4, 42), generator=torch.Generator().manual_seed(2))
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    losses, router = [], None
    for _ in range(updates):
        next_sum, ahead_sum = found(x, next_tokens=y, targets=(y, after))
        loss = next_sum / y.numel() + 0.3 * ahead_sum / after.numel()
        optimizer.zero_grad()
        loss.backward()
        if router is None:
            router = found.loop_router.linear.weight.grad.clone()
        optimizer.step()
        losses.append(loss.item())
    return losses, router


def test_a_tiny_training_of_two_updates_runs_and_the_router_learns_through_the_loss():
    losses, router = trained(2)
    assert len(losses) == 2 and all(math.isfinite(loss) for loss in losses)
    assert router.abs().sum() > 0


def test_with_loop_streams_the_router_reads_the_mean_of_the_streams_and_the_coda_the_mixture_of_them():
    rules = dict(residual_streams=2, loop_from=1, loop_layers=2, loop_streams=True)
    halting = model(2, **rules)
    x = text()
    with torch.no_grad(), listening(halting, "pass_out", "pass_halt") as heard:
        halting(x)
    assert heard["pass_out"][0].shape[0] == 2
    assert torch.equal(heard["pass_halt"][0], halting.loop_router(heard["pass_out"][0].mean(0)))
    forced(halting, 1.0)
    with torch.no_grad():
        assert torch.equal(halting(x), copied(halting, **rules)(x))


def test_a_cache_read_in_pieces_gives_the_forward_pass():
    halting = model(2)
    x = text(30)
    with torch.no_grad():
        whole = halting(x)
        cache = halting.new_cache(2)
        pieces = [halting.extend(x[:, a:b], cache)[0] for a, b in ((0, 12), (12, 30))]
    assert torch.allclose(torch.cat(pieces, 1), whole, atol=1e-4)


def test_the_router_is_the_one_weight_halting_adds_and_belongs_to_the_routers():
    plain, halting = model(2, halt=False), model(2)
    shapes = [{name: p.shape for name, p in one.named_parameters()} for one in (halting, plain)]
    added = dict(shapes[0].items() - shapes[1].items())
    assert added == {"loop_router.linear.weight": (1, 16), "loop_router.linear.bias": (1,)}
    assert {part_of(name) for name in added} == {ROUTERS}
    assert halting.loop_router.linear.bias.item() == pytest.approx(math.log(0.7 / 0.3))


def test_a_config_without_halting_is_saved_as_before_it_existed(tmp_path):
    ModelConfig(**CONFIG, loops=2).save(tmp_path / "config.json")
    assert not any(key.startswith("loop_halt") for key in json.loads((tmp_path / "config.json").read_text()))
    wanted = ModelConfig(**CONFIG, loops=2, loop_halt=True, loop_halt_prior=0.2)
    wanted.save(tmp_path / "halting.json")
    saved = json.loads((tmp_path / "halting.json").read_text())
    assert saved["loop_halt"] is True and saved["loop_halt_prior"] == 0.2 and "loop_halt_weight" not in saved
    assert ModelConfig.load(tmp_path / "halting.json") == wanted


@pytest.mark.parametrize("rules, problem", [
    (dict(loops=2, loop_halt_weight=0.1), "loop_halt_weight shapes the loop's halting, and loop_halt is off"),
    (dict(loop_halt=True), "loop_halt shapes the passes of a loop, and loops is 0"),
    (dict(loops=2, loop_halt=True, loop_halt_prior=1.0), "loop_halt_prior between 0 and 1"),
    (dict(loops=2, loop_halt=True, loop_halt_weight=-1), "loop_halt_weight must be at least 0"),
    (dict(loops=2, loop_halt=True, loop_kv=True), "loop_kv reads one pass a token"),
    (dict(loops=2, loop_halt=True, loop_draw=(1, 1, 2)), "loop_draw changes the number of passes"),
    (dict(loops=2, loop_halt=True, loop_losses=(1, 1, 2)), "loop_losses scores several passes"),
    (dict(loops=2, loop_halt=True, latent_steps=1), "latent_steps runs every layer again"),
])
def test_halting_that_cannot_hold_is_refused(rules, problem):
    with pytest.raises(ValueError, match=problem):
        ModelConfig(**CONFIG, **rules)
