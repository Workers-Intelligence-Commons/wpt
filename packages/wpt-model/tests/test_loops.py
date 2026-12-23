"""Loops: the text passes `loops` more times
through every layer with the same weights; at 0 nothing of the loop
remains. A text read through the cache, in any number of calls, gives
what the forward pass gives: every pass reads its own values of the
earlier tokens. The rules of how the passes follow each other (decay
between passes) are off unless the config sets them, and on they give
their formula."""

import hashlib
import json

import pytest
import torch
import torch.nn.functional as F

from wpt_model import WPT, ModelConfig, Routes
from wpt_model import attention, ttt
from wpt_model.edits import SKIP, TWICE, editing
from wpt_model.model import RESIDUALS, part_of
from wpt_model.sequence import WHOLE, Carried
from wpt_model.taps import listening

CONFIG = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
              attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
              shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
              residual_groups=10)


# the layout of the flow task's runs: window, window, exact, window, window, exact, then sparse layers 7 to 11, whose
# exact layer is layer 6
FLOW = dict(window_layers=2, sparse_layers=5)


def model(loops, **rules):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**{**CONFIG, "loops": loops, **rules})).eval()
    with torch.no_grad():  # the parameters that start at zero (sinks, convolutions, queries) made to count
        for p in found.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    return found


def text(T=150):
    ids = torch.randint(256, (2, T), generator=torch.Generator().manual_seed(1))
    ids[:, 70] = ttt.END_OF_DOCUMENT
    return ids


def one_pass(plain, first, ids, loop):
    """One pass of the plain model's layers from first, its first source."""
    return plain._pass(first, ids, plain.canonical[ids], plain.embedding(ids), None, None, Carried(0, {}), loop, ())[0]


def test_loops_add_no_weight_and_each_pass_starts_from_the_one_before_s_output():
    plain, looped = model(0), model(2)
    assert {k: v.shape for k, v in plain.state_dict().items()} == {k: v.shape for k, v in looped.state_dict().items()}
    looped.load_state_dict(plain.state_dict())
    ids = text()
    with torch.no_grad():
        hidden = plain.embedding(ids)
        for loop in range(3):  # one pass of the plain model, from the pass before's output
            hidden = one_pass(plain, hidden, ids, loop)
        expected = plain.head(plain.final_norm(hidden))
        assert torch.allclose(looped(ids), expected, atol=1e-5)
        assert not torch.allclose(plain(ids), expected, atol=1e-3)


@pytest.mark.parametrize("decay_last_pass", [False, True])
def test_with_a_decay_each_pass_starts_from_the_input_plus_the_decayed_change(decay_last_pass):
    # Loopback's Eq. 13: the next pass starts from h0 + lambda (out - h0), h0 the loop's input (here the embedding)
    plain, decayed = model(0), model(2, loop_decay=0.25, decay_last_pass=decay_last_pass)
    decayed.load_state_dict(plain.state_dict())
    ids = text()
    with torch.no_grad():
        start = plain.embedding(ids)
        hidden = start
        for loop in range(3):
            out = one_pass(plain, hidden, ids, loop)
            hidden = start + 0.25 * (out - start)
        head_reads = hidden if decay_last_pass else out
        assert torch.allclose(decayed(ids), plain.head(plain.final_norm(head_reads)), atol=1e-5)
        assert not torch.allclose(decayed(ids), model(2)(ids), atol=1e-3)


@pytest.mark.parametrize("decay", [{}, dict(loop_decay=0.25, decay_last_pass=True)])
def test_with_loop_losses_the_next_token_loss_is_the_weighted_sum_of_each_pass_s(decay):
    # Mixture-of-Loops' Eq. 8: sum_r w_r / sum(w) L_r, each pass read through the one head; the multi-token
    # prediction block and the scores read the last pass alone
    plain, last, weighed = model(0), model(2, **decay), model(2, loop_losses=[1, 0, 3], **decay)
    last.load_state_dict(plain.state_dict())
    weighed.load_state_dict(plain.state_dict())
    ids = text()[:, :90]
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    with torch.no_grad():
        start = hidden = plain.embedding(x)
        each = []
        for loop in range(3):
            out = one_pass(plain, hidden, x, loop)
            hidden = start + 0.25 * (out - start) if decay else out
            logits = plain.head(plain.final_norm(hidden if decay else out)).float()
            each.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum"))
        next_sum, ahead_sum, by_pass = weighed(x, next_tokens=y, targets=(y, after), by_pass=True)
        assert torch.allclose(by_pass, torch.stack([each[0], each[2]]), rtol=1e-5)
        assert torch.allclose(next_sum, (each[0] + 3 * each[2]) / 4, rtol=1e-5)
        assert torch.equal(ahead_sum, last(x, next_tokens=y, targets=(y, after))[1])
        assert torch.equal(weighed(x), last(x))
        # the last pass alone, said or left out, is the loss of a loop without the rule
        alone = model(2, loop_losses=[0, 0, 5], **decay)
        alone.load_state_dict(plain.state_dict())
        assert all(torch.equal(a, b) for a, b in zip(alone(x, next_tokens=y, targets=(y, after)),
                                                     last(x, next_tokens=y, targets=(y, after))))


FIRST_HALF = 3  # CONFIG's layers: window, exact, window (the first half), then exact and sparse


def through(found, numbers, residuals, first, ids, loop, bridge=None):
    """Layers `numbers` of the model found, in order, from first, through
    one set of Attention Residuals' sums, each reading what
    it reads: (their output, the first half's output as the second
    half's exact layers read it)."""
    sources, handoff = residuals.start(first), None
    canonical, embedding = found.canonical[ids], found.embedding(ids)
    for i, number in enumerate(numbers):
        layer = found.layers[number - 1]
        h = sources.input(2 * i)
        if number == FIRST_HALF + 1:
            bridge = h
        out, given = layer.attend(h, canonical, WHOLE, bridge, handoff)
        handoff = given if given is not None else handoff
        sources.output(2 * i, out)
        sources.output(2 * i + 1, layer.feed(sources.input(2 * i + 1), ids, embedding, WHOLE, loop=loop))
    return sources.end(), bridge


@pytest.mark.parametrize("looped", [1, 2, 3])
@pytest.mark.parametrize("rules", [{}, dict(loop_decay=0.25, decay_last_pass=True, loop_losses=[1, 0, 2])])
def test_with_loop_layers_the_loop_runs_the_first_layers_and_the_rest_run_once_after_it(looped, rules):
    # the first `looped` layers on every pass, each pass from the one before's output (or its decayed change);
    # then the other layers once, from what follows the last pass, through sums of their own, the second half's
    # exact layers reading the last pass's first-half output. A weighed pass's loss reads the layers after the loop
    # run from what follows that pass
    found = model(2, loop_layers=looped, **rules)
    ids = text()[:, :90]
    x, y = ids[:, :-1], ids[:, 1:]
    loop_part, coda = range(1, looped + 1), range(looped + 1, 6)
    with torch.no_grad():
        start = hidden = found.embedding(x)
        each = []
        for loop in range(3):
            out, bridge = through(found, loop_part, found.residuals, hidden, x, loop)
            hidden = start + 0.25 * (out - start) if rules else out
            if loop == 2 or rules and loop == 0:
                final, _ = through(found, coda, found.coda_residuals, hidden, x, loop, bridge)
                scores = found.head(found.final_norm(final)).float()
                each.append(F.cross_entropy(scores.flatten(0, 1), y.flatten(), reduction="sum"))
        got, features = found(x, features=(looped, 5))
        assert torch.allclose(got, scores, atol=1e-5)
        # a drafter's features keep the layers' numbers: layer `looped`'s is what follows the loop
        assert torch.allclose(features[..., :16], hidden.float(), atol=1e-5)
        assert torch.allclose(features[..., 16:], final.float(), atol=1e-5)
        if rules:
            _, by_pass = found(x, targets=(y,), by_pass=True)
            assert torch.allclose(by_pass, torch.stack(each), rtol=1e-5)


@pytest.mark.parametrize("own_mix", [False, True])
def test_with_loop_from_a_prelude_runs_once_and_the_decay_starts_from_its_output(own_mix):
    # Loopback's shape: layer 1 once, layers 2 and 3 on every pass, each pass after the first from h0 + 0.25 (out -
    # h0), h0 the prelude's output; then layers 4 and 5 once. With loop_own_mix each later pass reads its own sums
    found = model(2, loop_from=1, loop_layers=2, loop_decay=0.25, loop_own_mix=own_mix)
    ids = text()[:, :90]
    with torch.no_grad():
        h0, bridge = through(found, [1], found.prelude_residuals, found.embedding(ids), ids, 0)
        hidden = h0
        for loop in range(3):
            residuals = found.pass_residuals[loop - 1] if own_mix and loop else found.residuals
            read = hidden
            out, bridge = through(found, [2, 3], residuals, hidden, ids, loop)
            hidden = h0 + 0.25 * (out - h0) if loop < 2 else out
        final, _ = through(found, [4, 5], found.coda_residuals, hidden, ids, 2, bridge)
        got, features = found(ids, features=(0, 1))
        assert torch.allclose(got, found.head(found.final_norm(final)).float(), atol=1e-5)
        # a feature is a layer's input: layer 1's the embedding, in the prelude; layer 2's what the last pass read
        assert torch.allclose(features[..., :16], found.embedding(ids).float(), atol=1e-5)
        assert torch.allclose(features[..., 16:], read.float(), atol=1e-5)


def test_with_loop_own_mix_each_later_pass_has_sums_of_its_own_that_start_as_the_first_pass_s():
    shared, own = model(2, loop_layers=3), model(2, loop_layers=3, loop_own_mix=True)
    torch.manual_seed(0)
    fresh = WPT(ModelConfig(**CONFIG, loops=2, loop_layers=3, loop_own_mix=True))
    extra = sum(p.numel() for p in own.parameters()) - sum(p.numel() for p in shared.parameters())
    assert extra == 2 * sum(p.numel() for p in own.residuals.parameters())  # two later passes, a set each
    sets = [fresh.residuals, *fresh.pass_residuals]
    assert len({id(p) for s in sets for p in s.parameters()}) == 3 * len(list(fresh.residuals.parameters()))
    for later in fresh.pass_residuals:  # each starts where the first pass's sums start: queries at zero, norms at 1
        assert all(torch.equal(a, b) for a, b in zip(later.parameters(), fresh.residuals.parameters()))
    assert {part_of(name) for name, _ in own.named_parameters() if name.startswith("pass_residuals")} == {RESIDUALS}


@pytest.mark.parametrize("own_mix", [False, True])
def test_with_loop_message_each_pass_starts_from_h0_and_takes_the_pass_before_through_its_gate(own_mix):
    # Inkling 2 Mini's gated message: layer 1 once (h0), layers 2 and 3 on every pass, each pass after the first
    # from (1 - tanh(F z)) h0 + tanh(G z) out, z = P [RMSNorm(h0); RMSNorm(out)], out the pass before's output
    found = model(2, loop_from=1, loop_layers=2, loop_message=4, loop_own_mix=own_mix)
    ids = text()[:, :90]
    with torch.no_grad():
        h0, bridge = through(found, [1], found.prelude_residuals, found.embedding(ids), ids, 0)
        hidden = h0
        for loop in range(3):
            residuals = found.pass_residuals[loop - 1] if own_mix and loop else found.residuals
            out, bridge = through(found, [2, 3], residuals, hidden, ids, loop)
            if loop < 2:
                gate = found.loop_gates[loop]
                z = gate.p(torch.cat([gate.x_norm(h0), gate.m_norm(out)], -1))
                hidden = (1 - torch.tanh(gate.f(z))) * h0 + torch.tanh(gate.g(z)) * out
        final, _ = through(found, [4, 5], found.coda_residuals, out, ids, 2, bridge)
        assert torch.allclose(found(ids), found.head(found.final_norm(final)).float(), atol=1e-5)


def test_the_gate_of_loop_message_starts_closed_and_learns():
    torch.manual_seed(0)
    fresh = WPT(ModelConfig(**CONFIG, loops=2, loop_from=1, loop_layers=2, loop_message=4))
    x, m = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    for gate in fresh.loop_gates:  # closed: the pass reads h0 alone, whatever the pass before wrote
        assert torch.equal(gate(x, m), x)
    assert len(fresh.loop_gates) == 2 and len({id(g.p.weight) for g in fresh.loop_gates}) == 2
    assert {part_of(name) for name, _ in fresh.named_parameters() if name.startswith("loop_gates")} == {RESIDUALS}
    ids = text()[:, :66]
    fresh.train()

    def gradients():
        fresh.zero_grad()
        F.cross_entropy(fresh(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten()).backward()
        return [(gate.f.weight.grad.abs().max().item(), gate.g.weight.grad.abs().max().item())
                for gate in fresh.loop_gates]

    # the last gate's F and G get a gradient at zero, so it can open; the first's waits for it, since what the
    # first gate lets through reaches the head only through the pass that the closed last gate leaves out
    first, last = gradients()
    assert min(last) > 0 and max(first) == 0
    with torch.no_grad():
        fresh.loop_gates[1].g.weight.normal_(std=0.1)  # the last gate opened a little, as one update opens it
    first, last = gradients()
    assert min(first) > 0


def test_a_loop_of_the_first_layers_has_the_parameters_of_a_loop_of_every_layer():
    every, first = model(1), model(1, loop_layers=2)
    assert sum(p.numel() for p in every.parameters()) == sum(p.numel() for p in first.parameters())
    assert {part: len(found) for part, found in every.parts().items()} == \
        {part: len(found) for part, found in first.parts().items()}


def test_a_config_without_the_rules_of_the_loop_is_saved_as_before_they_existed(tmp_path):
    # config.json, the steps' fingerprints and the scheduler's setup read ModelConfig.numbers()
    ModelConfig(**CONFIG, loops=2).save(tmp_path / "config.json")
    saved = json.loads((tmp_path / "config.json").read_text())
    assert "loop_decay" not in saved and "decay_last_pass" not in saved
    assert ModelConfig.load(tmp_path / "config.json") == ModelConfig(**CONFIG, loops=2)
    ModelConfig(**CONFIG, loops=2, loop_decay=0.25).save(tmp_path / "decayed.json")
    assert ModelConfig.load(tmp_path / "decayed.json").loop_decay == 0.25


@pytest.mark.parametrize("rules, problem", [
    (dict(loops=0, loop_decay=0.25), "loop_decay shapes the passes of a loop, and loops is 0"),
    (dict(loops=1, loop_decay=1.5), "loop_decay must be above 0 and at most 1"),
    (dict(loops=1, decay_last_pass=True), "decay_last_pass decays by loop_decay, which is left out"),
    (dict(loops=0, loop_losses=[1]), "loop_losses shapes the passes of a loop, and loops is 0"),
    (dict(loops=2, loop_losses=[1, 1]), "loop_losses gives one weight per pass: 3, not 2"),
    (dict(loops=1, loop_losses=[1, 0]), "the last pass's above 0"),
    (dict(loops=1, loop_losses=[-1, 2]), "loop_losses are at least 0"),
    (dict(loops=0, loop_layers=2), "loop_layers shapes the passes of a loop, and loops is 0"),
    (dict(loops=1, loop_layers=5), "loop_layers must be between 1 and 4"),
    (dict(loops=1, loop_layers=-1), "loop_layers must be between 1 and 4"),
    (dict(loops=1, loop_layers=4), "would run sparse layer 5 once after the loop, while exact layer 4"),
    (dict(loops=0, loop_from=1), "loop_from shapes the passes of a loop, and loops is 0"),
    (dict(loops=0, loop_own_mix=True), "loop_own_mix shapes the passes of a loop, and loops is 0"),
    (dict(loops=1, loop_from=1), "with loop_layers"),
    (dict(loops=1, loop_from=2, loop_layers=3), "leave no layer after the loop: together at most 4"),
    (dict(loops=1, loop_from=1, loop_layers=3), "the loop would end before sparse layer 5"),
    (dict(loops=1, loop_from=1, loop_layers=2, value_residual=True), "loop_from runs the first layer once"),
    (dict(loops=1, loop_from=1, loop_layers=2, loop_kv=True), "leave loop_from out"),
    (dict(loops=0, loop_message=4), "loop_message shapes the passes of a loop, and loops is 0"),
    (dict(loops=1, loop_message=4, loop_decay=0.25), "leave loop_decay out"),
    (dict(loops=1, loop_message=4, loop_kv=True), "leave loop_message out"),
    (dict(FLOW, loops=1, loop_from=5, loop_layers=3), "the loop would end before sparse layer 9, whose exact layer 6"),
    (dict(FLOW, loops=1, loop_layers=7), "would run sparse layer 8 once after the loop, while exact layer 6"),
])
def test_rules_of_the_loop_that_cannot_hold_are_refused(rules, problem):
    with pytest.raises(ValueError, match=problem):
        ModelConfig(**{**CONFIG, **rules})


@pytest.mark.parametrize("loop_layers", [None, 3])
def test_each_pass_routes_on_its_own_and_replays_its_own_choices(loop_layers):
    # the layers after a loop of the first layers (here the routed layers 4 and 5) route once, in the last pass
    looped, routes = model(1, **({} if loop_layers is None else dict(loop_layers=loop_layers))), Routes()
    ids = text()[:1]
    with torch.no_grad():
        recorded = looped(ids, record=routes)
        replayed = looped(ids, replay=routes)
    last = looped.config.looped_layers
    routed = [(number, layer.experts) for number, layer in enumerate(looped.layers, start=1)
              if not layer.experts.hashed]
    assert set(routes.chosen) == {(experts, loop) for number, experts in routed
                                  for loop in ((0, 1) if number <= last else (1,))}
    assert torch.equal(recorded, replayed)


@pytest.mark.parametrize("rules", [{}, dict(loop_decay=0.25), dict(loop_decay=0.25, decay_last_pass=True),
                                   dict(loop_layers=1), dict(loop_layers=3, loop_decay=0.25, decay_last_pass=True),
                                   dict(loop_from=1, loop_layers=2, loop_decay=0.25, loop_own_mix=True),
                                   dict(loop_from=1, loop_layers=2, loop_message=4, loop_own_mix=True)])
def test_a_text_read_through_the_cache_in_pieces_gives_the_forward_pass(monkeypatch, rules, routing):
    # the cache's routes may differ from the whole text's at near ties only: a row is compared before the first
    # position that went to other experts (without rules, one token's experts lie 4e-6 apart, and the two routes'
    # rounding moves its scores by up to 1.5e-6)
    monkeypatch.setattr(attention, "TOP_K", 16)
    monkeypatch.setattr(ttt, "CHUNK", 32)
    looped = model(2, **rules)
    ids = text()
    with torch.no_grad():
        whole = looped(ids)
        cache = looped.new_cache(2, routes=True)
        pieces = torch.cat([looped.extend(ids[:, a:b], cache)[0] for a, b in ((0, 100), (100, 101), (101, 102),
                                                                               (102, 150))], 1)
        compared = []
        for row in range(2):
            first = routing.first_difference(looped, ids[row].tolist(), cache.routes[row])
            compared.append(150 if first is None else first)
            assert torch.allclose(pieces[row, :compared[-1]], whole[row, :compared[-1]], atol=1e-4)
        assert max(compared) > 102  # past the pieces of one token
        # each pass keeps its own values of the earlier tokens; the layers after the loop, the last pass's only
        modules = {id(module): number for number, layer in enumerate(looped.layers, start=1)
                   for module in layer.modules()}
        start = rules.get("loop_from", 0)
        loop_part = start + rules.get("loop_layers", 5)
        for module, name, loop in cache.text.values:  # the prelude's values once, at the first pass
            assert (modules[module] <= start and loop == 0) or start < modules[module] <= loop_part or loop == 2
        kept = {key[:2] for key in cache.text.values if start < modules[key[0]] <= loop_part}
        assert kept and {key for key in cache.text.values if key[:2] in kept} == \
            {(*key, loop) for key in kept for loop in range(3)}


def trained(rules, updates=12):
    """The loss of a tiny looping model on one batch of windows before and
    after a few updates of AdamW on it."""
    torch.manual_seed(0)
    found = WPT(ModelConfig(**CONFIG, loops=2, **rules)).train()
    optimizer = torch.optim.AdamW(found.parameters(), lr=3e-3)
    ids = torch.randint(256, (4, 66), generator=torch.Generator().manual_seed(2))
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    losses = []
    for _ in range(updates):
        next_sum, ahead_sum = found(x, next_tokens=y, targets=(y, after))
        loss = next_sum / y.numel() + 0.3 * ahead_sum / after.numel()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


@pytest.mark.parametrize("rules", [dict(loop_decay=0.25), dict(loop_decay=0.25, decay_last_pass=True),
                                   dict(loop_losses=[1, 1, 1]), dict(loop_decay=0.25, loop_losses=[1, 0, 2]),
                                   dict(loop_layers=3, loop_decay=0.25, decay_last_pass=True, loop_losses=[1, 1, 1]),
                                   dict(loop_from=1, loop_layers=2, loop_decay=0.25, loop_own_mix=True),
                                   dict(loop_from=1, loop_layers=2, loop_message=4, loop_own_mix=True)])
def test_a_looping_model_with_its_rules_learns(rules):
    losses = trained(rules)
    assert losses[-1] < losses[0] - 0.1


@pytest.mark.parametrize("loops", [0, 1])
def test_a_decay_of_1_is_no_decay_and_is_saved_as_none(loops, tmp_path):
    # h0 + 1 (out - h0) is out, so a family's column can write 1 for the sizes without a decay, looped or not
    ModelConfig(**CONFIG, loops=loops, loop_decay=1).save(tmp_path / "config.json")
    assert "loop_decay" not in json.loads((tmp_path / "config.json").read_text())
    assert ModelConfig(**CONFIG, loops=loops, loop_decay=1) == ModelConfig(**CONFIG, loops=loops)


# loops over the late layers of FLOW, which start on sparse layers whose exact layer 6 runs once in the prelude
LATE = [dict(loop_from=7, loop_layers=3), dict(loop_from=8, loop_layers=2), dict(loop_from=6, loop_layers=4)]
GATED = dict(loop_message=4, loop_reads=4, loop_blocks=True, loop_normed=True)


@pytest.mark.parametrize("rules", [*LATE, dict(LATE[0], **GATED), dict(LATE[0], **GATED, loop_anchor=True),
                                   dict(LATE[1], loop_draw=(1, 1, 1)),
                                   dict(LATE[0], residual_streams=2, residual_groups=22, loop_streams=True,
                                        loop_message=4, loop_reads=4, loop_blocks=True)])
def test_a_loop_of_the_late_sparse_layers_trains_every_parameter(rules):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**{**CONFIG, **FLOW, "loops": 2, **rules})).train()
    ids = torch.randint(256, (2, 66), generator=torch.Generator().manual_seed(2))
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    next_sum, ahead_sum = found(x, next_tokens=y, targets=(y, after))
    (next_sum + ahead_sum).backward()
    assert torch.isfinite(next_sum)
    assert [name for name, p in found.named_parameters() if p.grad is None] == []


@pytest.mark.parametrize("rules", LATE)
def test_the_sparse_layers_of_a_late_loop_read_the_handoff_the_prelude_s_exact_layer_made_once(monkeypatch, rules):
    looped = model(2, **FLOW, **rules)
    numbers = {id(layer.attention): number for number, layer in enumerate(looped.layers, start=1)}
    made, read = [], []
    exact, sparse = attention.ExactAttention.forward, attention.SparseAttention.forward

    def making(self, *args, **kwargs):
        out, handoff = exact(self, *args, **kwargs)
        made.append((numbers[id(self)], handoff))
        return out, handoff

    def reading(self, x, handoff, *args, **kwargs):
        read.append((numbers[id(self)], handoff))
        return sparse(self, x, handoff, *args, **kwargs)

    monkeypatch.setattr(attention.ExactAttention, "forward", making)
    monkeypatch.setattr(attention.SparseAttention, "forward", reading)
    with torch.no_grad():
        looped(text())
    start = rules["loop_from"]
    assert [number for number, _ in made] == [3, 6]  # each in the prelude, once
    # the prelude's sparse layers once, the loop's on each of the 3 passes, then the coda's layer 11
    looped_numbers = [number for _ in range(3) for number in range(start + 1, 11)]
    assert [number for number, _ in read] == [*range(7, start + 1), *looped_numbers, 11]
    assert all(handoff is made[1][1] for _, handoff in read)


@pytest.mark.parametrize("rules", LATE[:2])
def test_a_text_read_through_the_cache_in_pieces_gives_the_forward_pass_of_a_late_loop(monkeypatch, rules, routing):
    monkeypatch.setattr(attention, "TOP_K", 16)
    monkeypatch.setattr(ttt, "CHUNK", 32)
    looped = model(2, **FLOW, **rules)
    ids = text()
    with torch.no_grad():
        whole = looped(ids)
        cache = looped.new_cache(2, routes=True)
        pieces = torch.cat([looped.extend(ids[:, a:b], cache)[0] for a, b in ((0, 100), (100, 101), (101, 150))], 1)
    for row in range(2):
        first = routing.first_difference(looped, ids[row].tolist(), cache.routes[row])
        first = 150 if first is None else first
        # 11 layers over 3 passes round to below 1e-3 apart, as an accepted loop of FLOW's layers 4 and 5 does
        assert first > 101 and torch.allclose(pieces[row, :first], whole[row, :first], atol=3e-3)


def test_a_late_loop_offers_its_taps_once_per_run_and_takes_edits_of_its_layers():
    looped, ids = model(2, **FLOW, **LATE[0]), text()
    with torch.no_grad():
        plain = looped(ids)
        with listening(looped) as heard:
            assert torch.equal(looped(ids), plain)
        # layer 6 in the prelude, layer 8 on each pass, layer 11 in the coda
        assert [len(heard[f"layers.{n}.hidden"]) for n in (5, 7, 10)] == [1, 3, 1]
        assert len(heard["pass_in"]) == 3
        with editing(looped, "layers.5", SKIP) as edit:  # the exact layer: its handoff is still handed on
            skipped = looped(ids)
        assert edit.runs == 1 and not torch.equal(skipped, plain)
        with editing(looped, "layers.7", TWICE) as edit:
            twice = looped(ids)
        assert edit.runs == 3 and not torch.equal(twice, plain)


# the outputs, loss and gradients of accepted loops, on the CPU in one thread, hashed before a loop could start on a
# sparse layer (hill-climb at 569b76b3a8): they hold bit for bit
ACCEPTED = {"streams": (dict(loops=2, residual_streams=2, loop_from=1, loop_layers=2, loop_streams=True, loop_reads=4,
                             loop_blocks=True, loop_message=4), "2a2d6efa361c1616"),
            "anchor": (dict(loops=2, loop_layers=3, loop_reads=4, loop_blocks=True, loop_normed=True,
                            loop_anchor=True), "e4a81f27b79646e5"),
            "flow": (dict(FLOW, loops=1, loop_from=3, loop_layers=2, loop_message=4), "b0bfe68535943197")}


@pytest.mark.parametrize("name", ACCEPTED)
def test_a_loop_accepted_before_late_loops_computes_bit_for_bit_what_it_did(name):
    rules, expected = ACCEPTED[name]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        found = model(**{"loops": 0, **rules})
        ids = torch.randint(256, (2, 90), generator=torch.Generator().manual_seed(1))
        x, y = ids[:, :-1], ids[:, 1:]
        found.train()
        loss = found(x, targets=(y,))
        loss = loss[0] if isinstance(loss, tuple) else loss
        loss.backward()
        found.eval()
        with torch.no_grad():
            scores = found(x)
    finally:
        torch.set_num_threads(threads)
    digest = hashlib.sha256(scores.numpy().tobytes())
    digest.update(loss.detach().numpy().tobytes())
    for p in found.parameters():
        if p.grad is not None:
            digest.update(p.grad.numpy().tobytes())
    assert digest.hexdigest()[:16] == expected
