"""Multi-Gate Residuals (multigate.py): a pass through the streams gives
what the paper's formula gives, it starts as the paper sets it, the model
reads its sublayers' inputs through it when residual_streams is set and
is as before when it is not, a loop's parts hand their streams whole to
each other with loop_streams, and it refuses what it cannot go with."""

import math

import pytest
import torch
import torch.nn.functional as F

from wpt_model import WPT, ModelConfig, NorMuonAdamW
from wpt_model.multigate import Gate, MultiGate, Pool, forget_bias
from wpt_model.residuals import Mix

TINY = dict(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=10)  # 5 layers: the full form of their 10 sublayers


def formula(multigate, first, sublayers):
    """The paper's form, written from its Eqs. 1 to 5 and its Listing 1:
    the streams [first] grow by each output until there are n, then each
    output goes into every stream through the competitive gate. Returns
    every sublayer's input and the output head's."""
    streams, inputs, n, d = [first], [], multigate.streams, first.shape[-1]

    def pooled(query):
        stacked = torch.stack(streams, -2)  # (B, T, k, D), as Listing 1 lays them
        alpha = ((F.rms_norm(stacked, (d,), eps=1e-6) * query).sum(-1) / math.sqrt(d)).softmax(-1)
        return torch.einsum("btn,btnd->btd", alpha, stacked)

    for j, sublayer in enumerate(sublayers):
        inputs.append(first if j == 0 else pooled(multigate.pools[j - 1].query))
        out = sublayer(inputs[-1])
        if j < n - 1:
            streams.append(out)
            continue
        gate = multigate.gates[j - n + 1]
        stacked = torch.stack(streams, -2)
        score = (F.rms_norm(stacked, (d,), eps=1e-6) * gate.weight).sum(-1) / math.sqrt(d)
        beta = (F.pad(score, (1, 0), value=0) + gate.bias).softmax(-1)[..., 1:]
        streams = list((stacked + beta[..., None] * (out[..., None, :] - stacked)).unbind(-2))
    return inputs + [pooled(multigate.pools[-1].query)]


def through_streams(multigate, first, sublayers):
    streams, inputs = multigate.start(first), []
    for j, sublayer in enumerate(sublayers):
        inputs.append(streams.input(j))
        streams.output(j, sublayer(inputs[-1]))
    return inputs + [streams.end()]


@pytest.mark.parametrize("sublayers, n", [(6, 2), (7, 4), (4, 4)])
def test_the_streams_and_their_gradients_are_the_paper_s(sublayers, n):
    # trained queries, gate vectors and biases, and sublayers that read their inputs, so every gradient goes
    # through the pools and gates of later sublayers; (4, 4): one gated sublayer, the last
    torch.manual_seed(0)
    multigate = MultiGate(8, sublayers, n)
    with torch.no_grad():
        for p in multigate.parameters():
            p.normal_()
    first = torch.randn(2, 5, 8, requires_grad=True)
    weights = [torch.randn(8, 8, requires_grad=True) for _ in range(sublayers)]
    layers = [lambda h, w=w: torch.tanh(h @ w) for w in weights]
    parameters = [first, *weights, *multigate.parameters()]
    got, expected = through_streams(multigate, first, layers), formula(multigate, first, layers)
    directions = [torch.randn_like(h) for h in expected]
    got_grads = torch.autograd.grad(sum((h * d).sum() for h, d in zip(got, directions)), parameters)
    expected_grads = torch.autograd.grad(sum((h * d).sum() for h, d in zip(expected, directions)), parameters)
    for a, b in zip(got, expected):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    for a, b in zip(got_grads, expected_grads):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_it_starts_with_plain_averages_and_every_gate_at_eq_14_s_share():
    # queries and gate vectors at zero; at the paper's reference, 12 layers (24 sublayers) and 4 streams, each
    # stream's share is a sigmoid gate's of bias -3, and it shrinks as 1 / sqrt of the gated sublayers
    multigate = MultiGate(8, 24, 4)
    assert all(not p.any() for name, p in multigate.named_parameters() if not name.endswith("bias"))
    bias = multigate.gates[0].bias.detach()
    assert len(multigate.gates) == 21 and not bias[1:].any()
    torch.testing.assert_close(bias.softmax(0)[1:], torch.full((4,), torch.sigmoid(torch.tensor(-3.0)).item()))
    deeper = forget_bias(4 * 21 + 3, 4)  # four times the gated sublayers: each share about half
    share = 1 / (4 + math.exp(deeper))
    assert share == pytest.approx(torch.sigmoid(torch.tensor(-3.0)).item() / 2, rel=0.05)
    # the plain averages: the streams fill with the first three outputs, then each output goes in at that share
    first, outputs = torch.randn(1, 3, 8), [torch.randn(1, 3, 8) for _ in range(4)]
    streams, inputs = multigate.start(first), []
    for j, out in enumerate(outputs):
        inputs.append(streams.input(j))
        streams.output(j, out)
    beta = 1 / (4 + math.exp(bias[0].item()))
    gated = [s + beta * (outputs[3] - s) for s in [first, *outputs[:3]]]
    expected = [first, (first + outputs[0]) / 2, (first + outputs[0] + outputs[1]) / 3,
                (first + sum(outputs[:3])) / 4, sum(gated) / 4]
    for a, b in zip(inputs + [streams.input(4)], expected):
        torch.testing.assert_close(a, b)


def built(**settings):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**TINY, **settings}))


def test_with_residual_streams_the_sublayers_read_the_streams_and_their_gates_learn():
    # the model's sums are Multi-Gate Residuals, none of Attention Residuals; its scores differ from the same
    # model's under Attention Residuals; three updates move every query, gate vector and bias
    model, plain = built(residual_streams=4), built()
    assert isinstance(model.residuals, MultiGate) and not any(isinstance(m, Mix) for m in model.modules())
    assert len(model.residuals.pools) == 10 and len(model.residuals.gates) == 10 - 4 + 1
    ids = torch.randint(50, (2, 17))
    with torch.no_grad():
        assert not torch.allclose(model(ids[:, :-1]), plain(ids[:, :-1]))
    before = {name: p.detach().clone() for name, p in model.residuals.named_parameters()}
    optimizer = NorMuonAdamW(model.optimizer_roles(), lr=1e-2, weight_decay=0.0)
    for _ in range(3):
        scores = model(ids[:, :-1])
        F.cross_entropy(scores.float().reshape(-1, 50), ids[:, 1:].reshape(-1)).backward()
        optimizer.step()
        optimizer.zero_grad()
    for name, p in model.residuals.named_parameters():
        assert not torch.equal(p, before[name]), name


def test_residual_streams_at_zero_is_the_model_as_before():
    model, off = built(), built(residual_streams=0)
    assert "residual_streams" not in off.config.numbers() and off.config.numbers() == model.config.numbers()
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), off.state_dict().values()))
    ids = torch.randint(50, (2, 16))
    with torch.no_grad():
        assert torch.equal(model(ids), off(ids))


@pytest.mark.parametrize("settings", [dict(loops=1, loop_own_mix=True),
                                      dict(loops=1, loop_from=1, loop_layers=2, loop_own_mix=True)])
def test_each_run_of_the_layers_has_streams_of_its_own(settings):
    # a loop of every layer, each later pass with its own; a prelude, a loop and a coda, each its own streams
    model = built(residual_streams=2, **settings)
    found = [m for m in model.modules() if isinstance(m, MultiGate)]
    assert len(found) == (2 if "loop_from" not in settings else 4)
    ids = torch.randint(50, (2, 16))
    model(ids).float().sum().backward()
    assert all(p.grad is not None for m in found for p in m.parameters())


def test_complete_gives_the_queries_and_gate_vectors_their_rate():
    # twice the base width: the score is divided by sqrt(d) already, so the rate is m^-1/2; the biases are vectors
    model = built(residual_streams=4, parametrization="complete", base_width=8)
    scales, m = model.optimizer_scales(), 2.0
    for module in model.residuals.modules():
        if isinstance(module, Pool):
            assert scales[id(module.query)] == pytest.approx((m ** -0.5, 1.0, 1 / m))
        elif isinstance(module, Gate):
            assert scales[id(module.weight)] == pytest.approx((m ** -0.5, 1.0, 1 / m))
            assert scales[id(module.bias)] == pytest.approx((1.0, 1.0, 1 / m))


@pytest.mark.parametrize("settings, message", [
    (dict(residual_streams=1), "residual_streams is 0, none, or at least 2"),
    (dict(residual_streams=4, residual_groups=3), "residual_groups 10, the full form"),
    (dict(residual_streams=4, parametrization="complete", depth_scale="branch"), "depth_scale none"),
    (dict(residual_streams=4, residual_groups=14, window_layers=2, grow_from={"window_layers": 1, "sparse_layers": 1}),
     "leave residual_streams out"),
    (dict(residual_streams=11), "11 streams over 10 sublayers"),
    (dict(residual_streams=3, loops=1, loop_from=1, loop_layers=2), "3 streams over 2 sublayers")])
def test_what_it_cannot_go_with_is_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        ModelConfig(**{**TINY, **settings})


HANDED = dict(residual_streams=2, loops=2, loop_from=1, loop_layers=2, loop_streams=True)  # 1 layer, 2 looped, 2 after


@pytest.mark.parametrize("settings", [{}, dict(loop_decay=0.5, decay_last_pass=True, loop_losses=(1, 1, 2)),
                                      dict(loop_message=4, loop_reads=4, loop_blocks=True, loop_normed=True),
                                      dict(loop_message=4, loop_anchor=True), dict(loop_message=4, loop_own_mix=True)])
def test_with_loop_streams_a_looped_model_learns_through_every_parameter(settings):
    # the loop's rules on the pass's streams: the decay and its exits, the message and the reads of block sums, the
    # anchor, each later pass its own; every parameter the model without loop_streams trains gets a gradient
    model = built(**HANDED, **settings)
    assert len(model.prelude_residuals.pools) == 2 - 1 and len(model.prelude_residuals.gates) == 2 - 2 + 1
    assert len(model.residuals.pools) == 4 and len(model.residuals.gates) == 4  # a pool and a gate per sublayer
    assert len(model.coda_residuals.pools) == 4 + 1 and len(model.coda_residuals.gates) == 4
    bias = model.coda_residuals.gates[0].bias[0].item()
    assert bias == pytest.approx(forget_bias(4, 2, given=True)) and bias != pytest.approx(forget_bias(4, 2))
    ids = torch.randint(50, (2, 17))
    model(ids[:, :-1], targets=(ids[:, 1:],)).backward()
    untouched = {name for name, p in model.named_parameters() if p.grad is None}
    plain = built(**{**HANDED, "loop_streams": False}, **settings)
    plain(ids[:, :-1], targets=(ids[:, 1:],)).backward()
    assert untouched == {name for name, p in plain.named_parameters() if p.grad is None}
    assert not any(name.split(".")[0].endswith("residuals") for name in untouched)


def test_with_loop_streams_each_part_starts_from_the_streams_the_part_before_ended_with():
    # every call of a part of the layers recorded: the prelude ends with 2 streams, each pass starts from those the
    # part before ended with, and the coda from the last pass's, not from one pool of them
    model, calls = built(**HANDED), []
    run = model._pass

    def recorded(first, *args, **kwargs):
        out = run(first, *args, **kwargs)
        calls.append((first, out[0], "coda" if kwargs.get("coda") else "prelude" if kwargs.get("prelude") else "loop"))
        return out

    model._pass = recorded
    with torch.no_grad():
        model(torch.randint(50, (2, 16)))
    assert [part for _, _, part in calls] == ["prelude", "loop", "loop", "loop", "coda"]
    for (_, ended, _), (started, _, _) in zip(calls, calls[1:]):
        assert ended.shape == (2, 2, 16, 16) and started is ended
    assert calls[-1][1].shape == (2, 16, 16)  # the coda's pool, which the output head reads


def test_a_run_given_streams_refuses_one_hidden_state():
    with pytest.raises(ValueError, match="starts from"):
        MultiGate(8, 4, 2, given=True).start(torch.randn(1, 3, 8))


@pytest.mark.parametrize("settings, message", [
    (dict(HANDED, residual_streams=0), "residual_streams is 0: there are none"),
    (dict(HANDED, loops=0), "loop_streams shapes the passes of a loop"),
    (dict(HANDED, loop_from=0), "set loop_from"),
    (dict(HANDED, loop_kv=True), "loop_streams hands each pass's streams to the next, and loop_kv"),
    (dict(HANDED, branches=2, branch_layers=1), "loop_streams hands the streams along the loop's parts, and branches"),
    (dict(HANDED, loop_reads=4), "set loop_blocks")])
def test_what_loop_streams_cannot_go_with_is_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        ModelConfig(**{**TINY, **settings})
