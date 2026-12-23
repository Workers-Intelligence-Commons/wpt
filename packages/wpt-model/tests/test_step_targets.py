"""Step targets: each exit of the next-token loss (a pass of a loop) is scored against its own target
(forward's pass_targets), and the flow task of scripts/research/storage_flow.py asks pass t for the node
min(t, k) of the chain a k-hop question goes through, the last pass for the answer."""

import importlib.util
from pathlib import Path

import pytest
import torch

from wpt_model import WPT, ModelConfig

SCRIPT = Path(__file__).parents[3] / "scripts" / "research" / "storage_flow.py"
IGNORED = -100
CONFIG = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
              attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
              shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
              residual_groups=10)


def model(loops, **rules):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**{**CONFIG, "loops": loops, **rules})).eval()
    with torch.no_grad():  # the parameters that start at zero (sinks, convolutions, queries) made to count
        for p in found.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    return found


def text(T=90):
    return torch.randint(256, (2, T), generator=torch.Generator().manual_seed(1))


@pytest.fixture(scope="module")
def flow():
    spec = importlib.util.spec_from_file_location("storage_flow", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def batch(flow, rows=6, passes=3):
    task = flow.Pointers(nodes=12, length=8, queries=3, hops=5)
    x, y = task.batch(rows, torch.Generator().manual_seed(0))
    return task, x, y, task.steps(x, passes)


def test_with_every_pass_asked_for_the_answer_step_targets_are_the_loop_losses_with_the_same_weights():
    ids = text()[:, :90]
    x, y = ids[:, :-1], ids[:, 1:]
    y = y.clone()
    y[:, ::3] = IGNORED
    for rules in (dict(loop_losses=[1, 1, 1]), dict(loop_losses=[1, 0, 3])):
        found = model(2, **rules)
        passes = sum(weight > 0 for weight in rules["loop_losses"])
        with torch.no_grad():
            plain = found(x, targets=(y,), by_pass=True)
            stepped = found(x, targets=(y,), by_pass=True, pass_targets=y.expand(passes, -1, -1))
        assert all(torch.equal(a, b) for a, b in zip(plain, stepped))


def test_each_pass_is_scored_against_its_own_target():
    found = model(2, loop_losses=[1, 1, 1])
    ids = text()[:, :60]
    x = ids[:, :58]
    asked = torch.stack([ids[:, 2:], ids[:, 1:-1], ids[:, :-2]])  # three different targets, (3, B, 58)
    with torch.no_grad():
        total, each = found(x, targets=(asked[0],), by_pass=True, pass_targets=asked)
        for i in range(3):
            assert torch.equal(each[i], found(x, targets=(asked[i],), by_pass=True)[1][i])
        weights = found.config.pass_weights
        assert torch.allclose(total, sum(w * one for w, one in zip(weights, each)), rtol=1e-5)
        assert not torch.equal(each, found(x, targets=(asked[0],), by_pass=True)[1])


def test_with_one_pass_step_targets_are_the_ordinary_loss():
    found = model(0)
    ids = text()[:, :60]
    x, y = ids[:, :-1], ids[:, 1:]
    with torch.no_grad():
        assert torch.equal(found(x, targets=(y,)), found(x, targets=(y,), pass_targets=y[None]))


def test_the_gradients_of_a_stepped_loss_reach_the_weights_as_the_loop_losses_do():
    found = model(2, loop_losses=[1, 1, 1]).train()
    ids = text()[:, :60]
    x, y = ids[:, :-1], ids[:, 1:]
    grads = []
    for asked in (None, y.expand(3, -1, -1)):
        found.zero_grad()
        found(x, targets=(y,), pass_targets=asked).backward()
        grads.append([p.grad.clone() for p in found.parameters() if p.grad is not None])
    assert all(torch.equal(a, b) for a, b in zip(*grads))


@pytest.mark.parametrize("asked, problem", [(torch.zeros(2, 2, 59, dtype=torch.long), "one target per exit"),
                                            (torch.zeros(1, 2, 59, dtype=torch.long), "one target per exit")])
def test_pass_targets_must_match_the_exits(asked, problem):
    ids = text()[:, :60]
    x, y = ids[:, :-1], ids[:, 1:]
    with pytest.raises(ValueError, match=problem):
        model(2, loop_losses=[1, 1, 1])(x, targets=(y,), pass_targets=asked)
    with pytest.raises(ValueError, match="need targets"):
        model(2, loop_losses=[1, 1, 1])(x, pass_targets=asked)


def test_pass_t_of_the_flow_task_is_asked_for_node_min_t_k_of_the_chain_and_the_last_pass_for_the_answer(flow):
    task, x, y, steps = batch(flow)
    passes = len(steps)
    chain, _ = task.chains(x)
    asked = x[:, task.answers - 2] - task.HOPS + 1
    assert asked.min() >= 1 and asked.max() > passes  # some questions ask more hops than there are passes
    for t in range(1, passes + 1):
        place = steps[t - 1][:, task.answers - 1]
        for row in range(len(x)):
            for q in range(task.queries):
                k = int(asked[row, q])
                assert place[row, q] == chain[row, q, k if t == passes else min(t, k)]
        assert (steps[t - 1] != IGNORED).sum() == place.numel()  # every other place stays ignored
    assert torch.equal(steps[-1], y)  # the last pass is the ordinary target
    assert not torch.equal(steps[0], y)


def test_with_one_pass_the_flow_task_s_step_targets_are_its_ordinary_targets(flow):
    task, x, y, _ = batch(flow)
    assert torch.equal(task.steps(x, 1)[0], y)


def test_step_targets_need_a_looping_flow_model_of_fixed_passes(flow, capsys):
    base = ["flow", "--width", "16", "--streams", "0", "--seed", "0", "--steps", "1", "--step-targets"]
    for extra in ([], ["--loops", "2", "--loop-draw", "1,1,1"]):
        with pytest.raises(SystemExit):
            flow.main(base + extra)
        assert "--step-targets" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        flow.main(["storage"] + base[1:] + ["--loops", "2"])
    assert "--step-targets" in capsys.readouterr().err
