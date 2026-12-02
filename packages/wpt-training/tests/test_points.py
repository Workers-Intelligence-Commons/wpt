"""The FLOPs a step's updates spend, as its method counts them, and the
points of its curve: the weights every N updates and after its last, each
with the FLOPs spent up to it."""

from types import SimpleNamespace

import pytest
import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_orders.counts import scored_pass_compute
from wpt_telemetry import Telemetry
from wpt_training import (Data, FolderCheckpoint, Interrupted, Limit, Options, Strategy, in_process, load_step,
                          train)

TINY = dict(vocab_size=50, block_size=32, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
CPU = Strategy(torch.device("cpu"))
LENGTHS = (12, 16, 20, 14, 22, 18)
# 6 conversations, 2 per update, 3 epochs: 9 updates; anchored, 2 rounds of 3 updates after a plain part of 3
PLAIN = {"step": "answer-as-assistant", "settings": {"epochs": 3, "batch": 2}}
ANCHORED = {"step": "answer-as-assistant", "method": "assistant-tokens-anchored",
            "settings": {"rounds": 2, "epochs": 3, "batch": 2}}


def examples():
    """6 conversations of LENGTHS tokens, the assistant's tokens the second half of each."""
    generator = torch.Generator().manual_seed(7)
    found = []
    for length in LENGTHS:
        ids = torch.randint(50, (length,), generator=generator).tolist()
        found.append((ids, [index >= length // 2 for index in range(length)], ids))
    return {"examples": found, "learned": {"conversation": len(found)}}


def run(entry, every=1, folder=None, limit=None, resume=False):
    """(the model, what the step reached, {update: (FLOPs, weights)} of its points)."""
    step = load_step(entry, PARTS)
    data = Data(step.name, None, {}, None, CPU, Telemetry.off(), lambda *_: None, 1337, 1,
                call=in_process(SimpleNamespace(examples=examples)))
    method, environment = step.start_method(), step.start_environment(data)
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY))
    points = {}
    trained = train(model, CPU, step, method, environment, 1337, 1, Options(points_every=every),
                    checkpoint=FolderCheckpoint(folder) if folder else None, resume=resume, identity=1,
                    log=lambda *_: None, save_last=folder is not None, limit=limit,
                    points=lambda update, flops, weights: points.update(
                        {update: (flops, {name: value.clone() for name, value in weights.items()})}))
    return model, trained, points


def test_points_come_every_n_updates_and_after_the_last_with_the_flops_spent_up_to_them(on_the_cpu):
    model, trained, points = run(PLAIN, every=4)
    assert sorted(points) == [4, 8, 9]
    flops = [points[update][0] for update in (4, 8, 9)]
    assert 0 < flops[0] < flops[1] < flops[2] == trained.flops
    last = points[9][1]
    assert all(torch.equal(last[name], value) for name, value in model.state_dict().items())


def test_an_update_spends_its_passes_padded_to_the_longest_with_the_head_at_the_assistant_s_tokens(on_the_cpu):
    _, trained, points = run(PLAIN)
    step = load_step(PLAIN, PARTS)
    data = Data(step.name, None, {}, None, CPU, Telemetry.off(), lambda *_: None, 1337, 1,
                call=in_process(SimpleNamespace(examples=examples)))
    environment, numbers = step.start_environment(data), ModelConfig(**TINY).numbers()
    for update in range(1, 10):
        # the update's passes as the environment gives them: rows padded to the longest, -100 where nothing is learned
        expected = sum(scored_pass_compute(numbers, 50, *inputs.shape, int((targets != -100).sum()))
                       for inputs, targets, _ in environment.batch(update, None, CPU))
        assert points[update][0] - points.get(update - 1, (0,))[0] == expected
    assert trained.flops == points[9][0]


def test_anchored_learning_spends_its_rounds_updates_and_both_frozen_models_forward_passes(on_the_cpu):
    _, _, plain = run(PLAIN)
    _, anchored, points = run(ANCHORED)
    spent = {update: points[update][0] - points.get(update - 1, (0,))[0] for update in points}
    own = {update: plain[update][0] - plain.get(update - 1, (0,))[0] for update in plain}
    # the plain part is answer-as-assistant's; each round's update adds two forward passes, a third of training each
    assert all(spent[update] == own[update] for update in (1, 2, 3))
    assert all(3 * spent[update] == 5 * own[update] for update in range(4, 10))
    assert anchored.flops == points[9][0]


def test_a_resumed_step_counts_the_flops_spent_before_it_stopped(tmp_path, on_the_cpu):
    _, whole, _ = run(PLAIN, every=0)
    with pytest.raises(Interrupted):
        run(PLAIN, every=0, folder=tmp_path, limit=Limit(updates=4))
    _, resumed, _ = run(PLAIN, every=0, folder=tmp_path, resume=True)
    assert resumed.flops == whole.flops > 0
