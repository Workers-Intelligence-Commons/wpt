"""The method assistant-tokens-anchored of the answer-as-assistant step: a plain part, then rounds that
start again from the step's first weights and distill toward a mix of the
plain part's result and the model as each round finds it."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_telemetry import Telemetry
from wpt_training import (Data, FolderCheckpoint, Interrupted, Limit, PluginError, Strategy, in_process, load_step,
                          train)

TINY = dict(vocab_size=300, block_size=32, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
CPU = Strategy(torch.device("cpu"))
# 2 rounds and 1 epoch per part; 6 conversations, 2 per update: 3 updates per part, 9 in all
SMALL = {"rounds": 2, "epochs": 3, "batch": 2}
ANCHORED = {"step": "answer-as-assistant", "method": "assistant-tokens-anchored"}


def quiet(final):
    return contextlib.nullcontext()


def examples():
    """6 conversations of 12 to 22 tokens, the assistant's tokens marked in the second half of each, the
    same at the default levels."""
    generator = torch.Generator().manual_seed(7)
    found = []
    for length in (12, 16, 20, 14, 22, 18):
        ids = torch.randint(50, (length,), generator=generator).tolist()
        found.append((ids, [index >= length // 2 for index in range(length)], ids))
    return {"examples": found, "learned": {"conversation": len(found)}}


def started(entry):
    """(step, method, environment) of a step entry, its conversations given as the wpt manager's part gives them."""
    step = load_step(entry, PARTS)
    manager = SimpleNamespace(examples=examples)
    data = Data(step.name, None, {}, None, CPU, Telemetry.off(), lambda *_: None, 1337, 1, call=in_process(manager))
    return step, step.start_method(), step.start_environment(data)


def run(entry, folder=None, limit=None, resume=False, after=None):
    """The step trained on a tiny model from the same first weights; the model. after(update, model, method):
    called after each update."""
    step, method, environment = started(entry)
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY))
    if after is not None:
        own = method.after_update
        method.after_update = lambda update: (own(update), after(update, model, method))
    train(model, CPU, step, method, environment, 1337, 1, checkpoint=FolderCheckpoint(folder) if folder else None,
          resume=resume, identity=1, log=lambda *_: None, save_last=folder is not None, limit=limit)
    return model


def same(one: dict, other: dict) -> bool:
    return one.keys() == other.keys() and all(torch.equal(one[name], other[name]) for name in one)


def copied(model) -> dict:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def test_the_step_loads_with_its_method_the_conversations_and_answer_as_assistant_s_optimizer():
    step = load_step({**ANCHORED, "settings": {"epochs": 30}}, PARTS)
    plain = load_step({"step": "answer-as-assistant"}, PARTS)
    assert (step.method.name, step.environment.name, step.optimizer.name) == (
        "assistant-tokens-anchored", "conversations", "by-part")
    assert step.kinds == ("conversation",) and step.locked == ("balancing",)
    assert step.optimizer_settings == plain.optimizer_settings
    assert step.method_settings == {"rounds": 5, "alpha": 0.5, "space": "logits"}
    assert step.environment_settings == {"tag": "answer-as-assistant", "epochs": 30, "batch": 8,
                                        "default_levels": 0.5}
    # the conversations' 3 epochs by default do not fall into the default 5 rounds' 6 parts
    with pytest.raises(PluginError, match=r"epochs 3: a multiple of rounds \+ 1 \(6\)"):
        load_step(ANCHORED, PARTS)


@pytest.mark.parametrize("settings, why", [
    ({"rounds": 0}, "rounds: at least 1"),
    ({"alpha": 0}, "alpha: between 0 and 1"),
    ({"alpha": 1}, "alpha: between 0 and 1"),
    ({"space": "weights"}, "space 'weights': one of logits, probabilities"),
    ({"epochs": 31}, r"epochs 31: a multiple of rounds \+ 1 \(6\)"),
    ({"rounds": 2, "epochs": 4}, r"epochs 4: a multiple of rounds \+ 1 \(3\)"),
])
def test_settings_that_cannot_be_are_refused_before_any_step_runs(settings, why):
    with pytest.raises(PluginError, match=why):
        load_step({**ANCHORED, "settings": {"epochs": 30, **settings}}, PARTS)


def test_the_anchor_is_the_normalized_geometric_mean_in_logits_and_the_mixture_in_probabilities():
    from wpt_training.plugins import _load
    anchor = _load("methods", "assistant-tokens-anchored").module.anchor_log_probabilities
    generator = torch.Generator().manual_seed(0)
    current, reference = torch.randn(4, 9, generator=generator), torch.randn(4, 9, generator=generator)
    p, q = current.softmax(-1), reference.softmax(-1)
    geometric = p ** 0.7 * q ** 0.3
    torch.testing.assert_close(anchor(current, reference, 0.3, "logits").exp(),
                               geometric / geometric.sum(-1, keepdim=True))
    torch.testing.assert_close(anchor(current, reference, 0.3, "probabilities").exp(), 0.7 * p + 0.3 * q)


@pytest.mark.parametrize("space", ["logits", "probabilities"])
def test_a_round_s_loss_is_kl_from_the_anchor_to_the_model_at_the_assistant_s_tokens_alone(monkeypatch, space):
    from wpt_training import learned
    monkeypatch.setattr(learned, "SCORES", 3 * TINY["vocab_size"])  # the 4 tokens learned in chunks of 3
    step, method, environment = started({**ANCHORED,
                                         "settings": {**SMALL, "space": space, "alpha": 0.25}})
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY))
    method.begin(model, environment, SimpleNamespace(steps=9, log=lambda *_: None), 0, CPU)
    with torch.no_grad():  # the round's frozen model and the reference differ from the model trained
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    method._next_round()  # the reference is that model; the model goes back to its first weights
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    inputs = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
    targets = torch.tensor([[-100, 3, 4, 5], [-100, -100, 8, -100]])
    learned = 4
    model.train()
    share = method.learn(model, model, (inputs, targets, learned), 1, CPU, 0, quiet)
    found = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    assert not any(p.grad is not None for p in (*method.reference.parameters(), *method.anchor.parameters()))

    with torch.no_grad():
        current, reference = method.anchor(inputs), method.reference(inputs)
        assert not torch.equal(current, reference)
    model.zero_grad()
    log_p = model(inputs).float().log_softmax(-1)
    expected = 0.0
    for row, column in [(0, 1), (0, 2), (0, 3), (1, 2)]:
        p, q = current[row, column].softmax(-1), reference[row, column].softmax(-1)
        if space == "logits":
            anchor = p ** 0.75 * q ** 0.25
            anchor = anchor / anchor.sum()
        else:
            anchor = 0.75 * p + 0.25 * q
        expected = expected + (anchor * (anchor.log() - log_p[row, column])).sum()
    assert share.item() == pytest.approx(expected.item() / learned, rel=1e-4)
    (expected / learned).backward()
    for name, gradient in found.items():
        torch.testing.assert_close(gradient, model.get_parameter(name).grad, rtol=1e-4, atol=1e-6)


def test_the_plain_part_is_answer_as_assistant_then_round_1_starts_from_the_step_s_first_weights(on_the_cpu):
    # the plain part reads the conversations in the order the plain step of the same epochs reads them
    plain = run({"step": "answer-as-assistant", "settings": {"epochs": 1, "batch": 2}})
    torch.manual_seed(1337)
    first = copied(WPT(ModelConfig(**TINY)))
    seen = {}

    def after(update, model, method):
        seen[update] = (copied(model), method.part, None if method.reference is None else copied(method.reference),
                        None if method.anchor is None else copied(method.anchor))

    anchored = run({**ANCHORED, "settings": SMALL}, after=after)
    model, part, reference, anchor = seen[3]  # the plain part's last update
    assert part == 1 and same(reference, plain.state_dict())
    assert same(model, first) and same(anchor, first)
    assert seen[2][1] == 0 and seen[2][2] is None
    # round 2's frozen model is the model as round 1 left it; the reference stays
    model, part, reference_2, anchor = seen[6]
    assert part == 2 and same(anchor, model) and same(reference_2, reference)
    assert not same(model, first)
    # the last update starts no round
    assert seen[9][1] == 2 and same(seen[9][0], anchored.state_dict())


@pytest.mark.parametrize("stop", [2, 3, 4, 7])
def test_a_step_stopped_in_any_part_resumes_to_the_same_weights(tmp_path, on_the_cpu, stop):
    entry = {**ANCHORED, "settings": SMALL}
    whole = run(entry)
    with pytest.raises(Interrupted):
        run(entry, tmp_path, limit=Limit(updates=stop))
    resumed = run(entry, tmp_path, resume=True)
    assert same(resumed.state_dict(), whole.state_dict())


def test_a_custom_step_whose_epochs_do_not_fall_into_equal_parts_is_refused_before_it_runs(tmp_path):
    custom = tmp_path / "anchored-uneven.py"
    custom.write_text('METHOD = "assistant-tokens-anchored"\nENVIRONMENT = "conversations"\n'
                      'KINDS = ("conversation",)\nOPTIMIZER = {"name": "by-part"}\nLOCKED = ("balancing",)\n'
                      'SETTINGS = {"rounds": 2, "epochs": 2, "batch": 4}\n', encoding="utf-8", newline="\n")
    with pytest.raises(PluginError, match=r"epochs 2: a multiple of rounds \+ 1 \(3\)"):
        load_step({"step": str(custom)}, PARTS)


def test_updates_that_do_not_fall_into_equal_parts_are_refused_when_the_step_starts():
    step, method, environment = started({**ANCHORED, "settings": SMALL})
    with pytest.raises(ValueError, match="4 updates do not fall into 3 parts of equal length"):
        method.begin(WPT(ModelConfig(**TINY)), environment, SimpleNamespace(steps=4, log=lambda *_: None), 0, CPU)
