"""The next-token method's feedback passes (wpt_model's latent feedback):
each update runs the passes its share says, the model's fusion learns only
in the updates of several passes, evaluations record each pass's loss, and
one pass for every update trains as a model without feedback does."""

import contextlib

import pytest
import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_telemetry import Telemetry
from wpt_training import Data, StepFailed, Strategy, draw_numbers, load_step, train

TINY = dict(vocab_size=300, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
CPU = Strategy(torch.device("cpu"))


class Kept:
    """A run record that keeps its events."""

    def __init__(self):
        self.events = []

    def event(self, name, /, values=None, **attributes):
        self.events.append((name, values or {}))

    def log(self, *args, **kwargs):
        pass

    @contextlib.contextmanager
    def span(self, name, /, **attributes):
        yield None


def run(dataset, settings, **rules):
    """3 updates of 2 windows of 16 tokens, evaluated after the last: (the
    model before, the model after, the record's events)."""
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01, "warmup": 0.34}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32,
                                   "prefix_tokens": 96, "eval_tokens": 96, **settings}}, PARTS)
    [draws] = draw_numbers([step])
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY, **rules))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, draws))
    kept = Kept()
    try:
        train(model, CPU, step, step.start_method(), environment, 1337, draws, log=lambda *_: None, telemetry=kept)
    finally:
        environment.close()
    return before, model.state_dict(), kept.events


def test_the_passes_of_each_update_follow_their_shares_without_a_draw():
    stages = {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32, "prefix_tokens": 96}
    method = load_step({"step": "read-text", "settings": stages}, PARTS).method.module  # next-token
    shares = [0.75, 0.22, 0.03]
    chosen = [method.feedback_passes(shares, update) for update in range(1, 10001)]
    assert [round(chosen.count(k) / len(chosen), 3) for k in (1, 2, 3)] == shares
    assert {method.feedback_passes([1], update) for update in range(1, 100)} == {1}
    assert {method.feedback_passes([0, 1], update) for update in range(1, 100)} == {2}
    with pytest.raises(ValueError, match="summing to 1"):
        method.check({**method.SETTINGS, "feedback_passes": [0.5, 0.4]})


def test_updates_of_several_passes_train_the_fusion_and_evaluations_record_each_pass(dataset, on_the_cpu):
    before, after, events = run(dataset, {"feedback_passes": [0.5, 0.5]}, feedback=True)
    assert not torch.equal(before["feedback.up.weight"], after["feedback.up.weight"])
    [evaluation] = [values for name, values in events if name == "training.evaluation"]
    assert evaluation["val_loss"] == evaluation["val_loss_pass_1"] != evaluation["val_loss_pass_2"]
    steps = [values for name, values in events if name == "training.step"]
    assert len(steps) == 3 and not any("_pass_" in key for values in steps for key in values)


def test_the_log_line_gives_a_dash_for_the_training_losses_of_passes_feedback_does_not_record():
    from wpt_training.runner import _passes_line
    assert _passes_line(None, {1: 5.5, 2: 6.25}) == "pass 1 -/5.5000 | pass 2 -/6.2500 | "


def test_one_pass_for_every_update_trains_as_a_model_without_feedback(dataset, on_the_cpu):
    _, plain, _ = run(dataset, {})
    start, fed, _ = run(dataset, {"feedback_passes": [1]}, feedback=True)
    assert all(torch.equal(value, fed[name]) for name, value in plain.items())
    assert all(torch.equal(start[name], fed[name]) for name in fed if name.startswith("feedback."))  # never read


def test_feedback_passes_need_a_model_with_feedback(dataset):
    with pytest.raises(StepFailed, match="no latent feedback"):
        run(dataset, {"feedback_passes": [0.5, 0.5]})


def test_feedback_passes_train_whole_windows():
    from types import SimpleNamespace

    from wpt_training import parts
    from wpt_training.plugins import PluginError

    stages = {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32, "prefix_tokens": 96,
              "feedback_passes": [0.5, 0.5]}
    method = load_step({"step": "read-text", "settings": stages}, PARTS).start_method()
    with pytest.raises(PluginError, match="train whole"):
        parts.check(WPT(ModelConfig(**TINY, feedback=True)), method, [SimpleNamespace(block_size=16)], 8, CPU)


def test_periodic_feedback_schedule_and_later_loss_validation(dataset, on_the_cpu):
    stages = {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32, "prefix_tokens": 96}
    method = load_step({"step": "read-text", "settings": stages}, PARTS).method.module
    cycle = [2, 2, 2, 2, 2, 2, 2, 3]
    assert [method.feedback_passes(cycle, u, "periodic") for u in range(1, 17)] == cycle * 2
    before, after, events = run(dataset, {"feedback_passes": [2, 3], "feedback_schedule": "periodic"},
                                feedback=True, feedback_mode="asymmetric", feedback_loss="later")
    assert not torch.equal(before["feedback.up.weight"], after["feedback.up.weight"])
    [evaluation] = [values for name, values in events if name == "training.evaluation"]
    # With feedback_loss="later", validation compares the last supervised pass rather than unsupervised pass 1
    assert evaluation["val_loss"] == evaluation["val_loss_pass_3"]
