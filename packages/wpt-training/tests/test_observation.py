"""Observation while training (Options.observe_every): every N updates the
model is observed on fixed windows of the stage's length, and every update
records each part's gradient and update norms; it changes nothing of what
the step learns."""

import json

import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_model.model import part_of
from wpt_observe import SETS
from wpt_telemetry import Telemetry
from wpt_training import Data, Options, Strategy, load_step, runner, train

TINY = dict(vocab_size=300, block_size=32, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
CPU = Strategy(torch.device("cpu"))


def run(dataset, every, log=lambda *_: None):
    """8 updates over two stages of windows of 16 and 32 tokens: (the weights after each update, the record's
    training.step, training.observation and training.observation_skipped events)."""
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}, {"block_size": 32, "share": 1}],
                                   "tokens_per_update": 32, "prefix_tokens": 256, "eval_tokens": 128,
                                   "eval_batches": 2}}, PARTS)
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, 1))
    method = step.start_method()
    weights, events = [], []
    after = method.after_update
    method.after_update = lambda update: (after(update), weights.append(
        {name: value.clone() for name, value in model.named_parameters()}))
    telemetry = Telemetry.off()
    telemetry.event = lambda name, values=None, **attributes: events.append((name, values or {}, attributes))
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY))
    try:
        train(model, CPU, step, method, environment, 1337, 1, Options(observe_every=every), identity=1,
              log=log, telemetry=telemetry)
    finally:
        environment.close()
    kept = ("training.step", "training.observation", "training.observation_skipped")
    return weights, [event for event in events if event[0] in kept]


def test_observing_trains_the_same_bits_and_records_the_observations_and_the_parts_norms(dataset, on_the_cpu):
    plain, plain_events = run(dataset, 0)
    watched, events = run(dataset, 3)
    assert len(plain) == len(watched) == 8
    for one, other in zip(plain, watched):
        assert all(torch.equal(one[name], other[name]) for name in one)
    assert [e for e in plain_events if e[0] == "training.observation"] == []
    assert not any(name.startswith("gradient_norm_") for _, values, _ in plain_events for name in values)
    observations = [attributes for name, _, attributes in events if name == "training.observation"]
    assert [(one["step"], one["block_size"]) for one in observations] == [(3, 16), (6, 32)]
    assert [one["windows"] for one in observations] == [2, 1]  # a validation pass: 32 tokens of windows
    assert all(set(one["sets"]) == set(SETS) for one in observations)
    json.dumps(observations, allow_nan=False)
    assert observations[1]["sets"]["attention"]["layers.4.attention"]["queries"] == 32
    # each update's norms; an update's update norm is how far its step moved the part's weights
    steps = [values for name, values, _ in events if name == "training.step"]
    assert len(steps) == 8
    for update in range(1, 8):
        values = steps[update]
        assert values["gradient_norm_attention"] > 0
        moved = sum(float((watched[update][name] - watched[update - 1][name]).double().square().sum())
                    for name in watched[update] if part_of(name) == "attention")
        assert abs(values["update_norm_attention"] - moved ** 0.5) <= 1e-5 * moved ** 0.5


def test_an_observation_reads_no_more_tokens_than_its_budget_and_at_least_one_window(dataset, monkeypatch):
    monkeypatch.setattr(runner, "OBSERVED_TOKENS", 24)  # one window of 16 tokens, and still one of 32
    read = []

    def observe(model, windows):
        read.append(tuple(windows.shape))
        return {}

    monkeypatch.setattr(runner, "observe", observe)
    run(dataset, 3)
    assert read == [(1, 16), (1, 32)]


def test_an_observation_that_fails_is_recorded_as_skipped_and_the_training_goes_on(dataset, on_the_cpu, monkeypatch):
    plain, _ = run(dataset, 0)

    def observe(model, windows):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 512.00 MiB\nof which more")

    monkeypatch.setattr(runner, "observe", observe)
    said = []
    weights, events = run(dataset, 3, log=lambda text, *_: said.append(text))
    assert len(weights) == 8 and all(torch.equal(plain[-1][name], weights[-1][name]) for name in plain[-1])
    skipped = [attributes for name, _, attributes in events if name == "training.observation_skipped"]
    assert [(one["step"], one["block_size"], one["windows"]) for one in skipped] == [(3, 16, 2), (6, 32, 1)]
    assert skipped[0]["why"] == "OutOfMemoryError: CUDA out of memory. Tried to allocate 512.00 MiB"
    assert [line for line in said if "was skipped, and the training goes on: OutOfMemoryError" in line]
