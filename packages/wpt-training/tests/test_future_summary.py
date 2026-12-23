"""Training a model with Future Summary Prediction's head
(wpt_training.future_summary): the loss it adds, what its head learns, the
weights of future_summary_idf, and the windows in parts it refuses."""

import contextlib

import numpy as np
import pytest
import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_model.bag import bags
from wpt_model.ttt import END_OF_DOCUMENT as END
from wpt_telemetry import Telemetry
from wpt_training import Data, Strategy, draw_numbers, load_step, train
from wpt_training.future_summary import idf
from wpt_training.plugins import PluginError, TextMethod

TINY = dict(vocab_size=300, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
CPU = Strategy(torch.device("cpu"))
TAU = 5


def test_the_loss_adds_the_summary_s_mean_over_the_places_that_have_a_bag_at_its_weight():
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY, future_summary=TAU, future_summary_weight=0.5))
    ids = torch.randint(300, (2, 17))
    x, y = ids[:, :16], ids[:, 1:]
    with torch.no_grad():
        next_sum, ahead_sum, summary = model(x, next_tokens=y, targets=(y, y[:, 1:], bags(y[:, 1:], TAU - 1, 16)))
        loss = TextMethod().loss(model, x, y)
    expected = next_sum / 32 + 0.3 * ahead_sum / 30 + 0.5 * summary / (2 * (16 - TAU + 1))
    assert torch.allclose(loss, expected, rtol=1e-6)


def test_the_head_learns_which_tokens_come_later():
    # a few updates on the training loss of the same windows teach the summary head their bags: its loss falls,
    # which the loss of a model without the head never asks
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY, future_summary=TAU))
    ids = torch.randint(300, (4, 17))
    x, y = ids[:, :16], ids[:, 1:]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def summary():
        with torch.no_grad():
            return model(x, next_tokens=y, targets=(y, y[:, 1:], bags(y[:, 1:], TAU - 1, 16)))[2].item()

    first = summary()
    for _ in range(10):
        TextMethod().loss(model, x, y).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert summary() < 0.75 * first


def test_the_weights_are_each_token_s_inverse_document_frequency_over_its_mean():
    # three documents: 5 is in all three, 6 in one, and 7 in none
    tokens = np.array([5, 6, 5, END, 5, END, 5], dtype=np.uint32)
    weights, documents = idf(tokens, 300)
    raw = np.log(4 / (1 + np.array([3, 1, 0]))) + 1
    ends = np.log(4 / 3) + 1  # END, in the two documents it ends
    others = np.log(4) + 1
    mean = (raw.sum() + ends + 296 * others) / 300
    assert documents == 3 and np.allclose(weights[[5, 6, 7, END]], np.append(raw, ends) / mean)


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


def test_a_step_trains_the_head_and_sets_the_weights_once(dataset):
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01, "warmup": 0.34}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32,
                                   "prefix_tokens": 192, "eval_tokens": 96}}, PARTS)
    [draws] = draw_numbers([step])
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY, future_summary=TAU, future_summary_idf=True))
    start = model.future.bias.detach().clone()
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, draws))
    kept, lines = Kept(), []
    try:
        train(model, CPU, step, step.start_method(), environment, 1337, draws, log=lines.append, telemetry=kept)
    finally:
        environment.close()
    losses = [values["train_loss"] for name, values in kept.events if name == "training.step"]
    assert len(losses) == 6 and all(np.isfinite(losses))
    assert bool(model.summary_weighed) and not torch.equal(model.summary_weights, torch.ones(300))
    assert any("future_summary_idf" in line for line in lines)
    assert not torch.equal(model.future.bias, start)


def test_a_window_in_parts_is_refused():
    step = load_step({"step": "read-text", "settings": {"stages": [{"block_size": 32, "share": 1}],
                                                        "tokens_per_update": 64, "prefix_tokens": 64}}, PARTS)
    from wpt_training import parts
    model = WPT(ModelConfig(**{**TINY, "block_size": 32}, future_summary=TAU))
    stages = [type("Stage", (), {"block_size": 32})()]
    with pytest.raises(PluginError, match="future_summary reads the tau tokens"):
        parts.check(model, step.start_method(), stages, 16, CPU)
    parts.check(model, step.start_method(), stages, 0, CPU)  # whole windows
