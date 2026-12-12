"""Training through a store of counted N-grams (wpt_training.through_store):
the mixed loss, the leave-one-out lookups, the weights' posterior and an
update of a step trained so."""

import contextlib

import numpy as np
import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_telemetry import Telemetry
from wpt_training import Data, Strategy, draw_numbers, load_step, train
from wpt_training.through_store import ThroughStore

TINY = dict(vocab_size=300, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
CPU = Strategy(torch.device("cpu"))


def test_a_weight_of_zero_everywhere_gives_the_plain_next_token_loss():
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY)).eval()
    x, y = torch.randint(300, (2, 16)), torch.randint(300, (2, 16))
    plain = model(x, targets=(y,))
    zero = torch.zeros(2, 16)
    mixed = model(x, targets=(y,), mix=(zero, torch.rand(2, 16)))
    assert torch.allclose(mixed, plain, rtol=1e-5)
    # and a weight above zero mixes: a share of 1 for every target lowers the loss
    assert model(x, targets=(y,), mix=(torch.full((2, 16), 0.5), torch.ones(2, 16))) < plain


def test_a_place_reads_the_store_without_itself():
    # the stream 1 2 1 2 1 3 1 2: after "1" come 2 (3 times) and 3 (once, pruned at min_count 2)
    store = ThroughStore(np.array([1, 2, 1, 2, 1, 3, 1, 2]), orders=1, min_count=2)
    x, y = torch.tensor([[1, 1, 2]]), torch.tensor([[2, 3, 1]])
    cell, share = store.lookup(x, y)
    # "1 -> 2": the context's total 3 and the pair's count 3, each less this place: 2 / 2
    assert share[0, 0].item() == 1.0
    # "1 -> 3", pruned: the total stays 3 (the pair was never in it), and the target gets 0
    assert share[0, 1].item() == 0.0 and cell[0, 1] == cell[0, 0]  # totals 3 and 2 share a bucket (2 to 3)
    # "2 -> 1": seen twice, so the total 2 less this place, 1 / 1, in the bucket of a total of 1
    assert share[0, 2].item() == 1.0 and cell[0, 2] == cell[0, 0] - 1


def test_the_posterior_read_from_the_gradient_is_the_store_s_share_of_the_target():
    torch.manual_seed(0)
    p, q = torch.rand(6, dtype=torch.float64), torch.rand(6, dtype=torch.float64)
    weight = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
    w = weight.expand(6)
    loss = -torch.logaddexp(torch.log1p(-w) + p.log(), torch.log(w) + q.log()).sum()
    loss.backward()
    store = ThroughStore(np.array([1, 2, 1, 2]), orders=1, min_count=1)
    store.weights = torch.full_like(store.weights, 0.3)
    store.sums.zero_()
    cell = torch.full((6,), 7)
    table = torch.zeros(store.cells, dtype=torch.float64)
    table.grad = torch.zeros_like(table)
    table.grad[7] = weight.grad[0]
    store.seen(cell, table, 1.0)
    expected = (0.3 * q / (0.7 * p + 0.3 * q)).sum()
    assert torch.isclose(store.sums[0, 7], expected) and store.sums[1, 7] == 6


class Kept:
    def __init__(self):
        self.events = []

    def event(self, name, /, values=None, **attributes):
        self.events.append((name, values or {}))

    def log(self, *args, **kwargs):
        pass

    @contextlib.contextmanager
    def span(self, name, /, **attributes):
        yield None


def test_a_step_trains_through_the_store_and_moves_its_weights(dataset):
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01, "warmup": 0.34}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32,
                                   "prefix_tokens": 192, "eval_tokens": 96, "through_store": 2}}, PARTS)
    [draws] = draw_numbers([step])
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY))
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, draws))
    method, kept = step.start_method(), Kept()
    try:
        train(model, CPU, step, method, environment, 1337, draws, log=lambda _: None, telemetry=kept)
    finally:
        environment.close()
    losses = [values["train_loss"] for name, values in kept.events if name == "training.step"]
    assert len(losses) == 6 and all(np.isfinite(losses))
    weights = method.store.weights
    assert weights[:5].eq(0).all()  # no context: no weight
    assert (weights[5:] != 0.3).any() and weights.le(0.95).all()  # the posteriors moved them, under the ceiling


def test_a_window_in_segments_trains_through_the_store_as_the_whole_window():
    # each part reads the weights and shares of its own places, cut from its window's
    step = load_step({"step": "read-text", "settings": {"stages": [{"block_size": 256, "share": 1}],
                                                        "tokens_per_update": 512, "prefix_tokens": 512,
                                                        "through_store": 2}}, PARTS)
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(20, (2, 257), generator=generator)
    x, y = tokens[:, :-1], tokens[:, 1:]
    found = []
    for segment in (0, 128):
        torch.manual_seed(0)
        model = WPT(ModelConfig(**{**TINY, "block_size": 256})).train()
        method = step.start_method()
        method.store = ThroughStore(tokens.reshape(-1).numpy(), 2, 1)
        loss = method.learn(model, model, (x, y), 1, CPU, segment, lambda last: contextlib.nullcontext())
        found.append((float(loss), model.head.weight.grad.clone(), method.store.sums.clone()))
    (whole, grad, sums), (cut, cut_grad, cut_sums) = found
    assert abs(whole - cut) < 1e-5 * abs(whole)
    assert torch.allclose(grad, cut_grad, rtol=1e-3, atol=1e-6 * grad.abs().max().item())
    assert torch.allclose(sums, cut_sums, rtol=1e-4) and sums[1].sum() > 0
