"""Denoising windows (text-windows' denoising, arXiv 2612.16107): the
layout of a denoised window, its draw, the sentinels' rows of the model
(ModelConfig.sentinels) and a step that trains on them."""

import importlib

import numpy as np
import pytest
import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_orders import counts
from wpt_telemetry import Telemetry
from wpt_training import Data, Strategy, draw_numbers, load_step, train
from wpt_training.plugins import PluginError, Run

TINY = dict(vocab_size=300, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
CPU = Strategy(torch.device("cpu"))
WINDOWS = importlib.import_module("wpt_training.environments.text-windows")


def _undone(row, vocab):
    """The text a denoised window was made from: each sentinel in its
    body replaced by the span that follows it at the end."""
    sentinels = np.flatnonzero(row >= vocab)
    half = len(sentinels) // 2
    body, tail = row[:sentinels[half]], row[sentinels[half]:]
    spans = []
    for token in tail:
        if token >= vocab:
            spans.append([])
        else:
            spans[-1].append(int(token))
    text, k = [], 0
    for token in body:
        if token >= vocab:
            text += spans[k]
            k += 1
        else:
            text.append(int(token))
    return text, half


@pytest.mark.parametrize("span, rate", [(3, 0.15), (12, 0.5), (32, 0.15), (32, 0.5)])
def test_a_denoised_window_keeps_its_length_and_holds_its_first_tokens_with_their_spans_moved(span, rate):
    for n in (3, 17, 129, 1025):
        row = np.arange(n, dtype=np.int64)
        WINDOWS._denoise(row, np.random.default_rng(n), [[span, rate]], 5000, 64)
        read, masked, count = WINDOWS._layout(n, span, rate)
        text, spans = _undone(row, 5000)
        assert len(row) == n and read + 2 * count == n and spans == count
        assert text == list(range(read))  # the first L tokens, every one back in its place
        assert (row >= 5000).sum() == 2 * count
        if n == 1025:  # the rate of the tokens read is masked
            assert abs(masked / read - rate) < 0.01


def test_spans_beyond_the_sentinels_read_them_again_in_turn():
    row = np.arange(1025, dtype=np.int64)
    WINDOWS._denoise(row, np.random.default_rng(0), [[3, 0.15]], 5000, 4)
    sentinels = row[row >= 5000] - 5000
    count = len(sentinels) // 2
    assert sentinels[:count].tolist() == [k % 4 for k in range(count)] == sentinels[count:].tolist()


def test_the_denoised_windows_are_drawn_by_their_key_and_seed_alone():
    rows = np.arange(2000 * 33).reshape(2000, 33) % 200
    keys = list(range(0, 2000 * 32, 32))
    once = WINDOWS._denoised(rows.copy(), keys, 0.5, [[3, 0.15]], 300, 8, 1337, 1)
    denoised = (once >= 300).any(1)
    assert abs(denoised.mean() - 0.5) < 0.04
    assert (WINDOWS._denoised(rows[::-1].copy(), keys[::-1], 0.5, [[3, 0.15]], 300, 8, 1337, 1)[::-1] == once).all()
    other = WINDOWS._denoised(rows.copy(), keys, 0.5, [[3, 0.15]], 300, 8, 1338, 1)
    assert (other >= 300).any(1).tolist() != denoised.tolist()
    assert (WINDOWS._denoised(rows.copy(), keys, 0.0, [[3, 0.15]], 300, 8, 1337, 1) == rows).all()


def test_a_sentinel_reads_its_own_row_and_the_model_scores_only_the_vocabulary():
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY, sentinels=4)).eval()
    assert model.head.weight.shape[0] == 300 and model.sentinels.weight.shape == (4, 16)
    ids = torch.tensor([[5, 300, 7, 303]])
    rows = model._embed(ids)
    assert torch.equal(rows[0, 1], model.sentinels.weight[0]) and torch.equal(rows[0, 3], model.sentinels.weight[3])
    assert torch.equal(rows[0, 0], model.embedding.weight[5])
    assert model(ids).shape == (1, 4, 300)
    assert model.parts()["embedding"][-1] is model.sentinels.weight


def test_the_sentinels_rows_change_nothing_else_of_the_model_or_its_training(dataset):
    # the same start for every other weight (each part draws under its own name), and a step without denoising
    # trains them the same: the model with sentinels is the model without, plus rows nothing reads
    found = []
    for sentinels in (0, 4):
        torch.manual_seed(1337)
        model = WPT(ModelConfig(**TINY, sentinels=sentinels))
        start = {k: v.clone() for k, v in model.state_dict().items()}
        _train(model, dataset, {})
        found.append((start, model.state_dict()))
    (start, end), (start_s, end_s) = found
    assert set(start_s) - set(start) == {"sentinels.weight"}
    assert all(torch.equal(start[k], start_s[k]) and torch.equal(end[k], end_s[k]) for k in start)
    assert torch.equal(start_s["sentinels.weight"], end_s["sentinels.weight"])  # read by no window


def _train(model, dataset, settings, kept=None):
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01, "warmup": 0.34}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32,
                                   "prefix_tokens": 96, "eval_tokens": 96, **settings}}, PARTS)
    [draws] = draw_numbers([step])
    environment = step.start_environment(Data(step.name, dock, record, model.config, CPU, Telemetry.off(),
                                              lambda _: None, 1337, draws))
    if kept is not None:
        drawn = environment.batch
        environment.batch = lambda *a: kept.append(drawn(*a)) or kept[-1]
    try:
        train(model, CPU, step, step.start_method(), environment, 1337, draws, log=lambda _: None)
    finally:
        environment.close()


@pytest.mark.parametrize("extra", [{}, {"parametrization": "complete", "base_width": 8, "tied_tables": True}])
def test_a_step_that_denoises_reads_sentinels_and_trains_their_rows(dataset, extra):
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY, **extra, sentinels=4))
    start = model.sentinels.weight.detach().clone()
    kept = []
    _train(model, dataset, {"denoising": 1.0, "denoising_spans": [[2, 0.3]]}, kept)
    xs = [x for passes in kept for x, _ in passes]
    assert xs and all((x >= 300).any(1).all() for x in xs)  # every window denoised
    assert not torch.equal(start, model.sentinels.weight)  # the rows the sentinels read learned
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_a_sentinel_is_never_a_target_of_the_loss():
    step = load_step({"step": "read-text", "settings": {"stages": [{"block_size": 16, "share": 1}],
                                                        "tokens_per_update": 32, "prefix_tokens": 96}}, PARTS)
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY, sentinels=4)).eval()
    method = step.start_method()

    class Environment:
        stage_list = ()

    method.begin(model, Environment(), Run(tokens=1, parameters=1, steps=1, log=lambda _: None), 0, CPU)
    x = torch.randint(300, (2, 16))
    y = torch.randint(300, (2, 16))
    y[0, 3], y[1, 7] = 300, 302
    with torch.no_grad():
        loss = method.loss(model, x, y)
        kept = y.masked_fill(y >= 300, -100)
        expected = model(x, next_tokens=y, targets=(kept, kept[:, 1:]))
    assert torch.isclose(loss, expected[0] / 32 + method.mtp_weight * expected[1] / 30)


def test_denoising_needs_sentinels_and_the_parts_that_read_ids_refuse_them(dataset):
    with pytest.raises(ValueError, match="give the model sentinels"):
        _train(WPT(ModelConfig(**TINY)), dataset, {"denoising": 0.5})
    with pytest.raises(PluginError, match="denoising_spans"):
        _train(WPT(ModelConfig(**TINY)), dataset, {"denoising": 0.5, "denoising_spans": [[3, 1.0]]})
    with pytest.raises(ValueError, match="engram_layers"):
        ModelConfig(**{**TINY, "engram_layers": [2]}, sentinels=4)
    with pytest.raises(ValueError, match="spelling"):
        ModelConfig(**TINY, sentinels=4, spelling="input", spelling_buckets=8)


def test_the_counts_hold_the_sentinels_rows():
    model = {key: value for key, value in TINY.items() if key not in ("vocab_size", "block_size")}
    torch.manual_seed(0)
    built = WPT(ModelConfig(**TINY, sentinels=4))
    assert counts.parameters({**model, "sentinels": 4}, 300)[1] == sum(p.numel() for p in built.parameters())
    assert counts.parameters({**model, "sentinels": 4}, 300)[0] == counts.parameters(model, 300)[0]
