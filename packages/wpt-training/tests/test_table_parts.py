"""The next-token method's rows made from their parts (parts_start, parts_rows, parts_free): a step whose later rows
are tied to the first ones keeps them made from them until it frees them, and trains on either side."""


import pytest
import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_model.table_parts import FIRST_MERGE, matrix
from wpt_telemetry import Telemetry
from wpt_training import Data, Strategy, draw_numbers, load_step, train

VOCAB, FREE = 540, 520
TINY = dict(vocab_size=VOCAB, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3, tied_tables=True)
CPU = Strategy(torch.device("cpu"))
MERGES = [(token - FIRST_MERGE, token - 1) for token in range(FIRST_MERGE, VOCAB)]  # chains past FREE too


def run(dataset, **settings):
    """6 updates of 2 windows of 16 tokens: the trained model, and after each update whether its later rows were
    made from the first ones."""
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01, "warmup": 0.34}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32,
                                   "prefix_tokens": 192, "eval_tokens": 96, **settings}}, PARTS)
    [draws] = draw_numbers([step])
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY))
    model.set_merges(MERGES)
    tied, folded, after_update, before_update = [], [], model.after_update, model.before_update

    def watched(*args):
        after_update(*args)
        tied.append(made_from_parts(model))

    def folding():  # before the optimizer step: the later rows' gradient given to the rows they are made from
        before_update()
        folded.append(not model.tables()[0].grad[FREE:].any())

    model.after_update, model.before_update = watched, folding
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, draws))
    try:
        result = train(model, CPU, step, step.start_method(), environment, 1337, draws, log=lambda *_: None)
    finally:
        environment.close()
    assert result.steps == 6
    return model, tied, folded


def made_from_parts(model):
    [table] = model.tables()
    return torch.allclose(table[FREE:], matrix(MERGES, VOCAB, FREE) @ table[:FREE], atol=1e-5)


def test_rows_tied_for_the_whole_step_stay_made_from_their_parts(dataset):
    _, tied, folded = run(dataset, parts_rows=FREE, parts_free=1.0)
    assert tied == [True] * 6 and folded == [True] * 6


def test_rows_freed_halfway_move_on_their_own_after(dataset):
    model, tied, folded = run(dataset, parts_rows=FREE, parts_free=0.5)
    # made again after updates 1 to 3 (the projection, then the method frees them after update 3), free after
    assert tied[:3] == [True] * 3 and not any(tied[3:]) and model.tied_rows is None
    assert folded == [True] * 3 + [False] * 3
    _, untied, _ = run(dataset)
    assert not any(untied)  # without the setting, no row is made from its parts


def test_rows_started_from_their_parts_train(dataset):
    plain, *_ = run(dataset)
    started, *_ = run(dataset, parts_start=True)
    assert not torch.equal(plain.tables()[0], started.tables()[0])


def test_parts_settings_that_cannot_be_are_refused():
    for settings in ({"parts_rows": 100}, {"parts_free": 1.5}, {"parts_start": 1}):
        with pytest.raises(Exception, match="parts_"):
            load_step({"step": "read-text", "settings": {"stages": [{"block_size": 16, "share": 1}],
                                                         "tokens_per_update": 32, "prefix_tokens": 192, **settings}},
                      PARTS)
