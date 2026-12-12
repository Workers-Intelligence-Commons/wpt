"""A model grown in depth while it reads text (ModelConfig.grow_from, the
next-token method's grow_at): it trains its shallow layers, grows after
its share of the updates, then trains the whole model; what it spends
follows, and a run stopped on either side of the growth and resumed ends
as the unbroken run does."""

import pytest
import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_orders.counts import compute_per_token
from wpt_telemetry import Telemetry
from wpt_training import Data, FolderCheckpoint, Interrupted, Limit, Options, Strategy, StepFailed, draw_numbers
from wpt_training import load_step, train

TINY = dict(vocab_size=300, block_size=16, window_layers=2, sparse_groups=1, sparse_layers=2, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=16, grow_from={"window_layers": 1, "sparse_layers": 1})
CPU = Strategy(torch.device("cpu"))


def run(dataset, grow_at=0.5, folder=None, limit=None, resume=False):
    """6 updates of 2 windows of 16 tokens, growing after the third: (the model, what the step reached)."""
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01, "warmup": 0.34}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32,
                                   "prefix_tokens": 192, "eval_tokens": 96, "grow_at": grow_at}}, PARTS)
    [draws] = draw_numbers([step])
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY))
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, draws))
    try:
        trained = train(model, CPU, step, step.start_method(), environment, 1337, draws, Options(),
                        checkpoint=FolderCheckpoint(folder) if folder else None, resume=resume, identity=1,
                        log=lambda *_: None, save_last=folder is not None, limit=limit)
    finally:
        environment.close()
    return model, trained


def test_the_model_trains_its_shallow_layers_then_grows_and_spends_what_each_part_computes(dataset, on_the_cpu):
    model, trained = run(dataset)
    assert model.grown and "grow_from" not in model.config.numbers()
    config = ModelConfig(**TINY)
    shallow, whole = (compute_per_token(numbers, TINY["vocab_size"], 16)
                      for numbers in (config.shallow_numbers(), config.grown().numbers()))
    assert shallow < whole and trained.flops == 3 * 32 * shallow + 3 * 32 * whole
    for name, value in model.state_dict().items():
        assert torch.isfinite(value.float()).all(), name


@pytest.mark.parametrize("stop", [2, 4])
def test_a_run_stopped_before_or_after_the_growth_and_resumed_ends_as_the_unbroken_run(dataset, tmp_path, stop,
                                                                                    on_the_cpu):
    whole, _ = run(dataset)
    with pytest.raises(Interrupted):
        run(dataset, folder=tmp_path, limit=Limit(updates=stop))
    resumed, _ = run(dataset, folder=tmp_path, resume=True)
    assert resumed.grown
    expected = whole.state_dict()
    assert all(torch.equal(value, expected[name]) for name, value in resumed.state_dict().items())


def test_a_model_with_grow_from_and_no_grow_at_is_refused(dataset, on_the_cpu):
    with pytest.raises(StepFailed, match="grow_at"):
        run(dataset, grow_at=0)
