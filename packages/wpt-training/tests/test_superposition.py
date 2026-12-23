"""Token-Superposition Training (the next-token method's superposition_bag
and superposition_share; arXiv 2605.06546): the model reads bags of tokens
as places and is scored against the next bag, for the first share of the
updates, then reads tokens; what it spends follows, and a run stopped on
either side of the switch and resumed ends as the unbroken run does."""

import pytest
import torch
import torch.nn.functional as F

from wpt_model import PARTS, WPT, ModelConfig
from wpt_orders.counts import compute_per_token
from wpt_telemetry import Telemetry
from wpt_training import (Data, FolderCheckpoint, Interrupted, Limit, Options, PluginError, Strategy, StepFailed,
                          draw_numbers)
from wpt_training import load_step, train

TINY = dict(vocab_size=300, block_size=16, window_layers=2, sparse_groups=1, sparse_layers=2, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=16)
CPU = Strategy(torch.device("cpu"))


def run(dataset, bag=4, share=0.5, block=16, folder=None, limit=None, resume=False, **rules):
    """6 updates of 2 windows of 16 tokens, on bags until the third: (the model, what the step reached)."""
    dock, record = dataset
    settings = {"stages": [{"block_size": block, "share": 1}], "tokens_per_update": 32, "prefix_tokens": 192,
                "eval_tokens": 96}
    if bag:
        settings |= {"superposition_bag": bag, "superposition_share": share}
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01, "warmup": 0.34}},
                      "settings": settings}, PARTS)
    [draws] = draw_numbers([step])
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY, **rules))
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, draws))
    try:
        trained = train(model, CPU, step, step.start_method(), environment, 1337, draws, Options(),
                        checkpoint=FolderCheckpoint(folder) if folder else None, resume=resume, identity=1,
                        log=lambda *_: None, save_last=folder is not None, limit=limit)
    finally:
        environment.close()
    return model, trained


def test_a_bag_is_read_as_the_mean_of_its_tokens_and_scored_against_each_token_of_its_target(on_the_cpu):
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY)).eval()
    x = torch.randint(0, 300, (2, 8))
    # a bag of two copies of a token is that token: the mean of one embedding twice, the same last id
    torch.testing.assert_close(model(x.repeat_interleave(2, 1).view(2, 8, 2)), model(x))
    bags = torch.randint(0, 300, (2, 8, 4))
    targets = torch.randint(0, 300, (2, 8, 4))
    targets[:, -1, 1:] = -100
    with torch.no_grad():
        summed = model(bags, targets=(targets,))
        scores = model(bags)
    expected = sum(F.cross_entropy(scores.reshape(-1, 300), targets[..., i].reshape(-1), reduction="sum")
                   for i in range(4)) / 4
    torch.testing.assert_close(summed, expected)


def test_the_step_trains_on_bags_then_on_tokens_and_spends_what_each_phase_computes(dataset, on_the_cpu):
    model, trained = run(dataset)
    untouched, plain = run(dataset, bag=0)
    assert any(not torch.equal(value, untouched.state_dict()[name]) for name, value in model.state_dict().items())
    numbers, V = ModelConfig(**TINY).numbers(), TINY["vocab_size"]
    one = compute_per_token(numbers, V, 4)
    on_bags = 2 * 4 * (one + 3 * (one - compute_per_token(numbers, 0, 4)))  # 2 windows of 4 places, 4 heads a place
    assert trained.flops == 3 * on_bags + 3 * 32 * compute_per_token(numbers, V, 16) == 3 * on_bags + plain.flops // 2
    for name, value in model.state_dict().items():
        assert torch.isfinite(value.float()).all(), name


@pytest.mark.parametrize("stop", [2, 4])
def test_a_run_stopped_before_or_after_the_switch_and_resumed_ends_as_the_unbroken_run(dataset, tmp_path, stop,
                                                                                    on_the_cpu):
    whole, _ = run(dataset)
    with pytest.raises(Interrupted):
        run(dataset, folder=tmp_path, limit=Limit(updates=stop))
    resumed, _ = run(dataset, folder=tmp_path, resume=True)
    expected = whole.state_dict()
    assert all(torch.equal(value, expected[name]) for name, value in resumed.state_dict().items())


def test_windows_that_do_not_cut_into_bags_are_refused(dataset, on_the_cpu):
    with pytest.raises(StepFailed, match="superposition_bag"):
        run(dataset, bag=3)


@pytest.mark.parametrize("rules", [{"future_summary": 4}, {"latent_steps": 2}])
def test_a_model_whose_parts_read_one_token_at_each_place_is_refused(dataset, rules):
    with pytest.raises(StepFailed, match=f"superposition_bag with the model's {next(iter(rules))}"):
        run(dataset, **rules)


@pytest.mark.parametrize("settings, words", [({"superposition_bag": 4}, "both on"),
                                             ({"superposition_share": 0.3}, "both on"),
                                             ({"superposition_bag": 4, "superposition_share": 1}, "less than 1"),
                                             ({"superposition_bag": 4, "superposition_share": 0.3,
                                               "through_store": 3}, "through_store")])
def test_settings_that_cannot_be_are_refused(settings, words):
    with pytest.raises(PluginError, match=words):
        load_step({"step": "read-text", "settings": {"stages": [{"block_size": 16, "share": 1}],
                                                     "tokens_per_update": 32, "prefix_tokens": 192, **settings}}, PARTS)
