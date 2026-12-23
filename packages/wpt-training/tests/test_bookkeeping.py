"""An update whose loss nothing reads before the next one starts leaves its
bookkeeping (its loss read back from the device, its event) until the next
update's work is queued, so the host never waits for the device between
two updates (runner.py). The training is the same bit for bit, and so is
its record, in the same order."""

import torch

from wpt_model import PARTS, WPT, ModelConfig
from wpt_telemetry import Telemetry
from wpt_training import Data, FolderCheckpoint, Options, Strategy, load_step, train

TINY = dict(vocab_size=300, block_size=32, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
CPU = Strategy(torch.device("cpu"))


def run(dataset, folder, reads_loss):
    """10 updates over two stages, an evaluation every 4 updates and a checkpoint every 3; the weights after each
    update, and the record's events with the batches asked, in order. reads_loss: an environment that reads each
    update's loss, so no update may wait for the next one."""
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}, {"block_size": 32, "share": 1}],
                                   "tokens_per_update": 32, "prefix_tokens": 320, "eval_tokens": 128,
                                   "eval_batches": 2}}, PARTS)
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, 1))
    seen, weights = [], []
    batch = environment.batch
    environment.batch = lambda update, *rest: seen.append(("batch", update)) or batch(update, *rest)
    if reads_loss:
        environment.__class__ = type("ReadsLoss", (type(environment),), {
            "after_update": lambda self, update, loss: seen.append(("loss read", update))})
    method = step.start_method()
    after = method.after_update
    method.after_update = lambda update: (after(update), weights.append(
        {name: value.clone() for name, value in model.state_dict().items()}))
    telemetry = Telemetry.off()
    telemetry.event = lambda name, values=None, **attributes: seen.append(
        (name, attributes.get("step"),
         {key: value for key, value in (values or {}).items() if key not in ("seconds", "joules")},
         attributes.get("learning_rates")))
    torch.manual_seed(1337)
    model = WPT(ModelConfig(**TINY))
    try:
        train(model, CPU, step, method, environment, 1337, 1, Options(checkpoint_every=3),
              checkpoint=FolderCheckpoint(folder), identity=1, log=lambda *_: None, telemetry=telemetry,
              save_last=True)
    finally:
        environment.close()
    return weights, [entry for entry in seen if entry[0] != "loss read"], seen


def test_an_update_that_waits_for_the_next_one_trains_and_records_the_same(dataset, tmp_path):
    waiting, events, order = run(dataset, tmp_path / "waits", reads_loss=False)
    alone, events_alone, order_alone = run(dataset, tmp_path / "alone", reads_loss=True)
    assert len(waiting) == len(alone) == 10
    for one, other in zip(waiting, alone):
        assert one.keys() == other.keys() and all(torch.equal(one[name], other[name]) for name in one)
    # the record's events, their numbers and learning rates included, as each update recorded them right away; the
    # batches asked between them aside
    assert [e for e in events if e[0] != "batch"] == [e for e in events_alone if e[0] != "batch"]
    steps = [e[1] for e in events if e[0] == "training.step"]
    assert steps == list(range(1, 11))
    # update 1 waited: its event came once update 2's batch was asked; an update that evaluates (4) or saves (3)
    # did not, nor the last of a stage (5)
    position = {entry[:2]: index for index, entry in enumerate(order)}
    assert position[("batch", 2)] < position[("training.step", 1)]
    for update in (3, 4, 5):
        assert position[("training.step", update)] < position[("batch", update + 1)]
    for update in range(1, 10):  # an environment that reads the loss has it before the next batch
        assert order_alone.index(("loss read", update)) < order_alone.index(("batch", update + 1))


def test_the_log_says_the_work_goes_on_once_it_has_been_silent_for_progress_seconds(dataset, monkeypatch):
    # a queue stops a run whose log is silent for long: with no line for PROGRESS seconds (0 here), each pass done
    # says so, between the lines an update and a stage write anyway
    from wpt_training import runner
    monkeypatch.setattr(runner, "PROGRESS", 0)
    dock, record = dataset
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.01}},
                      "settings": {"stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 32,
                                   "prefix_tokens": 96}}, PARTS)
    environment = step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None,
                                              1337, 1))
    lines = []
    torch.manual_seed(1337)
    try:
        train(WPT(ModelConfig(**TINY)), CPU, step, step.start_method(), environment, 1337, 1,
              identity=1, log=lambda text, *_: lines.append(text))
    finally:
        environment.close()
    assert [line for line in lines if " done" in line] == [f"update {update}: pass 1 of 1 done" for update in (1, 2, 3)]
