"""Text windows' token files built ahead (environments/text-windows.py,
prepare and _Later): on a rented gpu worker the corpus's files arrive
over the manager's link for minutes, and the GPU should check its kernels
and probe its memory meanwhile instead of waiting."""

import threading

import pytest
import torch

from wpt_corpus import shards as shards_module
from wpt_model import PARTS
from wpt_telemetry import Telemetry
from wpt_training import Data, Strategy, draw_numbers, load_step

CPU = Strategy(torch.device("cpu"))


def read_text():
    return load_step({"step": "read-text", "settings": {"stages": [{"block_size": 16, "share": 1}],
                                                        "tokens_per_update": 32, "prefix_tokens": 320}}, PARTS)


def start(step, dock, record):
    return step.start_environment(Data(step.name, dock, record, None, CPU, Telemetry.off(), lambda _: None, 1337,
                                       draw_numbers([step])[0]))


def test_a_step_starts_before_its_token_file_is_built_and_its_first_batch_waits_for_it(dataset, monkeypatch):
    dock, record = dataset
    step = read_text()
    whole = start(step, dock, record)
    try:
        expected = whole.batch(1, None, CPU)
    finally:
        whole.close()
    building, read = threading.Event(), shards_module.read_shard

    def held(path):
        assert building.wait(5)
        return read(path)

    monkeypatch.setattr(shards_module, "read_shard", held)
    for file in (dock.scratch / "tokens").iterdir():  # built again, held until the first batch is asked for
        file.unlink()
    environment = start(step, dock, record)  # returns while the file waits
    try:
        assert len(environment.train_tokens) == 320
        assert not list((dock.scratch / "tokens").glob("*.u32"))
        building.set()
        for (x, y), (x0, y0) in zip(environment.batch(1, None, CPU), expected):
            assert torch.equal(x, x0) and torch.equal(y, y0)
    finally:
        environment.close()


def test_a_step_prepared_ahead_finds_its_token_file_built(dataset, monkeypatch):
    dock, record = dataset
    step = read_text()
    step.prepare(record, dock)
    monkeypatch.setattr(shards_module, "read_shard", lambda path: pytest.fail("a token file was built again"))
    environment = start(step, dock, record)
    try:
        environment.batch(1, None, CPU)
    finally:
        environment.close()


def test_a_token_file_of_another_length_than_the_record_says_is_refused_at_the_first_batch(dataset):
    dock, record = dataset
    for shard in record["shards"]["plain"]:  # the record and the files disagree
        shard["tokens"] = 100
    environment = start(read_text(), dock, record)
    try:
        with pytest.raises(ValueError, match="the token files hold 320 tokens, and the corpus's record says 200"):
            environment.batch(1, None, CPU)
    finally:
        environment.close()
