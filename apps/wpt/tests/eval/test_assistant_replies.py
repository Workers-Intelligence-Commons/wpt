"""The built-in test assistant_replies: only the tokens the assistant wrote
count, every conversation of its set is one the chat format renders, and a
model whose context cannot hold one is not measured."""

import importlib.util
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from wpt_telemetry import Telemetry

from wpt.eval import BATTERIES, BUILT_IN, NotMeasured
from wpt_formats import check, learned
from wpt_tokenizer import Tokenizer

ASSISTANT, OTHER = 1.0, 50.0  # the loss the fake model gives the assistant's tokens and every other token


@pytest.fixture(scope="module")
def replies():
    spec = importlib.util.spec_from_file_location("assistant_replies_under_test", BUILT_IN / "assistant_replies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Costs:
    """A model that costs each token the assistant wrote ASSISTANT nats and every other token OTHER, as the chat
    format marks them (wpt_formats.learned)."""

    def __init__(self, tokenizer, block_size=1 << 16):
        self.tokenizer, self.config = tokenizer, SimpleNamespace(block_size=block_size, vocab_size=tokenizer.vocab_size)
        self.read = 0

    def losses(self, windows):
        self.read += len(windows)
        return [np.where(np.array(learned(self.tokenizer, window)[1:]), ASSISTANT, OTHER).astype(np.float32)
                for window in windows]


def context(model):
    return SimpleNamespace(model=model, tokenizer=model.tokenizer, telemetry=Telemetry.off(), name="assistant_replies",
                           seeds=[], reference=None)


def test_only_the_tokens_the_assistant_wrote_count(replies):
    model = Costs(Tokenizer([]))
    result = replies.run(context(model))
    whole = {one.name: one for one in result.scores}
    nats = whole["assistant_replies.nats_per_token"]
    assert model.read == len(replies.load()) == result.data["conversations"]
    assert nats.value == pytest.approx(ASSISTANT) and nats.chance == pytest.approx(math.log(model.config.vocab_size))
    assert whole["assistant_replies.bits_per_byte"].value == pytest.approx(
        ASSISTANT / math.log(2) * result.data["tokens"] / result.data["bytes"])
    # each conversation is an item of the score, paired by its id, and so is each part of the diagnostics
    assert set(nats.items) == {one["id"] for one in replies.load()}
    assert all(one.diagnostic for one in result.scores if one.name.count(".") > 1)


def test_a_model_whose_context_cannot_hold_a_conversation_is_not_measured(replies):
    with pytest.raises(NotMeasured, match="more than the model's context"):
        replies.run(context(Costs(Tokenizer([]), block_size=64)))


def test_every_conversation_of_the_set_is_one_the_chat_format_renders(replies):
    found = replies.load()
    assert len({one["id"] for one in found}) == len(found)
    for one in found:
        assert check(one["conversation"], "conversation") is None, one["id"]
        assert one["conversation"]["messages"][-1]["role"] == "assistant", one["id"]
    assert "assistant_replies" in BATTERIES["assistant"]
