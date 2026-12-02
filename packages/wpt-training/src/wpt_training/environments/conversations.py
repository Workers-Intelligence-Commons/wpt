"""The conversations the corpus holds, tagged `tag` (docs/chat-format.md;
docs/training.md, "The answer-as-assistant step").

Each conversation whose text carries the tag is a row of the corpus's token files of conversations,
its tokens as the chat format renders them (wpt_formats.render), and the
tokens the assistant wrote are marked, read back from the format's tokens
(wpt_formats.learned, with the tokenizer): those are the only ones a
method learns. The turn before every assistant turn closes with that
turn's reasoning level, the one its message stores or the default one;
each time a conversation goes into an update, with the probability
`default_levels` (drawn from the step's seed) every level of it is the
default one instead (wpt_formats.default_levels), so the model
learns to answer under both. Each epoch goes over every conversation once,
in an order drawn from the order's seed and the step's number in the order,
`batch` conversations per update (the last update of an epoch may hold
fewer). Conversation j of an update goes to process j % world_size, and
each process takes --micro-batch of its conversations per pass (default:
all of them, or the number the runner chose from the device's memory,
per_pass, foreseeing each conversation as long as the longest); a process
left with fewer passes than the others makes passes that learn nothing,
so that every process makes as many.

A corpus with no conversation tagged `tag` is refused before any step runs
(check_corpus). Each conversation must fit the model's context
(block_size + 1 tokens, as text windows); a longer one fails the step,
since cutting it would drop the answers it holds, and so does one without
an assistant message.

The wpt manager reads the conversations and marks them (Encoded, the
environment's part there, which holds the tokenizer); the gpu worker's
main process gets only the token ids and the marks of what the assistant
wrote, and shares them with the other processes.
"""

import math

import torch

from wpt_corpus.shards import read_verified, shard_file
from wpt_training import Environment, Stage, StepFailed, tagged

GIVES = "conversations"
KINDS = ("conversation",)  # the kinds of texts it reads (depot.kinds)
SETTINGS = {"tag": "answer-as-assistant", "epochs": 3, "batch": 8, "default_levels": 0.5}
IGNORED = -100  # the target of a token the model does not learn: PyTorch's cross_entropy leaves it out


def check(settings):
    for key in ("epochs", "batch"):
        if settings[key] < 1:
            raise ValueError(f"{key}: at least 1")
    if not 0 <= settings["default_levels"] <= 1:
        raise ValueError("default_levels: a probability, from 0 to 1")


def rows(record, dock, tag, kinds):
    """(depot, text id, tokens) of each of the corpus's texts of kinds tagged tag, in
    order, each token file checked (read_verified) and its local copy
    released once read."""
    wanted = tagged(record, dock, tag)
    for shard in (one for kind in kinds for one in record["shards"].get(kind, [])):
        found = read_verified(dock, shard)
        dock.release(shard_file(shard))
        for tokens, depot, text, _, _ in found:
            if (depot, text) in wanted:
                yield depot, text, tokens


def check_corpus(settings, record, dock, kinds):
    if not any(True for _ in rows(record, dock, settings["tag"], kinds)):
        raise ValueError(f"no conversations: the corpus holds none tagged {settings['tag']}")


class Encoded:
    """The environment's part on the wpt manager: the conversations' tokens,
    what the assistant wrote of them (wpt_formats.learned) and their tokens
    with every turn at the default level, each checked."""

    def __init__(self, settings, context):
        from wpt_formats import default_levels, learned  # the manager's own: the gpu worker has no tokenizer

        limit = context.config.block_size + 1
        examples = []
        for depot, text, tokens in rows(context.record, context.dock, settings["tag"], context.kinds):
            ids = [int(token) for token in tokens]
            learn = learned(context.tokenizer, ids)
            if len(ids) > limit:
                raise StepFailed(f"{depot} {text}: {len(ids)} tokens, more than the model's context ({limit} with "
                                 "the first token)")
            if not any(learn[1:]):
                raise StepFailed(f"{depot} {text}: no assistant message to learn from")
            examples.append((ids, learn, default_levels(ids)))
        self.found = {"examples": examples, "learned": dict.fromkeys(context.kinds, len(examples))}
        context.telemetry.event(f"{context.step}.conversations", conversations=len(examples),
                                tokens=sum(len(ids) for ids, *_ in examples))

    def examples(self) -> dict:
        """{"examples": [(token ids, whether the assistant wrote each, the ids at the default levels)],
        "learned": {kind: how many}}."""
        return self.found


def manager(settings, context):
    return Encoded(settings, context)


class Conversations(Environment):
    def __init__(self, settings, data):
        self.settings, self.data = settings, data
        found = _asked(data, "examples")
        self.examples = [(list(ids), list(learn), list(plain)) for ids, learn, plain in found["examples"]]
        self.learned = found["learned"]
        self.tokens = sum(len(ids) for ids, _, _ in self.examples)
        self.per_epoch = math.ceil(len(self.examples) / settings["batch"])
        longest = max((len(ids) - 1 for ids, _, _ in self.examples), default=None)  # a pass's inputs
        self.stage_list = (Stage(settings["epochs"] * self.per_epoch, settings["batch"], longest=longest),)
        self.micro = data.micro_batch
        order = torch.Generator().manual_seed(data.step_seed)
        self.orders = [torch.randperm(len(self.examples), generator=order).tolist() for _ in range(settings["epochs"])]
        self.losses = []

    def batch(self, step, model, strategy):
        epoch, index = divmod(step - 1, self.per_epoch)
        start = index * self.settings["batch"]
        picked = self.orders[epoch][start:start + self.settings["batch"]]
        draw = torch.Generator().manual_seed(hash((self.data.step_seed, step)))
        defaulted = (torch.rand(len(picked), generator=draw) < self.settings["default_levels"]).tolist()
        chosen = [(plain if default else ids, learn) for (ids, learn, plain), default in
                  zip((self.examples[i] for i in picked), defaulted)]
        learned = sum(sum(learn[1:]) for _, learn in chosen)
        mine = chosen[strategy.rank::strategy.world_size]
        share = math.ceil(len(chosen) / strategy.world_size)
        micro = self.micro or share
        passes = []
        for a in range(math.ceil(share / micro)):
            examples = mine[a * micro:(a + 1) * micro]
            # a pass that learns nothing: every process makes as many passes, each process's gradients shared at once
            passes.append((*_batch(examples or chosen[:1], strategy.device, learn=bool(examples)), learned))
        return passes

    def per_pass(self, index, examples):
        """Each process takes `examples` of its conversations per pass: the
        runner's choice (wpt_training.memory)."""
        self.micro = examples

    def after_update(self, step, loss):
        self.losses.append(loss)
        epoch, index = divmod(step - 1, self.per_epoch)
        if index == self.per_epoch - 1:
            self.data.log(f"{self.data.step} epoch {epoch + 1}/{self.settings['epochs']}: mean loss "
                          f"{sum(self.losses) / len(self.losses):.4f} over {len(self.examples)} conversations")
            self.losses = []

    def state_dict(self):
        return {"losses": list(self.losses)}

    def load_state_dict(self, state):
        self.losses = list(state["losses"])


def _asked(data, name):
    """The manager part's answer to name(), asked once by the main process
    and shared with the others; a StepFailed there fails the step in every
    process."""
    found = None
    if data.strategy.is_main:
        try:
            found = ("answer", data.call(name))
        except StepFailed as error:
            found = ("failed", error.reason)
    kind, value = data.strategy.broadcast(found)
    if kind == "failed":
        raise StepFailed(value)
    return value


def _batch(examples, device, learn=True):
    """(inputs, targets) padded to the longest example: each target is the
    next token where the model learns it, IGNORED elsewhere (everywhere
    without learn). Padding sits after every real token, so causal
    attention never lets it change them."""
    width = max(len(ids) for ids, _ in examples) - 1
    inputs = torch.zeros(len(examples), width, dtype=torch.long)
    targets = torch.full((len(examples), width), IGNORED, dtype=torch.long)
    for row, (ids, marks) in enumerate(examples):
        inputs[row, :len(ids) - 1] = torch.tensor(ids[:-1])
        if learn:
            targets[row, :len(ids) - 1] = torch.tensor([t if keep else IGNORED
                                                        for t, keep in zip(ids[1:], marks[1:])])
    return inputs.to(device), targets.to(device)


def start(settings, data):
    return Conversations(settings, data)
