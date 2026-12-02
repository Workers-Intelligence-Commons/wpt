"""Learning to write the assistant's tokens of conversations.

Each conversation is read whole, and the loss is the next-token loss of
the tokens the assistant wrote only (thinking, text, tool calls and the
closing <|im_end|>): the other turns are context the model reads and does
not learn to write. The loss of an update is the mean over every such
token of its conversations, on every process. Only those tokens are
scored, a chunk at a time (wpt_training.learned), and the FLOPs it counts
are those of its passes (wpt_training.learned.pass_compute). The multi-token
prediction block is not used, so it does not change.

A loss that is not finite stops the step (StepFailed): lower the
optimizer's lr.
"""

import math

from wpt_model import MULTI_TOKEN_PREDICTION
from wpt_training import Method, StepFailed
from wpt_training.learned import next_token_loss, pass_compute

READS = "conversations"


class AssistantTokens(Method):
    unreached = (MULTI_TOKEN_PREDICTION,)

    def learn(self, model, wrapped, examples, passes, strategy, segment, quiet):
        """examples: (inputs, targets, learned): targets -100 where nothing
        is learned (everywhere in a pass whose process had no conversation
        left), learned the number of tokens to learn in the whole update
        over every process."""
        inputs, targets, learned = examples
        with quiet(True):
            share = next_token_loss(model, wrapped, inputs, targets) / learned
            # the processes' gradients are averaged: each process's share counts world_size times
            (share * strategy.world_size).backward()
        return share.detach()

    def compute(self, model, examples):
        inputs, targets, _ = examples
        return pass_compute(model, inputs, targets)

    def update_loss(self, losses, strategy):
        loss = super().update_loss(losses, strategy)
        if not math.isfinite(loss):  # the same in every process, which all stop
            raise StepFailed(f"the loss is {loss}; lower the optimizer's lr")
        return loss


def start(settings):
    return AssistantTokens()
