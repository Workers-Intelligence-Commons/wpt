"""Learning to write the assistant's tokens of conversations with dynamic
fine-tuning.

The tokens learned are those of assistant-tokens: the tokens the assistant
wrote only. Each one's loss is -p * log p, p the probability the model
gives it, the weight p taken as a number (detached): no gradient goes
through it, so the gradient is the next-token loss's scaled by p. The loss
of an update is the sum over every such token of its conversations, on
every process, divided by their number, as assistant-tokens reduces it,
only those tokens scored (wpt_training.learned), and the FLOPs it counts
are those of its passes (wpt_training.learned.pass_compute). The multi-token
prediction block is not used, so it does not change.

A loss that is not finite stops the step (StepFailed): lower the
optimizer's lr.
"""

import math

import torch.nn.functional as F

from wpt_model import MULTI_TOKEN_PREDICTION
from wpt_training import Method, StepFailed
from wpt_training.learned import learned_hidden, pass_compute, summed

READS = "conversations"


def dft_loss(scores, targets):
    """The summed losses of FP32 scores (N, V) against targets (N,),
    -p.detach() * log p each."""
    log_p = -F.cross_entropy(scores, targets, reduction="none")
    return (-log_p.detach().exp() * log_p).sum()


class AssistantTokensDft(Method):
    unreached = (MULTI_TOKEN_PREDICTION,)

    def learn(self, model, wrapped, examples, passes, strategy, segment, quiet):
        """examples: (inputs, targets, learned), as assistant-tokens reads them."""
        inputs, targets, learned = examples
        with quiet(True):
            hidden, chosen = learned_hidden(wrapped, inputs, targets)
            share = summed(model, hidden, dft_loss, chosen) / learned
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
    return AssistantTokensDft()
