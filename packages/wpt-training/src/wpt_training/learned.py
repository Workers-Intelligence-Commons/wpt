"""The loss of the tokens a method learns, scored only where it learns
them, a chunk at a time.

The model gives the hidden states its output head reads (wpt_model's
forward with head_input), and only those whose target is learned are
kept. A chunk of them is scored at a time, as SCORES scores, and each
chunk is a checkpoint: it keeps only its hidden states, and the backward
pass computes its scores again. The scores of every learned token are
never held at once, and the tokens learned nothing are never scored: the
loss and its gradients are those of the scores of every token, within
rounding. pass_compute counts what such a pass costs.
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from wpt_orders.counts import scored_pass_compute

IGNORED = -100  # the target of a token the model does not learn, as F.cross_entropy leaves it out
SCORES = 2 ** 23  # scores a chunk holds: 512 tokens of a vocabulary of 16,384


def learned_hidden(model, inputs, targets):
    """(the hidden states the output head reads at each token whose target
    is learned (N, d_model), those targets (N,)), in the order of the
    tokens. model: the model as the step calls it (wrapped)."""
    chosen = targets != IGNORED
    return model(inputs, head_input=True)[chosen], targets[chosen]


def next_token_loss(model, wrapped, inputs, targets):
    """The next-token loss of inputs' tokens whose target is learned,
    summed. model: the model; wrapped: the model as the step calls it."""
    hidden, chosen = learned_hidden(wrapped, inputs, targets)
    return summed(model, hidden, _cross_entropy, chosen)


def summed(model, hidden, loss, *alongside):
    """The sum over chunks of hidden's rows of loss(scores, *each of
    alongside's same rows), scores the chunk's FP32 scores (rows,
    vocab_size) by model.scores. With no row, 0 through the graph, so that
    every weight still gets a gradient, of 0."""
    if not len(hidden):
        return model.scores(hidden).sum()
    rows = max(1, SCORES // model.config.vocab_size)
    total = 0
    for a in range(0, len(hidden), rows):
        chunk = [hidden[a:a + rows], *(one[a:a + rows] for one in alongside)]
        total = total + (checkpoint(_scored, model, loss, *chunk, use_reentrant=False) if torch.is_grad_enabled()
                         else _scored(model, loss, *chunk))
    return total


def pass_compute(model, inputs, targets, forward_only=False) -> int:
    """The FLOPs of a pass of the model over inputs (B, W), padding
    included, its output head reading only the tokens whose target is
    learned (wpt_orders.counts.scored_pass_compute): training, or with
    forward_only its forward pass alone."""
    rows, width = inputs.shape
    scored = int((targets != IGNORED).sum())
    return scored_pass_compute(model.config.numbers(), model.config.vocab_size, rows, width, scored, forward_only)


def _cross_entropy(scores, targets):
    return F.cross_entropy(scores, targets, reduction="sum")


def _scored(model, loss, hidden, *alongside):
    return loss(model.scores(hidden), *alongside)
