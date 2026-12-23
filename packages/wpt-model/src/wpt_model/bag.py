"""A bag of tokens as a target: which tokens of the vocabulary a bag
holds, whatever their order and however often each comes, read as a
multi-hot vector, and the summed binary cross-entropy of scores against
it. Future Summary Prediction's head (model.FutureSummary) learns the bag
of the tokens 2 to tau places after each token; any loss that asks the
model for the set of coming tokens rather than their order can read it.

A bag is a row of token ids, -1 where it holds no token, so that bags of
several sizes fit one tensor. A row that holds no token at all counts for
nothing: no target, no loss.
"""

import torch
import torch.nn.functional as F

NONE = -1  # a place of a bag that holds no token


def bags(tokens, size, places):
    """(B, places, size) bags of tokens (B, n): place i's bag holds
    tokens[:, i:i + size], whole, and holds nothing (NONE) where those
    run past the tokens' end, so that a bag cut short never teaches that
    a token it did not see is not coming."""
    B, n = tokens.shape
    found = tokens.new_full((B, places, size), NONE)
    whole = min(max(n - size + 1, 0), places)
    if whole:
        found[:, :whole] = tokens.unfold(1, size, 1)[:, :whole]
    return found


def bag_loss(scores, bag, weights=None):
    """The binary cross-entropy of scores (n, V), each token's a logit,
    against the multi-hot vector of each row's bag (n, k), summed over the
    vocabulary and the rows (the paper's Eq. 10): each token in the bag
    counts -log sigmoid(z), each other -log(1 - sigmoid(z)), times its
    weight in weights (V,) when given. Computed in FP32."""
    n, V = scores.shape
    target = scores.new_zeros(n, V + 1, dtype=torch.float32)  # a spare column the places without a token mark
    target.scatter_(1, bag.masked_fill(bag < 0, V), 1.0)
    each = F.binary_cross_entropy_with_logits(scores.float(), target[:, :V], weight=weights, reduction="none")
    return (each.sum(1) * (bag >= 0).any(1)).sum()
