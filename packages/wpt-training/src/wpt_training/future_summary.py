"""What training gives Future Summary Prediction's head
(wpt_model.ModelConfig.future_summary = tau; arXiv 2510.14751, FSP-BoW):
each place's bag of the tokens 2 to tau places after it, and with
future_summary_idf each token's weight in its loss.

A place's bag is x_{t+2} .. x_{t+tau} (the paper's Eq. 9), tau - 1 tokens
read from the window's own targets: the next token is left out, the
next-token loss already asks for it. A place whose bag would run past the
window's end has none and counts for nothing; the paper does not say what
it does with them. The loss of a window is the bags' summed loss over the
places that have one, B (T - tau + 1), times future_summary_weight.

The weights: the paper weighs each token's term by "e.g. tf-idf" and
gives no formula. Here a bag is a set, so a token's term frequency in it
is 1 or 0, and its weight is its inverse document frequency in the
training tokens alone, smoothed as scikit-learn's,
ln((1 + N) / (1 + df)) + 1 over N documents (ended by the end-of-document
token) of which df hold it, divided by its mean over the vocabulary so
that the loss keeps its size. Computed once, when the model holds none
yet: a resumed run, and the steps after the first, keep the weights
saved with the model.
"""

import numpy as np
import torch

from wpt_model.bag import bags
from wpt_model.ttt import END_OF_DOCUMENT as END

from .plugins import PluginError

BLOCK = 1 << 24  # training tokens counted at once, cut at a document's end


def targets(config, y):
    """The bags of windows y (B, T) for the head of a model of config, ()
    without one: what follows the next tokens and the tokens after next in
    forward's targets."""
    tau = getattr(config, "future_summary", 0)
    if not tau:
        return ()
    return (bags(y[:, 1:], tau - 1, y.shape[1]),)


def share(config, summed, rows, window):
    """The window's share of the summed bag loss: its mean over the places
    that have a bag, times the config's weight."""
    return config.future_summary_weight * summed / (rows * max(window - config.future_summary + 1, 1))


def refuse_parts(model):
    """PluginError when the model has Future Summary Prediction's head, for
    a window trained in parts (parts.check)."""
    if getattr(getattr(model, "config", None), "future_summary", 0):
        raise PluginError("future_summary reads the tau tokens after each place, which a part of a window does not "
                          "hold: train whole windows (no --segment shorter than the window, no window split across "
                          "processes)")


def set_weights(model, environment, run):
    """Sets the model's weights of future_summary_idf from the
    environment's training tokens, unless it holds some already; run, the
    step's record, logs it."""
    config = getattr(model, "config", None)
    if not getattr(config, "future_summary_idf", False) or bool(model.summary_weighed):
        return
    tokens = getattr(environment, "train_tokens", None)
    if tokens is None or not hasattr(tokens, "__getitem__") or hasattr(tokens, "ends"):
        raise PluginError("future_summary_idf counts the step's training tokens, which only a step that holds them "
                          "whole reads (not with --stream)")
    weights, documents = idf(tokens, config.vocab_size)
    run.log(f"future_summary_idf: each token's weight from {documents:,} documents of {len(tokens):,} training tokens")
    model.set_summary_weights(torch.from_numpy(weights).float())


def idf(tokens, vocab_size):
    """(each token's smoothed inverse document frequency over its mean
    (vocab_size,), the documents counted) of tokens, a sequence of ids
    whose documents each end with END (the last may not)."""
    n, start = len(tokens), 0
    holding = np.zeros(vocab_size, dtype=np.int64)  # df: the documents that hold each token
    documents = 0
    while start < n:
        stop = min(start + BLOCK, n)
        while stop < n:  # a block ends just after a document's end, so no document is counted in two
            ends = np.flatnonzero(np.asarray(tokens[start:stop]) == END)
            if len(ends):
                stop = start + int(ends[-1]) + 1
                break
            stop = min(stop + BLOCK, n)
        piece = np.asarray(tokens[start:stop]).astype(np.int64)
        document = np.concatenate([[0], np.cumsum(piece[:-1] == END)])
        holding += np.bincount(np.unique(document * vocab_size + piece) % vocab_size, minlength=vocab_size)
        documents += int(document[-1]) + 1
        start = stop
    found = np.log((1 + documents) / (1 + holding)) + 1
    return found / found.mean(), documents
