"""Calibration: whether the probability the model gives its likeliest
token matches how often that token is the right one, on the held-out
reading (wpt.eval.held_out). Too sure of itself, a model loops; not sure
enough, it writes noise.

Scores:

- ece: the expected calibration error of the likeliest token, over BINS
  bins of its probability: the share of the tokens in each bin times the
  gap between the bin's mean probability and how often its likeliest
  token was right; 0 is a calibrated model. Its error comes from GROUPS
  groups of the chunks, each left out in turn (the jackknife);
- overconfidence: the mean probability of the likeliest token less how
  often it is right (above 0: too sure);
- top_1: how often the likeliest token is the right one;
- entropy_less_loss: the mean entropy of the model's distribution less the
  mean loss of the right token, in nats; a calibrated model's are equal
  on average, a model too sure of itself has the lower entropy.

The chunks are read in the order every test of the held-out text shares
(wpt.eval.held_out.read_held_out), until entropy_less_loss, a mean of
losses whose seed spread is the validation loss's, is reliable; the
others have no known seed spread and are read as far.
"""

import hashlib
import math

import numpy as np

from wpt.eval import Result
from wpt.eval.held_out import read_held_out
from wpt.eval.scores import Score, from_items
from wpt.eval.sequential import described, published_spread

BY_SPLIT = True
BINS = 15
GROUPS = 20


def ece(probability: np.ndarray, right: np.ndarray) -> float | None:
    if not len(probability):
        return None
    where = np.minimum((probability * BINS).astype(np.int64), BINS - 1)
    total = 0.0
    for b in range(BINS):
        mask = where == b
        if mask.any():
            total += mask.sum() / len(probability) * abs(float(probability[mask].mean()) - float(right[mask].mean()))
    return total


def jackknife(values, groups) -> float | None:
    """The jackknife error of a statistic from its values with each group left out in turn."""
    found = [one for one in values if one is not None]
    g = len(found)
    if g < 2:
        return None
    center = sum(found) / g
    return math.sqrt((g - 1) / g * sum((one - center) ** 2 for one in found))


def figures(read) -> list:
    right = (read.rank == 1).astype(np.float64)
    group = np.array([hashlib.sha256(f"group:{n}".encode()).digest()[0] % GROUPS for n in range(int(read.chunk.max())
                                                                                              + 1)]) \
        if len(read.chunk) else np.zeros(0, np.int64)
    of_token = group[read.chunk] if len(read.chunk) else read.chunk
    value = ece(read.top_probability, right)
    left_out = [ece(read.top_probability[of_token != g], right[of_token != g]) for g in range(GROUPS)
                if (of_token == g).any()]
    ones = np.ones(len(right))
    return [Score("calibration.ece", value, jackknife(left_out, GROUPS), better="lower", ceiling=0.0,
                  about=f"expected calibration error of the likeliest token, {BINS} bins"),
            from_items("calibration.overconfidence", read.chunk_items(read.top_probability - right, ones),
                       about="mean probability of the likeliest token less how often it is right"),
            from_items("calibration.top_1", read.chunk_items(right, ones), better="higher", ceiling=1.0,
                       about="how often the likeliest token is the right one"),
            from_items("calibration.entropy_less_loss", read.chunk_items(read.entropy - read.loss, ones),
                       unit="nats", spread=published_spread("nats", "loss"), about="mean entropy of the distribution less the mean loss (below 0: too sure)")]


def run(context) -> Result:
    scores, read, summary = read_held_out(context, figures)
    lines = ["Calibration on the held-out text: the expected calibration error of the likeliest token (0: "
             "calibrated), its overconfidence (mean probability less how often it is right), how often it is right, "
             "and the mean entropy less the mean loss (below 0: too sure of itself). " + described(summary), "",
             "| | value | error |", "| --- | --- | --- |"]
    lines += [f"| {one.name} | {one.value:.4f} | {one.error or 0:.4f} |" for one in scores if one.value is not None]
    return Result({"split": read.split, "reading": summary, "figures": {one.name: one.value for one in scores}}, "\n".join(lines),
                  tuple(scores))
