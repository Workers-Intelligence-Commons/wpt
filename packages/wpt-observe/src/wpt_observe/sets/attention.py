"""Each attention layer's heads: per module, for each query head, the mean
over the queries of the entropy of its weights (nats) and of that entropy
over its most (the log of the columns the query reads; 0 where it reads
one), the sink's mean weight (0 in a layer without a sink), the share of
heads whose normalized entropy is under COLLAPSED (a head that looks at
one token), and in a Parallax layer the mean size of the probe's
correction. queries: how many were read."""

import torch

from ..reading import by_module

TAPS = ("*.entropy", "*.rows", "*.sink", "*.parallax")
COLLAPSED = 0.05


def summary(heard, reading) -> dict:
    rows, sinks, corrections = by_module(heard, "rows"), by_module(heard, "sink"), by_module(heard, "parallax")
    found = {}
    for path, entropy in by_module(heard, "entropy").items():
        H = entropy.shape[-1]
        entropy = entropy.reshape(-1, H).float()
        read = rows[path].reshape(-1, 1).float()
        normalized = torch.where(read > 1, entropy / read.clamp(min=2).log(), 0.0).mean(0)
        sink = sinks.get(path)
        found[path] = {"queries": entropy.shape[0], "entropy": entropy.mean(0), "normalized": normalized,
                       "sink": torch.zeros(H) if sink is None else sink.reshape(-1, H).float().mean(0),
                       "collapsed": (normalized < COLLAPSED).float().mean()}
        if path in corrections:
            found[path]["parallax"] = corrections[path].reshape(-1, H).float().mean(0)
    return found
