"""The routed experts of each layer: tokens, the rows routed (a token's
slice of the latent each); load, how many times each expert was chosen;
dead, the share of experts chosen under DEAD of an even share; variation,
the standard deviation of the loads over their mean; and in a
router-balanced layer the router's entropy over each row's choices,
averaged over the rows (router_entropy, nats), its most
(router_entropy_max) and their ratio (router_entropy_share)."""

import math

import torch

from ..reading import by_module

TAPS = ("*.choices", "*.scores")
DEAD = 0.1


def summary(heard, reading) -> dict:
    scores = by_module(heard, "scores")
    found = {}
    for path, choices in by_module(heard, "choices").items():
        load = choices.sum(0, dtype=torch.float64)
        shares = load / load.sum().clamp(min=1)
        n = len(load)
        one = {"tokens": choices.shape[0], "load": load, "dead": (shares < DEAD / n).double().mean(),
               "variation": shares.std(correction=0) / shares.mean()}
        if path in scores:
            s = scores[path].double()
            share = s / s.sum(-1, keepdim=True)
            entropy = -(share * share.clamp(min=1e-30).log()).sum(-1).mean()
            most = math.log(s.shape[-1])
            one.update(router_entropy=entropy, router_entropy_max=most, router_entropy_share=entropy / most)
        found[path] = one
    return found
