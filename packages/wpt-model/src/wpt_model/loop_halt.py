"""Halting in the loop (ModelConfig.loop_halt): each token decides, after
each pass of the loop, whether it goes on to another one. Per-token adaptive
depth, as in Adaptive Computation Time (Graves 2016, arXiv 1603.08983),
PonderNet (Banino et al. 2021, arXiv 2107.05407) and Mixture-of-Recursions
(Bae et al. 2025, arXiv 2507.10524). The latent steps' router and mixture
(latent.py) do the same for latent steps; this module adds what the loop
needs of its own.

After pass k < N (N = loops + 1), a router, latent.Router (sigma(Linear(
RMSNorm(out))), its bias starting at the prior's), reads the pass's output
at each token and gives g^(k), the probability of going on; g^(N) = 0. With
loop_streams, it reads the mean of the n streams the pass hands on. A
token then exits after pass k with p_exit^(k) = p_reach^(k) (1 - g^(k)),
p_reach^(1) = 1, p_reach^(k+1) = p_reach^(k) g^(k) (latent.exits).

Every pass runs for every token, in training and in generation, so halting
saves no compute yet: the layers after the loop (the coda, or the output
head) read the mixture sum_k p_exit^(k) h^(k) of the passes' outputs
(latent.mixture), h^(k) what the pass hands on (its output, decayed when
decay_last_pass says so). The mixture is differentiable, so the
cross-entropy trains the router through it, as the paper of the latent
steps does: ACT's weighted mean of states, MoR's expert-choice mixture
without the dropped tokens.

The loss that keeps the router honest is PonderNet's: loop_halt_weight
times the sum over tokens of KL(p_exit || prior), the prior a geometric
distribution truncated at N: stop after each pass with probability
loop_halt_prior = lambda_p, the rest of the probability on pass N,
prior_k = lambda_p (1 - lambda_p)^(k-1) for k < N and (1 - lambda_p)^(N-1)
for k = N. Without it, nothing opposes the cross-entropy, which pulls
every token to the pass that predicts best; a cost per pass would pull
every token to one pass unless its weight is tuned against the
cross-entropy's, and the correctness-aware form of the latent steps reads
the head after every pass, which costs a coda for each pass. The prior is the
fixed distribution the router departs from only where the cross-entropy
pays for it, and it keeps the exit distribution spread, so no token's
router collapses on one pass by drift alone. Only the training loss
carries it (a model in training mode, or a loss that asks the
multi-token prediction's too); a validation loss is the cross-entropy alone. Every token
counts, whether its target counts in the cross-entropy or not.

Taps (taps.py), offered by the model itself: pass_halt (B, T), g^(k) of
the pass, FP32, once per pass but the last (whose g is 0), in order.
exits(heard["pass_halt"]) gives p_exit of every pass (N, B, T), from which
a look reads each token's expected number of passes.
"""

import math

import torch

from .latent import exits, mixture  # noqa: F401 (the loop's halting reads them as the latent steps do)


class Pondering:
    """What the passes of a halting loop leave for the training loss: the
    router's g^(k) (B, T), FP32, of every pass but the last."""

    def __init__(self, gates):
        self.gates = gates


def prior(passes, stop):
    """The prior's log-probabilities of exiting after each of `passes`
    passes (passes,), FP32: geometric with probability `stop` of stopping
    at each pass, the rest on the last."""
    k = torch.arange(passes, dtype=torch.float32)
    log = math.log(stop) + k * math.log1p(-stop)
    log[-1] = (passes - 1) * math.log1p(-stop)
    return log


def penalty(gates, stop, weight):
    """weight x sum over tokens of KL(p_exit || prior) (the module's
    docstring), FP32. gates: g^(k) of every pass but the last."""
    p = exits(gates)
    log = prior(len(p), stop).to(p.device)
    # p log p, with 0 log 0 = 0: the clamp keeps its gradient finite where a gate saturates
    entropy = (p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(0)
    return weight * (entropy - (p * log.view(-1, *(1,) * (p.dim() - 1))).sum(0)).sum()
