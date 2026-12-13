"""Latent steps (ModelConfig.latent_steps; Pretraining with Token-Level
Adaptive Latent Chain-of-Thought, arXiv 2602.08220, after PonderLM-2,
arXiv 2509.23184): before its scores, each token runs l_max latent steps,
each a pass of every layer whose input at the token is the step before's
output there. The paper lets a token stop sooner (below); this form runs
every step and weighs them.

With K = l_max + 1 steps, step 1 is the model's own pass over the
embeddings, and step k > 1 starts at each token from h^(k-1), the step
before's output (the output head's input, before the final norm). Every
step keeps the token's position. Steps are written (t, k), and step k of
token t reads, in every attention layer, the keys and values of every
step k' <= k of every token t' <= t (the paper's Eq. 2), so step k of
every token runs at once, the K steps one after the other: the paper's
step-parallel unrolling, not PonderLM-2's Jacobi rounds.

A router reads each step's output and gives the probability g^(k) of going
on to the next (Eq. 3), g^(K) = 0. The head reads the mixture
sum_k p_exit^(k) h^(k), p_exit^(k) = p_reach^(k) (1 - g^(k)), p_reach^(1)
= 1, p_reach^(k+1) = p_reach^(k) g^(k) (Eqs. 4, 5, 8), through the final
norm. Training adds latent_weight x sum over tokens and steps k < K of
g^(k) sg(p_target^(k))^latent_power (Eq. 10), p_target^(k) the
probability the head gives the target from h^(k) alone. The multi-token
prediction block reads the mixture too.

How each kind of layer reads the steps: an attention layer's table at step
k holds, for each token, its k steps' keys and values one after the other
(attention.interleave), so that row t k + j holds step j + 1 of token t; a query of
step k of token t sits at row t k + k - 1, and the rows a causal reading
sees up to there are exactly the 2D mask's. A window layer then reads the
k WINDOW rows back (every step of its last WINDOW tokens), an exact layer
chooses k TOP_K rows among those at least k WINDOW rows back (WINDOW
tokens), and a sparse layer reads its k WINDOW last rows, all through the
kernels' contract of rows (kernels.py), unchanged. The modules that read
earlier tokens otherwise (Engram, the Canon convolutions, In-Place TTT, a
Gated DeltaNet) read their own step's earlier tokens only, a subset of what
the mask allows: each step keeps them apart, as a loop keeps its passes'
(sequence.Place.at).

Choices the paper leaves open, made here: what a step feeds back is the
output before the final norm, as is, without projection; the router is
sigma(Linear(RMSNorm(h^(k)))), the norm without a weight of its own, and
its bias starts at 0; the mixture is of the outputs before the final norm,
which the head then reads through it; the penalty sums over tokens, as
the cross-entropy it is added to does, and only the training loss carries
it (a validation loss is the cross-entropy alone).

Compute: every layer runs l_max + 1 times per token, and step k's
attention reads k times the rows, so training costs about l_max + 1 times
the layers' FLOPs and more for the attention, plus the head read forward
only at each step but the last (wpt_orders.counts); generation the same per
token read.

Left for later: the threshold tau that stops a token's steps once p_reach
falls below it (Eq. 6), so every token runs every step, in training and in
generation, and the latent steps save no compute yet; a pass of the steps
compiled or recorded as CUDA graphs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .carry import Entries, described
from .layers import EPS
from .sequence import Place


class Stepped(Place):
    """The place of latent step `step` (from 0) of a pass at place `inner`:
    every module reads earlier tokens through inner.at(step), its own
    step's values kept apart, and an attention layer reads the tables of
    every step so far through stepped. tables: what the steps before made,
    shared by the steps of one pass."""

    def __init__(self, inner, step, tables):
        self.inner = inner.at(step)
        self.start, self.collect, self.loop = inner.start, inner.collect, step
        self.steps = step + 1
        self.tables = tables

    def at(self, loop):
        raise ValueError("a latent step is not a pass of a loop: latent_steps runs without loops")

    def before(self, module, name, x):
        return self.inner.before(module, name, x)

    def joined(self, module, name, x):
        return self.inner.joined(module, name, x)

    def everything(self, module, name, new):
        return self.inner.everything(module, name, new)

    def stepped(self, module, name, x):
        """The tables of every step so far, in order, this step's last: each
        a window layer's joined table (name a Tail) or an exact layer's
        every entry (name an Entries), as this step's place gives it of x.
        Running a step again (a recomputed sublayer) replaces its table."""
        if isinstance(described(module, name), Entries):
            table = self.inner.everything(module, name, x)
        else:
            table = self.inner.joined(module, name, x)
        found = self.tables.setdefault((id(module), name), {})
        found[self.steps - 1] = table
        return [found[j] for j in range(self.steps)]


class Router(nn.Module):
    """The probability of going on to the next latent step, from a step's
    output h (..., D): sigma(Linear(RMSNorm(h))) (..., ), in FP32."""

    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, 1)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h):
        x = F.rms_norm(h.float(), (h.shape[-1],), eps=EPS)
        return torch.sigmoid(F.linear(x, self.linear.weight.float(), self.linear.bias.float()))[..., 0]


class Thoughts:
    """What the latent steps of a pass leave for the training loss: each
    step's output h^(k) (B, T, D), and the router's g^(k) (B, T), FP32, of
    every step but the last."""

    def __init__(self, states, gates):
        self.states, self.gates = states, gates


def mixture(states, gates):
    """sum_k p_exit^(k) h^(k) (the module's docstring), in FP32, returned
    in the states' dtype."""
    return sum(weight[..., None] * h.float() for weight, h in zip(exits(gates), states)).to(states[-1].dtype)


def exits(gates):
    """p_exit^(k) of every step (K, B, T), FP32, from the gates of every step but the last."""
    reach, found = torch.ones_like(gates[0]), []
    for g in gates:
        found.append(reach * (1 - g))
        reach = reach * g
    return torch.stack(found + [reach])
