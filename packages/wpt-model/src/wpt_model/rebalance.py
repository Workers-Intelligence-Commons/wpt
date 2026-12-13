"""Weight Scale Rebalancing (UDV-Rebalance, Hou, Graham and Yurtsever,
arXiv 2611.32866), with ModelConfig.rebalance: a diagonal of scales D
between two weight matrices that follow each other, U then V, and a
rebalancing after the optimizer's steps that pins each of U's rows (each
inner unit's input weights) and each of V's columns (its output weights)
to a fixed norm, the norm it takes off moved into D. U and V then keep the
directions, D the magnitudes, and the optimizer only turns directions:
the part of an update that would grow or shrink a unit goes into D.

The pairs (the paper's Section 3, as WPT's layers have them):

- each attention's values and output projection, D between the heads'
  outputs and the output projection, one scale for each dimension of each
  head it reads (out_scale; the paper's per-head (W_v, W_o) pairs). The
  one key-value head's values are shared by every head, and an exact
  layer's by the sparse layers after it: a value dimension's scale goes
  into that dimension of every head of every layer that reads it. The
  attention is linear in the values and the sigmoid gate multiplies each
  dimension, so the pair is rebalanced exactly, the model's function
  unchanged;
- each SiTU-GLU feed-forward block (the shared experts, every routed
  expert, the multi-token prediction block's): its gate and its up
  projections are two U, each with a D before the activation (gate_scale,
  up_scale; the paper's SwiGLU form, its Section F.3), and its down
  projection is V. SiTU-GLU is not positively homogeneous, so V's columns
  are pinned and the scale taken off them is dropped (the paper's rule
  for GELU), which changes the function a little at each rebalancing.

Not paired: the queries and keys, which every attention layer normalizes
by RMSNorm (QK-norm), which would undo any scale D gave them (the paper
leaves QK-norm out for that reason, its Section F.5); the Gated DeltaNet
layers; the latent projections of the routed experts, an RMSNorm between
them; the vocabulary tables, routers, Engram, norms.

The norm (a choice of WPT's): each row or column is pinned at the norm it
has on average at the start, the start draw's RMS 1 / sqrt(3 fan_in), times
the parametrization's start (transfer.rule), where the paper pins every
entry's RMS at a fixed alpha = 0.01. With NorMuon, whose update has a fixed
RMS, the step a factor takes relative to its size is then the reference's
at the order's rate, so a trial at the order's rates compares with it; the
paper's alpha with WPT's rates would make every step several times larger.

When (the paper's Algorithm 2): once when the model is built, then after
every rebalance_every updates of training (wpt_training's by-part
optimizer; the paper: every update). A pair one of whose factors a step
locks is left as it is.

D gets no gradient: it changes only by rebalancing, and D's only bound is
the weight decay of the factors, which the next rebalancing moves into D
(a decoupled form of the paper's penalty, its Eq. 2, on D through the
factors). The weight decay of a feed-forward block's gate and up
projections is doubled (rates), since its down projection's decay is
dropped with its scale, so that every D decays alike (the paper's factor 2
of R_ffn).

The paper's rate rule (its Eq. 3), with rebalance_rate C above 0: a
factor W of a pair d wide outside and r wide inside (r scales in its D)
trains at C ||W||_F / d with AdamW, whatever the order's rate; NorMuon's
update has an RMS of UPDATE_RMS times its rate, where AdamW's is about 0.2
times its rate (the paper's conversion to other optimizers), so the rate
is 0.2 / UPDATE_RMS times that, and the schedule multiplies it as every
rate. ||W||_F is the pinned norm, so the relative step of a factor is 0.2
C sqrt(r / d), whatever the width: the rule replaces the parametrization's
rate for those factors. The paper's C is 0.0217, fit on vision models with
AdamW.

At inference, merge folds every D into its U or V: the same function with
plain weights and a config without rebalance (checkpoint.load_model).
"""

import math
from dataclasses import replace

import torch
import torch.nn as nn

from . import transfer
from .attention import ExactAttention, SparseAttention, WindowAttention
from .experts import ExpertPool, Experts
from .layers import FeedForward, rescaled
from .optimizer import UPDATE_RMS

ADAMW_RMS = 0.2  # an AdamW update's RMS for a rate of 1, the paper's conversion of rates to other optimizers


def _start_rms(config, weight):
    """The RMS of a matrix's entries at the start: 1 / sqrt(3 fan_in), its
    uniform draw's, times the parametrization's start."""
    shape = tuple(weight.shape)
    return transfer.rule(config, "matrix", None, shape).start / math.sqrt(3 * shape[-1])


def _rows(config, weight):
    """Pins each row of weight (..., rows, columns) at its start norm, in
    place: each row's norm over that norm, (..., rows)."""
    target = _start_rms(config, weight) * math.sqrt(weight.shape[-1])
    s = weight.float().norm(dim=-1).clamp_min(1e-30) / target
    weight.copy_(weight / s[..., None].to(weight.dtype))
    return s


def _columns(config, weight):
    """Pins each column of weight (..., rows, columns) at its start norm, in
    place: each column's norm over that norm, (..., columns)."""
    target = _start_rms(config, weight) * math.sqrt(weight.shape[-2])
    s = weight.float().norm(dim=-2).clamp_min(1e-30) / target
    weight.copy_(weight / s[..., None, :].to(weight.dtype))
    return s


def _feed_forwards(model):
    """Every module whose gate and up projections have scales: the
    FeedForward blocks, and those that hold routed experts' weights."""
    return [m for m in model.modules() if isinstance(m, (FeedForward, Experts, ExpertPool))
            and getattr(m, "gate_scale", None) is not None]


def _weights(block):
    """(gate, up, down) weights of a FeedForward block or of stacked routed experts."""
    if isinstance(block, FeedForward):
        return block.gate.weight, block.up.weight, block.down.weight
    return block.w_gate, block.w_up, block.w_down


def _attentions(model):
    """[(the module whose values are paired, the attention layers that read
    them)]: each window layer and the multi-token prediction block's with
    itself, each exact layer with itself and the sparse layers after it."""
    found = []
    for layer in model.layers:
        attention = layer.attention
        if getattr(attention, "out_scale", None) is None:
            continue
        if isinstance(attention, SparseAttention):
            found[-1][1].append(attention)
        elif isinstance(attention, (WindowAttention, ExactAttention)):
            found.append((attention, [attention]))
    if getattr(model.mtp.attention, "out_scale", None) is not None:
        found.append((model.mtp.attention, [model.mtp.attention]))
    return found


def _trained(*weights):
    return all(w.requires_grad for w in weights)


@torch.no_grad()
def rebalance(model):
    """Pins every pair's factors and moves their norms into the scales
    between them (the module's docstring), in place; a pair one of whose
    factors a step locks is left as it is."""
    config = model.config
    for block in _feed_forwards(model):
        gate, up, down = _weights(block)
        if not _trained(gate, up, down):
            continue
        block.gate_scale.mul_(_rows(config, gate))
        block.up_scale.mul_(_rows(config, up))
        _columns(config, down)  # its scale cannot cross the activation: dropped
    for source, readers in _attentions(model):
        if not _trained(source.v.weight, *(reader.out.weight for reader in readers)):
            continue
        s = _rows(config, source.v.weight)  # one per value dimension, which every head of every reader reads
        for reader in readers:
            reader.out_scale.view(-1, len(s)).mul_(s)
            reader.out_scale.mul_(_columns(config, reader.out.weight))


@torch.no_grad()
def merge(model):
    """Folds every scale into its weights and drops the scales: the same
    function with plain weights, the model's config without rebalance."""
    for block in _feed_forwards(model):
        gate, up, _ = _weights(block)
        gate.copy_(rescaled(gate, block.gate_scale, -2))
        up.copy_(rescaled(up, block.up_scale, -2))
        block.gate_scale = block.up_scale = None
    for _, readers in _attentions(model):
        for reader in readers:
            reader.out.weight.copy_(rescaled(reader.out.weight, reader.out_scale, -1))
            reader.out_scale = None
    model.config = replace(model.config, rebalance=False)


def _factors(model):
    """(weight, outer width d, inner width r, whether its decay doubles) of
    every factor of a pair; a stack of routed experts' weights is a stack
    of factors of one shape."""
    for block in _feed_forwards(model):
        gate, up, down = _weights(block)
        d, r = gate.shape[-1], gate.shape[-2]
        yield from ((gate, d, r, True), (up, d, r, True), (down, d, r, False))
    for source, readers in _attentions(model):
        d, r = readers[0].out.weight.shape
        yield source.v.weight, d, r, False
        for reader in readers:
            yield reader.out.weight, d, r, False


def scales(model, roles, base, constant, lr):
    """{id(parameter): (rate, weight decay, epsilon)} of NorMuonAdamW for
    the parameters of roles: base's (transfer.scales; None, every one 1),
    with each pair's factors' changed: a feed-forward block's gate and up
    decay doubled, and with constant C above 0 the paper's rate rule in
    place of the rate, a share of the order's rate lr (the module's
    docstring)."""
    found = dict(base) if base is not None else {id(p): (1.0, 1.0, 1.0) for _, p, _, _ in roles}
    for weight, d, r, doubles in _factors(model):
        if id(weight) not in found:
            continue
        rate, decay, eps = found[id(weight)]
        if constant:  # C ||W||_F / d, the pinned ||W||_F of one matrix being its RMS times sqrt(its entries)
            norm = _start_rms(model.config, weight) * math.sqrt(weight.shape[-2] * weight.shape[-1])
            rate = ADAMW_RMS / UPDATE_RMS * constant * norm / d / lr
        found[id(weight)] = (rate, 2 * decay if doubles else decay, eps)
    return found
