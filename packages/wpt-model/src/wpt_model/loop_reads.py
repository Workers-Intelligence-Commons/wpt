"""How the passes of a loop read each other, after Inkling 2 Mini (Thinking
Machines, 2026; Goodfire's reading of it, "Interpreting Inkling 2 Mini",
appendix) and FERN ("Eliminating Implicit Clocks in Looped Language
Models"). Each part is a setting of ModelConfig, off by default; the model
(model.py) runs them.

A gate (LoopGate) takes x, what a pass would read, and m, a message from
the pass before: z = P [RMSNorm(x); RMSNorm(m)], of the bottleneck's width,
then x' = (1 - tanh(F z)) x + tanh(G z) m. F and G start at zero, so every
gate starts closed (x' = x): a looping model starts as each pass reading
what it would read without the message, and learns how much to take.

A reader (Reader) makes m from the pass before, given as its sources side
by side (n, B, T, D): its output alone (n = 1), or with loop_blocks its
block sums, each the sum of one group of residual_groups' sublayer outputs
in the loop, from zero (with loop_history, those of every earlier pass),
mixed as m = sum_j softmax_j(u . v̂_j / sqrt(D)) v_j, v̂_j = v_j / RMS(v_j),
u the reader's query, which starts at zero (a plain average). With
loop_normed, the mix is of the v̂_j, Inkling's, so m's scale is bounded
whatever the passes' norms; without it, of the v_j as they are.

A normed message joins what it is mixed into at that one's RMS (joined):
it brings no scale of its own, and the gate's x keeps its scale, which the
layers read (Engram adds to a sublayer's input before its RMSNorm). Inkling
mixes two unit-scale vectors; here x is what Attention Residuals or the
loop gives, at its own scale.

With loop_message, each pass after the first starts from h0 through one
gate (model.py). With loop_reads, from the second pass on, each looped
sublayer's input h goes through a reader and a gate of its own (LoopRead):
h' = gate(h, joined(reader(pass before), h)), the gate closed giving h
itself. Inkling gives a looped layer four reads, for its attention's
queries, keys and values and for its experts; here the attention makes its
queries, keys and values from one input, so they share one read, and a
looped layer has two. The reads are shared by every pass: nothing in them
says which pass it is.

Passes holds one forward pass's reads across the passes: the pass
before's sources, and this pass's block sums as its sublayers complete
them. With loop_history, the sources of every earlier pass, side by side
(InfiLoop, "Scaling to Tens of Thousands of Test-Time Iterations with
Loop-Native Attention Residuals", https://arxiv.org/abs/2610.11570): the
reader's softmax is then attention over the passes' block sums, a
content-scored mix of the whole history, and the gate stays each token's
step size. The reader has the same parameters whatever the number of
sources, so the passes it mixes need not be the number it trained on.
The block sums are summed here from the sublayers' outputs, apart from
the sums of Attention Residuals or the streams of Multi-Gate Residuals, so
they are the same whichever links the sublayers. With residual_groups at its
full form, each looped sublayer's output is a block of its own, where
Inkling's blocks each sum 6 layers.

anchored is FERN's anchor (loop_anchor): what a pass starts from, h0,
RMS-normalized with no learned scale, so no pass's start carries the scale
the passes before gave it.

draw is loop_draw's choice of how many passes an update of training runs,
a function of the update's number alone, so every process draws the same;
scheduled is loop_schedule's, read off the schedule by the update's number.

Everything here runs in FP32 and in PyTorch, on every device: no kernel
covers it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import EPS
from .taps import tap


def normed(x):
    """x / RMS(x) over the last dimension, with no learned scale, in FP32."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def anchored(h0):
    """FERN's anchor: h0 RMS-normalized, in h0's dtype."""
    return normed(h0).to(h0.dtype)


def draw(weights, update):
    """The number of passes, from 1, of training's update number `update`
    under loop_draw's weights: a draw seeded by the update alone."""
    generator = torch.Generator().manual_seed(int(update))
    return 1 + torch.multinomial(torch.tensor(weights, dtype=torch.float64), 1, generator=generator).item()


def scheduled(schedule, update):
    """The number of passes of training's update number `update` (from 0)
    under loop_schedule's (passes, updates) pairs: the first pair's for its
    updates, then the next's, the last pair's for every update after them."""
    for passes, updates in schedule:
        if update < updates:
            return passes
        update -= updates
    return schedule[-1][0]


class LoopGate(nn.Module):
    """A gate of the loop (the module's docstring): x' = (1 - tanh(F z)) x
    + tanh(G z) m, z = P [RMSNorm(x); RMSNorm(m)], F and G at zero at the
    start. Computed in FP32.

    Taps (taps.py), at each call: kept, 1 - tanh(F z), and taken,
    tanh(G z), FP32, of x's shape ((n, B, T, D) with loop_streams)."""

    def __init__(self, width: int, bottleneck: int):
        super().__init__()
        self.x_norm, self.m_norm = nn.RMSNorm(width, eps=EPS), nn.RMSNorm(width, eps=EPS)
        self.p = nn.Linear(2 * width, bottleneck, bias=False)
        self.f, self.g = nn.Linear(bottleneck, width, bias=False), nn.Linear(bottleneck, width, bias=False)
        nn.init.zeros_(self.f.weight)
        nn.init.zeros_(self.g.weight)

    def forward(self, x, m):
        x32, m32 = x.float(), m.float()
        z = self.p(torch.cat([self.x_norm(x32), self.m_norm(m32)], -1).to(self.p.weight.dtype)).float()
        kept = 1 - torch.tanh(F.linear(z, self.f.weight.float()))
        taken = torch.tanh(F.linear(z, self.g.weight.float()))
        tap(self, "kept", kept)
        tap(self, "taken", taken)
        return (kept * x32 + taken * m32).to(x.dtype)


class Reader(nn.Module):
    """The message m (B, T, D), FP32, a reader makes from the pass before's
    sources (n, B, T, D): with blocks, their mix by its query (which it then
    holds); else the one source, the output. normed: of the sources
    RMS-normalized."""

    def __init__(self, width: int, blocks: bool, normed: bool):
        super().__init__()
        self.normed = normed
        self.query = nn.Parameter(torch.zeros(width)) if blocks else None

    def forward(self, before):
        before = before.float()
        unit = normed(before) if self.normed or self.query is not None else None
        values = unit if self.normed else before
        if self.query is None:
            return values[0]
        weights = (torch.einsum("nbtd,d->nbt", unit, self.query.float()) / unit.shape[-1] ** 0.5).softmax(0)
        return torch.einsum("nbt,nbtd->btd", weights, values)


def joined(m, x, normed_message):
    """The message m as it joins x in a gate: a normed message brought to
    x's RMS, so that it carries no scale of its own and keeps the scale of
    what it joins; else m as it is."""
    if not normed_message:
        return m
    x = x.float()
    return m * torch.sqrt(x.square().mean(-1, keepdim=True) + EPS)


class LoopRead(nn.Module):
    """One looped sublayer's read of the pass before (loop_reads): its
    input h -> gate(h, joined(reader(before), h)), in h's dtype."""

    def __init__(self, width: int, bottleneck: int, blocks: bool, normed: bool):
        super().__init__()
        self.read = Reader(width, blocks, normed)
        self.gate = LoopGate(width, bottleneck)

    def forward(self, h, before):
        return self.gate(h, joined(self.read(before), h, self.read.normed))


class Passes:
    """One forward pass's reads across the passes of the loop: reads, the
    LoopRead of each looped sublayer in order, or None without loop_reads;
    ends, for each sublayer whether it ends its block (ModelConfig.loop_ends);
    blocks, whether the pass before is given as its block sums rather than
    its output; history, whether what is read is every earlier pass's
    sources side by side (loop_history) rather than the pass before's."""

    def __init__(self, reads, ends, blocks, history=False):
        self.reads, self.ends, self.blocks, self.history = reads, ends, blocks, history
        self.before = None  # what is read: the pass before's sources (n, B, T, D), or with history every earlier
        # pass's; None in the first pass
        self.earlier = []  # with history, each earlier pass's sources
        self.done, self.partial = [], None  # this pass's complete block sums, and the current one so far

    def read(self, j, h):
        """Sublayer j's input h, as its read of the pass before gives it."""
        if self.reads is None or self.before is None:
            return h
        return self.reads[j](h, self.before)

    def output(self, j, out):
        """Sublayer j's output joins its block's sum."""
        if self.blocks:
            self.partial = out if self.partial is None else self.partial + out
            if self.ends[j]:
                self.done.append(self.partial)
                self.partial = None

    def again(self, j, out):
        """Sublayer j's output of a second run (edits.TWICE), scaled by its
        opening already (model._join), joins the block sum held open, else
        the last one closed: the block its layer's last sublayer joined."""
        if self.blocks:
            if self.partial is not None:
                self.partial = self.partial + out
            else:
                self.done[-1] = self.done[-1] + out

    def revise(self, g, u):
        """HelixLoop Local (arXiv 2612.24497, Eq. 2a): retroactively scales
        each block sum written in this pass by g and adds u to the last one."""
        if self.blocks and self.done:
            self.done = [b * g.to(b.dtype) for b in self.done]
            self.done[-1] = self.done[-1] + u.to(self.done[-1].dtype)

    def turn(self, out):
        """The pass whose output is out ends: it becomes the pass before.
        Returns what the next pass reads (n, B, T, D): its sources, or with
        history those of every pass so far, the oldest first."""
        sources = torch.stack(self.done) if self.blocks else out[None]
        if self.history:
            self.earlier.append(sources)
            sources = torch.cat(self.earlier)
        self.before = sources
        self.done, self.partial = [], None
        return self.before
