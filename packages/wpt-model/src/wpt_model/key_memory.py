"""A memory layer of product keys (arXiv 1907.05242, at scale 2412.09764):
a table of N = n² value rows that the experts sublayer's input reads by
its meaning, beside the experts. Each of HEADS heads makes a query from
that input, splits it in two halves, scores each half against its own n
half-keys, keeps the TOP best of each, scores the TOP² pairs by the sum of
their halves' scores and keeps the TOP best pairs: row i·n + j for half-key
i and half-key j. The rows' values, weighted by a softmax of their scores,
are summed over every head, gated by SiLU of the input and projected back
to the width; the projection starts at zero, so the layer starts as
nothing.

A token reads HEADS × TOP rows whatever N, so its compute grows with n
(its half-keys) and not with N, while the table holds N × d_model numbers:
like Engram's tables, the parameters held grow without the compute. Unlike
them its rows are chosen by what the layers computed, not by the last
tokens' ids, so a row answers a context, not an N-gram. Nothing is kept
from a token to the next, so a cache holds nothing of it."""

import torch
import torch.nn as nn
import torch.nn.functional as F

HEADS = 4  # queries per token, each with its own half-keys; they share the values
TOP = 16  # half-keys kept on each side, and rows kept, per head


class KeyMemory(nn.Module):
    def __init__(self, config):
        super().__init__()
        D, N = config.d_model, config.key_memory_rows
        self.n = round(N ** 0.5)
        half = D // 2
        self.query = nn.Linear(D, HEADS * 2 * half, bias=False)
        self.keys = nn.Parameter(torch.randn(HEADS, 2, self.n, half) * half ** -0.5)
        self.values = nn.Parameter(torch.randn(N, D) * D ** -0.5)
        self.gate = nn.Linear(D, D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        nn.init.zeros_(self.out.weight)  # the layer starts as nothing

    def forward(self, x):
        """x (B, T, D), the experts sublayer's normalized input -> what the
        memory adds to the sublayer's output (B, T, D)."""
        shape, D = x.shape, x.shape[-1]
        flat = x.reshape(-1, D)
        m, n = len(flat), self.n
        q = F.rms_norm(self.query(flat).view(m, HEADS, 2, D // 2), (D // 2,))
        scores = torch.einsum("mhsd,hsnd->mhsn", q, self.keys.to(q.dtype))  # each half against its half-keys
        best, index = scores.float().topk(TOP, -1)  # (m, HEADS, 2, TOP)
        pairs = (best[:, :, 0, :, None] + best[:, :, 1, None, :]).flatten(-2)  # (m, HEADS, TOP²)
        chosen, pair = pairs.topk(TOP, -1)
        rows = index[:, :, 0].gather(-1, pair // TOP) * n + index[:, :, 1].gather(-1, pair % TOP)
        weights = torch.softmax(chosen, -1)  # each head's rows; the heads add up
        read = F.embedding_bag(rows.view(m, -1), self.values, mode="sum",
                               per_sample_weights=weights.view(m, -1).to(self.values.dtype))
        return self.out(read.to(x.dtype) * F.silu(self.gate(flat))).view(shape)
