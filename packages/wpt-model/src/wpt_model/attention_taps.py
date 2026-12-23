"""The taps of an attention layer's weights (attention.py, taps.py),
recomputed here in PyTorch from the queries and the table the layer read,
only when a listening wants them: the kernels that compute the layer's
output keep no weights, and the output stays theirs. Their agreement with the
Triton kernels' weights on a GPU is not checked.

    entropy   (B, T, H) each query head's entropy, in nats, of its weights over every column it
              reads: the table's rows, its own key in a loop KV pass, the sink
    rows      (B, T) the columns each query reads: the entropy is at most their log
    sink      (B, T, H) the sink's weight, in a layer with a sink
    parallax  (B, T, H) in a Parallax layer, the size (L1) of the probe's correction of the
              weights; the entropy is the uncorrected weights', since corrected ones may be
              below zero
    weights   (B, T, H, N) each query head's weight on each of the table's N rows (the sink's
              and a loop KV pass's own key left out): the last T rows hold the pass's tokens,
              in order, those before them what came earlier (a window layer's rows before
              the text's start weigh 0). Uncorrected, as the entropy's; kept only when it
              is wanted itself, as it is T times the size of the others

The weights are the softmax's of the scaled scores plus the forget gate's
bias, or with Softpick its weights, whose entropy is that of the weights
divided by their sum (they may sum to less than 1). A block of queries at a
time, so memory holds about BLOCK_VALUES scores.
"""

import torch

from . import softpick as picked
from .taps import tap, wanted

NAMES = ("entropy", "rows", "sink", "parallax", "weights")
BLOCK_VALUES = 1 << 24


@torch.no_grad()
def weigh(module, q, k, rows, positions, scale, sink=None, window=None, chosen=None, own_k=None, forget=None,
          probe=None, softpick=False):
    """Taps module's weights (the module's docstring). q (B, T, H, c), k (B,
    N, c) the table's keys; rows (T,) or (B, T), each query's own row in
    the table, and positions (T,) or (B, T), its place in its text: no
    query reads a row before its text. window: the rows each query reads
    back from its own, itself included, or None for every row up to its
    own. chosen (B, T, K): more rows each query reads, -1 for none, or None.
    own_k (B, T, c): each query's own key, read in place of its own row, or
    None. sink (H,), forget (c at the table's rows, (B, N, H)), probe (B, T,
    H, c), softpick: as the layer reads them."""
    B, T, H, _ = q.shape
    N = k.shape[1]
    rows, positions = rows.expand(B, T), positions.expand(B, T)
    first = (rows - positions).clamp(min=0)  # the row of the text's first token
    last = rows - int(own_k is not None)
    low = first if window is None else torch.maximum(first, rows - window + 1)
    q, k = q.float(), k.float()
    ck = None if forget is None else forget.float()
    cq = None if ck is None else ck.gather(1, rows.clamp(max=N - 1)[..., None].expand(B, T, H))
    columns = torch.arange(N, device=q.device)
    found = {name: [] for name in NAMES}
    whole = wanted(module, "weights")
    step = max(1, BLOCK_VALUES // (B * H * max(N, 1)))
    for start in range(0, T, step):
        part = slice(start, start + step)
        z = torch.einsum("brhc,bnc->brhn", q[:, part], k) * scale
        if ck is not None:
            z = z + (cq[:, part, :, None] - ck.transpose(1, 2)[:, None])
        seen = (columns >= low[:, part, None]) & (columns <= last[:, part, None])  # (B, R, N)
        if chosen is not None:
            picks = chosen[:, part]
            counts = torch.zeros(seen.shape, dtype=torch.int32, device=q.device)
            seen = seen | (counts.scatter_add_(-1, picks.clamp(min=0), (picks >= 0).int()) > 0)
        z = z.masked_fill(~seen[:, :, None], float("-inf"))
        extra = []
        if own_k is not None:
            extra.append(torch.einsum("brhc,brc->brh", q[:, part], own_k[:, part].float()) * scale)
        if sink is not None:
            extra.append(sink.float().expand(*z.shape[:3]))
        weights = torch.cat([z] + [one[..., None] for one in extra], -1)
        if softpick:
            weights = picked.parts(weights)[0]
            spread = weights / weights.sum(-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
        else:
            weights = weights.softmax(-1)
            spread = weights
        found["entropy"].append(-torch.where(spread > 0, spread * spread.log(), 0.0).sum(-1))
        found["rows"].append(seen.sum(-1) + len(extra))
        if whole:
            found["weights"].append(weights[..., :N])
        if sink is not None:
            found["sink"].append(weights[..., -1])
        if probe is not None:
            r = torch.einsum("brhc,bnc->brhn", probe[:, part].float(), k)
            p = weights[..., :N]
            R = (p * r).sum(-1)
            size = (p * (R[..., None] - r)).abs().sum(-1)
            found["parallax"].append(size if sink is None else size + (weights[..., -1] * R).abs())
    for name, values in found.items():
        if values:
            tap(module, name, torch.cat(values, 1))
