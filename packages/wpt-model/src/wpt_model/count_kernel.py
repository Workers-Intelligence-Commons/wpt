"""The quantile-balancing histogram of a routed layer (experts.Experts._count),
as one Triton kernel: the bins of the scores and their additions into the
histogram in one pass, with no intermediate tensor."""

import torch
import triton
import triton.language as tl

BLOCK_ROWS = 8


@triton.jit
def _count_kernel(s_ptr, cutoff_ptr, bias_ptr, start_ptr, hist_ptr, rows, slots, BINS: tl.constexpr,
                  WINDOW: tl.constexpr, BR: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BR + tl.arange(0, BR)
    j = tl.arange(0, BS)
    rmask = r < rows
    mask = rmask[:, None] & (j[None, :] < slots)
    load_mask = mask
    s = tl.load(s_ptr + r[:, None] * slots + j[None, :], mask=load_mask, other=0.0).to(tl.float32)
    cutoff = tl.load(cutoff_ptr + r, mask=rmask, other=0.0)
    bias = tl.load(bias_ptr + r[:, None] * slots + j[None, :], mask=load_mask, other=0.0).to(tl.float32)
    start = tl.load(start_ptr + r, mask=rmask, other=0)
    offset = s - cutoff[:, None] + bias
    bins = tl.floor((offset + WINDOW) * (BINS / (2.0 * WINDOW))).to(tl.int64)
    bins = tl.minimum(tl.maximum(bins, 0), BINS - 1)
    at = (start[:, None] + j[None, :]) * BINS + bins
    tl.atomic_add(hist_ptr + at, 1, mask=mask, sem="relaxed")


def count(s, cutoff, bias, start, histogram, bins, window):
    """Add the histogram's counts of the bins of s (rows, slots) - cutoff +
    bias at each row's group start, into histogram (groups * slots, bins).
    bins and window are experts.BINS and experts.WINDOW."""
    rows, slots = s.shape
    s, cutoff, bias = s.contiguous(), cutoff.contiguous(), bias.contiguous()
    start = start.reshape(rows).contiguous()
    bs = triton.next_power_of_2(slots)
    grid = (triton.cdiv(rows, BLOCK_ROWS),)
    _count_kernel[grid](s, cutoff, bias, start, histogram.view(-1), rows, slots, BINS=bins, WINDOW=window,
                        BR=BLOCK_ROWS, BS=bs, num_warps=4)
