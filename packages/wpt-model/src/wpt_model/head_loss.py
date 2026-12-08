"""The output head and its summed cross-entropy in one pass, gradients
included: the forward pass takes the tokens a
chunk at a time and computes their scores, then in one Triton kernel
their losses and, in place of the scores, their gradient, then the
gradients of the chunk's hidden states and of the head weight, which the
backward pass only scales by the incoming gradient. The head weight is
cast once to the hidden states' dtype, each chunk's weight gradient is
one product in that dtype, as autocast gives any weight's, and the chunks'
add up in one FP32 sum as they come: memory holds that sum, not a
gradient of the whole weight per chunk. Nothing waits on the host, so a
CUDA graph can record it (model.py).

The kernel takes one token's row of scores per program, in blocks of
BLOCK: a first pass keeps a running maximum and sum of exponentials in
FP32, which give the row's log-sum-exp, and a second pass writes each
score's gradient, softmax minus the target's one, in the scores' dtype.
The second pass reads the row again from the GPU's cache, where the first
pass has just left it, so the scores cross the GPU's memory about once
each way: the cost of a kernel bound by its memory traffic. A target of
-100 counts for nothing, as in F.cross_entropy: a loss and a gradient of
0. With a cap c above 0, each score z is read as c·tanh(z/c), the head's
soft cap (model.Head), and its gradient is multiplied by that function's
slope, 1 - tanh(z/c)². With sigsoftmax, each score y, capped first, is
read as y + log σ(y), and its gradient multiplied by that function's
slope, 2 - σ(y). BLOCK and WARPS are a first choice measured on an RTX 5080 laptop GPU
(sm_120) at 4,096 tokens and 32,768 scores each, where blocks of 8,192 to
32,768 and 8 to 32 warps tie; they are open to review on an H100 (sm_90).
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

BLOCK = 8192  # scores per block of a row
WARPS = 8  # warps per row
LOG2E = tl.constexpr(1.4426950408889634)  # the kernel works in base 2, for exp2
LN2 = tl.constexpr(0.6931471805599453)
IGNORED = tl.constexpr(-100)  # F.cross_entropy's ignore_index


@triton.jit
def _tanh(u):
    """tanh(u) from exp: 1 - 2/(e^(2u) + 1), which stays within ±1 for any u."""
    return 1.0 - 2.0 / (tl.exp(2.0 * u) + 1.0)


@triton.jit
def _logsigmoid(y):
    """log σ(y) = min(y, 0) - log(1 + e^-|y|), finite for any y."""
    return tl.minimum(y, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(y)))


@triton.jit
def _loss_kernel(scores_ptr, targets_ptr, losses_ptr, V, cap, BLOCK: tl.constexpr, CAPPED: tl.constexpr,
                 SIGSOFT: tl.constexpr):
    """One row's loss into losses_ptr, and its scores (V,) replaced by
    their gradient."""
    row = tl.program_id(0).to(tl.int64)
    scores = scores_ptr + row * V
    target = tl.load(targets_ptr + row)
    kept = target != IGNORED
    # read before the first loop: its reductions order this load before the docks below
    x_target = tl.load(scores + target, mask=kept, other=0.0).to(tl.float32)
    if CAPPED:
        x_target = cap * _tanh(x_target / cap)
    if SIGSOFT:
        x_target = x_target + _logsigmoid(x_target)
    x_target = x_target * LOG2E
    columns = tl.arange(0, BLOCK)
    top = tl.full([BLOCK], float("-inf"), tl.float32)  # each column's running maximum, and the sum below it
    total = tl.zeros([BLOCK], tl.float32)
    for v0 in range(0, V, BLOCK):
        x = tl.load(scores + v0 + columns, mask=v0 + columns < V, other=0.0).to(tl.float32)
        if CAPPED:
            x = cap * _tanh(x / cap)
        if SIGSOFT:
            x = x + _logsigmoid(x)
        x = tl.where(v0 + columns < V, x * LOG2E, float("-inf"))
        higher = tl.maximum(top, x)
        safe = tl.where(higher == float("-inf"), 0.0, higher)  # a column past V: no score yet, and none to add
        total = total * tl.exp2(top - safe) + tl.exp2(x - safe)
        top = higher
    best = tl.max(top, 0)
    lse = best + tl.log2(tl.sum(total * tl.exp2(top - best), 0))
    for v0 in range(0, V, BLOCK):
        v = v0 + columns
        x = tl.load(scores + v, mask=v < V, other=0.0).to(tl.float32)
        if CAPPED:
            th = _tanh(x / cap)
            x = cap * th
        if SIGSOFT:
            ls = _logsigmoid(x)
            slope = 2.0 - tl.exp(ls)  # sigsoftmax's slope, 2 - σ(y)
            x = x + ls
        gradient = tl.exp2(x * LOG2E - lse) - (v == target).to(tl.float32)
        if SIGSOFT:
            gradient = gradient * slope
        if CAPPED:
            gradient = gradient * (1.0 - th * th)  # the cap's slope
        tl.store(scores + v, tl.where(kept, gradient, 0.0).to(scores_ptr.dtype.element_ty), mask=v < V)
    tl.store(losses_ptr + row, tl.where(kept, (lse - x_target) * LN2, 0.0))


class _HeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, targets, weight, chunk, cap, sigsoftmax):
        hidden, targets = hidden.contiguous(), targets.contiguous()
        cast = weight.to(hidden.dtype)
        d_hidden = torch.empty_like(hidden)
        d_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
        total = 0
        for a in range(0, len(targets), chunk):
            part = hidden[a:a + chunk]
            scores = F.linear(part, cast)
            rows, V = scores.shape
            losses = torch.empty(rows, dtype=torch.float32, device=hidden.device)
            # the losses, and in place of the scores their gradient
            _loss_kernel[(rows,)](scores, targets[a:a + chunk], losses, V, float(cap or 1.0),
                                  BLOCK=min(BLOCK, triton.next_power_of_2(V)), CAPPED=bool(cap),
                                  SIGSOFT=bool(sigsoftmax), num_warps=WARPS)
            torch.matmul(scores, cast, out=d_hidden[a:a + chunk])
            d_weight += scores.t() @ part
            total = total + losses.sum()
        ctx.save_for_backward(d_hidden, d_weight)
        ctx.dtype = weight.dtype
        return total if torch.is_tensor(total) else hidden.new_zeros((), dtype=torch.float32)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        d_hidden, d_weight = ctx.saved_tensors
        return d_hidden.mul_(grad), None, d_weight.mul_(grad).to(ctx.dtype), None, None, None


class _MixtureLoss(torch.autograd.Function):
    """The same for a mixture of softmaxes: facets (m, K, d_model), each
    read through weight, and prior (m, K), the facets' log-weights. A
    token's loss is -log sum_k exp(prior_k - loss_k), loss_k its facet's
    own cross-entropy, which the kernel gives with that facet's gradient
    softmax - one-hot; the mixture's gradient of facet k's scores is that
    gradient times r_k, the facet's share of the target's probability,
    softmax_k(prior_k - loss_k), and its gradient of prior_k is -r_k."""

    @staticmethod
    def forward(ctx, facets, prior, targets, weight, chunk, cap, sigsoftmax):
        facets, targets = facets.contiguous(), targets.contiguous()
        m, K, D = facets.shape
        cast = weight.to(facets.dtype)
        d_facets = torch.empty_like(facets)
        d_prior = torch.empty(prior.shape, dtype=torch.float32, device=prior.device)
        d_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
        total = facets.new_zeros((), dtype=torch.float32)
        for a in range(0, m, chunk):
            part = facets[a:a + chunk].reshape(-1, D)  # a row per token and facet
            kept = targets[a:a + chunk] != -100
            scores = F.linear(part, cast)
            rows, V = scores.shape
            losses = torch.empty(rows, dtype=torch.float32, device=facets.device)
            _loss_kernel[(rows,)](scores, targets[a:a + chunk].repeat_interleave(K), losses, V, float(cap or 1.0),
                                  BLOCK=min(BLOCK, triton.next_power_of_2(V)), CAPPED=bool(cap),
                                  SIGSOFT=bool(sigsoftmax), num_warps=WARPS)
            joint = prior[a:a + chunk].float() - losses.view(-1, K)
            share = torch.softmax(joint, -1) * kept[:, None]
            total = total - (torch.logsumexp(joint, -1) * kept).sum()
            scores.mul_(share.reshape(-1, 1).to(scores.dtype))
            d_facets[a:a + chunk] = (scores @ cast).view(-1, K, D)
            d_weight += scores.t() @ part
            d_prior[a:a + chunk] = -share
        ctx.save_for_backward(d_facets, d_prior, d_weight)
        ctx.dtypes = prior.dtype, weight.dtype
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        d_facets, d_prior, d_weight = ctx.saved_tensors
        return (d_facets.mul_(grad), d_prior.mul_(grad).to(ctx.dtypes[0]), None,
                d_weight.mul_(grad).to(ctx.dtypes[1]), None, None, None)


def mixture_loss(facets, prior, targets, weight, chunk=None, cap=0.0, sigsoftmax=False):
    """The summed cross-entropy of a mixture of softmaxes (model.Head with
    facets): facets (m, K, d_model) read through weight, mixed by the
    log-weights prior (m, K), against targets (m,), `chunk` tokens at a
    time."""
    return _MixtureLoss.apply(facets, prior, targets, weight, chunk or max(1, len(targets)), cap, sigsoftmax)


def head_loss(hidden, targets, weight, chunk=None, cap=0.0, sigsoftmax=False):
    """The summed cross-entropy of the scores hidden (m, d_model) @ weight^T,
    soft-capped at cap when above 0, then through sigsoftmax when asked
    (model.Head), against targets (m,), in hidden's
    dtype, `chunk` tokens at a time (all at once when None); weight is cast
    to that dtype, and its gradient comes back in its own."""
    return _HeadLoss.apply(hidden, targets, weight, chunk or max(1, len(targets)), cap, sigsoftmax)
