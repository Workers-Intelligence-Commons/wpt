"""Softpick, the rectified softmax (arXiv 2504.20966), in place of the
attention's softmax when ModelConfig.softpick is on. A query's weight of
column i, of scaled score x_i, is

    s_i = ReLU(e^(x_i - m) - e^-m) / (sum_j |e^(x_j - m) - e^-m| + EPS),

the paper's Eq. 2, its stable form of ReLU(e^x_i - 1) / sum_j |e^x_j - 1|.
A column the query does not read (a later token, a masked row) is no x_j
at all: it adds nothing to the sum. The weights are never below zero and
sum to at most 1, so a row may give little or nothing to every column,
which is what lets Softpick do without an attention sink.

Choices of this reading, open to review:

- m is the largest score, or 0 when every score is below 0. When every
  score is below 0, every weight and its gradient are 0 whatever m is, so
  this is the paper's m = max x, and e^-m never grows past 1.
- The window and sparse layers keep their learned sink logit per head, as
  one more column of zero value: it adds |e^(sink - m) - e^-m| to the
  sum, nothing at its start of 0, and learns as the other scores do.
- A loop KV pass's own key and value (pytorch_kernels.py) are one more
  column, as in the softmax.
- With Parallax (attention.py), the probe corrects Softpick's weights as
  it corrects the softmax's: s_j (1 + R - r_j), R = sum_j s_j r_j.
- An exact layer chooses its rows by Softpick's weights, the largest over
  the heads, as it chooses them by the softmax's without it; rows of
  weight 0 tie, and topk breaks the ties.
- With the forget gate (attention.py), its bias c_i - c_j is added to the
  scaled score x_j before Softpick weighs it, in every kind of layer, as
  before the softmax; the sink and the own column get none. Its gradient
  is dL/dx_j itself, summed into c_i and taken from c_j as
  pytorch_kernels.py's softmax form does.

The window layers compute it in dense_attention's PyTorch form (dense),
under torch.compile when training compiles. No GPU kernel computes it:
the exact and sparse operations of kernels.py, and the window layers' pass
through them, run exact_attention and sparse_attention here on every
device. These are pytorch_kernels.py's contract in FP32, one block of
queries at a time over the whole table, the block's weights made again
in the backward pass. They wait on nothing from the host, so CUDA graphs
can record them. Every form's backward pass reads the paper's Eq. 7,
with x_j the scaled score, a_j = dL/ds_j and D = sum_j s_j a_j:

    dL/dx_j = e^(x_j - m) / sum (step(x_j) a_j - sign(x_j) D),

step(x) 1 above 0, else 0, sign(x) -1 below 0, else 1. Its sign(0) = 1
gives a score of exactly 0, such as a sink logit at its start, a slope
that autograd's |x| would not.
"""

import torch

from wic_utils.lines import WARNING, say

from .pytorch_kernels import (_cast, _chosen_backward, _chosen_bias, _forget_backward, _forget_bias, _forget_grads,
                              _forget_rows, _gather, _rows, _scatter_add, _scores, _window, chosen_columns, reads)

EPS = 1e-6  # the paper's epsilon (its Table 6)
_said = False  # whether the first GPU call has said that no kernel computes Softpick


def parts(x):
    """(s, u): Softpick's weights of the scores x (..., n), FP32, -inf where
    a column is not read, and u = e^(x - m) / their denominator, which the
    backward pass reads (the module's docstring)."""
    m = x.detach().amax(-1, keepdim=True).clamp(min=0)
    e = (x - m).exp()  # 0 where -inf
    shifted = torch.where(torch.isneginf(x), 0.0, e - (-m).exp())
    total = shifted.abs().sum(-1, keepdim=True) + EPS
    return shifted.clamp(min=0) / total, e / total


def slopes(x, u, a, D):
    """dL/dx by the paper's Eq. 7 (the module's docstring), from a = dL/ds
    and D = sum_j s_j a_j (..., 1). Autograd would take |x| and ReLU's slope
    at 0 as 0, and a sink logit at its start of 0 would then never learn."""
    return u * (torch.where(x > 0, a, 0.0) - torch.where(x >= 0, 1.0, -1.0) * D)


class _Weights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        s, u = parts(x)
        ctx.save_for_backward(x, s, u)
        return s

    @staticmethod
    def backward(ctx, a):
        x, s, u = ctx.saved_tensors
        return slopes(x, u, a, (s * a).sum(-1, keepdim=True))


def weights(x):
    """Softpick's weights of the scores x (..., n), FP32, -inf where a
    column is not read, differentiable by the paper's Eq. 7."""
    return _Weights.apply(x)


def dense(z, v, sink, own=None, r=None):
    """dense_attention's output with Softpick (attention.py): z (..., H, Q,
    K), the scaled scores, -inf where not visible; v (..., K, c); sink
    (H,); own: (the queries' scores of their own keys (..., H, Q), own
    values (..., Q, c)) or None; r: the Parallax probes' products (..., H,
    Q, K) or None -> (..., Q, H, c)."""
    columns = [z] + ([] if own is None else [own[0][..., None]])
    s = weights(torch.cat(columns + [sink.float()[:, None, None].expand_as(z[..., :1])], -1))
    p = s[..., :z.shape[-1]]
    if r is not None:
        p = p * (1 + (p * r).sum(-1, keepdim=True) - r)
    o = torch.einsum("...hqk,...kc->...qhc", p.to(v.dtype), v)
    if own is not None:
        o = o + torch.einsum("...hq,...qc->...qhc", s[..., -2].to(v.dtype), own[1])
    return o


def _said_once(device):
    global _said
    if device.type == "cuda" and not _said:
        _said = True
        say("Softpick: no GPU kernel computes it, so the exact and sparse layers' attention runs in its PyTorch "
            "form on this GPU (softpick.py), slower and with more memory than the kernels", WARNING)


def _mix(w, values):
    """The weighted sum of values, (B, n, c) shared or (B, R, n, c) gathered, by w (B, R, H, n)."""
    if values.ndim == 3:
        return torch.einsum("brhn,bnc->brhc", w, values)
    return torch.einsum("brhk,brkc->brhc", w, values)


def _against(g, values):
    """g (B, R, H, c) against each row of values, as _mix reads them: (B, R, H, n)."""
    if values.ndim == 3:
        return torch.einsum("brhc,bnc->brhn", g, values)
    return torch.einsum("brhc,brkc->brhk", g, values)


def _columns(z, mine, sink):
    """The block's scores, the own column and the sink's after the table's."""
    found = [z]
    if mine is not None:
        found.append(mine[..., None])
    if sink is not None:
        found.append(sink[:, None].expand(*z.shape[:-1], 1))
    return torch.cat(found, -1)


def _forward(z, mine, sink, values, r, own_v):
    """One block's (output, the uncorrected output or None, R or None, the
    table's weights s): z (B, R, H, n) scaled, mine (B, R, H) or None, sink
    (H,) or None, r (B, R, H, n) or None, own_v (B, R, c) or None."""
    s_all = parts(_columns(z, mine, sink))[0]
    n = z.shape[-1]
    s = s_all[..., :n]
    plain, R = None, None
    if r is None:
        out = _mix(s, values)
    else:
        plain, R = _mix(s, values), (s * r).sum(-1)
        out = _mix(s * (1 + R[..., None] - r), values)
    if mine is not None:
        out = out + s_all[..., n, None] * own_v[:, :, None]
    return out, plain, R, s


def _backward(z, mine, sink, values, r, own_v, g, out, plain, R):
    """One block's gradients (the module's docstring): (dL/dz, dL/dmine or
    None, dL/dsink (H,) or None, the weights of dv, dL/dr or None, the own
    column's weights or None)."""
    x = _columns(z, mine, sink)
    s_all, u = parts(x)
    n = z.shape[-1]
    s = s_all[..., :n]
    gv = _against(g, values)
    total = (g * out).sum(-1)  # (B, R, H)
    if r is None:
        a, D, w, dr = gv, total, s, None
    else:
        go = (g * plain).sum(-1)
        a = (1 + R[..., None] - r) * gv + r * go[..., None]
        D, w, dr = total + R * go, s * (1 + R[..., None] - r), s * (go[..., None] - gv)
    found = [a]
    if mine is not None:
        found.append(torch.einsum("brhc,brc->brh", g, own_v)[..., None])
    if sink is not None:
        found.append(torch.zeros_like(a[..., :1]))  # the sink carries no value
    a_all = torch.cat(found, -1)
    dx = slopes(x, u, a_all, D[..., None])
    d_mine = dx[..., n] if mine is not None else None
    d_sink = dx[..., -1].sum((0, 1)) if sink is not None else None
    return dx[..., :n], d_mine, d_sink, w, dr, (s_all[..., n] if mine is not None else None)


def _own_scores(q, own_k, part, scale):
    return None if own_k is None else torch.einsum("brhc,brc->brh", q[:, part], own_k[:, part]) * scale


class _Exact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, positions, scale, top_k, window, own_k, own_v, probe, cq, ck):
        B, T, H, c = q.shape
        N = k.shape[1]
        given, dtype = (q, k, v, own_k, own_v, probe), q.dtype
        q, k, v, own_k, own_v, probe = (None if x is None else x.float() for x in given)
        last = reads(positions, own_k)
        out = q.new_empty(B, T, H, c)
        plain, R = (None, None) if probe is None else (q.new_empty(B, T, H, c), q.new_empty(B, T, H))
        K = chosen_columns(top_k, window, N)
        chosen = torch.full((B, T, K), -1, dtype=torch.long, device=q.device)
        rows = _rows(B, H, N)
        for start in range(0, T, rows):
            part = slice(start, start + rows)
            z = _forget_bias(_scores(q[:, part], k, last[:, part], scale, N), cq, ck, part, N)
            r = None if probe is None else torch.einsum("brhc,bnc->brhn", probe[:, part], k)
            out[:, part], p, ratio, s = _forward(z, _own_scores(q, own_k, part, scale), None, v, r,
                                                 None if own_v is None else own_v[:, part])
            if probe is not None:
                plain[:, part], R[:, part] = p, ratio
            if K:
                score = s.amax(2)  # (B, R, N): each row's largest weight over the heads
                near = torch.arange(N, device=q.device) > positions[:, part, None] - window
                best, index = score.masked_fill(near, float("-inf")).topk(K, -1)
                chosen[:, part] = index.masked_fill(best == float("-inf"), -1)
        ctx.save_for_backward(*given, positions, out, plain, R, cq, ck)
        ctx.scale = scale
        ctx.mark_non_differentiable(chosen)
        return out.to(dtype), chosen

    @staticmethod
    def backward(ctx, d_out, _d_chosen):
        *given, positions, out, plain, R, cq, ck = ctx.saved_tensors
        q, k, v, own_k, own_v, probe = (None if x is None else x.float() for x in given)
        B, T, H, c = q.shape
        N, scale = k.shape[1], ctx.scale
        d_cq, d_ck = _forget_grads(cq, ck)
        last = reads(positions, own_k)
        d_out = d_out.float()
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        d_own_k, d_own_v = (None, None) if own_k is None else (torch.empty_like(own_k), torch.empty_like(own_v))
        d_probe = None if probe is None else torch.empty_like(probe)
        rows = _rows(B, H, N)
        for start in range(0, T, rows):
            part = slice(start, start + rows)
            z = _forget_bias(_scores(q[:, part], k, last[:, part], scale, N), cq, ck, part, N)
            r = None if probe is None else torch.einsum("brhc,bnc->brhn", probe[:, part], k)
            dz, d_mine, _, w, dr, s_own = _backward(
                z, _own_scores(q, own_k, part, scale), None, v, r, None if own_v is None else own_v[:, part],
                d_out[:, part], out[:, part], None if plain is None else plain[:, part],
                None if R is None else R[:, part])
            _forget_backward(d_cq, d_ck, dz, part, N)  # dz is dL/dx, x the score the bias is added to
            dz = dz * scale
            dq[:, part] = torch.einsum("brhn,bnc->brhc", dz, k)
            dk += torch.einsum("brhn,brhc->bnc", dz, q[:, part])
            dv += torch.einsum("brhn,brhc->bnc", w, d_out[:, part])
            if probe is not None:
                d_probe[:, part] = torch.einsum("brhn,bnc->brhc", dr, k)
                dk += torch.einsum("brhn,brhc->bnc", dr, probe[:, part])
            if own_k is not None:
                d_mine = d_mine * scale
                dq[:, part] += d_mine[..., None] * own_k[:, part, None]
                d_own_k[:, part] = torch.einsum("brh,brhc->brc", d_mine, q[:, part])
                d_own_v[:, part] = torch.einsum("brh,brhc->brc", s_own, d_out[:, part])
        dq, dk, dv, d_own_k, d_own_v, d_probe = _cast((dq, dk, dv, d_own_k, d_own_v, d_probe), given)
        return dq, dk, dv, None, None, None, None, d_own_k, d_own_v, d_probe, d_cq, d_ck


class _Sparse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, idx, scale, own_k, own_v, probe, cq, ck):
        B, T, H, c = q.shape
        given, dtype = (q, k, v, sink, own_k, own_v, probe), q.dtype
        q, k, v, sink, own_k, own_v, probe = (None if x is None else x.float() for x in given)
        out = q.new_empty(B, T, H, c)
        plain, R = (None, None) if probe is None else (q.new_empty(B, T, H, c), q.new_empty(B, T, H))
        rows = _rows(B, idx.shape[-1], max(c, H))
        for start in range(0, T, rows):
            part = slice(start, start + rows)
            keys, values = _gather(k, idx[:, part]), _gather(v, idx[:, part])
            z = torch.einsum("brhc,brkc->brhk", q[:, part], keys) * scale
            z = _chosen_bias(z, cq, ck, idx, part).masked_fill(idx[:, part, None, :] < 0, float("-inf"))
            r = None if probe is None else torch.einsum("brhc,brkc->brhk", probe[:, part], keys)
            out[:, part], p, ratio, _ = _forward(z, _own_scores(q, own_k, part, scale), sink, values, r,
                                                 None if own_v is None else own_v[:, part])
            if probe is not None:
                plain[:, part], R[:, part] = p, ratio
        ctx.save_for_backward(*given, idx, out, plain, R, cq, ck)
        ctx.scale = scale
        return out.to(dtype)

    @staticmethod
    def backward(ctx, d_out):
        *given, idx, out, plain, R, cq, ck = ctx.saved_tensors
        q, k, v, sink, own_k, own_v, probe = (None if x is None else x.float() for x in given)
        B, T, H, c = q.shape
        scale = ctx.scale
        d_cq, d_ck = _forget_grads(cq, ck)
        d_out = d_out.float()
        dq, dk, dv, d_sink = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v), torch.zeros_like(sink)
        d_own_k, d_own_v = (None, None) if own_k is None else (torch.empty_like(own_k), torch.empty_like(own_v))
        d_probe = None if probe is None else torch.empty_like(probe)
        rows = _rows(B, idx.shape[-1], max(c, H))
        for start in range(0, T, rows):
            part = slice(start, start + rows)
            keys, values = _gather(k, idx[:, part]), _gather(v, idx[:, part])
            z = torch.einsum("brhc,brkc->brhk", q[:, part], keys) * scale
            z = _chosen_bias(z, cq, ck, idx, part).masked_fill(idx[:, part, None, :] < 0, float("-inf"))
            r = None if probe is None else torch.einsum("brhc,brkc->brhk", probe[:, part], keys)
            dz, d_mine, d_part_sink, w, dr, s_own = _backward(
                z, _own_scores(q, own_k, part, scale), sink, values, r, None if own_v is None else own_v[:, part],
                d_out[:, part], out[:, part], None if plain is None else plain[:, part],
                None if R is None else R[:, part])
            d_sink += d_part_sink
            _chosen_backward(d_cq, d_ck, dz, idx, part)  # dz is dL/dx, x the score the bias is added to
            dz = dz * scale
            dq[:, part] = torch.einsum("brhk,brkc->brhc", dz, keys)
            d_keys = torch.einsum("brhk,brhc->brkc", dz, q[:, part])
            if probe is not None:
                d_probe[:, part] = torch.einsum("brhk,brkc->brhc", dr, keys)
                d_keys = d_keys + torch.einsum("brhk,brhc->brkc", dr, probe[:, part])
            _scatter_add(dk, idx[:, part], d_keys)
            _scatter_add(dv, idx[:, part], torch.einsum("brhk,brhc->brkc", w, d_out[:, part]))
            if own_k is not None:
                d_mine = d_mine * scale
                dq[:, part] += d_mine[..., None] * own_k[:, part, None]
                d_own_k[:, part] = torch.einsum("brh,brhc->brc", d_mine, q[:, part])
                d_own_v[:, part] = torch.einsum("brh,brhc->brc", s_own, d_out[:, part])
        grads = _cast((dq, dk, dv, d_sink, d_own_k, d_own_v, d_probe), given)
        return *grads[:4], None, None, *grads[4:], d_cq, d_ck


def exact_attention(q, k, v, positions, scale, top_k, window, own=None, probe=None, forget=None):
    """pytorch_kernels.exact_attention's contract with Softpick's weights:
    (output (B, T, H, c), the chosen rows (B, T, K)). own: (own_k, own_v)
    or None; probe: (B, T, H, c) or None; forget: c (B, N, H) or None."""
    _said_once(q.device)
    return _Exact.apply(q, k, v, positions, scale, top_k, window, *(own or (None, None)), probe,
                        *_forget_rows(forget, positions))


def sparse_attention(q, k, v, sink, idx, positions, scale, window, own=None, probe=None, forget=None):
    """pytorch_kernels.sparse_attention's contract with Softpick's weights:
    the output (B, T, H, c) over each query's rows idx (B, T, K) and its
    last window tokens, with the sink as one more column of zero value;
    own, probe and forget as exact_attention's."""
    _said_once(q.device)
    last, window = (positions, window) if own is None else (positions - 1, window - 1)
    rows = torch.cat([idx, _window(last, window, k.shape[1])], -1)
    return _Sparse.apply(q, k, v, sink, rows, scale, *(own or (None, None)), probe,
                         *_forget_rows(forget, positions))
