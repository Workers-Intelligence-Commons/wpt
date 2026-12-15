"""The PyTorch form of the two attention operations whose cost grows with
the text (kernels.py): the reference that the GPU kernels of
triton_kernels.py and tilelang_kernels.py are tested against, and what runs
where no kernels do.

Both operations read a table of every token so far, one key-value head
shared by every query head (MQA), where token p sits at row p, and a
query at position p sees the rows up to p:

    exact_attention   every query attends to every row it sees, and also
                      gives the top_k rows it weighs most among those at
                      least `window` tokens back (HySparse2's oracle
                      selection, arXiv 2609.26368)
    sparse_attention  every query attends to the rows its indices name plus
                      its last `window` tokens, with a learned sink logit
                      per head added to the softmax's denominator

The contract every kernel module keeps (NAME, exact_attention,
sparse_attention): q (B, T, H, c) and the table's k and v (B, N, c) in one
dtype; positions (B, T) int64, each query's position, which is also its own
row; sink (H,) FP32; indices (B, T, K) int64, -1 for none. A query of a
generation cache's padding may sit past the table's last row: it reads
the rows up to the last. Indices are read at the positions they were
chosen at, so the GPU kernels invert a tensor of indices once (inverse).
Each operation is differentiable in its floating-point inputs and returns
its output in q's dtype.

Both operations also take own, (own_k, own_v) each (B, T, c) in q's dtype,
or None: a loop KV model's passes after the first. Each query then reads the rows before its own position and, in place
of its own row, own's key and value at its token: one more column of its
softmax. A sparse query's window then reads the window - 1 rows before
its own. The exact layer's choice stays among the rows at least `window`
tokens back, by weights whose denominator holds the own column. Every form
computes the own column's part of the backward pass the same way, in
PyTorch (own_gradients): the table's rows' part reads the forward pass's
lse and delta over every column, so a form's kernels compute it as they
do without own, reading the rows up to the one before each query's own.
The TileLang form computes no own column (kernels.py).

A row's weight for a query is its softmax probability in one head, and a
row's score is its largest weight over the heads: HySparse's group-wise
maximum, where MQA makes every head one group. Selection compares the
scores of one query only, so each query picks its own rows. Equal scores
go to whichever row topk returns first.

Both operations also take probe, (B, T, H, c) in q's dtype, or None:
each query head's Parallax probe rho (attention.py), never with own. Row
j's weight p_j then becomes p_j (1 + R - r_j), r_j = rho . k_j and R =
sum_j p_j r_j, and with o the softmax's output and g the output's
gradient, the backward pass reads

    dL/dv_j = p_j (1 + R - r_j) g
    dL/dr_j = p_j (g . o - g . v_j)
    dL/dz_j = p_j (e_j - D),  e_j = (1 + R - r_j) g . v_j + r_j g . o,
                              D = sum_j p_j e_j = g . out + R g . o

z_j being row j's scaled score; the sink, a row of zero key and value,
gets -p_sink D. Without a probe these are the softmax's own (delta = D).
Only this form computes probes: kernels.py sends their calls here.

Both operations also take forget, c (B, N, H) in FP32 or None: a gated
layer's sums of log f (attention.py's forget gate), token p's at row p.
Row j's scaled score for a query at position i then gets c_i - c_j,
c_i read at the query's position (the last row for a padding query past
the table). The gradient of a score's bias goes to c_i with its sign and
to c_j against it, so dL/dc_i = sum_j dL/dz_ij and dL/dc_j = -sum_i
dL/dz_ij. The exact layer's choice reads the gated weights. This form and
the Triton form compute it; kernels.py sends the other forms' calls here.

This form computes in FP32 from inputs in any dtype, one block of queries
at a time, in the forward and the backward pass, so memory holds one
block's scores (about BLOCK_VALUES values) instead of every query's: it
grows with the text, never with its square. A block reads only the rows
its last query sees.
"""

import torch
from torch.utils.weak import WeakIdKeyDictionary

NAME = "PyTorch"
FORGET = True  # computes the forget gate's bias (kernels.py)
BLOCK_VALUES = 1 << 24  # scores or gathered values per block of queries: 64 MiB in FP32


def _rows(batch, *sizes):
    """Queries per block, so one block's largest tensor holds about BLOCK_VALUES values."""
    values = batch
    for size in sizes:
        values *= max(1, size)
    return max(1, BLOCK_VALUES // values)


def _blocks(positions, rows, N):
    """(the block's slice, the rows of the table its queries see) for each
    block of `rows` queries, of a table of N rows (a padding query of a
    generation cache may sit past them)."""
    ends = positions.amax(0)  # (T,): the last row any query of that column sees
    for start in range(0, positions.shape[1], rows):
        part = slice(start, start + rows)
        yield part, min(int(ends[part].max()) + 1, N)


def _scores(q, k, positions, scale, seen):
    """z (B, R, H, seen): the scaled dot products, -inf past each query."""
    z = torch.einsum("brhc,bnc->brhn", q, k[:, :seen]) * scale
    later = torch.arange(seen, device=q.device) > positions[..., None]  # (B, R, seen)
    return z.masked_fill(later[:, :, None], float("-inf"))


def chosen_columns(top_k, window, N):
    """The columns of the chosen rows, for a table of N rows: top_k, or the
    rows at least window tokens before the table's last when fewer. It
    reads no tensor, so no kernel waits on the GPU for it."""
    return max(0, min(top_k, N - window))


_INVERSES = WeakIdKeyDictionary()  # each choice of rows still alive -> (its version, {settings: its inverse})


def inverse(idx, settings, make):
    """The GPU kernels' inverse of a choice of rows idx (for each row, the
    queries that chose it, or each query's rows as a bit mask), as make()
    gives it, made once while the tensor idx lives and keeps its version:
    the sparse layers that read one exact layer's choice share it in their
    passes. settings: which inverse, and what else it depends on (the
    table's rows, the window); one choice keeps one of each. The positions
    are not compared: a choice is read at the positions it was made for."""
    held = _INVERSES.get(idx)
    if held is None or held[0] != idx._version:
        held = _INVERSES[idx] = (idx._version, {})
    if settings not in held[1]:
        held[1][settings] = make()
    return held[1][settings]


def reads(positions, own):
    """The last row of the table each query reads: its own, or with own the one before."""
    return positions if own is None else positions - 1


def own_gradients(q, own_k, own_v, d_out, lse, delta, scale):
    """The own column's part of the backward pass (the module's docstring),
    in FP32, from q and d_out (B, T, H, c), own_k and own_v (B, T, c), and
    the forward pass's lse and delta (B, T, H), both over every column:
    (its share of dq without the scale, d_own_k, d_own_v)."""
    q, own_k, own_v, d_out = q.float(), own_k.float(), own_v.float(), d_out.float()
    p = (torch.einsum("bthc,btc->bth", q, own_k) * scale - lse).exp()
    dz = p * (torch.einsum("bthc,btc->bth", d_out, own_v) - delta)
    return (dz[..., None] * own_k[:, :, None], torch.einsum("bth,bthc->btc", dz, q) * scale,
            torch.einsum("bth,bthc->btc", p, d_out))


def _with_own(lse, q, own, part, scale):
    """The log of the softmax denominator of part's queries q (B, R, H, c):
    the table's lse (B, R, H), and with own their own keys' scores too."""
    if own is None:
        return lse
    return torch.logaddexp(lse, torch.einsum("brhc,brc->brh", q, own[0][:, part]) * scale)


def _own_share(q, own, part, lse, scale):
    """The own values' share of the output of part's queries q, 0 without own."""
    if own is None:
        return 0
    p = (torch.einsum("brhc,brc->brh", q, own[0][:, part]) * scale - lse).exp()
    return p[..., None] * own[1][:, part, None]


def _own_backward(dq, q, own, d_out, lse, delta, scale):
    """(d_own_k, d_own_v), (None, None) without own; with own, adds its share to dq."""
    if own is None:
        return None, None
    share, d_own_k, d_own_v = own_gradients(q, *own, d_out, lse, delta, scale)
    dq += share * scale
    return d_own_k, d_own_v


def _corrected(p, r):
    """(Parallax's weights p (1 + R - r), R (..., H)) from the softmax's
    weights p and the probe's products r (..., H, n)."""
    R = (p * r).sum(-1)
    return p * (1 + R[..., None] - r), R


def _probe_scores(probe, keys, part):
    """r (B, R, H, n): part's probes against the rows keys, (B, n, c) shared or (B, R, n, c) gathered."""
    if keys.ndim == 3:
        return torch.einsum("brhc,bnc->brhn", probe[:, part], keys)
    return torch.einsum("brhc,brkc->brhk", probe[:, part], keys)


def _probe_backward(p, r, R, g, gv, plain, total):
    """(dL/dz without the scale, the weights of dv, dL/dr) for one block of a Parallax layer (the module's
    docstring): p the softmax's weights, r the probe's products, R their sum weighted by p, g the output's
    gradient, gv = g . v_j, plain the softmax's output o, total = sum (g * out) over c."""
    go = (g * plain).sum(-1)  # (B, R, H): g . o
    e = (1 + R[..., None] - r) * gv + r * go[..., None]
    D = total + R * go
    return p * (e - D[..., None]), p * (1 + R[..., None] - r), p * (go[..., None] - gv), D


def _forget_rows(forget, positions):
    """(c at each query's position (B, T, H), c at every row (B, N, H)), or
    (None, None) without the forget gate."""
    if forget is None:
        return None, None
    rows = positions.clamp(max=forget.shape[1] - 1)[..., None].expand(-1, -1, forget.shape[-1])
    return torch.gather(forget.float(), 1, rows), forget.float()


def _forget_bias(z, cq, ck, part, seen):
    """The scores z (B, R, H, seen) of part's queries against the table's first seen rows, plus the forget gate's
    bias; z itself without it."""
    if cq is None:
        return z
    return z + (cq[:, part, :, None] - ck[:, :seen].transpose(1, 2)[:, None])


def _forget_grads(cq, ck):
    """Zeros for the gradients of cq and ck, or (None, None) without the forget gate."""
    return (None, None) if cq is None else (torch.zeros_like(cq), torch.zeros_like(ck))


def _forget_backward(d_cq, d_ck, raw, part, seen):
    """Adds the shares of raw = dL/dz (B, R, H, seen), unscaled, to the gradients of cq and ck."""
    if d_cq is not None:
        d_cq[:, part] += raw.sum(-1)
        d_ck[:, :seen] -= raw.sum(1).transpose(1, 2)


def _cast(grads, given):
    return tuple(None if grad is None else grad.to(x.dtype) for grad, x in zip(grads, given))


class _Exact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, positions, scale, top_k, window, own_k, own_v, probe=None, cq=None, ck=None):
        if probe is not None:
            return _exact_probed(ctx, q, k, v, positions, scale, top_k, window, probe, cq, ck)
        B, T, H, c = q.shape
        given, dtype = (q, k, v, own_k, own_v), q.dtype
        q, k, v = q.float(), k.float(), v.float()
        own = None if own_k is None else (own_k.float(), own_v.float())
        last = reads(positions, own)
        out, lse = q.new_empty(B, T, H, c), q.new_empty(B, T, H)
        K = chosen_columns(top_k, window, k.shape[1])
        chosen = torch.full((B, T, K), -1, dtype=torch.long, device=q.device)
        for part, seen in _blocks(positions, _rows(B, H, k.shape[1]), k.shape[1]):
            z = _forget_bias(_scores(q[:, part], k, last[:, part], scale, seen), cq, ck, part, seen)
            lse[:, part] = _with_own(torch.logsumexp(z, -1), q[:, part], own, part, scale)
            log_p = z - lse[:, part, :, None]
            out[:, part] = (torch.einsum("brhn,bnc->brhc", log_p.exp(), v[:, :seen])
                            + _own_share(q[:, part], own, part, lse[:, part], scale))
            if K:
                score = log_p.amax(2)  # (B, R, seen): each row's largest log-weight over the heads
                near = torch.arange(seen, device=q.device) > positions[:, part, None] - window
                score = score.masked_fill(near, float("-inf"))
                best, index = score.topk(min(K, seen), -1)
                chosen[:, part, :index.shape[-1]] = index.masked_fill(best == float("-inf"), -1)
        ctx.save_for_backward(*given, positions, out, lse, cq, ck)  # the inputs as given: no FP32 copy is kept
        ctx.scale, ctx.probed = scale, False
        ctx.mark_non_differentiable(chosen)
        return out.to(dtype), chosen

    @staticmethod
    def backward(ctx, d_out, _d_chosen):
        if ctx.probed:
            return _exact_probed_backward(ctx, d_out)
        *given, positions, out, lse, cq, ck = ctx.saved_tensors
        q, k, v = (x.float() for x in given[:3])
        own = None if given[3] is None else (given[3].float(), given[4].float())
        last = reads(positions, own)
        B, T, H, c = q.shape
        d_out = d_out.float()
        delta = (d_out * out).sum(-1)  # (B, T, H): sum_j p_j dp_j
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        d_cq, d_ck = _forget_grads(cq, ck)
        for part, seen in _blocks(positions, _rows(B, H, k.shape[1]), k.shape[1]):
            z = _forget_bias(_scores(q[:, part], k, last[:, part], ctx.scale, seen), cq, ck, part, seen)
            p = (z - lse[:, part, :, None]).exp()
            dp = torch.einsum("brhc,bnc->brhn", d_out[:, part], v[:, :seen])
            raw = p * (dp - delta[:, part, :, None])
            _forget_backward(d_cq, d_ck, raw, part, seen)
            dz = raw * ctx.scale
            dq[:, part] = torch.einsum("brhn,bnc->brhc", dz, k[:, :seen])
            dk[:, :seen] += torch.einsum("brhn,brhc->bnc", dz, q[:, part])
            dv[:, :seen] += torch.einsum("brhn,brhc->bnc", p, d_out[:, part])
        d_own = _own_backward(dq, q, own, d_out, lse, delta, ctx.scale)
        return *_cast((dq, dk, dv), given), None, None, None, None, *_cast(d_own, given[3:]), None, d_cq, d_ck


def _exact_probed(ctx, q, k, v, positions, scale, top_k, window, probe, cq=None, ck=None):
    """_Exact's forward pass with Parallax probes (the module's docstring):
    the rows are chosen by the softmax's weights, as without them."""
    B, T, H, c = q.shape
    given, dtype = (q, k, v, probe), q.dtype
    q, k, v, probe = q.float(), k.float(), v.float(), probe.float()
    out, plain, lse, R = q.new_empty(B, T, H, c), q.new_empty(B, T, H, c), q.new_empty(B, T, H), q.new_empty(B, T, H)
    K = chosen_columns(top_k, window, k.shape[1])
    chosen = torch.full((B, T, K), -1, dtype=torch.long, device=q.device)
    for part, seen in _blocks(positions, _rows(B, H, k.shape[1]), k.shape[1]):
        z = _forget_bias(_scores(q[:, part], k, positions[:, part], scale, seen), cq, ck, part, seen)
        lse[:, part] = torch.logsumexp(z, -1)
        log_p = z - lse[:, part, :, None]
        p = log_p.exp()
        weights, R[:, part] = _corrected(p, _probe_scores(probe, k[:, :seen], part))
        plain[:, part] = torch.einsum("brhn,bnc->brhc", p, v[:, :seen])
        out[:, part] = torch.einsum("brhn,bnc->brhc", weights, v[:, :seen])
        if K:
            score = log_p.amax(2)
            near = torch.arange(seen, device=q.device) > positions[:, part, None] - window
            score = score.masked_fill(near, float("-inf"))
            best, index = score.topk(min(K, seen), -1)
            chosen[:, part, :index.shape[-1]] = index.masked_fill(best == float("-inf"), -1)
    ctx.save_for_backward(*given, positions, out, plain, lse, R, cq, ck)
    ctx.scale, ctx.probed = scale, True
    ctx.mark_non_differentiable(chosen)
    return out.to(dtype), chosen


def _exact_probed_backward(ctx, d_out):
    *given, positions, out, plain, lse, R, cq, ck = ctx.saved_tensors
    q, k, v, probe = (x.float() for x in given)
    B, T, H, c = q.shape
    d_out = d_out.float()
    total = (d_out * out).sum(-1)
    dq, dk, dv, d_probe = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v), torch.empty_like(probe)
    d_cq, d_ck = _forget_grads(cq, ck)
    for part, seen in _blocks(positions, _rows(B, H, k.shape[1]), k.shape[1]):
        z = _forget_bias(_scores(q[:, part], k, positions[:, part], ctx.scale, seen), cq, ck, part, seen)
        p = (z - lse[:, part, :, None]).exp()
        r = _probe_scores(probe, k[:, :seen], part)
        gv = torch.einsum("brhc,bnc->brhn", d_out[:, part], v[:, :seen])
        dz, weights, dr, _ = _probe_backward(p, r, R[:, part], d_out[:, part], gv, plain[:, part], total[:, part])
        _forget_backward(d_cq, d_ck, dz, part, seen)
        dz = dz * ctx.scale
        dq[:, part] = torch.einsum("brhn,bnc->brhc", dz, k[:, :seen])
        d_probe[:, part] = torch.einsum("brhn,bnc->brhc", dr, k[:, :seen])
        dk[:, :seen] += (torch.einsum("brhn,brhc->bnc", dz, q[:, part])
                         + torch.einsum("brhn,brhc->bnc", dr, probe[:, part]))
        dv[:, :seen] += torch.einsum("brhn,brhc->bnc", weights, d_out[:, part])
    dq, dk, dv, d_probe = _cast((dq, dk, dv, d_probe), given)
    return dq, dk, dv, None, None, None, None, None, None, d_probe, d_cq, d_ck


def exact_attention(q, k, v, positions, scale, top_k, window, own=None, probe=None, forget=None):
    """(output (B, T, H, c), the chosen rows (B, T, K)): K =
    chosen_columns(top_k, window, N), -1 where a query has fewer rows
    `window` tokens back. The rows are in no particular order. own: (own_k,
    own_v) or None; probe: (B, T, H, c) or None, never with own; forget:
    c (B, N, H) or None (the module's docstring)."""
    cq, ck = _forget_rows(forget, positions)
    if probe is not None:
        return _Exact.apply(q, k, v, positions, scale, top_k, window, None, None, probe, cq, ck)
    return _Exact.apply(q, k, v, positions, scale, top_k, window, *(own or (None, None)), None, cq, ck)


def _window(positions, window, N):
    """(B, T, min(window, N)): each query's last window rows, -1 before
    the text and past the table's N rows. A table of fewer than window rows
    (a short text, generation's first tokens) holds no row further back,
    so it needs no more columns: none is gathered only to be masked."""
    window = min(window, N)
    rows = positions[..., None] - window + 1 + torch.arange(window, device=positions.device)
    return rows.masked_fill((rows < 0) | (rows >= N), -1)


def _gather(table, idx):
    """table (B, N, c), idx (B, R, K) -> (B, R, K, c). An index of -1 reads
    row 0, which the caller masks."""
    B, N, c = table.shape
    flat = idx.clamp(min=0) + torch.arange(B, device=idx.device)[:, None, None] * N
    return table.reshape(B * N, c)[flat]


def _scatter_add(table_grad, idx, values):
    """The reverse of _gather: adds values (B, R, K, c) into table_grad (B, N, c)."""
    B, N, c = table_grad.shape
    flat = idx.clamp(min=0) + torch.arange(B, device=idx.device)[:, None, None] * N
    table_grad.view(B * N, c).index_add_(0, flat.reshape(-1), values.reshape(-1, c))


class _Sparse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, idx, scale, own_k, own_v, probe=None, cq=None, ck=None):
        if probe is not None:
            return _sparse_probed(ctx, q, k, v, sink, idx, scale, probe, cq, ck)
        B, T, H, c = q.shape
        given, dtype = (q, k, v, sink, own_k, own_v), q.dtype
        q, k, v, sink = q.float(), k.float(), v.float(), sink.float()
        own = None if own_k is None else (own_k.float(), own_v.float())
        out, lse = q.new_empty(B, T, H, c), q.new_empty(B, T, H)
        rows = _rows(B, idx.shape[-1], max(c, H))
        for start in range(0, T, rows):
            part = slice(start, start + rows)
            z = torch.einsum("brhc,brkc->brhk", q[:, part], _gather(k, idx[:, part])) * scale
            z = _chosen_bias(z, cq, ck, idx, part).masked_fill(idx[:, part, None, :] < 0, float("-inf"))
            both = _with_own(torch.logsumexp(z, -1), q[:, part], own, part, scale)
            lse[:, part] = torch.logaddexp(both, sink)  # the sink joins the denominator
            out[:, part] = (torch.einsum("brhk,brkc->brhc", (z - lse[:, part, :, None]).exp(), _gather(v, idx[:, part]))
                            + _own_share(q[:, part], own, part, lse[:, part], scale))
        ctx.save_for_backward(*given, idx, out, lse, cq, ck)
        ctx.scale, ctx.probed = scale, False
        return out.to(dtype)

    @staticmethod
    def backward(ctx, d_out):
        if ctx.probed:
            return _sparse_probed_backward(ctx, d_out)
        *given, idx, out, lse, cq, ck = ctx.saved_tensors
        q, k, v, sink = (x.float() for x in given[:4])
        own = None if given[4] is None else (given[4].float(), given[5].float())
        B, T, H, c = q.shape
        d_out = d_out.float()
        delta = (d_out * out).sum(-1)  # (B, T, H): sum_j p_j dp_j
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        d_cq, d_ck = _forget_grads(cq, ck)
        rows = _rows(B, idx.shape[-1], max(c, H))
        for start in range(0, T, rows):
            part = slice(start, start + rows)
            keys, values = _gather(k, idx[:, part]), _gather(v, idx[:, part])
            z = torch.einsum("brhc,brkc->brhk", q[:, part], keys) * ctx.scale
            z = _chosen_bias(z, cq, ck, idx, part).masked_fill(idx[:, part, None, :] < 0, float("-inf"))
            p = (z - lse[:, part, :, None]).exp()
            dp = torch.einsum("brhc,brkc->brhk", d_out[:, part], values)
            raw = p * (dp - delta[:, part, :, None])
            _chosen_backward(d_cq, d_ck, raw, idx, part)
            dz = raw * ctx.scale
            dq[:, part] = torch.einsum("brhk,brkc->brhc", dz, keys)
            _scatter_add(dk, idx[:, part], torch.einsum("brhk,brhc->brkc", dz, q[:, part]))
            _scatter_add(dv, idx[:, part], torch.einsum("brhk,brhc->brkc", p, d_out[:, part]))
        d_sink = -((sink - lse).exp() * delta).sum((0, 1))  # the sink carries no value
        d_own = _own_backward(dq, q, own, d_out, lse, delta, ctx.scale)
        return *_cast((dq, dk, dv, d_sink), given), None, None, *_cast(d_own, given[4:]), None, d_cq, d_ck


def _chosen_bias(z, cq, ck, idx, part):
    """The scores z (B, R, H, K) of part's queries against their rows idx, plus the forget gate's bias, each row
    read at its own position; z itself without it. A row of -1 reads row 0, which the caller masks."""
    if cq is None:
        return z
    return z + (cq[:, part, :, None] - _gather(ck, idx[:, part]).transpose(2, 3))


def _chosen_backward(d_cq, d_ck, raw, idx, part):
    """Adds the shares of raw = dL/dz (B, R, H, K), unscaled, to the gradients of cq and of ck at the rows idx."""
    if d_cq is not None:
        d_cq[:, part] += raw.sum(-1)
        _scatter_add(d_ck, idx[:, part], -raw.transpose(2, 3))


def _sparse_probed(ctx, q, k, v, sink, idx, scale, probe, cq=None, ck=None):
    """_Sparse's forward pass with Parallax probes (the module's docstring)."""
    B, T, H, c = q.shape
    given, dtype = (q, k, v, sink, probe), q.dtype
    q, k, v, sink, probe = q.float(), k.float(), v.float(), sink.float(), probe.float()
    out, plain, lse, R = q.new_empty(B, T, H, c), q.new_empty(B, T, H, c), q.new_empty(B, T, H), q.new_empty(B, T, H)
    rows = _rows(B, idx.shape[-1], max(c, H))
    for start in range(0, T, rows):
        part = slice(start, start + rows)
        keys, values = _gather(k, idx[:, part]), _gather(v, idx[:, part])
        z = torch.einsum("brhc,brkc->brhk", q[:, part], keys) * scale
        z = _chosen_bias(z, cq, ck, idx, part).masked_fill(idx[:, part, None, :] < 0, float("-inf"))
        lse[:, part] = torch.logaddexp(torch.logsumexp(z, -1), sink)
        p = (z - lse[:, part, :, None]).exp()
        weights, R[:, part] = _corrected(p, _probe_scores(probe, keys, part))
        plain[:, part] = torch.einsum("brhk,brkc->brhc", p, values)
        out[:, part] = torch.einsum("brhk,brkc->brhc", weights, values)
    ctx.save_for_backward(*given, idx, out, plain, lse, R, cq, ck)
    ctx.scale, ctx.probed = scale, True
    return out.to(dtype)


def _sparse_probed_backward(ctx, d_out):
    *given, idx, out, plain, lse, R, cq, ck = ctx.saved_tensors
    q, k, v, sink, probe = (x.float() for x in given)
    B, T, H, c = q.shape
    d_out = d_out.float()
    total = (d_out * out).sum(-1)
    dq, dk, dv, d_probe = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v), torch.empty_like(probe)
    D = torch.empty_like(total)
    d_cq, d_ck = _forget_grads(cq, ck)
    rows = _rows(B, idx.shape[-1], max(c, H))
    for start in range(0, T, rows):
        part = slice(start, start + rows)
        keys, values = _gather(k, idx[:, part]), _gather(v, idx[:, part])
        z = torch.einsum("brhc,brkc->brhk", q[:, part], keys) * ctx.scale
        z = _chosen_bias(z, cq, ck, idx, part).masked_fill(idx[:, part, None, :] < 0, float("-inf"))
        p = (z - lse[:, part, :, None]).exp()
        r = _probe_scores(probe, keys, part)
        gv = torch.einsum("brhc,brkc->brhk", d_out[:, part], values)
        dz, weights, dr, D[:, part] = _probe_backward(p, r, R[:, part], d_out[:, part], gv, plain[:, part],
                                                      total[:, part])
        _chosen_backward(d_cq, d_ck, dz, idx, part)
        dz = dz * ctx.scale
        dq[:, part] = torch.einsum("brhk,brkc->brhc", dz, keys)
        d_probe[:, part] = torch.einsum("brhk,brkc->brhc", dr, keys)
        _scatter_add(dk, idx[:, part], torch.einsum("brhk,brhc->brkc", dz, q[:, part])
                     + torch.einsum("brhk,brhc->brkc", dr, probe[:, part]))
        _scatter_add(dv, idx[:, part], torch.einsum("brhk,brhc->brkc", weights, d_out[:, part]))
    d_sink = -((sink - lse).exp() * D).sum((0, 1))  # the sink: a row of zero key and value
    dq, dk, dv, d_sink, d_probe = _cast((dq, dk, dv, d_sink, d_probe), given)
    return dq, dk, dv, d_sink, None, None, None, None, d_probe, d_cq, d_ck


def sparse_attention(q, k, v, sink, idx, positions, scale, window, own=None, probe=None, forget=None):
    """The output (B, T, H, c) over each query's rows idx (B, T, K) and its
    last window tokens. own: (own_k, own_v) or None; probe: (B, T, H, c) or
    None, never with own; forget: c (B, N, H) or None (the module's
    docstring)."""
    last, window = (positions, window) if own is None else (positions - 1, window - 1)
    rows = torch.cat([idx, _window(last, window, k.shape[1])], -1)
    cq, ck = _forget_rows(forget, positions)
    if probe is not None:
        return _Sparse.apply(q, k, v, sink, rows, scale, None, None, probe, cq, ck)
    return _Sparse.apply(q, k, v, sink, rows, scale, *(own or (None, None)), None, cq, ck)
