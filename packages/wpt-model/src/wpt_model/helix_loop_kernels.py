"""Fused Triton kernels for HelixLoop Local (helix_loop.py), forward and backward.

HelixLocal runs at pass boundaries outside torch.compile's layer compilation,
so fusing its triple RMSNorm, token-local boundary mix + dual RMSNorm, and
commit step removes most of its HBM traffic and kernel launches during both
training and evaluation.

Block sizes and warp counts are fixed from shape, never timed, so runs stay
repeatable bit for bit.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


def _warps(size: int) -> int:
    if size >= 1024:
        return 8
    if size >= 256:
        return 4
    return 2


@triton.jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _triple_norm_fwd_kernel(
    s_ptr, d_ptr,
    sh_ptr, dh_ptr, xh_ptr,
    sr_ptr, dr_ptr, xr_ptr,
    M, D: tl.constexpr, DP: tl.constexpr, EPS: tl.constexpr,
):
    """One program per token m: s_hat = RMSNorm(s), d_hat = RMSNorm(d), x_hat = RMSNorm(s + d)."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    s = tl.load(s_ptr + off, mask=mask, other=0.0).to(tl.float32)
    dl = tl.load(d_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x = s + dl
    sr = tl.rsqrt(tl.sum(s * s, axis=0) / D + EPS)
    dr = tl.rsqrt(tl.sum(dl * dl, axis=0) / D + EPS)
    xr = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    tl.store(sh_ptr + off, (s * sr).to(sh_ptr.dtype.element_ty), mask=mask)
    tl.store(dh_ptr + off, (dl * dr).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(xh_ptr + off, (x * xr).to(xh_ptr.dtype.element_ty), mask=mask)
    tl.store(sr_ptr + m, sr)
    tl.store(dr_ptr + m, dr)
    tl.store(xr_ptr + m, xr)


@triton.jit
def _triple_norm_bwd_kernel(
    s_ptr, d_ptr, sr_ptr, dr_ptr, xr_ptr,
    gsh_ptr, gdh_ptr, gxh_ptr,
    ds_ptr, dd_ptr,
    M, D: tl.constexpr, DP: tl.constexpr,
):
    """Exact reverse pass of _triple_norm_fwd_kernel."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    s = tl.load(s_ptr + off, mask=mask, other=0.0).to(tl.float32)
    dl = tl.load(d_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x = s + dl
    sr = tl.load(sr_ptr + m).to(tl.float32)
    dr = tl.load(dr_ptr + m).to(tl.float32)
    xr = tl.load(xr_ptr + m).to(tl.float32)
    gsh = tl.load(gsh_ptr + off, mask=mask, other=0.0).to(tl.float32)
    gdh = tl.load(gdh_ptr + off, mask=mask, other=0.0).to(tl.float32)
    gxh = tl.load(gxh_ptr + off, mask=mask, other=0.0).to(tl.float32)

    sh, dh, xh = s * sr, dl * dr, x * xr
    ds_s = sr * (gsh - (tl.sum(gsh * sh, axis=0) / D) * sh)
    dd_d = dr * (gdh - (tl.sum(gdh * dh, axis=0) / D) * dh)
    dx_x = xr * (gxh - (tl.sum(gxh * xh, axis=0) / D) * xh)
    tl.store(ds_ptr + off, (ds_s + dx_x).to(ds_ptr.dtype.element_ty), mask=mask)
    tl.store(dd_ptr + off, (dd_d + dx_x).to(dd_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _boundary_mix_fwd_kernel(
    q_ptr, k_ptr, v_ptr, c_ptr, bl_ptr,
    ou_ptr, og_ptr, rh_ptr, rf_ptr,
    M, H: tl.constexpr, DH: tl.constexpr, DP: tl.constexpr, EPS: tl.constexpr,
):
    """Fuses o_t = sigmoid(bl) * (silu(q) * v) + (1 - sigmoid(bl)) * k + c,
    per-head RMSNorm o_u, and full-width RMSNorm o_g."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    d = tl.arange(0, DP)
    d_mask = d < DH
    base = m * H * DH

    sq_full = tl.zeros((), dtype=tl.float32)
    for h in tl.static_range(H):
        off = base + h * DH + d
        q = tl.load(q_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        c = tl.load(c_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.sigmoid(tl.load(bl_ptr + m * H + h).to(tl.float32))
        o = b * ((q * tl.sigmoid(q)) * v) + (1.0 - b) * k + c
        sq_h = tl.sum(o * o, axis=0)
        sq_full += sq_h
        r_h = tl.rsqrt(sq_h / DH + EPS)
        tl.store(rh_ptr + m * H + h, r_h)
        tl.store(ou_ptr + off, (o * r_h).to(ou_ptr.dtype.element_ty), mask=d_mask)

    r_f = tl.rsqrt(sq_full / (H * DH) + EPS)
    tl.store(rf_ptr + m, r_f)
    for h in tl.static_range(H):
        off = base + h * DH + d
        q = tl.load(q_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        c = tl.load(c_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.sigmoid(tl.load(bl_ptr + m * H + h).to(tl.float32))
        o = b * ((q * tl.sigmoid(q)) * v) + (1.0 - b) * k + c
        tl.store(og_ptr + off, (o * r_f).to(og_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _boundary_mix_bwd_kernel(
    q_ptr, k_ptr, v_ptr, c_ptr, bl_ptr, rh_ptr, rf_ptr,
    gou_ptr, gog_ptr,
    dq_ptr, dk_ptr, dv_ptr, dc_ptr, dbl_ptr,
    M, H: tl.constexpr, DH: tl.constexpr, DP: tl.constexpr,
):
    """Exact reverse pass of _boundary_mix_fwd_kernel without storing o_t."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    d = tl.arange(0, DP)
    d_mask = d < DH
    base = m * H * DH
    r_f = tl.load(rf_ptr + m).to(tl.float32)

    # Pass 1: dot(gog, og) over full width
    dot_full = tl.zeros((), dtype=tl.float32)
    for h in tl.static_range(H):
        off = base + h * DH + d
        q = tl.load(q_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        c = tl.load(c_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.sigmoid(tl.load(bl_ptr + m * H + h).to(tl.float32))
        o = b * ((q * tl.sigmoid(q)) * v) + (1.0 - b) * k + c
        gog = tl.load(gog_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        dot_full += tl.sum(gog * (o * r_f), axis=0)
    mean_full = dot_full / (H * DH)

    # Pass 2: combine head and full RMSNorm grads, propagate to q, k, v, c, bl
    for h in tl.static_range(H):
        off = base + h * DH + d
        q = tl.load(q_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        c = tl.load(c_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.sigmoid(tl.load(bl_ptr + m * H + h).to(tl.float32))
        sq = tl.sigmoid(q)
        silu_q = q * sq
        o = b * (silu_q * v) + (1.0 - b) * k + c

        r_h = tl.load(rh_ptr + m * H + h).to(tl.float32)
        gou = tl.load(gou_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        gog = tl.load(gog_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        ou = o * r_h
        og = o * r_f
        do_u = r_h * (gou - (tl.sum(gou * ou, axis=0) / DH) * ou)
        do_g = r_f * (gog - mean_full * og)
        do = do_u + do_g

        dsilu_q = sq * (1.0 + q * (1.0 - sq))
        dq = do * (b * v * dsilu_q)
        dk = do * (1.0 - b)
        dv = do * (b * silu_q)
        dbl = tl.sum(do * (silu_q * v - k), axis=0) * (b * (1.0 - b))

        tl.store(dq_ptr + off, dq.to(dq_ptr.dtype.element_ty), mask=d_mask)
        tl.store(dk_ptr + off, dk.to(dk_ptr.dtype.element_ty), mask=d_mask)
        tl.store(dv_ptr + off, dv.to(dv_ptr.dtype.element_ty), mask=d_mask)
        tl.store(dc_ptr + off, do.to(dc_ptr.dtype.element_ty), mask=d_mask)
        tl.store(dbl_ptr + m * H + h, dbl.to(dbl_ptr.dtype.element_ty))


@triton.jit
def _commit_fwd_kernel(
    s_ptr, d_ptr, gl_ptr, u_ptr,
    sn_ptr, gr_ptr,
    n, BLOCK: tl.constexpr,
):
    """Fuses g_r = 1 + tanh(g_logits) and s_next = s_prev + g_r * delta + u_r."""
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = at < n
    s = tl.load(s_ptr + at, mask=mask, other=0.0).to(tl.float32)
    dl = tl.load(d_ptr + at, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(gl_ptr + at, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + at, mask=mask, other=0.0).to(tl.float32)
    g_r = 1.0 + _tanh(gl)
    s_next = s + g_r * dl + u
    tl.store(gr_ptr + at, g_r.to(gr_ptr.dtype.element_ty), mask=mask)
    tl.store(sn_ptr + at, s_next.to(sn_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _commit_bwd_kernel(
    d_ptr, gl_ptr, gsn_ptr, ggr_ptr,
    ds_ptr, dd_ptr, dgl_ptr, du_ptr,
    n, BLOCK: tl.constexpr, HAS_GGR: tl.constexpr,
):
    """Exact reverse pass of _commit_fwd_kernel."""
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = at < n
    dl = tl.load(d_ptr + at, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(gl_ptr + at, mask=mask, other=0.0).to(tl.float32)
    gsn = tl.load(gsn_ptr + at, mask=mask, other=0.0).to(tl.float32)
    t = _tanh(gl)
    g_r = 1.0 + t
    g_gate = gsn * dl
    if HAS_GGR:
        g_gate = g_gate + tl.load(ggr_ptr + at, mask=mask, other=0.0).to(tl.float32)
    dgl = g_gate * (1.0 - t * t)
    tl.store(ds_ptr + at, gsn.to(ds_ptr.dtype.element_ty), mask=mask)
    tl.store(dd_ptr + at, (gsn * g_r).to(dd_ptr.dtype.element_ty), mask=mask)
    tl.store(dgl_ptr + at, dgl.to(dgl_ptr.dtype.element_ty), mask=mask)
    tl.store(du_ptr + at, gsn.to(du_ptr.dtype.element_ty), mask=mask)


class _TripleNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_prev, delta, eps):
        B, T, D = delta.shape
        M = B * T
        s_c, d_c = s_prev.contiguous(), delta.contiguous()
        dtype = delta.dtype
        sh = torch.empty((M, D), dtype=dtype, device=delta.device)
        dh = torch.empty((M, D), dtype=dtype, device=delta.device)
        xh = torch.empty((M, D), dtype=dtype, device=delta.device)
        sr = torch.empty((M,), dtype=torch.float32, device=delta.device)
        dr = torch.empty((M,), dtype=torch.float32, device=delta.device)
        xr = torch.empty((M,), dtype=torch.float32, device=delta.device)
        dp = triton.next_power_of_2(D)
        _triple_norm_fwd_kernel[(M,)](
            s_c, d_c, sh, dh, xh, sr, dr, xr,
            M, D=D, DP=dp, EPS=eps, num_warps=_warps(dp),
        )
        ctx.save_for_backward(s_c, d_c, sr, dr, xr)
        ctx.shape, ctx.dp = (B, T, D), dp
        return sh.view(B, T, D), dh.view(B, T, D), xh.view(B, T, D)

    @staticmethod
    @once_differentiable
    def backward(ctx, gsh, gdh, gxh):
        B, T, D = ctx.shape
        M = B * T
        s_c, d_c, sr, dr, xr = ctx.saved_tensors
        gsh_c = gsh.contiguous() if gsh is not None else torch.zeros_like(s_c)
        gdh_c = gdh.contiguous() if gdh is not None else torch.zeros_like(d_c)
        gxh_c = gxh.contiguous() if gxh is not None else torch.zeros_like(d_c)
        ds = torch.empty_like(s_c)
        dd = torch.empty_like(d_c)
        _triple_norm_bwd_kernel[(M,)](
            s_c, d_c, sr, dr, xr, gsh_c, gdh_c, gxh_c, ds, dd,
            M, D=D, DP=ctx.dp, num_warps=_warps(ctx.dp),
        )
        return ds.view(B, T, D), dd.view(B, T, D), None


class _BoundaryMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, c, beta_logits, heads, head_dim, eps):
        B, T, D = q.shape
        M = B * T
        q_c, k_c, v_c, c_c, bl_c = (t.contiguous() for t in (q, k, v, c, beta_logits))
        dtype = q.dtype
        ou = torch.empty((M, D), dtype=dtype, device=q.device)
        og = torch.empty((M, D), dtype=dtype, device=q.device)
        rh = torch.empty((M, heads), dtype=torch.float32, device=q.device)
        rf = torch.empty((M,), dtype=torch.float32, device=q.device)
        dp = triton.next_power_of_2(head_dim)
        _boundary_mix_fwd_kernel[(M,)](
            q_c, k_c, v_c, c_c, bl_c, ou, og, rh, rf,
            M, H=heads, DH=head_dim, DP=dp, EPS=eps, num_warps=_warps(dp),
        )
        ctx.save_for_backward(q_c, k_c, v_c, c_c, bl_c, rh, rf)
        ctx.meta = (B, T, D, heads, head_dim, dp)
        return ou.view(B, T, D), og.view(B, T, D)

    @staticmethod
    @once_differentiable
    def backward(ctx, gou, gog):
        B, T, D, heads, head_dim, dp = ctx.meta
        M = B * T
        q_c, k_c, v_c, c_c, bl_c, rh, rf = ctx.saved_tensors
        gou_c = gou.contiguous() if gou is not None else torch.zeros_like(q_c)
        gog_c = gog.contiguous() if gog is not None else torch.zeros_like(q_c)
        dq, dk, dv, dc = (torch.empty_like(t) for t in (q_c, k_c, v_c, c_c))
        dbl = torch.empty_like(bl_c)
        _boundary_mix_bwd_kernel[(M,)](
            q_c, k_c, v_c, c_c, bl_c, rh, rf, gou_c, gog_c,
            dq, dk, dv, dc, dbl,
            M, H=heads, DH=head_dim, DP=dp, num_warps=_warps(dp),
        )
        return dq.view(B, T, D), dk.view(B, T, D), dv.view(B, T, D), dc.view(B, T, D), dbl.view(B, T, heads), None, None, None


class _Commit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_prev, delta, g_logits, u_r):
        s_c, d_c, gl_c, u_c = (t.contiguous() for t in (s_prev, delta, g_logits, u_r))
        sn = torch.empty_like(d_c)
        gr = torch.empty_like(d_c)
        n = d_c.numel()
        block = 1024
        _commit_fwd_kernel[(triton.cdiv(n, block),)](s_c, d_c, gl_c, u_c, sn, gr, n, BLOCK=block)
        ctx.save_for_backward(d_c, gl_c)
        ctx.s_dtype, ctx.u_dtype = s_prev.dtype, u_r.dtype
        return sn, gr

    @staticmethod
    @once_differentiable
    def backward(ctx, gsn, ggr):
        d_c, gl_c = ctx.saved_tensors
        gsn_c = gsn.contiguous() if gsn is not None else torch.zeros_like(d_c)
        has_ggr = ggr is not None
        ggr_c = ggr.contiguous() if has_ggr else d_c
        ds = torch.empty(d_c.shape, dtype=ctx.s_dtype, device=d_c.device)
        dd = torch.empty_like(d_c)
        dgl = torch.empty_like(gl_c)
        du = torch.empty(d_c.shape, dtype=ctx.u_dtype, device=d_c.device)
        n = d_c.numel()
        block = 1024
        _commit_bwd_kernel[(triton.cdiv(n, block),)](
            d_c, gl_c, gsn_c, ggr_c, ds, dd, dgl, du,
            n, BLOCK=block, HAS_GGR=has_ggr,
        )
        return ds, dd, dgl, du


def triple_rmsnorm(s_prev, delta, eps):
    return _TripleNorm.apply(s_prev, delta, eps)


def boundary_mix(q, k, v, c, beta_logits, heads, head_dim, eps):
    return _BoundaryMix.apply(q, k, v, c, beta_logits, heads, head_dim, eps)


def commit(s_prev, delta, g_logits, u_r):
    return _Commit.apply(s_prev, delta, g_logits, u_r)
