"""Fused Triton kernels for cross-loop state transitions (loop_ops.py),
forward and backward:

- Cross-Loop Residual (OmegaLoop, arXiv 2612.35519, Eqs. 3-4):
  `clr_norm(s, weight, eps)` and fused `clr_add_norm(s, r, weight, eps)`
  which accumulates `s_next = s + r` and computes `s_hat = RMSNorm(s_next)`
  in a single HBM pass.
- FERN Zero-Homogeneous State Anchor (Eq. 1):
  `fern_unit_rms(h, eps)` (parameter-free unit-RMS normalization) and
  `fern_combine(x0, wh_out, eps)` (`x0 + sg(RMS(x0)) * wh_out` with
  detached `RMS(x0)` in backward).
- Shift-Residual Parallel (OmegaLoop, arXiv 2612.35519, Eqs. 10-11):
  `srp_fuse(h_in, b_prev, has_prev, weight, eps)` fusing both parameter-free
  unit-RMS normalizations, the masked sum, and the shared learnable RMSNorm
  into one kernel.

Block sizes and warp counts are fixed from width, never timed, so runs stay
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


# ---- Cross-Loop Residual (CLR): fused RMSNorm and residual-add + RMSNorm ----

@triton.jit
def _clr_norm_fwd_kernel(
    s_ptr, w_ptr, out_ptr, rstd_ptr,
    M, D: tl.constexpr, DP: tl.constexpr, EPS: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    s = tl.load(s_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(s * s, axis=0) / D + EPS)
    out = (s * rstd) * w
    tl.store(rstd_ptr + m, rstd)
    tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _clr_norm_bwd_kernel(
    s_ptr, w_ptr, rstd_ptr, dout_ptr, ds_ptr, dw_part_ptr,
    M, D: tl.constexpr, DP: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    s = tl.load(s_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + m).to(tl.float32)
    dout = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
    normed = s * rstd
    dw = dout * normed
    gn = dout * w
    ds = rstd * (gn - (tl.sum(gn * normed, axis=0) / D) * normed)
    tl.store(ds_ptr + off, ds.to(ds_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_part_ptr + off, dw, mask=mask)


@triton.jit
def _clr_add_norm_fwd_kernel(
    s_ptr, r_ptr, w_ptr, s_next_ptr, s_hat_ptr, rstd_ptr,
    M, D: tl.constexpr, DP: tl.constexpr, EPS: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    s = tl.load(s_ptr + off, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
    s_next = s + r
    rstd = tl.rsqrt(tl.sum(s_next * s_next, axis=0) / D + EPS)
    s_hat = (s_next * rstd) * w
    tl.store(rstd_ptr + m, rstd)
    tl.store(s_next_ptr + off, s_next.to(s_next_ptr.dtype.element_ty), mask=mask)
    tl.store(s_hat_ptr + off, s_hat.to(s_hat_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _clr_add_norm_bwd_kernel(
    s_next_ptr, w_ptr, rstd_ptr, ds_next_ptr, ds_hat_ptr, d_total_ptr, dw_part_ptr,
    M, D: tl.constexpr, DP: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    s_next = tl.load(s_next_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + m).to(tl.float32)
    ds_next = tl.load(ds_next_ptr + off, mask=mask, other=0.0).to(tl.float32)
    ds_hat = tl.load(ds_hat_ptr + off, mask=mask, other=0.0).to(tl.float32)
    normed = s_next * rstd
    dw = ds_hat * normed
    gn = ds_hat * w
    d_total = ds_next + rstd * (gn - (tl.sum(gn * normed, axis=0) / D) * normed)
    tl.store(d_total_ptr + off, d_total.to(d_total_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_part_ptr + off, dw, mask=mask)


class _ClrNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, weight, eps):
        shape = s.shape
        D = shape[-1]
        M = s.numel() // D
        s_c = s.reshape(M, D).contiguous()
        w_c = weight.contiguous()
        out = torch.empty_like(s_c)
        rstd = torch.empty((M,), dtype=torch.float32, device=s.device)
        dp = triton.next_power_of_2(D)
        _clr_norm_fwd_kernel[(M,)](s_c, w_c, out, rstd, M, D=D, DP=dp, EPS=eps, num_warps=_warps(dp))
        ctx.save_for_backward(s_c, w_c, rstd)
        ctx.meta = (shape, M, D, dp, weight.dtype)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        shape, M, D, dp, w_dtype = ctx.meta
        s_c, w_c, rstd = ctx.saved_tensors
        dout_c = dout.reshape(M, D).contiguous()
        ds = torch.empty_like(s_c)
        dw_part = torch.empty((M, D), dtype=torch.float32, device=s_c.device)
        _clr_norm_bwd_kernel[(M,)](s_c, w_c, rstd, dout_c, ds, dw_part, M, D=D, DP=dp, num_warps=_warps(dp))
        return ds.view(shape), dw_part.sum(0).to(w_dtype), None


class _ClrAddNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, r, weight, eps):
        shape = s.shape
        D = shape[-1]
        M = s.numel() // D
        s_c = s.reshape(M, D).contiguous()
        r_c = r.reshape(M, D).contiguous()
        w_c = weight.contiguous()
        s_next = torch.empty_like(s_c)
        s_hat = torch.empty_like(s_c)
        rstd = torch.empty((M,), dtype=torch.float32, device=s.device)
        dp = triton.next_power_of_2(D)
        _clr_add_norm_fwd_kernel[(M,)](
            s_c, r_c, w_c, s_next, s_hat, rstd, M, D=D, DP=dp, EPS=eps, num_warps=_warps(dp),
        )
        ctx.save_for_backward(s_next, w_c, rstd)
        ctx.meta = (shape, M, D, dp, r.dtype, weight.dtype)
        return s_next.view(shape), s_hat.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, ds_next, ds_hat):
        shape, M, D, dp, r_dtype, w_dtype = ctx.meta
        s_next, w_c, rstd = ctx.saved_tensors
        dsn_c = ds_next.reshape(M, D).contiguous() if ds_next is not None else torch.zeros_like(s_next)
        dsh_c = ds_hat.reshape(M, D).contiguous() if ds_hat is not None else torch.zeros_like(s_next)
        d_total = torch.empty_like(s_next)
        dw_part = torch.empty((M, D), dtype=torch.float32, device=s_next.device)
        _clr_add_norm_bwd_kernel[(M,)](
            s_next, w_c, rstd, dsn_c, dsh_c, d_total, dw_part, M, D=D, DP=dp, num_warps=_warps(dp),
        )
        ds = d_total.view(shape)
        dr = ds if r_dtype == ds.dtype else ds.to(r_dtype)
        return ds, dr, dw_part.sum(0).to(w_dtype), None


def clr_norm(s, weight, eps: float):
    return _ClrNorm.apply(s, weight, eps)


def clr_add_norm(s, r, weight, eps: float):
    return _ClrAddNorm.apply(s, r, weight, eps)


# ---- FERN Zero-Homogeneous State Anchor: unit RMS and stopgrad-RMS combine ----

@triton.jit
def _unit_rms_fwd_kernel(
    h_ptr, out_ptr, rstd_ptr,
    M, D: tl.constexpr, DP: tl.constexpr, EPS: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / D + EPS)
    out = h * rstd
    tl.store(rstd_ptr + m, rstd)
    tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _unit_rms_bwd_kernel(
    h_ptr, rstd_ptr, dout_ptr, dh_ptr,
    M, D: tl.constexpr, DP: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + m).to(tl.float32)
    dout = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = h * rstd
    dh = rstd * (dout - (tl.sum(dout * u, axis=0) / D) * u)
    tl.store(dh_ptr + off, dh.to(dh_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fern_combine_fwd_kernel(
    x0_ptr, wh_ptr, out_ptr, rms_ptr,
    M, D: tl.constexpr, DP: tl.constexpr, EPS: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    x0 = tl.load(x0_ptr + off, mask=mask, other=0.0).to(tl.float32)
    wh = tl.load(wh_ptr + off, mask=mask, other=0.0).to(tl.float32)
    rms = tl.sqrt(tl.sum(x0 * x0, axis=0) / D + EPS)
    out = x0 + rms * wh
    tl.store(rms_ptr + m, rms)
    tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fern_combine_bwd_kernel(
    rms_ptr, dout_ptr, dwh_ptr,
    M, D: tl.constexpr, DP: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    rms = tl.load(rms_ptr + m).to(tl.float32)
    dout = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
    dwh = dout * rms
    tl.store(dwh_ptr + off, dwh.to(dwh_ptr.dtype.element_ty), mask=mask)


class _FernUnitRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, eps):
        shape = h.shape
        D = shape[-1]
        M = h.numel() // D
        h_c = h.reshape(M, D).contiguous()
        out = torch.empty_like(h_c)
        rstd = torch.empty((M,), dtype=torch.float32, device=h.device)
        dp = triton.next_power_of_2(D)
        _unit_rms_fwd_kernel[(M,)](h_c, out, rstd, M, D=D, DP=dp, EPS=eps, num_warps=_warps(dp))
        ctx.save_for_backward(h_c, rstd)
        ctx.meta = (shape, M, D, dp)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        shape, M, D, dp = ctx.meta
        h_c, rstd = ctx.saved_tensors
        dout_c = dout.reshape(M, D).contiguous()
        dh = torch.empty_like(h_c)
        _unit_rms_bwd_kernel[(M,)](h_c, rstd, dout_c, dh, M, D=D, DP=dp, num_warps=_warps(dp))
        return dh.view(shape), None


class _FernCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, wh_out, eps):
        shape = x0.shape
        D = shape[-1]
        M = x0.numel() // D
        x0_c = x0.reshape(M, D).contiguous()
        wh_c = wh_out.reshape(M, D).contiguous()
        out = torch.empty_like(x0_c)
        rms = torch.empty((M,), dtype=torch.float32, device=x0.device)
        dp = triton.next_power_of_2(D)
        _fern_combine_fwd_kernel[(M,)](x0_c, wh_c, out, rms, M, D=D, DP=dp, EPS=eps, num_warps=_warps(dp))
        ctx.save_for_backward(rms)
        ctx.meta = (shape, M, D, dp, x0.dtype, wh_out.dtype)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        shape, M, D, dp, x0_dtype, wh_dtype = ctx.meta
        rms, = ctx.saved_tensors
        dout_c = dout.reshape(M, D).contiguous()
        dwh = torch.empty((M, D), dtype=wh_dtype, device=dout.device)
        _fern_combine_bwd_kernel[(M,)](rms, dout_c, dwh, M, D=D, DP=dp, num_warps=_warps(dp))
        dx0 = dout if dout.dtype == x0_dtype else dout.to(x0_dtype)
        return dx0, dwh.view(shape), None


def fern_unit_rms(h, eps: float):
    return _FernUnitRMS.apply(h, eps)


def fern_combine(x0, wh_out, eps: float):
    return _FernCombine.apply(x0, wh_out, eps)


# ---- Shift-Residual Parallel (SRP): fused dual unit-RMS + learnable RMSNorm ----

@triton.jit
def _srp_fuse_fwd_kernel(
    h_ptr, b_ptr, hp_ptr, w_ptr, out_ptr, rh_ptr, rb_ptr, ru_ptr,
    M, T, D: tl.constexpr, DP: tl.constexpr,
    USE_PREV: tl.constexpr, HP_IS_1D: tl.constexpr, EPS: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c

    h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
    rh = tl.rsqrt(tl.sum(h * h, axis=0) / D + EPS)
    uh = h * rh
    tl.store(rh_ptr + m, rh)

    if USE_PREV:
        p_idx = (m % T) if HP_IS_1D else m
        hp = tl.load(hp_ptr + p_idx) != 0
        b = tl.load(b_ptr + off, mask=mask, other=0.0).to(tl.float32)
        rb = tl.where(hp, tl.rsqrt(tl.sum(b * b, axis=0) / D + EPS), 0.0)
        tl.store(rb_ptr + m, rb)
        u = tl.where(hp, uh + b * rb, uh)
    else:
        u = uh

    ru = tl.rsqrt(tl.sum(u * u, axis=0) / D + EPS)
    tl.store(ru_ptr + m, ru)
    out = (u * ru) * w
    tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _srp_fuse_bwd_kernel(
    h_ptr, b_ptr, hp_ptr, w_ptr, rh_ptr, rb_ptr, ru_ptr, dout_ptr,
    dh_ptr, db_ptr, dw_part_ptr,
    M, T, D: tl.constexpr, DP: tl.constexpr,
    USE_PREV: tl.constexpr, HP_IS_1D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c

    h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
    rh = tl.load(rh_ptr + m).to(tl.float32)
    ru = tl.load(ru_ptr + m).to(tl.float32)
    dout = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)

    uh = h * rh
    if USE_PREV:
        p_idx = (m % T) if HP_IS_1D else m
        hp = tl.load(hp_ptr + p_idx) != 0
        b = tl.load(b_ptr + off, mask=mask, other=0.0).to(tl.float32)
        rb = tl.load(rb_ptr + m).to(tl.float32)
        ub = tl.where(hp, b * rb, 0.0)
        u = uh + ub
    else:
        u = uh

    nu = u * ru
    dw = dout * nu
    gn = dout * w
    du = ru * (gn - (tl.sum(gn * nu, axis=0) / D) * nu)
    dh = rh * (du - (tl.sum(du * uh, axis=0) / D) * uh)

    tl.store(dh_ptr + off, dh.to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_part_ptr + off, dw, mask=mask)

    if USE_PREV:
        db = tl.where(hp, rb * (du - (tl.sum(du * ub, axis=0) / D) * ub), 0.0)
        tl.store(db_ptr + off, db.to(db_ptr.dtype.element_ty), mask=mask)


class _SrpFuse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_in, b_prev, has_prev, weight, eps):
        B, T, D = h_in.shape
        M = B * T
        h_c = h_in.reshape(M, D).contiguous()
        w_c = weight.contiguous()
        use_prev = b_prev is not None
        b_c = b_prev.reshape(M, D).contiguous() if use_prev else h_c
        hp_c = has_prev.to(torch.uint8).contiguous() if use_prev else h_c
        hp_1d = use_prev and hp_c.ndim == 1
        out = torch.empty_like(h_c)
        rh = torch.empty((M,), dtype=torch.float32, device=h_in.device)
        rb = torch.empty((M,), dtype=torch.float32, device=h_in.device) if use_prev else rh
        ru = torch.empty((M,), dtype=torch.float32, device=h_in.device)
        dp = triton.next_power_of_2(D)
        _srp_fuse_fwd_kernel[(M,)](
            h_c, b_c, hp_c, w_c, out, rh, rb, ru,
            M, T, D=D, DP=dp, USE_PREV=use_prev, HP_IS_1D=hp_1d, EPS=eps, num_warps=_warps(dp),
        )
        ctx.save_for_backward(h_c, b_c, hp_c, w_c, rh, rb, ru)
        ctx.meta = (B, T, D, dp, use_prev, hp_1d, b_prev.dtype if use_prev else None, weight.dtype)
        return out.view(B, T, D)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        B, T, D, dp, use_prev, hp_1d, b_dtype, w_dtype = ctx.meta
        M = B * T
        h_c, b_c, hp_c, w_c, rh, rb, ru = ctx.saved_tensors
        dout_c = dout.reshape(M, D).contiguous()
        dh = torch.empty_like(h_c)
        db = torch.empty((M, D), dtype=b_dtype, device=h_c.device) if use_prev else dh
        dw_part = torch.empty((M, D), dtype=torch.float32, device=h_c.device)
        _srp_fuse_bwd_kernel[(M,)](
            h_c, b_c, hp_c, w_c, rh, rb, ru, dout_c,
            dh, db, dw_part,
            M, T, D=D, DP=dp, USE_PREV=use_prev, HP_IS_1D=hp_1d, num_warps=_warps(dp),
        )
        return (dh.view(B, T, D), db.view(B, T, D) if use_prev else None, None,
                dw_part.sum(0).to(w_dtype), None)


def srp_fuse(h_in, b_prev, has_prev, weight, eps: float):
    return _SrpFuse.apply(h_in, b_prev, has_prev, weight, eps)
