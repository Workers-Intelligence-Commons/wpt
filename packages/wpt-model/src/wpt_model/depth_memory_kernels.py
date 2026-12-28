"""Fused Triton kernels for Linear Depth Memory (depth_memory.py), forward
and backward.

Each program owns one (token, group) tile (Dv x Dk for M, Dk x Dk for P) in
registers, eliminating all intermediate einsum / outer-product HBM tensors
and hundreds of kernel launches per pass in both delta-rule and exact
Sherman-Morrison RLS modes.

Block sizes and warp counts are fixed from (Dv, Dk), never timed, so runs
stay repeatable bit for bit.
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
def _delta_update_fwd_kernel(
    M_ptr, v_ptr, k_ptr, w_ptr, l_ptr, out_ptr,
    N, G: tl.constexpr, DV: tl.constexpr, DK: tl.constexpr,
    DPV: tl.constexpr, DPK: tl.constexpr,
    HAS_OMEGA: tl.constexpr, HAS_LAM: tl.constexpr,
):
    """One program per (token, group) index n in [0, BT * G)."""
    n = tl.program_id(0).to(tl.int64)
    if n >= N:
        return
    i = tl.arange(0, DPV)
    j = tl.arange(0, DPK)
    im, jm = i < DV, j < DK
    mm = im[:, None] & jm[None, :]
    m_off = n * DV * DK + i[:, None] * DK + j[None, :]

    M_mat = tl.load(M_ptr + m_off, mask=mm, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + n * DV + i, mask=im, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + n * DK + j, mask=jm, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + n).to(tl.float32) if HAS_OMEGA else 1.0
    l = tl.load(l_ptr + (n % G)).to(tl.float32) if HAS_LAM else 1.0

    pred = tl.sum(M_mat * k[None, :], axis=1)
    err = (v - pred) * w
    M_next = l * M_mat + err[:, None] * k[None, :]
    tl.store(out_ptr + m_off, M_next, mask=mm)


@triton.jit
def _delta_update_bwd_kernel(
    M_ptr, v_ptr, k_ptr, w_ptr, l_ptr, dM_next_ptr,
    dM_ptr, dv_ptr, dk_ptr, dw_ptr, dl_part_ptr,
    N, G: tl.constexpr, DV: tl.constexpr, DK: tl.constexpr,
    DPV: tl.constexpr, DPK: tl.constexpr,
    HAS_OMEGA: tl.constexpr, HAS_LAM: tl.constexpr,
):
    """Exact reverse pass of _delta_update_fwd_kernel in registers."""
    n = tl.program_id(0).to(tl.int64)
    if n >= N:
        return
    i = tl.arange(0, DPV)
    j = tl.arange(0, DPK)
    im, jm = i < DV, j < DK
    mm = im[:, None] & jm[None, :]
    m_off = n * DV * DK + i[:, None] * DK + j[None, :]

    M_mat = tl.load(M_ptr + m_off, mask=mm, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + n * DV + i, mask=im, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + n * DK + j, mask=jm, other=0.0).to(tl.float32)
    dMn = tl.load(dM_next_ptr + m_off, mask=mm, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + n).to(tl.float32) if HAS_OMEGA else 1.0
    l = tl.load(l_ptr + (n % G)).to(tl.float32) if HAS_LAM else 1.0

    pred = tl.sum(M_mat * k[None, :], axis=1)
    diff = v - pred
    g_err = tl.sum(dMn * k[None, :], axis=1)
    dv = g_err * w
    g_pred = -dv
    dM_prev = l * dMn + g_pred[:, None] * k[None, :]
    dk = tl.sum(dMn * (w * diff)[:, None], axis=0) + tl.sum(M_mat * g_pred[:, None], axis=0)

    tl.store(dM_ptr + m_off, dM_prev, mask=mm)
    tl.store(dv_ptr + n * DV + i, dv, mask=im)
    tl.store(dk_ptr + n * DK + j, dk, mask=jm)
    if HAS_OMEGA:
        tl.store(dw_ptr + n, tl.sum(g_err * diff, axis=0))
    if HAS_LAM:
        tl.store(dl_part_ptr + n, tl.sum(tl.sum(dMn * M_mat, axis=1), axis=0))


@triton.jit
def _rls_update_fwd_kernel(
    M_ptr, P_ptr, v_ptr, k_ptr, w_ptr, l_ptr,
    Mn_ptr, Pn_ptr,
    N, G: tl.constexpr, DV: tl.constexpr, DK: tl.constexpr,
    DPV: tl.constexpr, DPK: tl.constexpr,
    HAS_OMEGA: tl.constexpr, HAS_LAM: tl.constexpr,
):
    """One program per (token, group): exact Sherman-Morrison RLS update in registers."""
    n = tl.program_id(0).to(tl.int64)
    if n >= N:
        return
    i = tl.arange(0, DPV)
    j = tl.arange(0, DPK)
    im, jm = i < DV, j < DK
    mm = im[:, None] & jm[None, :]
    pm = jm[:, None] & jm[None, :]
    m_off = n * DV * DK + i[:, None] * DK + j[None, :]
    p_off = n * DK * DK + j[:, None] * DK + j[None, :]

    M_mat = tl.load(M_ptr + m_off, mask=mm, other=0.0).to(tl.float32)
    P_mat = tl.load(P_ptr + p_off, mask=pm, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + n * DV + i, mask=im, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + n * DK + j, mask=jm, other=0.0).to(tl.float32)
    l = tl.load(l_ptr + (n % G)).to(tl.float32) if HAS_LAM else 1.0
    if HAS_OMEGA:
        w = tl.load(w_ptr + n).to(tl.float32)
        s = tl.sqrt(tl.maximum(w, 1e-12))
        kb = k * s
        vb = v * s
    else:
        kb = k
        vb = v

    p = tl.sum(P_mat * kb[None, :], axis=1)
    denom = tl.maximum(l + tl.sum(kb * p, axis=0), 1e-6)
    kappa = p / denom
    u = vb - tl.sum(M_mat * kb[None, :], axis=1)
    M_next = M_mat + u[:, None] * kappa[None, :]
    P_next = (P_mat - kappa[:, None] * p[None, :]) / l
    tl.store(Mn_ptr + m_off, M_next, mask=mm)
    tl.store(Pn_ptr + p_off, P_next, mask=pm)


@triton.jit
def _rls_update_bwd_kernel(
    M_ptr, P_ptr, v_ptr, k_ptr, w_ptr, l_ptr,
    dMn_ptr, dPn_ptr,
    dM_ptr, dP_ptr, dv_ptr, dk_ptr, dw_ptr, dl_part_ptr,
    N, G: tl.constexpr, DV: tl.constexpr, DK: tl.constexpr,
    DPV: tl.constexpr, DPK: tl.constexpr,
    HAS_OMEGA: tl.constexpr, HAS_LAM: tl.constexpr,
):
    """Exact reverse pass of Sherman-Morrison RLS update in registers."""
    n = tl.program_id(0).to(tl.int64)
    if n >= N:
        return
    i = tl.arange(0, DPV)
    j = tl.arange(0, DPK)
    im, jm = i < DV, j < DK
    mm = im[:, None] & jm[None, :]
    pm = jm[:, None] & jm[None, :]
    m_off = n * DV * DK + i[:, None] * DK + j[None, :]
    p_off = n * DK * DK + j[:, None] * DK + j[None, :]

    M_mat = tl.load(M_ptr + m_off, mask=mm, other=0.0).to(tl.float32)
    P_mat = tl.load(P_ptr + p_off, mask=pm, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + n * DV + i, mask=im, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + n * DK + j, mask=jm, other=0.0).to(tl.float32)
    dMn = tl.load(dMn_ptr + m_off, mask=mm, other=0.0).to(tl.float32)
    dPn = tl.load(dPn_ptr + p_off, mask=pm, other=0.0).to(tl.float32)
    l = tl.load(l_ptr + (n % G)).to(tl.float32) if HAS_LAM else 1.0
    if HAS_OMEGA:
        w = tl.load(w_ptr + n).to(tl.float32)
        s = tl.sqrt(tl.maximum(w, 1e-12))
        kb = k * s
        vb = v * s
    else:
        w = 1.0
        s = 1.0
        kb = k
        vb = v

    # Recompute forward intermediates in registers
    p = tl.sum(P_mat * kb[None, :], axis=1)
    denom_raw = l + tl.sum(kb * p, axis=0)
    denom = tl.maximum(denom_raw, 1e-6)
    kappa = p / denom
    u = vb - tl.sum(M_mat * kb[None, :], axis=1)
    P_mid = P_mat - kappa[:, None] * p[None, :]
    P_next = P_mid / l

    # Reverse pass
    dP_mid = dPn / l
    du = tl.sum(dMn * kappa[None, :], axis=1)
    dkappa_M = tl.sum(dMn * u[:, None], axis=0)
    dM_prev = dMn - du[:, None] * kb[None, :]
    dkb = -tl.sum(M_mat * du[:, None], axis=0)

    dkappa = dkappa_M - tl.sum(dP_mid * p[None, :], axis=1)
    dp = -tl.sum(dP_mid * kappa[:, None], axis=0)

    dp = dp + dkappa / denom
    ddenom = -tl.sum(dkappa * kappa, axis=0) / denom
    ddenom_raw = tl.where(denom_raw > 1e-6, ddenom, 0.0)

    dkb = dkb + ddenom_raw * p
    dp = dp + ddenom_raw * kb

    dP_prev = dP_mid + dp[:, None] * kb[None, :]
    dkb = dkb + tl.sum(P_mat * dp[:, None], axis=0)

    tl.store(dM_ptr + m_off, dM_prev, mask=mm)
    tl.store(dP_ptr + p_off, dP_prev, mask=pm)
    tl.store(dv_ptr + n * DV + i, du * s, mask=im)
    tl.store(dk_ptr + n * DK + j, dkb * s, mask=jm)
    if HAS_OMEGA:
        ds = tl.sum(dkb * k, axis=0) + tl.sum(du * v, axis=0)
        dw = tl.where(w > 1e-12, ds * (0.5 / s), 0.0)
        tl.store(dw_ptr + n, dw)
    if HAS_LAM:
        dlam_div = -tl.sum(tl.sum(dPn * P_next, axis=1), axis=0) / l
        tl.store(dl_part_ptr + n, dlam_div + ddenom_raw)


@triton.jit
def _memory_read_fwd_kernel(
    x_ptr, M_ptr, q_ptr, out_ptr,
    N, DV: tl.constexpr, DK: tl.constexpr, DPV: tl.constexpr, DPK: tl.constexpr,
):
    """Fuses out = (x.float() + M @ q_tilde).to(x.dtype) in one register pass."""
    n = tl.program_id(0).to(tl.int64)
    if n >= N:
        return
    i = tl.arange(0, DPV)
    j = tl.arange(0, DPK)
    im, jm = i < DV, j < DK
    mm = im[:, None] & jm[None, :]
    M_mat = tl.load(M_ptr + n * DV * DK + i[:, None] * DK + j[None, :], mask=mm, other=0.0).to(tl.float32)
    q = tl.load(q_ptr + n * DK + j, mask=jm, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + n * DV + i, mask=im, other=0.0).to(tl.float32)
    out = x + tl.sum(M_mat * q[None, :], axis=1)
    tl.store(out_ptr + n * DV + i, out.to(out_ptr.dtype.element_ty), mask=im)


@triton.jit
def _memory_read_bwd_kernel(
    M_ptr, q_ptr, dout_ptr,
    dx_ptr, dM_ptr, dq_ptr,
    N, DV: tl.constexpr, DK: tl.constexpr, DPV: tl.constexpr, DPK: tl.constexpr,
):
    """Exact reverse pass of _memory_read_fwd_kernel."""
    n = tl.program_id(0).to(tl.int64)
    if n >= N:
        return
    i = tl.arange(0, DPV)
    j = tl.arange(0, DPK)
    im, jm = i < DV, j < DK
    mm = im[:, None] & jm[None, :]
    m_off = n * DV * DK + i[:, None] * DK + j[None, :]
    M_mat = tl.load(M_ptr + m_off, mask=mm, other=0.0).to(tl.float32)
    q = tl.load(q_ptr + n * DK + j, mask=jm, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + n * DV + i, mask=im, other=0.0).to(tl.float32)
    dM = dout[:, None] * q[None, :]
    dq = tl.sum(M_mat * dout[:, None], axis=0)
    tl.store(dx_ptr + n * DV + i, dout.to(dx_ptr.dtype.element_ty), mask=im)
    tl.store(dM_ptr + m_off, dM, mask=mm)
    tl.store(dq_ptr + n * DK + j, dq, mask=jm)


class _DeltaUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, v, k, omega, lam):
        B, T, G, Dv, Dk = M.shape
        N = B * T * G
        M_c, v_c, k_c = M.contiguous(), v.contiguous(), k.contiguous()
        has_w, has_l = omega is not None, lam is not None
        w_c = omega.contiguous() if has_w else k_c
        l_c = lam.contiguous() if has_l else k_c
        out = torch.empty_like(M_c)
        dpv, dpk = triton.next_power_of_2(Dv), triton.next_power_of_2(Dk)
        _delta_update_fwd_kernel[(N,)](
            M_c, v_c, k_c, w_c, l_c, out,
            N, G=G, DV=Dv, DK=Dk, DPV=dpv, DPK=dpk,
            HAS_OMEGA=has_w, HAS_LAM=has_l, num_warps=_warps(dpv * dpk),
        )
        ctx.save_for_backward(M_c, v_c, k_c, w_c if has_w else torch.empty(0, device=M.device),
                              l_c if has_l else torch.empty(0, device=M.device))
        ctx.meta = (B, T, G, Dv, Dk, dpv, dpk, has_w, has_l)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dM_next):
        B, T, G, Dv, Dk, dpv, dpk, has_w, has_l = ctx.meta
        N = B * T * G
        M_c, v_c, k_c, w_c, l_c = ctx.saved_tensors
        dMn = dM_next.contiguous()
        dM = torch.empty_like(M_c)
        dv = torch.empty_like(v_c)
        dk = torch.empty_like(k_c)
        dw = torch.empty((B, T, G), dtype=torch.float32, device=M_c.device) if has_w else k_c
        dl_part = torch.empty((B * T, G), dtype=torch.float32, device=M_c.device) if has_l else k_c
        _delta_update_bwd_kernel[(N,)](
            M_c, v_c, k_c, w_c if has_w else k_c, l_c if has_l else k_c, dMn,
            dM, dv, dk, dw, dl_part,
            N, G=G, DV=Dv, DK=Dk, DPV=dpv, DPK=dpk,
            HAS_OMEGA=has_w, HAS_LAM=has_l, num_warps=_warps(dpv * dpk),
        )
        return dM, dv, dk, (dw if has_w else None), (dl_part.sum(0) if has_l else None)


class _RlsUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, P, v, k, omega, lam):
        B, T, G, Dv, Dk = M.shape
        N = B * T * G
        M_c, P_c, v_c, k_c = M.contiguous(), P.contiguous(), v.contiguous(), k.contiguous()
        has_w, has_l = omega is not None, lam is not None
        w_c = omega.contiguous() if has_w else k_c
        l_c = lam.contiguous() if has_l else k_c
        Mn, Pn = torch.empty_like(M_c), torch.empty_like(P_c)
        dpv, dpk = triton.next_power_of_2(Dv), triton.next_power_of_2(Dk)
        _rls_update_fwd_kernel[(N,)](
            M_c, P_c, v_c, k_c, w_c, l_c, Mn, Pn,
            N, G=G, DV=Dv, DK=Dk, DPV=dpv, DPK=dpk,
            HAS_OMEGA=has_w, HAS_LAM=has_l, num_warps=_warps(max(dpv * dpk, dpk * dpk)),
        )
        ctx.save_for_backward(M_c, P_c, v_c, k_c, w_c if has_w else torch.empty(0, device=M.device),
                              l_c if has_l else torch.empty(0, device=M.device))
        ctx.meta = (B, T, G, Dv, Dk, dpv, dpk, has_w, has_l)
        return Mn, Pn

    @staticmethod
    @once_differentiable
    def backward(ctx, dMn, dPn):
        B, T, G, Dv, Dk, dpv, dpk, has_w, has_l = ctx.meta
        N = B * T * G
        M_c, P_c, v_c, k_c, w_c, l_c = ctx.saved_tensors
        dMn_c = dMn.contiguous() if dMn is not None else torch.zeros_like(M_c)
        dPn_c = dPn.contiguous() if dPn is not None else torch.zeros_like(P_c)
        dM, dP = torch.empty_like(M_c), torch.empty_like(P_c)
        dv, dk = torch.empty_like(v_c), torch.empty_like(k_c)
        dw = torch.empty((B, T, G), dtype=torch.float32, device=M_c.device) if has_w else k_c
        dl_part = torch.empty((B * T, G), dtype=torch.float32, device=M_c.device) if has_l else k_c
        _rls_update_bwd_kernel[(N,)](
            M_c, P_c, v_c, k_c, w_c if has_w else k_c, l_c if has_l else k_c,
            dMn_c, dPn_c, dM, dP, dv, dk, dw, dl_part,
            N, G=G, DV=Dv, DK=Dk, DPV=dpv, DPK=dpk,
            HAS_OMEGA=has_w, HAS_LAM=has_l, num_warps=_warps(max(dpv * dpk, dpk * dpk)),
        )
        return dM, dP, dv, dk, (dw if has_w else None), (dl_part.sum(0) if has_l else None)


class _MemoryRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, M, q_tilde):
        B, T, G, Dv, Dk = M.shape
        N = B * T * G
        x_c, M_c, q_c = x.contiguous(), M.contiguous(), q_tilde.contiguous()
        out = torch.empty_like(x_c)
        dpv, dpk = triton.next_power_of_2(Dv), triton.next_power_of_2(Dk)
        _memory_read_fwd_kernel[(N,)](
            x_c, M_c, q_c, out,
            N, DV=Dv, DK=Dk, DPV=dpv, DPK=dpk, num_warps=_warps(dpv * dpk),
        )
        ctx.save_for_backward(M_c, q_c)
        ctx.meta = (B, T, G, Dv, Dk, dpv, dpk, x.dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        B, T, G, Dv, Dk, dpv, dpk, x_dtype = ctx.meta
        N = B * T * G
        M_c, q_c = ctx.saved_tensors
        dout_c = dout.contiguous()
        dx = torch.empty((B, T, G * Dv), dtype=x_dtype, device=M_c.device)
        dM = torch.empty_like(M_c)
        dq = torch.empty_like(q_c)
        _memory_read_bwd_kernel[(N,)](
            M_c, q_c, dout_c, dx, dM, dq,
            N, DV=Dv, DK=Dk, DPV=dpv, DPK=dpk, num_warps=_warps(dpv * dpk),
        )
        return dx, dM, dq


def delta_update(M, v, k, omega, lam):
    return _DeltaUpdate.apply(M, v, k, omega, lam)


def rls_update(M, P, v, k, omega, lam):
    return _RlsUpdate.apply(M, P, v, k, omega, lam)


def memory_read(x, M, q_tilde):
    return _MemoryRead.apply(x, M, q_tilde)
