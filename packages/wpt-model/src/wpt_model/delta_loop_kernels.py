"""Fused Triton kernels for DeltaLoop (delta_loop.py), forward and backward.

Runs on CUDA outside torch.compile (wpt eval, generation, and uncompiled
passes), eliminating the multiple FP32 intermediate HBM reads/writes of
global + per-head RMS normalization, cosine similarity, directional erasure,
gate input packing, and bounded magnitude scaling.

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
def _prepare_fwd_kernel(
    c_ptr, p_ptr, u_ptr, p_hat_ptr, proj_ptr, stats_ptr,
    M, H: tl.constexpr, DH: tl.constexpr, DP: tl.constexpr,
    HAS_PREV: tl.constexpr, EPS: tl.constexpr,
):
    """One program per token m: global unit-RMS u, per-head log-RMS tau,
    and (when HAS_PREV) unit-RMS p_hat, cosine rho, and projection <u, p_hat>/dh."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    d = tl.arange(0, DP)
    d_mask = d < DH
    base = m * H * DH

    # Pass 1: accumulate global and per-head squares
    sq_all = tl.zeros((), dtype=tl.float32)
    for h in tl.static_range(H):
        off = base + h * DH + d
        c_h = tl.load(c_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        sq_h = tl.sum(c_h * c_h, axis=0)
        sq_all += sq_h
        head_rms = tl.sqrt(sq_h / DH + EPS)
        tau_h = tl.log(head_rms + EPS)
        tl.store(stats_ptr + m * (2 * H) + h, tau_h)

    inv_rms_all = tl.rsqrt(sq_all / (H * DH) + EPS)

    # Pass 2: normalize c -> u, and compute p_hat, rho, proj
    for h in tl.static_range(H):
        off = base + h * DH + d
        c_h = tl.load(c_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        u_h = c_h * inv_rms_all
        tl.store(u_ptr + off, u_h, mask=d_mask)
        if HAS_PREV:
            p_h = tl.load(p_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            p_rms = tl.sqrt(tl.sum(p_h * p_h, axis=0) / DH + EPS)
            p_hat_h = p_h / p_rms
            u_rms = tl.sqrt(tl.sum(u_h * u_h, axis=0) / DH + EPS)
            dot_up = tl.sum(u_h * p_h, axis=0) / DH
            rho_h = dot_up / (u_rms * p_rms)
            proj_h = dot_up / p_rms
            tl.store(p_hat_ptr + off, p_hat_h, mask=d_mask)
            tl.store(proj_ptr + m * H + h, proj_h)
            tl.store(stats_ptr + m * (2 * H) + H + h, rho_h)
        else:
            tl.store(stats_ptr + m * (2 * H) + H + h, tl.zeros((), dtype=tl.float32))


@triton.jit
def _prepare_bwd_kernel(
    c_ptr, p_ptr, u_ptr, p_hat_ptr,
    du_ptr, dp_hat_ptr, dproj_ptr, dstats_ptr,
    dc_ptr, dp_ptr,
    M, H: tl.constexpr, DH: tl.constexpr, DP: tl.constexpr,
    HAS_PREV: tl.constexpr, EPS: tl.constexpr,
):
    """Exact reverse pass of _prepare_fwd_kernel in one program per token m."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    d = tl.arange(0, DP)
    d_mask = d < DH
    base = m * H * DH

    sq_all = tl.zeros((), dtype=tl.float32)
    dot_gu_u = tl.zeros((), dtype=tl.float32)
    for h in tl.static_range(H):
        off = base + h * DH + d
        c_h = tl.load(c_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        sq_all += tl.sum(c_h * c_h, axis=0)
        u_h = tl.load(u_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        gu_h = tl.load(du_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        if HAS_PREV:
            p_h = tl.load(p_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            p_hat_h = tl.load(p_hat_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            p_rms = tl.sqrt(tl.sum(p_h * p_h, axis=0) / DH + EPS)
            u_rms = tl.sqrt(tl.sum(u_h * u_h, axis=0) / DH + EPS)
            proj_h = tl.sum(u_h * p_hat_h, axis=0) / DH
            rho_h = proj_h / u_rms
            dproj_h = tl.load(dproj_ptr + m * H + h).to(tl.float32)
            drho_h = tl.load(dstats_ptr + m * (2 * H) + H + h).to(tl.float32)
            inv_u_rms = 1.0 / u_rms
            gu_h = (gu_h
                    + (dproj_h / DH) * p_hat_h
                    + (drho_h * inv_u_rms / DH) * (p_hat_h - (rho_h * inv_u_rms) * u_h))
            gp_hat_h = tl.load(dp_hat_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            gp_hat_h = gp_hat_h + ((dproj_h + drho_h * inv_u_rms) / DH) * u_h
            mean_gp = tl.sum(gp_hat_h * p_hat_h, axis=0) / DH
            dp_h = (gp_hat_h - mean_gp * p_hat_h) / p_rms
            tl.store(dp_ptr + off, dp_h, mask=d_mask)
        dot_gu_u += tl.sum(gu_h * u_h, axis=0)

    rms_all = tl.sqrt(sq_all / (H * DH) + EPS)
    inv_rms_all = 1.0 / rms_all
    mean_gu_u = dot_gu_u / (H * DH)

    for h in tl.static_range(H):
        off = base + h * DH + d
        c_h = tl.load(c_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        u_h = tl.load(u_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        gu_h = tl.load(du_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        if HAS_PREV:
            p_hat_h = tl.load(p_hat_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            u_rms = tl.sqrt(tl.sum(u_h * u_h, axis=0) / DH + EPS)
            proj_h = tl.sum(u_h * p_hat_h, axis=0) / DH
            rho_h = proj_h / u_rms
            dproj_h = tl.load(dproj_ptr + m * H + h).to(tl.float32)
            drho_h = tl.load(dstats_ptr + m * (2 * H) + H + h).to(tl.float32)
            inv_u_rms = 1.0 / u_rms
            gu_h = (gu_h
                    + (dproj_h / DH) * p_hat_h
                    + (drho_h * inv_u_rms / DH) * (p_hat_h - (rho_h * inv_u_rms) * u_h))
        head_rms = tl.sqrt(tl.sum(c_h * c_h, axis=0) / DH + EPS)
        dtau_h = tl.load(dstats_ptr + m * (2 * H) + h).to(tl.float32)
        dc_tau = dtau_h * c_h / (DH * head_rms * (head_rms + EPS))
        dc_h = (gu_h - mean_gu_u * u_h) * inv_rms_all + dc_tau
        tl.store(dc_ptr + off, dc_h.to(dc_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _erase_pack_fwd_kernel(
    u_ptr, p_hat_ptr, proj_ptr, beta_ptr, stats_ptr,
    u_delta_ptr, gate_in_ptr,
    M, H: tl.constexpr, DH: tl.constexpr, DP: tl.constexpr,
):
    """Fuses u_delta = u - beta * proj * p_hat and packing [u_delta, tau, rho]."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    d = tl.arange(0, DP)
    d_mask = d < DH
    D = H * DH
    base_u = m * D
    base_g = m * (D + 2 * H)

    for h in tl.static_range(H):
        off = base_u + h * DH + d
        u_h = tl.load(u_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        p_hat_h = tl.load(p_hat_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        proj_h = tl.load(proj_ptr + m * H + h).to(tl.float32)
        beta_h = tl.load(beta_ptr + m * H + h).to(tl.float32)
        ud_h = u_h - (beta_h * proj_h) * p_hat_h
        tl.store(u_delta_ptr + off, ud_h, mask=d_mask)
        tl.store(gate_in_ptr + base_g + h * DH + d, ud_h, mask=d_mask)

    for s in tl.static_range(2 * H):
        val = tl.load(stats_ptr + m * (2 * H) + s).to(tl.float32)
        tl.store(gate_in_ptr + base_g + D + s, val)


@triton.jit
def _erase_pack_bwd_kernel(
    p_hat_ptr, proj_ptr, beta_ptr,
    du_delta_ptr, dgate_in_ptr,
    du_ptr, dp_hat_ptr, dproj_ptr, dbeta_ptr, dstats_ptr,
    M, H: tl.constexpr, DH: tl.constexpr, DP: tl.constexpr,
):
    """Exact reverse pass of _erase_pack_fwd_kernel."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    d = tl.arange(0, DP)
    d_mask = d < DH
    D = H * DH
    base_u = m * D
    base_g = m * (D + 2 * H)

    for h in tl.static_range(H):
        off = base_u + h * DH + d
        p_hat_h = tl.load(p_hat_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
        proj_h = tl.load(proj_ptr + m * H + h).to(tl.float32)
        beta_h = tl.load(beta_ptr + m * H + h).to(tl.float32)
        g_ud = (tl.load(du_delta_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
                + tl.load(dgate_in_ptr + base_g + h * DH + d, mask=d_mask, other=0.0).to(tl.float32))
        tl.store(du_ptr + off, g_ud, mask=d_mask)
        tl.store(dp_hat_ptr + off, -(beta_h * proj_h) * g_ud, mask=d_mask)
        dot_gp = tl.sum(g_ud * p_hat_h, axis=0)
        tl.store(dproj_ptr + m * H + h, -beta_h * dot_gp)
        tl.store(dbeta_ptr + m * H + h, -proj_h * dot_gp)

    for s in tl.static_range(2 * H):
        val = tl.load(dgate_in_ptr + base_g + D + s).to(tl.float32)
        tl.store(dstats_ptr + m * (2 * H) + s, val)


@triton.jit
def _gate_scale_fwd_kernel(
    u_delta_ptr, logits_ptr, scale_ptr,
    out_ptr, u_tilde_ptr,
    M, D: tl.constexpr, DP: tl.constexpr,
):
    """Fuses gate = 2*sigmoid(logits), u_tilde = gate*u_delta, out = (scale*u_tilde).to(dtype)."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    d = tl.arange(0, DP)
    mask = d < D
    off = m * D + d
    ud = tl.load(u_delta_ptr + off, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(logits_ptr + off, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    u_tilde = (2.0 * tl.sigmoid(z)) * ud
    out = scale * u_tilde
    tl.store(u_tilde_ptr + off, u_tilde, mask=mask)
    tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gate_scale_bwd_kernel(
    u_delta_ptr, logits_ptr, scale_ptr,
    dout_ptr, du_tilde_ptr,
    du_delta_ptr, dlogits_ptr, dscale_part_ptr,
    M, D: tl.constexpr, DP: tl.constexpr,
    HAS_DU_TILDE: tl.constexpr,
):
    """Exact reverse pass of _gate_scale_fwd_kernel."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    d = tl.arange(0, DP)
    mask = d < D
    off = m * D + d
    ud = tl.load(u_delta_ptr + off, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(logits_ptr + off, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    dout = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(z)
    gate = 2.0 * s
    u_tilde = gate * ud
    gu_tilde = dout * scale
    if HAS_DU_TILDE:
        gu_tilde = gu_tilde + tl.load(du_tilde_ptr + off, mask=mask, other=0.0).to(tl.float32)
    dud = gu_tilde * gate
    dz = gu_tilde * ud * (2.0 * s * (1.0 - s))
    tl.store(du_delta_ptr + off, dud, mask=mask)
    tl.store(dlogits_ptr + off, dz, mask=mask)
    tl.store(dscale_part_ptr + m, tl.sum(dout * u_tilde, axis=0))


class _Prepare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, context, prev, eps):
        B, T, H, dh = context.shape
        M = B * T
        c = context.contiguous()
        has_prev = prev is not None
        p = prev.float().contiguous() if has_prev else c
        u = torch.empty((M, H, dh), dtype=torch.float32, device=c.device)
        p_hat = torch.empty((M, H, dh), dtype=torch.float32, device=c.device) if has_prev else u
        proj = torch.empty((M, H), dtype=torch.float32, device=c.device) if has_prev else u
        stats = torch.empty((M, 2 * H), dtype=torch.float32, device=c.device)
        dp = triton.next_power_of_2(dh)
        _prepare_fwd_kernel[(M,)](
            c, p, u, p_hat, proj, stats,
            M, H=H, DH=dh, DP=dp, HAS_PREV=has_prev, EPS=eps,
            num_warps=_warps(dp),
        )
        if has_prev:
            ctx.save_for_backward(c, p, u, p_hat)
        else:
            ctx.save_for_backward(c, u)
        ctx.shape = (B, T, H, dh)
        ctx.has_prev, ctx.eps, ctx.dp = has_prev, eps, dp
        if has_prev:
            return u.view(B, T, H, dh), p_hat.view(B, T, H, dh), proj.view(B, T, H), stats.view(B, T, 2 * H)
        return u.view(B, T, H, dh), None, None, stats.view(B, T, 2 * H)

    @staticmethod
    @once_differentiable
    def backward(ctx, du, dp_hat, dproj, dstats):
        B, T, H, dh = ctx.shape
        M = B * T
        has_prev = ctx.has_prev
        if has_prev:
            c, p, u, p_hat = ctx.saved_tensors
        else:
            c, u = ctx.saved_tensors
            p = p_hat = u
        du_c = du.contiguous() if du is not None else torch.zeros_like(u)
        dstats_c = dstats.contiguous() if dstats is not None else torch.zeros((M, 2 * H), dtype=torch.float32, device=c.device)
        if has_prev:
            dp_hat_c = dp_hat.contiguous() if dp_hat is not None else torch.zeros_like(p_hat)
            dproj_c = dproj.contiguous() if dproj is not None else torch.zeros((M, H), dtype=torch.float32, device=c.device)
            dp_out = torch.empty_like(p)
        else:
            dp_hat_c = dproj_c = dp_out = u
        dc_out = torch.empty_like(c)
        _prepare_bwd_kernel[(M,)](
            c, p, u, p_hat,
            du_c, dp_hat_c, dproj_c, dstats_c,
            dc_out, dp_out,
            M, H=H, DH=dh, DP=ctx.dp, HAS_PREV=has_prev, EPS=ctx.eps,
            num_warps=_warps(ctx.dp),
        )
        return dc_out.view(B, T, H, dh), (dp_out.view(B, T, H, dh) if has_prev else None), None


class _ErasePack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, p_hat, proj, beta, stats):
        B, T, H, dh = u.shape
        M, D = B * T, H * dh
        u_c, p_hat_c = u.contiguous(), p_hat.contiguous()
        proj_c, beta_c, stats_c = proj.contiguous(), beta.contiguous(), stats.contiguous()
        u_delta = torch.empty((M, D), dtype=torch.float32, device=u.device)
        gate_in = torch.empty((M, D + 2 * H), dtype=torch.float32, device=u.device)
        dp = triton.next_power_of_2(dh)
        _erase_pack_fwd_kernel[(M,)](
            u_c, p_hat_c, proj_c, beta_c, stats_c,
            u_delta, gate_in,
            M, H=H, DH=dh, DP=dp, num_warps=_warps(dp),
        )
        ctx.save_for_backward(p_hat_c, proj_c, beta_c)
        ctx.shape = (B, T, H, dh)
        ctx.dp = dp
        return u_delta.view(B, T, D), gate_in.view(B, T, D + 2 * H)

    @staticmethod
    @once_differentiable
    def backward(ctx, du_delta, dgate_in):
        B, T, H, dh = ctx.shape
        M, D = B * T, H * dh
        p_hat_c, proj_c, beta_c = ctx.saved_tensors
        du_delta_c = du_delta.contiguous() if du_delta is not None else torch.zeros((M, D), dtype=torch.float32, device=p_hat_c.device)
        dgate_in_c = dgate_in.contiguous() if dgate_in is not None else torch.zeros((M, D + 2 * H), dtype=torch.float32, device=p_hat_c.device)
        du = torch.empty((M, D), dtype=torch.float32, device=p_hat_c.device)
        dp_hat = torch.empty((M, D), dtype=torch.float32, device=p_hat_c.device)
        dproj = torch.empty((M, H), dtype=torch.float32, device=p_hat_c.device)
        dbeta = torch.empty((M, H), dtype=torch.float32, device=p_hat_c.device)
        dstats = torch.empty((M, 2 * H), dtype=torch.float32, device=p_hat_c.device)
        _erase_pack_bwd_kernel[(M,)](
            p_hat_c, proj_c, beta_c,
            du_delta_c, dgate_in_c,
            du, dp_hat, dproj, dbeta, dstats,
            M, H=H, DH=dh, DP=ctx.dp, num_warps=_warps(ctx.dp),
        )
        return (du.view(B, T, H, dh), dp_hat.view(B, T, H, dh),
                dproj.view(B, T, H), dbeta.view(B, T, H), dstats.view(B, T, 2 * H))


class _GateScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u_delta, logits, scale, out_dtype):
        B, T, D = u_delta.shape
        M = B * T
        ud_c, z_c, sc_c = u_delta.contiguous(), logits.contiguous(), scale.float().contiguous()
        out = torch.empty((M, D), dtype=out_dtype, device=ud_c.device)
        u_tilde = torch.empty((M, D), dtype=torch.float32, device=ud_c.device)
        dp = triton.next_power_of_2(D)
        _gate_scale_fwd_kernel[(M,)](
            ud_c, z_c, sc_c, out, u_tilde,
            M, D=D, DP=dp, num_warps=_warps(dp),
        )
        ctx.save_for_backward(ud_c, z_c, sc_c)
        ctx.shape = (B, T, D)
        ctx.dp = dp
        ctx.scale_dtype = scale.dtype
        return out.view(B, T, D), u_tilde.view(B, T, D)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, du_tilde):
        B, T, D = ctx.shape
        M = B * T
        ud_c, z_c, sc_c = ctx.saved_tensors
        dout_c = dout.contiguous() if dout is not None else torch.zeros((M, D), dtype=torch.float32, device=ud_c.device)
        has_du_tilde = du_tilde is not None
        du_tilde_c = du_tilde.contiguous() if has_du_tilde else ud_c
        du_delta = torch.empty((M, D), dtype=torch.float32, device=ud_c.device)
        dlogits = torch.empty((M, D), dtype=torch.float32, device=ud_c.device)
        dscale_part = torch.empty((M,), dtype=torch.float32, device=ud_c.device)
        _gate_scale_bwd_kernel[(M,)](
            ud_c, z_c, sc_c, dout_c, du_tilde_c,
            du_delta, dlogits, dscale_part,
            M, D=D, DP=ctx.dp, HAS_DU_TILDE=has_du_tilde, num_warps=_warps(ctx.dp),
        )
        return du_delta.view(B, T, D), dlogits.view(B, T, D), dscale_part.sum().to(ctx.scale_dtype), None


def prepare(context, prev, eps):
    return _Prepare.apply(context, prev, eps)


def erase_pack(u, p_hat, proj, beta, stats):
    return _ErasePack.apply(u, p_hat, proj, beta, stats)


def gate_scale(u_delta, logits, scale, out_dtype):
    return _GateScale.apply(u_delta, logits, scale, out_dtype)
