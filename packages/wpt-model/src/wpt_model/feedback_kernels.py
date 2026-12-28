"""Fused Triton kernels for Latent Feedback (feedback.py), forward and backward.

Feedback runs at the top of each pass outside torch.compile's layer
compilation, so fusing sigmoid(gate_logits) * up_out -> RMSNorm(weight) ->
stopgrad(RMS(embedding)) rescaling + plain mask into one kernel per token
avoids multiple FP32 HBM roundtrips in both single and Recurloop asymmetric
modes.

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


@triton.jit
def _feedback_fuse_fwd_kernel(
    up_ptr, gl_ptr, nw_ptr, emb_ptr, plain_ptr,
    out_ptr, rstd_ptr, erms_ptr,
    M, T, D: tl.constexpr, DP: tl.constexpr,
    PLAIN_IS_1D: tl.constexpr, ASYMMETRIC: tl.constexpr,
    ALPHA: tl.constexpr, EPS: tl.constexpr,
):
    """One program per token m: fused gate, RMSNorm, optional asymmetric
    stopgrad-RMS rescaling, and plain-token mask."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    p_idx = (m % T) if PLAIN_IS_1D else m
    is_plain = tl.load(plain_ptr + p_idx) != 0

    emb = tl.load(emb_ptr + off, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + off, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(gl_ptr + off, mask=mask, other=0.0).to(tl.float32)
    nw = tl.load(nw_ptr + c, mask=mask, other=0.0).to(tl.float32)

    prod = up * tl.sigmoid(gl)
    rstd = tl.rsqrt(tl.sum(prod * prod, axis=0) / D + EPS)
    fused = (prod * rstd) * nw
    tl.store(rstd_ptr + m, rstd)

    if ASYMMETRIC:
        erms = tl.sqrt(tl.sum(emb * emb, axis=0) / D + EPS)
        tl.store(erms_ptr + m, erms)
        out = tl.where(is_plain, emb, emb + (ALPHA * erms) * fused)
    else:
        out = tl.where(is_plain, emb, fused)
    tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _feedback_fuse_bwd_kernel(
    up_ptr, gl_ptr, nw_ptr, plain_ptr, rstd_ptr, erms_ptr, dout_ptr,
    dup_ptr, dgl_ptr, dnw_part_ptr, demb_ptr,
    M, T, D: tl.constexpr, DP: tl.constexpr,
    PLAIN_IS_1D: tl.constexpr, ASYMMETRIC: tl.constexpr,
    ALPHA: tl.constexpr,
):
    """Exact reverse pass of _feedback_fuse_fwd_kernel (e_rms is detached)."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M:
        return
    c = tl.arange(0, DP)
    mask = c < D
    off = m * D + c
    p_idx = (m % T) if PLAIN_IS_1D else m
    is_plain = tl.load(plain_ptr + p_idx) != 0

    dout = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
    if ASYMMETRIC:
        # emb contributes directly with weight 1 (e_rms is detached)
        tl.store(demb_ptr + off, dout.to(demb_ptr.dtype.element_ty), mask=mask)
    else:
        demb = tl.where(is_plain, dout, 0.0)
        tl.store(demb_ptr + off, demb.to(demb_ptr.dtype.element_ty), mask=mask)

    up = tl.load(up_ptr + off, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(gl_ptr + off, mask=mask, other=0.0).to(tl.float32)
    nw = tl.load(nw_ptr + c, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + m).to(tl.float32)

    if ASYMMETRIC:
        erms = tl.load(erms_ptr + m).to(tl.float32)
        gfused = tl.where(is_plain, 0.0, dout * (ALPHA * erms))
    else:
        gfused = tl.where(is_plain, 0.0, dout)

    sig = tl.sigmoid(gl)
    prod = up * sig
    normed = prod * rstd
    dnw = gfused * normed
    gnormed = gfused * nw
    dprod = rstd * (gnormed - (tl.sum(gnormed * normed, axis=0) / D) * normed)
    dup = dprod * sig
    dgl = dprod * prod * (1.0 - sig)

    tl.store(dup_ptr + off, dup.to(dup_ptr.dtype.element_ty), mask=mask)
    tl.store(dgl_ptr + off, dgl.to(dgl_ptr.dtype.element_ty), mask=mask)
    tl.store(dnw_part_ptr + off, dnw, mask=mask)


class _FeedbackFuse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up_out, gate_logits, norm_weight, embedding, plain, asymmetric, alpha, eps):
        B, T, D = embedding.shape
        M = B * T
        up_c = up_out.contiguous()
        gl_c = gate_logits.contiguous()
        nw_c = norm_weight.contiguous()
        emb_c = embedding.contiguous()
        plain_c = plain.to(torch.uint8).contiguous()
        plain_1d = plain_c.ndim == 1
        out = torch.empty((M, D), dtype=embedding.dtype, device=embedding.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=embedding.device)
        erms = torch.empty((M,), dtype=torch.float32, device=embedding.device) if asymmetric else rstd
        dp = triton.next_power_of_2(D)
        _feedback_fuse_fwd_kernel[(M,)](
            up_c, gl_c, nw_c, emb_c, plain_c,
            out, rstd, erms,
            M, T, D=D, DP=dp, PLAIN_IS_1D=plain_1d, ASYMMETRIC=asymmetric,
            ALPHA=alpha, EPS=eps, num_warps=_warps(dp),
        )
        ctx.save_for_backward(up_c, gl_c, nw_c, plain_c, rstd, erms)
        ctx.meta = (B, T, D, dp, plain_1d, asymmetric, alpha, norm_weight.dtype)
        return out.view(B, T, D)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        B, T, D, dp, plain_1d, asymmetric, alpha, nw_dtype = ctx.meta
        M = B * T
        up_c, gl_c, nw_c, plain_c, rstd, erms = ctx.saved_tensors
        dout_c = dout.contiguous()
        dup = torch.empty_like(up_c)
        dgl = torch.empty_like(gl_c)
        dnw_part = torch.empty((M, D), dtype=torch.float32, device=up_c.device)
        demb = torch.empty((M, D), dtype=dout.dtype, device=up_c.device)
        _feedback_fuse_bwd_kernel[(M,)](
            up_c, gl_c, nw_c, plain_c, rstd, erms, dout_c,
            dup, dgl, dnw_part, demb,
            M, T, D=D, DP=dp, PLAIN_IS_1D=plain_1d, ASYMMETRIC=asymmetric,
            ALPHA=alpha, num_warps=_warps(dp),
        )
        return (dup.view(B, T, D), dgl.view(B, T, D), dnw_part.sum(0).to(nw_dtype),
                demb.view(B, T, D), None, None, None, None)


def feedback_fuse(up_out, gate_logits, norm_weight, embedding, plain, asymmetric: bool, alpha: float, eps: float):
    return _FeedbackFuse.apply(up_out, gate_logits, norm_weight, embedding, plain, asymmetric, alpha, eps)
