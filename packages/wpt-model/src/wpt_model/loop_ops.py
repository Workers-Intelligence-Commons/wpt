"""Cross-loop state transition modules with fused CUDA Triton kernels
(loop_kernels.py) and exact PyTorch fallbacks:

- CrossLoopResidual (OmegaLoop CLR, arXiv 2612.35519, Eqs. 3-4):
  Wraps the shared looped core in a pre-norm additive residual stream:
  s^(0) = h_in; for pass k = 1..K: s_hat^(k) = N(s^(k-1)), r^(k) = F(s_hat^(k)),
  s^(k) = s^(k-1) + r^(k), where N is one shared learnable RMSNorm (+D params).

- FernAnchor (FERN Zero-Homogeneous State Anchor, Eq. 1):
  Pass 0 reads x0 directly; each later pass reads
  s_k = x0 + sg(RMS(x0)) * W_h(h_prev / RMS(h_prev)), where RMS(x0) is
  detached from gradients and W_h (D x D, no bias, init std 0.25 / sqrt(D))
  is trained with AdamW (+D^2 params). Exact zero-homogeneity in h_prev
  prevents implicit norm clocks across passes.

- ShiftResidualParallel (OmegaLoop SRP, arXiv 2612.35519, Eqs. 10-11):
  Replaces same-position cross-loop dependence with a 1-token shifted state
  from pass k - 1 at t - 1 while keeping the same-position residual stream:
  s_hat_t^(k) = N_in(unit_rms(h_in_t) + [k>1 & t>0] * unit_rms(s_{t-1}^(k-1))),
  r_t^(k) = F(s_hat_t^(k)), s_t^(k) = s_t^(k-1) + r_t^(k) (+D params).
  Carries one Tail(1) per pass transition so WHOLE, Carried, Split and
  generation Cache (extend, undo, select) all match identically.

- LoopConnection (LT-LC, arXiv 2612.48093, Eq. 9):
  Caches each looped layer's full residual update f_j(H) = attn_out + ffn_out
  from pass t and adds alpha_j^(t) * f_j to layer j's input and residual
  stream on pass t + 1 before attention, with one learned signed scalar
  alpha_j^(t) initialized at 0 per looped layer and pass transition
  (+(most_passes - 1) * looped_layers params, 1D AdamW vector).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .carry import Tail
from .layers import EPS


def _triton_kernels():
    try:
        from . import loop_kernels
        return loop_kernels
    except ImportError:
        return None


def _unit_rms_py(x):
    x32 = x.float()
    return x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + EPS)


class CrossLoopResidual(nn.Module):
    """OmegaLoop Cross-Loop Residual (arXiv 2612.35519, Eqs. 3-4): shared
    learnable RMSNorm feeding the looped core and fused residual update."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def norm(self, s):
        """s_hat = RMSNorm(s) * weight, in s's dtype."""
        if s.is_cuda and (k := _triton_kernels()) is not None:
            return k.clr_norm(s, self.weight, EPS)
        with torch.autocast(s.device.type, enabled=False):
            return (_unit_rms_py(s) * self.weight.float()).to(s.dtype)

    def add_and_norm(self, s, r):
        """Fused s_next = s + r and s_hat = RMSNorm(s_next) * weight."""
        if s.is_cuda and (k := _triton_kernels()) is not None:
            return k.clr_add_norm(s, r, self.weight, EPS)
        with torch.autocast(s.device.type, enabled=False):
            s_next = s.float() + r.float()
            s_hat = _unit_rms_py(s_next) * self.weight.float()
            return s_next.to(s.dtype), s_hat.to(s.dtype)


class FernAnchor(nn.Module):
    """FERN Zero-Homogeneous State Anchor (Eq. 1):
    x0 + sg(RMS(x0)) * W_h(h_prev / RMS(h_prev))."""

    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)
        nn.init.normal_(self.proj.weight, 0.0, 0.25 / math.sqrt(width))

    def forward(self, x0, h_prev):
        if x0.is_cuda and (k := _triton_kernels()) is not None:
            u = k.fern_unit_rms(h_prev, EPS)
            wh = F.linear(u, self.proj.weight.to(u.dtype))
            return k.fern_combine(x0, wh, EPS)
        with torch.autocast(x0.device.type, enabled=False):
            u = _unit_rms_py(h_prev)
            wh = F.linear(u, self.proj.weight.float())
            x0_32 = x0.float()
            rms = (x0_32.square().mean(-1, keepdim=True) + EPS).sqrt().detach()
            return (x0_32 + rms * wh).to(x0.dtype)


class ShiftResidualParallel(nn.Module):
    """OmegaLoop Shift-Residual Parallel (arXiv 2612.35519, Eqs. 10-11):
    shifted previous-pass input fusion with Tail(1) carry contract."""

    def __init__(self, width: int, most_passes: int):
        super().__init__()
        self.most_passes = most_passes
        self.weight = nn.Parameter(torch.ones(width))

    def passes_on(self):
        return {f"srp_{p}": Tail(1) for p in range(max(0, self.most_passes - 1))}

    def shift(self, sequence, prev_pass: int, prev_s):
        """Shifts pass `prev_pass`'s state right by 1 token through `sequence`
        (Tail(1)), returning (b_prev (B, T, D), has_prev bool mask)."""
        T = prev_s.shape[1]
        table = sequence.at(0).joined(self, f"srp_{prev_pass}", prev_s)
        b_prev = Tail(1).whole(table, T)[:, :T]
        has_prev = sequence.positions(T, prev_s.device) > 0
        return b_prev, has_prev

    def fuse(self, h_in, b_prev=None, has_prev=None):
        """N_in(unit_rms(h_in) + has_prev * unit_rms(b_prev)), in h_in's dtype."""
        if h_in.is_cuda and (k := _triton_kernels()) is not None:
            return k.srp_fuse(h_in, b_prev, has_prev, self.weight, EPS)
        with torch.autocast(h_in.device.type, enabled=False):
            uh = _unit_rms_py(h_in)
            if b_prev is not None:
                ub = _unit_rms_py(b_prev)
                mask = has_prev[..., None] if has_prev.ndim == 2 else has_prev[None, :, None]
                u = torch.where(mask, uh + ub, uh)
            else:
                u = uh
            return (_unit_rms_py(u) * self.weight.float()).to(h_in.dtype)


class LoopConnection(nn.Module):
    """Loop Connections (LT-LC, arXiv 2612.48093, Eq. 9): learned signed
    scalar alpha_j^(t) (initialized at 0) per looped layer and pass transition
    adding alpha_j^(t) * f_j(H^(t)) to layer j's input on pass t + 1."""

    def __init__(self, looped_layers: int, most_passes: int):
        super().__init__()
        self.looped_layers = looped_layers
        self.most_passes = most_passes
        self.alpha = nn.Parameter(torch.zeros(max(0, most_passes - 1) * looped_layers))

    def apply(self, h, prev_delta, loop: int, place: int):
        """Returns (h_tilde, shift) = (h + alpha * prev_delta, alpha * prev_delta)
        in h's dtype, computed in FP32 so small signed scalars stay accurate in BF16."""
        with torch.autocast(h.device.type, enabled=False):
            a = self.alpha[(loop - 1) * self.looped_layers + place].float()
            shift = a * prev_delta.float()
            h_tilde = h.float() + shift
            return h_tilde.to(h.dtype), shift.to(h.dtype)

    def layer_delta(self, attn_out, ffn_out):
        """Full layer residual update f_j(H) = attn_out + ffn_out in attn_out's dtype."""
        with torch.autocast(attn_out.device.type, enabled=False):
            return (attn_out.float() + ffn_out.float()).to(attn_out.dtype)
