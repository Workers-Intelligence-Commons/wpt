"""DeltaLoop (arXiv 2612.22671): decoupled write control right before W_O in
looped attention blocks.

On pass r of a looped attention layer, given the multi-head context c^(r) of
shape (B, T, H, d_h) and the cached pre-W_O controlled state p^(r-1) from pass
r - 1 (None on pass 1):

    1. Global unit-RMS normalization:
       u^(r) = c^(r) / RMS(c^(r))
    2. Per-head statistics:
       tau_h^(r) = log(RMS(c_h^(r)) + eps)
       rho_h^(r) = cos(u_h^(r), p_h^(r-1))    (0 on pass 1)
    3. Directional soft erasure (r >= 2):
       beta^(r) = tanh(W_delta [tau^(r); rho^(r)]) in (-1, 1)^H
       u_delta,h^(r) = u_h^(r) - beta_h^(r) * (<u_h^(r), p_hat_h^(r-1)> / d_h) * p_hat_h^(r-1)
       where p_hat_h^(r-1) = p_h^(r-1) / RMS(p_h^(r-1))
    4. Bounded magnitude gating (rank r_g bottleneck):
       g^(r) = 2 * sigmoid(W_up SiLU(W_down [u_delta^(r); tau^(r); rho^(r)])) in (0, 2)^d
    5. Output and cache overwrite:
       u_tilde^(r) = g^(r) * u_delta^(r)
       a^(r) = W_O(s_l * u_tilde^(r)),   p^(r) <- u_tilde^(r)

Initialization: W_delta = 0, W_up = 0, s_l = 1 (beta = 0, g = 1 at step 0).
Taps (taps.py): write_rms (B, T) and beta_mean (B, T).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .taps import tap, wanted

STATS_EPS = 1e-6


def _triton_kernels():
    try:
        from . import delta_loop_kernels
        return delta_loop_kernels
    except ImportError:
        return None


class DeltaLoop(nn.Module):
    """Per-block DeltaLoop write controller inserted immediately before W_O."""

    def __init__(self, heads: int, head_dim: int, rank: int):
        super().__init__()
        self.heads, self.head_dim, self.rank = heads, head_dim, rank
        width = heads * head_dim
        self.erase = nn.Linear(2 * heads, heads, bias=False)
        self.down = nn.Linear(width + 2 * heads, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.scale = nn.Parameter(torch.ones(()))
        nn.init.zeros_(self.erase.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, context: torch.Tensor, prev: torch.Tensor | None = None):
        """context: (B, T, H, d_h), prev: cached u_tilde^(r-1) (B, T, H, d_h) or None.
        Returns (scaled pre-W_O flat vector (B, T, H * d_h) in context.dtype,
        new cache p^(r) of shape (B, T, H, d_h) in FP32)."""
        B, T, H, d_h = context.shape
        if (context.is_cuda and not torch.compiler.is_compiling()
                and d_h <= 256 and H * d_h <= 4096 and (dk := _triton_kernels()) is not None):
            with torch.autocast(context.device.type, enabled=False):
                u, p_hat, proj, stats = dk.prepare(context, prev, STATS_EPS)
                if prev is None:
                    beta = None
                    u_delta_flat = u.flatten(2)
                    gate_in = torch.cat([u_delta_flat, stats], -1)
                else:
                    beta = torch.tanh(F.linear(stats, self.erase.weight.float()))
                    u_delta_flat, gate_in = dk.erase_pack(u, p_hat, proj, beta, stats)
                hidden = F.silu(F.linear(gate_in, self.down.weight.float()))
                gate_logits = F.linear(hidden, self.up.weight.float())
                out, u_tilde_flat = dk.gate_scale(u_delta_flat, gate_logits, self.scale, context.dtype)
                if wanted(self, "write_rms"):
                    tap(self, "write_rms", out.float().square().mean(-1).sqrt())
                if wanted(self, "beta_mean"):
                    tap(self, "beta_mean",
                        torch.zeros((B, T), dtype=torch.float32, device=context.device) if beta is None else beta.mean(-1))
                return out, u_tilde_flat.view(B, T, H, d_h)
        with torch.autocast(context.device.type, enabled=False):
            c = context.float()
            rms_all = (c.flatten(2).square().mean(-1, keepdim=True) + STATS_EPS).sqrt()  # (B, T, 1)
            u = c / rms_all.unsqueeze(-1)  # (B, T, H, d_h), global unit RMS
            head_rms = (c.square().mean(-1) + STATS_EPS).sqrt()  # (B, T, H)
            tau = torch.log(head_rms + STATS_EPS)
            if prev is None:
                rho = torch.zeros_like(tau)
                beta = None
                u_delta = u
            else:
                p = prev.float()
                p_rms = (p.square().mean(-1, keepdim=True) + STATS_EPS).sqrt()  # (B, T, H, 1)
                p_hat = p / p_rms
                u_rms = (u.square().mean(-1, keepdim=True) + STATS_EPS).sqrt()
                rho = (u * p).mean(-1) / (u_rms.squeeze(-1) * p_rms.squeeze(-1))
                stats = torch.cat([tau, rho], -1)
                beta = torch.tanh(F.linear(stats, self.erase.weight.float()))
                proj = (u * p_hat).mean(-1, keepdim=True)  # <u_h, p_hat_h> / d_h
                u_delta = u - beta.unsqueeze(-1) * proj * p_hat
            u_delta_flat = u_delta.flatten(2)
            gate_in = torch.cat([u_delta_flat, tau, rho], -1)
            hidden = F.silu(F.linear(gate_in, self.down.weight.float()))
            gate = 2.0 * torch.sigmoid(F.linear(hidden, self.up.weight.float()))
            u_tilde = gate * u_delta_flat
            out = self.scale.float() * u_tilde
            if wanted(self, "write_rms"):
                tap(self, "write_rms", out.square().mean(-1).sqrt())
            if wanted(self, "beta_mean"):
                tap(self, "beta_mean", torch.zeros_like(tau[..., 0]) if beta is None else beta.mean(-1))
            return out.to(context.dtype), u_tilde.view(B, T, H, d_h)
