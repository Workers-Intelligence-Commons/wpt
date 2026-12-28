"""HelixLoop (Local) pass-boundary transition block (arXiv 2612.24497):
inserted at the exit of each looped pass r to revise pass r's residual blocks
and trajectory summary without sequence state.

Given the trajectory summary before pass r, s_{r-1} (B, T, D), and the pass's
net change Delta_r = out_r - s_{r-1}:

    1. Normalized views: s_hat = RMSNorm(s_{r-1}), d_hat = RMSNorm(Delta_r),
       x_r = s_{r-1} + Delta_r, x_hat = RMSNorm(x_r).
    2. 64-dim interaction: e_r = SiLU(W_s s_hat + W_d d_hat).
    3. Token-local boundary kernel (Eq. 3) with 64-dim heads and rank-68 skip:
       o_t = beta_t * (SiLU(q_t) * v_t) + (1 - beta_t) * k_t + c_t
    4. Zero-initialized readout:
       u_r = W_u (HeadRMSNorm(o_t) * sigmoid(W_ug x_hat))
       g_r = 1 + tanh(W_g [RMSNorm(o_t); e_r])  in (0, 2)^D
    5. Commit rule (Eq. 2):
       s_r = s_{r-1} + g_r * Delta_r + u_r
       B'_{r,j} = g_r * B_{r,j} + 1[j=m] * u_r  (retroactive block update)

At initialization (W_u = 0, W_g = 0), g_r = 1 and u_r = 0, so the transition
is an exact identity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import EPS

INTERACTION_DIM = 64
HEAD_DIM = 64
SKIP_RANK = 68


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), eps=EPS)


def _triton_kernels():
    try:
        from . import helix_loop_kernels
        return helix_loop_kernels
    except ImportError:
        return None


class HelixLocal(nn.Module):
    """One pass's token-local boundary transition block (arXiv 2612.24497)."""

    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.heads = max(1, width // HEAD_DIM)
        if width % self.heads != 0:
            self.heads = 1
        self.head_dim = width // self.heads
        # Skinny interaction / key-value / skip projections
        self.w_s = nn.Linear(width, INTERACTION_DIM, bias=False)
        self.w_d = nn.Linear(width, INTERACTION_DIM, bias=False)
        self.w_k = nn.Linear(INTERACTION_DIM, width, bias=False)
        self.w_v = nn.Linear(INTERACTION_DIM, width, bias=False)
        self.w_beta = nn.Linear(INTERACTION_DIM, self.heads, bias=False)
        self.skip_down = nn.Linear(width, SKIP_RANK, bias=False)
        self.skip_up = nn.Linear(SKIP_RANK, width, bias=False)
        # Full-width query & commit readouts (w_u and w_g zero-initialized for exact identity at step 0)
        self.w_q = nn.Linear(width, width, bias=False)
        self.w_ug = nn.Linear(width, width, bias=False)
        self.w_u = nn.Linear(width, width, bias=False)
        self.w_g = nn.Linear(width + INTERACTION_DIM, width, bias=False)
        nn.init.zeros_(self.w_u.weight)
        nn.init.zeros_(self.w_g.weight)

    def skinny_parameters(self):
        """Low-rank / 64-dim parameters routed to AdamW ('vector') instead of NorMuon."""
        for module in (self.w_s, self.w_d, self.w_k, self.w_v, self.w_beta, self.skip_down, self.skip_up):
            yield from module.parameters()

    def forward(self, s_prev: torch.Tensor, delta: torch.Tensor):
        """s_prev, delta: (B, T, D) -> (s_next, g_r, u_r), each (B, T, D)."""
        dtype = delta.dtype
        B, T, D = delta.shape
        H, dh = self.heads, self.head_dim
        if (delta.is_cuda and not torch.compiler.is_compiling()
                and D <= 4096 and dh <= 256 and (hk := _triton_kernels()) is not None):
            s_hat, d_hat, x_hat = hk.triple_rmsnorm(s_prev, delta, EPS)
            e_r = F.silu(self.w_s(s_hat) + self.w_d(d_hat))
            q_t = self.w_q(x_hat)
            k_t = self.w_k(e_r)
            v_t = self.w_v(e_r)
            beta_logits = self.w_beta(e_r)
            c_t = self.skip_up(self.skip_down(x_hat))
            o_u, o_g = hk.boundary_mix(q_t, k_t, v_t, c_t, beta_logits, H, dh, EPS)
            u_r = self.w_u(o_u * torch.sigmoid(self.w_ug(x_hat).float()).to(dtype))
            g_logits = self.w_g(torch.cat([o_g, e_r], -1))
            s_next, g_r = hk.commit(s_prev, delta, g_logits, u_r)
            return s_next, g_r, u_r
        s_hat = _rms_norm(s_prev.float()).to(dtype)
        d_hat = _rms_norm(delta.float()).to(dtype)
        x_hat = _rms_norm((s_prev.float() + delta.float())).to(dtype)
        e_r = F.silu(self.w_s(s_hat) + self.w_d(d_hat))  # (B, T, 64)
        q_t = self.w_q(x_hat).view(B, T, H, dh)
        k_t = self.w_k(e_r).view(B, T, H, dh)
        v_t = self.w_v(e_r).view(B, T, H, dh)
        beta = torch.sigmoid(self.w_beta(e_r).float()).view(B, T, H, 1).to(dtype)
        c_t = self.skip_up(self.skip_down(x_hat)).view(B, T, H, dh)
        o_t = (beta * (F.silu(q_t) * v_t) + (1.0 - beta) * k_t + c_t)  # (B, T, H, dh)
        o_u = _rms_norm(o_t.float()).to(dtype).flatten(2)
        u_r = self.w_u(o_u * torch.sigmoid(self.w_ug(x_hat).float()).to(dtype))
        o_g = _rms_norm(o_t.float().flatten(2)).to(dtype)
        g_r = (1.0 + torch.tanh(self.w_g(torch.cat([o_g, e_r], -1)).float())).to(dtype)
        s_next = (s_prev.float() + g_r.float() * delta.float() + u_r.float()).to(dtype)
        return s_next, g_r, u_r
