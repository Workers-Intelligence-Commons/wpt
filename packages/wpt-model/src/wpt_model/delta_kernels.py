"""The chunks' state recurrence of a Gated DeltaNet (delta.py), forward and
backward, as Triton kernels: S[i] is the state before chunk i, S[i + 1] =
M[i] S[i] + N[i]. The columns of S move independently, so each program
keeps one block of columns of the state and walks every chunk in order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _states_forward_kernel(M_ptr, N_ptr, S_ptr, states_ptr, final_ptr, n, c,
                           BC: tl.constexpr, BN: tl.constexpr, PRECISION: tl.constexpr):
    """One (batch, head, column block): states before every chunk and the
    state after the last chunk, from M, N (B H n c c) and the initial state
    (B H c c), all contiguous FP32."""
    pid = tl.program_id(0)
    ncols = tl.cdiv(c, BN)
    bh = (pid // ncols).to(tl.int64)
    jb = pid % ncols
    rows = tl.arange(0, BC)
    cols = jb * BN + tl.arange(0, BN)
    row_mask = rows < c
    col_mask = cols < c
    mask = row_mask[:, None] & col_mask[None, :]
    mask_m = row_mask[:, None] & row_mask[None, :]
    s_off = bh * c * c
    state = tl.load(S_ptr + s_off + rows[:, None] * c + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    for i in range(n):
        off = (bh * n + i) * c * c
        tl.store(states_ptr + off + rows[:, None] * c + cols[None, :], state, mask=mask)
        matrix = tl.load(M_ptr + off + rows[:, None] * c + rows[None, :], mask=mask_m, other=0.0).to(tl.float32)
        add = tl.load(N_ptr + off + rows[:, None] * c + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        state = tl.dot(matrix, state, input_precision=PRECISION) + add
    tl.store(final_ptr + s_off + rows[:, None] * c + cols[None, :], state, mask=mask)


@triton.jit
def _states_backward_kernel(M_ptr, d_states_ptr, d_final_ptr, g_after_ptr, d_S0_ptr, n, c,
                            HAS_D_STATES: tl.constexpr, NEED_DS0: tl.constexpr,
                            BC: tl.constexpr, BN: tl.constexpr, PRECISION: tl.constexpr):
    """One (batch, head, column block): the gradient on the state after
    each chunk (g_after, B H n c c), and on the initial state."""
    pid = tl.program_id(0)
    ncols = tl.cdiv(c, BN)
    bh = (pid // ncols).to(tl.int64)
    jb = pid % ncols
    rows = tl.arange(0, BC)
    cols = jb * BN + tl.arange(0, BN)
    row_mask = rows < c
    col_mask = cols < c
    mask = row_mask[:, None] & col_mask[None, :]
    mask_m = row_mask[:, None] & row_mask[None, :]
    s_off = bh * c * c
    g = tl.load(d_final_ptr + s_off + rows[:, None] * c + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    for step in range(n):
        i = n - 1 - step
        off = (bh * n + i) * c * c
        tl.store(g_after_ptr + off + rows[:, None] * c + cols[None, :], g, mask=mask)
        if HAS_D_STATES:
            direct = tl.load(d_states_ptr + off + rows[:, None] * c + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        else:
            direct = tl.zeros([BC, BN], tl.float32)
        # M^T: row r of the output is column r of M, reduced over M's rows k
        matrix = tl.load(M_ptr + off + rows[None, :] * c + rows[:, None], mask=mask_m, other=0.0).to(tl.float32)
        g = direct + tl.dot(matrix, g, input_precision=PRECISION)
    if NEED_DS0:
        tl.store(d_S0_ptr + s_off + rows[:, None] * c + cols[None, :], g, mask=mask)


def _config(c):
    """Column block and warps for a head width c: fixed by c, never timed,
    so the bits of a run do not depend on the machine's mood."""
    if c >= 96:
        return 128, 16, 8
    if c >= 48:
        return 64, 16, 4
    return 32, 16, 4


def _precision():
    return "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee"


class _States(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, N, S):
        M, N, S = M.contiguous(), N.contiguous(), S.contiguous()
        B, H, n, c, _ = M.shape
        states = torch.empty((B, H, n, c, c), dtype=S.dtype, device=S.device)
        final = torch.empty_like(S)
        bc, bn, warps = _config(c)
        precision = _precision()
        grid = (B * H * triton.cdiv(c, bn),)
        _states_forward_kernel[grid](M, N, S, states, final, n, c, BC=bc, BN=bn, PRECISION=precision,
                                     num_warps=warps, num_stages=1)
        ctx.save_for_backward(M, states)
        ctx.n, ctx.c, ctx.bc, ctx.bn, ctx.warps, ctx.precision = n, c, bc, bn, warps, precision
        ctx.B, ctx.H = B, H
        return states, final

    @staticmethod
    def backward(ctx, d_states, d_final):
        M, states = ctx.saved_tensors
        B, H, n, c = ctx.B, ctx.H, ctx.n, ctx.c
        need_ds0 = ctx.needs_input_grad[2]
        if d_final is None:
            d_final = torch.zeros((B, H, c, c), dtype=states.dtype, device=states.device)
        else:
            d_final = d_final.contiguous()
        has_d_states = d_states is not None
        d_states_use = d_states.contiguous() if has_d_states else states
        g_after = torch.empty_like(states)
        d_S0 = torch.empty((B, H, c, c), dtype=states.dtype, device=states.device) if need_ds0 else states
        grid = (B * H * triton.cdiv(c, ctx.bn),)
        _states_backward_kernel[grid](M, d_states_use, d_final, g_after, d_S0, n, c,
                                      HAS_D_STATES=has_d_states, NEED_DS0=need_ds0,
                                      BC=ctx.bc, BN=ctx.bn, PRECISION=ctx.precision, num_warps=ctx.warps, num_stages=1)
        with torch.no_grad():
            dM = torch.matmul(g_after, states.detach().transpose(-1, -2))
        return dM, g_after, d_S0 if need_ds0 else None


def states(M, N, S):
    """The states before each chunk of M, N (B, H, n, c, c) and the state
    after the last one, from the state before the first (B, H, c, c)."""
    return _States.apply(M, N, S)
