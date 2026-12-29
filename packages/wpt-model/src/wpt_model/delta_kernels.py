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


@triton.jit
def _load16(ptr, base, c, row_off, col_off):
    r = row_off + tl.arange(0, 16)
    k = col_off + tl.arange(0, 16)
    mask = (r[:, None] < c) & (k[None, :] < c)
    return tl.load(ptr + base + r[:, None] * c + k[None, :], mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _store16(ptr, base, c, row_off, col_off, val):
    r = row_off + tl.arange(0, 16)
    k = col_off + tl.arange(0, 16)
    mask = (r[:, None] < c) & (k[None, :] < c)
    tl.store(ptr + base + r[:, None] * c + k[None, :], val, mask=mask)


@triton.jit
def _inv16(L_ptr, base, c, row_off):
    """Exact inverse of the 16x16 unit lower-triangular diagonal block (I + L)
    starting at (row_off, row_off) of a (c, c) matrix."""
    r = tl.arange(0, 16)
    k = tl.arange(0, 16)
    A = tl.where(r[:, None] == k[None, :], 1.0, 0.0).to(tl.float32)
    for i in range(1, 16):
        row_idx = row_off + i
        col_idx = row_off + k
        mask = (row_idx < c) & (k < i) & (col_idx < c)
        l_row = tl.load(L_ptr + base + row_idx * c + col_idx, mask=mask, other=0.0).to(tl.float32)
        update = -tl.sum(l_row[:, None] * A, axis=0)
        A = tl.where((r[:, None] == i) & (k[None, :] < i), update[None, :], A)
    return A


@triton.jit
def _invert_unit_lower_64_kernel(L_ptr, A_ptr, C: tl.constexpr):
    """Invert (I + L) in SRAM for a (C, C) strictly lower-triangular FP32 matrix
    with 1 <= C <= 64, writing the full (C, C) inverse into A_ptr."""
    pid = tl.program_id(0).to(tl.int64)
    base = pid * C * C
    zeros = tl.zeros([16, 16], tl.float32)

    A00 = _inv16(L_ptr, base, C, 0)
    _store16(A_ptr, base, C, 0, 0, A00)
    if C <= 16:
        return

    A11 = _inv16(L_ptr, base, C, 16)
    L10 = _load16(L_ptr, base, C, 16, 0)
    A10 = -tl.dot(A11, tl.dot(L10, A00, input_precision="ieee"), input_precision="ieee")
    _store16(A_ptr, base, C, 0, 16, zeros)
    _store16(A_ptr, base, C, 16, 0, A10)
    _store16(A_ptr, base, C, 16, 16, A11)
    if C <= 32:
        return

    A22 = _inv16(L_ptr, base, C, 32)
    L20 = _load16(L_ptr, base, C, 32, 0)
    L21 = _load16(L_ptr, base, C, 32, 16)
    T20 = tl.dot(L20, A00, input_precision="ieee") + tl.dot(L21, A10, input_precision="ieee")
    T21 = tl.dot(L21, A11, input_precision="ieee")
    A20 = -tl.dot(A22, T20, input_precision="ieee")
    A21 = -tl.dot(A22, T21, input_precision="ieee")
    _store16(A_ptr, base, C, 0, 32, zeros)
    _store16(A_ptr, base, C, 16, 32, zeros)
    _store16(A_ptr, base, C, 32, 0, A20)
    _store16(A_ptr, base, C, 32, 16, A21)
    _store16(A_ptr, base, C, 32, 32, A22)
    if C <= 48:
        return

    A33 = _inv16(L_ptr, base, C, 48)
    L32 = _load16(L_ptr, base, C, 48, 32)
    A32 = -tl.dot(A33, tl.dot(L32, A22, input_precision="ieee"), input_precision="ieee")
    L30 = _load16(L_ptr, base, C, 48, 0)
    L31 = _load16(L_ptr, base, C, 48, 16)
    T30 = tl.dot(L30, A00, input_precision="ieee") + tl.dot(L31, A10, input_precision="ieee")
    T31 = tl.dot(L31, A11, input_precision="ieee")
    A30 = -(tl.dot(A32, T20, input_precision="ieee") + tl.dot(A33, T30, input_precision="ieee"))
    A31 = -(tl.dot(A32, T21, input_precision="ieee") + tl.dot(A33, T31, input_precision="ieee"))
    _store16(A_ptr, base, C, 0, 48, zeros)
    _store16(A_ptr, base, C, 16, 48, zeros)
    _store16(A_ptr, base, C, 32, 48, zeros)
    _store16(A_ptr, base, C, 48, 0, A30)
    _store16(A_ptr, base, C, 48, 16, A31)
    _store16(A_ptr, base, C, 48, 32, A32)
    _store16(A_ptr, base, C, 48, 48, A33)


class _SolveUnitLower(torch.autograd.Function):
    """Solve (I + lower) @ X = rhs for strictly lower-triangular FP32 lower
    (..., C, C) with C <= 64 using an in-SRAM Triton inverse and batched
    matmuls in both forward and backward (no cuBLAS strsmBatched)."""

    @staticmethod
    def forward(ctx, lower, rhs):
        lower_c = lower.contiguous().float()
        rhs_c = rhs.contiguous().float()
        C = lower_c.shape[-1]
        batch = lower_c.numel() // (C * C)
        inv = torch.empty_like(lower_c)
        if batch > 0:
            _invert_unit_lower_64_kernel[(batch,)](lower_c, inv, C=C, num_warps=4, num_stages=1)
        with torch.autocast(device_type="cuda", enabled=False):
            out = torch.matmul(inv, rhs_c)
        ctx.save_for_backward(inv, out)
        return out

    @staticmethod
    def backward(ctx, d_out):
        inv, out = ctx.saved_tensors
        with torch.autocast(device_type="cuda", enabled=False):
            d_rhs = torch.matmul(inv.transpose(-1, -2), d_out.float())
            d_lower = None
            if ctx.needs_input_grad[0]:
                d_lower = -torch.matmul(d_rhs, out.transpose(-1, -2)).tril(-1)
        return d_lower, d_rhs if ctx.needs_input_grad[1] else None


def solve_unit_lower(lower, rhs):
    """Solve (I + lower) @ X = rhs where lower is strictly lower-triangular
    FP32 (..., C, C) with 1 <= C <= 64 on CUDA."""
    return _SolveUnitLower.apply(lower, rhs)
