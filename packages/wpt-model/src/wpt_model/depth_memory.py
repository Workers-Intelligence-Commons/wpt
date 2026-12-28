"""Linear Depth Memory (arXiv 2610.18809): associative memory along depth,
replacing Attention Residuals (residuals.py) behind the same contract when
ModelConfig.depth_memory is "delta" or "rls".

Each step l = 0 .. sublayers maintains a residual stream x_l (B, T, D), a
grouped linear associative memory M_l (B, T, G, D_v, D_k) with D_v = D / G
(initialized to M_-1 = 0), and in "rls" mode an inverse key covariance
P_l (B, T, G, D_k, D_k) initialized to P_-1 = I.

Step 0 writes v_0 = e (the embedding) from x_0 = e and reads for sublayer 0:
    Read((x, M), q) = x + gamma * M (g * q)
Each sublayer j = 0 .. sublayers - 1 produces delta_j (scaled by branch when
set), updates x <- x + delta_j, writes v = delta_j into (M, P) using keys
from x, and reads the input for sublayer j + 1 (or for the output head at
j = sublayers - 1).

Addressing uses a shared SiLU bottleneck of width H (depth_memory_hidden):
    h^(R) = SiLU(Aff(RMSNorm(x))),  q = L2Norm(Aff(h^(R))),  g = 2 sigmoid(Aff(h^(R)))
    h^(W) = SiLU(Aff(RMSNorm(x))),  k = L2Norm(Aff(h^(W))),  omega = 2 sigmoid(Aff(h^(W)))
with optional fixed omega = 1 (depth_memory_weight=False) and fixed
lambda = 1 (depth_memory_forget=False; when True, lambda = sigmoid(logit)
initialized to 0.99).

Mode "delta" updates M without P_l:
    M_l = lambda_l M_{l-1} + omega_l (v_l - M_{l-1} k_l) k_l^T
Mode "rls" solves the exact weighted ridge depth regression via
Sherman-Morrison (Eqs. 7 and 8):
    k_bar = sqrt(omega_l) k_l,  v_bar = sqrt(omega_l) v_l
    kappa_l = P_{l-1} k_bar / (lambda_l + k_bar^T P_{l-1} k_bar)
    u_l = v_bar - M_{l-1} k_bar
    M_l = M_{l-1} + u_l kappa_l^T
    P_l = (P_{l-1} - kappa_l k_bar^T P_{l-1}) / lambda_l

All memory recurrence math runs in FP32 for numerical stability; the residual
stream and sublayer inputs stay in the pass's compute dtype. In a compiled
pass the memory updates and reads run through torch.compile.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import EPS, compute_dtype
from .residuals import _through_compile

MODES = ("none", "delta", "rls")
FORGET_INIT = math.log(0.99 / 0.01)  # sigmoid(logit) = 0.99 at initialization


def _triton_kernels():
    try:
        from . import depth_memory_kernels
        return depth_memory_kernels
    except ImportError:
        return None


def _use_triton(M: torch.Tensor) -> bool:
    return M.is_cuda and not torch.compiler.is_compiling() and M.shape[-2] <= 128 and M.shape[-1] <= 32


def _init_address(linear: nn.Linear):
    nn.init.normal_(linear.weight, mean=0.0, std=0.02)
    nn.init.zeros_(linear.bias)


def _init_gate(linear: nn.Linear):
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)


class WriteCell(nn.Module):
    """Generates keys k (G, D_k), optional importance weights omega (G,) and
    optional forgetting factors lambda (G,) from x."""

    def __init__(self, width, groups, key_dim, hidden, forget=False, weight=False):
        super().__init__()
        self.groups, self.key_dim = groups, key_dim
        self.norm = nn.RMSNorm(width, eps=EPS)
        self.down = nn.Linear(width, hidden)
        self.key = nn.Linear(hidden, groups * key_dim)
        _init_address(self.down)
        _init_address(self.key)
        if weight:
            self.weight_gate = nn.Linear(hidden, groups)
            _init_gate(self.weight_gate)
        else:
            self.weight_gate = None
        if forget:
            self.forget_logit = nn.Parameter(torch.full((groups,), FORGET_INIT))
        else:
            self.forget_logit = None

    def forward(self, x):
        h = F.silu(self.down(self.norm(x)))
        k = self.key(h).float().unflatten(-1, (self.groups, self.key_dim))
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
        omega = 2.0 * torch.sigmoid(self.weight_gate(h).float()) if self.weight_gate is not None else None
        lam = torch.sigmoid(self.forget_logit.float()) if self.forget_logit is not None else None
        return k, omega, lam


class ReadCell(nn.Module):
    """Generates gated queries q_tilde = gamma * g * q (G, D_k) from x."""

    def __init__(self, width, groups, key_dim, hidden):
        super().__init__()
        self.groups, self.key_dim = groups, key_dim
        self.norm = nn.RMSNorm(width, eps=EPS)
        self.down = nn.Linear(width, hidden)
        self.query = nn.Linear(hidden, groups * key_dim)
        self.gate = nn.Linear(hidden, groups)
        self.gain = nn.Parameter(torch.ones(groups))
        _init_address(self.down)
        _init_address(self.query)
        _init_gate(self.gate)

    def forward(self, x):
        h = F.silu(self.down(self.norm(x)))
        q = self.query(h).float().unflatten(-1, (self.groups, self.key_dim))
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        g = 2.0 * torch.sigmoid(self.gate(h).float())
        return q * (g * self.gain.float()).unsqueeze(-1)


class DepthMemory(nn.Module):
    """Linear Depth Memory for `sublayers` sublayers: `sublayers + 1` write
    and read cells (step 0 for the embedding, steps 1 .. sublayers for the
    sublayers' outputs, the last read feeding the output head)."""

    def __init__(self, width, sublayers, mode, groups=8, key_dim=8, hidden=32, forget=False, weight=False, branch=1.0):
        super().__init__()
        if mode not in ("delta", "rls"):
            raise ValueError(f"depth memory mode {mode!r}: delta or rls")
        if groups < 1 or width % groups != 0:
            raise ValueError(f"depth memory: width {width} must split into groups {groups}")
        self.width, self.sublayers, self.mode = width, sublayers, mode
        self.groups, self.value_dim, self.key_dim = groups, width // groups, key_dim
        self.hidden, self.forget, self.weight = hidden, forget, weight
        self.branch = branch
        self.writes = nn.ModuleList(WriteCell(width, groups, key_dim, hidden, forget, weight)
                                    for _ in range(sublayers + 1))
        self.reads = nn.ModuleList(ReadCell(width, groups, key_dim, hidden) for _ in range(sublayers + 1))

    def start(self, embedding, compiled=False):
        """Starts one pass from embedding (B, T, D), writing v_0 = embedding
        into M_-1 = 0 (and P_-1 = I in rls mode). compiled: the memory updates
        and reads run through torch.compile."""
        return MemorySources(self, embedding, compiled)


class MemorySources:
    """The state of one pass through DepthMemory, matching residuals.Sources:
    input(j), output(j, out), skip(j, h), again(j, out, opening), end()."""

    def __init__(self, memory: DepthMemory, embedding: torch.Tensor, compiled: bool = False):
        self.memory = memory
        self.compiled = compiled
        self.dtype = compute_dtype(embedding)
        self.x = embedding.to(self.dtype)
        B, T, _ = embedding.shape
        G, Dv, Dk = memory.groups, memory.value_dim, memory.key_dim
        self.M = embedding.new_zeros((B, T, G, Dv, Dk), dtype=torch.float32)
        if memory.mode == "rls":
            eye = torch.eye(Dk, device=embedding.device, dtype=torch.float32)
            self.P = eye.view(1, 1, 1, Dk, Dk).expand(B, T, G, Dk, Dk).clone()
        else:
            self.P = None
        self._write(0, self.x)

    def _run(self, function):
        return _through_compile(function) if self.compiled else function

    def _write(self, step: int, value: torch.Tensor):
        G, Dv = self.memory.groups, self.memory.value_dim
        with torch.autocast(self.x.device.type, enabled=False):
            k, omega, lam = self.memory.writes[step](self.x.to(self.memory.writes[step].down.weight.dtype))
            v = value.float().unflatten(-1, (G, Dv))
            mk = _triton_kernels() if _use_triton(self.M) else None
            if self.memory.mode == "delta":
                if mk is not None:
                    self.M = mk.delta_update(self.M, v, k, omega, lam)
                else:
                    self.M = self._run(_delta_update)(self.M, v, k, omega, lam)
            else:
                if mk is not None:
                    self.M, self.P = mk.rls_update(self.M, self.P, v, k, omega, lam)
                else:
                    self.M, self.P = self._run(_rls_update)(self.M, self.P, v, k, omega, lam)

    def input(self, j: int) -> torch.Tensor:
        """Read for sublayer j (or the output head when j == sublayers)."""
        cell = self.memory.reads[j]
        with torch.autocast(self.x.device.type, enabled=False):
            q_tilde = cell(self.x.to(cell.down.weight.dtype))
            mk = _triton_kernels() if _use_triton(self.M) else None
            if mk is not None:
                return mk.memory_read(self.x, self.M, q_tilde)
            return self._run(_memory_read)(self.x, self.M, q_tilde)

    def output(self, j: int, out: torch.Tensor):
        """Updates the residual stream with sublayer j's output and writes it
        into the depth memory."""
        v = out.to(self.dtype)
        if self.memory.branch != 1.0:
            v = v * self.memory.branch
        self.x = self.x + v
        self._write(j + 1, v)

    def skip(self, j: int, h: torch.Tensor):
        """Skips sublayer j (edits.SKIP): leaves x, M and P unchanged."""
        return

    def again(self, j: int, out: torch.Tensor, opening: float = 1.0):
        """Second run of sublayer j (edits.TWICE), scaled by opening."""
        if opening == 0.0:
            return
        v = out.to(self.dtype)
        if self.memory.branch != 1.0:
            v = v * self.memory.branch
        if opening != 1.0:
            v = v * opening
        self.x = self.x + v
        self._write(j + 1, v)

    def end(self) -> torch.Tensor:
        """The output head's input, after the final read."""
        return self.input(self.memory.sublayers)


def _delta_update(M, v, k, omega, lam):
    """Mode "delta" memory update in FP32: M_l = lam M_{l-1} + omega (v - M_{l-1} k) k^T."""
    pred = torch.einsum("btgvk,btgk->btgv", M, k)
    err = v - pred
    if omega is not None:
        err = err * omega.unsqueeze(-1)
    M_prev = M if lam is None else M * lam.view(1, 1, -1, 1, 1)
    return M_prev + err.unsqueeze(-1) * k.unsqueeze(-2)


def _rls_update(M, P, v, k, omega, lam):
    """Mode "rls" Sherman-Morrison update in FP32 (Eqs. 7 and 8)."""
    if omega is not None:
        root = omega.clamp_min(1e-12).sqrt()
        k_bar = k * root.unsqueeze(-1)
        v_bar = v * root.unsqueeze(-1)
    else:
        k_bar, v_bar = k, v
    p = torch.einsum("btgij,btgj->btgi", P, k_bar)
    lam_v = 1.0 if lam is None else lam.view(1, 1, -1)
    denom = (lam_v + (k_bar * p).sum(-1)).clamp_min(1e-6)
    kappa = p / denom.unsqueeze(-1)
    u = v_bar - torch.einsum("btgvk,btgk->btgv", M, k_bar)
    M_next = M + u.unsqueeze(-1) * kappa.unsqueeze(-2)
    P_next = P - kappa.unsqueeze(-1) * p.unsqueeze(-2)
    P_next = P_next if lam is None else P_next / lam.view(1, 1, -1, 1, 1)
    return M_next, P_next


def _memory_read(x, M, q_tilde):
    """x + M q_tilde in FP32, returned in x's compute dtype."""
    read = torch.einsum("btgvk,btgk->btgv", M, q_tilde).flatten(-2)
    return (x.float() + read).to(x.dtype)
