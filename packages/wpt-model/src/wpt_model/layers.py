"""Small parts several sublayers share."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .carry import Tail
from .loop_lora import lora_apply, make_adapters

EPS = 1e-6
CONV_KERNEL = 4


def compute_dtype(tensor):
    """The dtype a pass computes in: autocast's (BF16 on a GPU) when it is on
    for the tensor's device, else the tensor's own."""
    device = tensor.device.type
    return torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else tensor.dtype


class ShortConv(nn.Module):
    """A depthwise causal convolution over time: each channel sees its own
    last `kernel` values, `dilation` tokens apart. (B, T, C) -> (B, T, C).
    earlier: the `reach` inputs before x (B, reach, C), zeros when None
    (before the text). It passes on its last `reach` inputs (carry.py),
    "inputs"."""

    def __init__(self, channels, kernel=CONV_KERNEL, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel, groups=channels, dilation=dilation, bias=False)

    @property
    def reach(self):
        """How many inputs before a token its output reads."""
        return (self.conv.kernel_size[0] - 1) * self.conv.dilation[0]

    def passes_on(self):
        return {"inputs": Tail(self.reach)}

    def forward(self, x, earlier=None):
        if earlier is None:
            earlier = x.new_zeros(x.shape[0], self.reach, x.shape[2])
        return self.conv(torch.cat([earlier.to(x.dtype), x], 1).transpose(1, 2)).transpose(1, 2)


def situ_glu(gate, up):
    """SiTU-GLU (K3) of the two branches' pre-activations: each branch is
    capped by a scaled tanh, so one unit's output never exceeds 100. On a
    GPU where Triton imports, outside torch.compile (which fuses it by
    itself), one kernel each way (situ_kernels.py), else as written here."""
    if gate.is_cuda and gate.dtype == up.dtype and not torch.compiler.is_compiling() and (fused := _fused_situ()):
        return fused(gate, up)
    return 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * (25 * torch.tanh(up / 25))


# the activations a token mixes on the up branch (Mixture of Activations, arXiv 2605.26647: its Type-II dictionary
# K_G in the paper's order; LeakyReLU's slope is PyTorch's 0.01, which the paper leaves open)
MIXED_ACTIVATIONS = (lambda u: u, lambda u: F.gelu(u), F.silu, F.relu, F.leaky_relu, lambda u: F.relu(u) ** 2,
                     torch.tanh)


def glu(gate, up, mix=None):
    """situ_glu, or with mix (..., K), each token's weights of the first K
    MIXED_ACTIVATIONS, Mixture of Activations' one-sided form (arXiv
    2605.26647, its Eq. 8): the up branch's identity becomes
    sum_k mix_k sigma_k(up), capped as SiTU-GLU caps it, so one unit's
    output still never exceeds 100. No kernel computes the mixed form: it
    runs in PyTorch, which torch.compile fuses where it compiles. The
    result has up's type whatever mix's, since the down projection's
    kernel takes its two operands in one type."""
    if mix is None:
        return situ_glu(gate, up)
    mixed = sum(mix[..., k, None] * activation(up) for k, activation in enumerate(MIXED_ACTIVATIONS[:mix.shape[-1]]))
    return (4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * (25 * torch.tanh(mixed / 25))).to(up.dtype)


_situ = None  # situ_kernels.situ_glu once imported, False where it does not import


def _fused_situ():
    """situ_kernels.situ_glu, or None where Triton does not import; imported once."""
    global _situ
    if _situ is None:
        try:
            from .situ_kernels import situ_glu as fused
            _situ = fused
        except Exception:  # an ImportError, or an error of Triton's own while it starts
            _situ = False
    return _situ or None


def rescaled(weight, scale, dim):
    """weight with each of its slices along dim multiplied by scale's
    entry (rebalance.py), or weight itself when scale is None. scale's
    shape is weight's up to dim: one entry per slice of each matrix of a
    stack."""
    if scale is None:
        return weight
    after = weight.ndim - 1 - dim % weight.ndim
    return weight * scale.view(*scale.shape, *(1,) * after).to(weight.dtype)


class Multipliers(nn.Module):
    """The learned scale of a matrix, or of each matrix of a stack
    (Learnable Multipliers, arXiv 2601.04890, its Eqs. 2 and 3): "scalar",
    W -> s W; "vector", W_ij -> r_i W_ij c_j, r one per row (output) and c
    one per column (input). Each starts at 1, so the matrix starts as it
    would without them. shape: the matrix's, or the stack's (..., rows,
    columns); s is then (..., 1), r (..., rows) and c (..., columns).

    Called on the weight, it returns the matrix the layer computes with:
    the product is taken on the weight, not on the activations, so what a
    layer computes is one matrix, which a model shipped without
    multipliers could hold merged (the paper's inference form).

    Why under NorMuon: NorMuon sets the size of every update of W (each
    row to the same running RMS, the whole matrix to UPDATE_RMS), so the
    gradient's size never reaches W, and W's norm settles where its updates
    and its weight decay balance, not where the loss wants it; the paper
    finds the same of Adam and Muon. The multipliers give the scale back to
    the loss: s, r and c are trained by AdamW (optimizer.roles' vectors),
    whose step follows each one's own gradient, sum_j W_ij c_j G_ij for
    r_i, a whole row's. NorMuon's row normalization makes every row of W
    move alike; r then sets each row's size, which NorMuon cannot. An
    update of W changes r_i W_ij c_j by r_i c_j times NorMuon's step, so the
    change stays the same share of the scaled matrix. Their own weight
    decay, small (ModelConfig.multiplier_decay), pulls them toward 0 and
    settles the symmetries the paper names: a scale that a norm after the
    matrix cancels (the queries' and keys' rows, read through q_norm and
    k_norm), or that two multipliers share (a row of one matrix and the
    column of the next)."""

    def __init__(self, kind, shape):
        super().__init__()
        *lead, rows, columns = shape
        self.kind = kind
        if kind == "scalar":
            self.scale = nn.Parameter(torch.ones(*lead, 1))
        else:
            self.rows = nn.Parameter(torch.ones(*lead, rows))
            self.columns = nn.Parameter(torch.ones(*lead, columns))

    def forward(self, weight):
        if self.kind == "scalar":
            return weight * self.scale[..., None].to(weight.dtype)
        return weight * self.rows[..., :, None].to(weight.dtype) * self.columns[..., None, :].to(weight.dtype)


class Linear(nn.Linear):
    """nn.Linear without a bias whose weight is read through its
    Multipliers (scaled). Its weight is drawn as nn.Linear's, so a model
    with multipliers starts from the same weights as one without."""

    def __init__(self, width, out, multipliers):
        super().__init__(width, out, bias=False)
        self.multipliers = Multipliers(multipliers, self.weight.shape)

    def scaled(self):
        return self.multipliers(self.weight)

    def forward(self, x):
        return F.linear(x, self.scaled())


def linear(width, out, multipliers=None):
    """A matrix width -> out without a bias: nn.Linear, or with multipliers
    ("scalar" or "vector") a Linear that learns its scale."""
    return nn.Linear(width, out, bias=False) if multipliers is None else Linear(width, out, multipliers)


def scaled(module):
    """The weight a linear module computes with: a Linear's through its multipliers, else its own."""
    return module.scaled() if isinstance(module, Linear) else module.weight


class FeedForward(nn.Module):
    """One SiTU-GLU feed-forward block: width -> hidden -> width.
    multipliers: each matrix's (linear), or None. With rebalance, each
    hidden unit's gate and up pre-activations are multiplied by scales of
    their own (gate_scale, up_scale), which only rebalancing changes
    (rebalance.py)."""

    def __init__(self, width, hidden, multipliers=None, rebalance=False, loop_lora=0, loop_passes=1):
        super().__init__()
        self.gate = linear(width, hidden, multipliers)
        self.up = linear(width, hidden, multipliers)
        self.down = linear(hidden, width, multipliers)
        self.loop_lora = make_adapters({"gate": (width, hidden), "up": (width, hidden), "down": (hidden, width)},
                                       loop_passes, loop_lora)
        for name in ("gate_scale", "up_scale"):
            self.register_buffer(name, torch.ones(hidden) if rebalance else None)

    def hidden(self, x, mix=None, loop=0):
        """The hidden units' outputs, before the down projection. mix: each
        token's weights of the activations it mixes (glu), or None."""
        if self.gate_scale is None:
            return glu(lora_apply(self, "gate", x, loop), lora_apply(self, "up", x, loop), mix)
        g = F.linear(x, rescaled(scaled(self.gate), self.gate_scale, 0))
        u = F.linear(x, rescaled(scaled(self.up), self.up_scale, 0))
        if self.loop_lora is not None:
            g = g + self.loop_lora["gate"].delta(x, loop)
            u = u + self.loop_lora["up"].delta(x, loop)
        return glu(g, u, mix)

    def forward(self, x, mix=None, loop=0):
        return lora_apply(self, "down", self.hidden(x, mix, loop), loop)


def expert_forward(x, w_gate, w_up, w_down, mix=None):
    """One routed expert, whose weights are slices of the stacked tensors;
    mix: each row's weights of the activations it mixes (glu), or None."""
    return F.linear(glu(F.linear(x, w_gate), F.linear(x, w_up), mix), w_down)


def grouped_experts(x, ends, w_gate, w_up, w_down, mix=None):
    """All routed experts at once: x holds the tokens grouped by expert in
    expert order, and expert j's tokens end at row ends[j] (int32; an expert
    with no tokens ends where the one before it does). The weights are the
    stacked tensors, cast to x's dtype, which must be BF16 on a CUDA device.
    Each width must be a multiple of 8, so that every row is a multiple of
    16 bytes. The products are PyTorch's grouped ones, or grouped.py's on a
    GPU PyTorch's have no kernel for, which neither waits on the host. mix:
    each row's weights of the activations it mixes (glu), or None."""
    w_gate, w_up, w_down = (w.to(x.dtype).transpose(1, 2) for w in (w_gate, w_up, w_down))
    product = _grouped_product(x.device)
    hidden = glu(product(x, w_gate, ends), product(x, w_up, ends), mix)
    return product(hidden, w_down, ends)


def _grouped_mm(a, b, ends):
    return F.grouped_mm(a, b, offs=ends)


_products = {}  # device -> the grouped product that runs there


def _grouped_product(device):
    """The grouped matrix product for device, decided once per device:
    PyTorch's where Triton does not import, as before it."""
    if device not in _products:
        try:
            from . import grouped
        except ImportError:
            _products[device] = _grouped_mm
        else:
            _products[device] = grouped.grouped_mm if grouped.needed(device) else _grouped_mm
    return _products[device]
