"""Gated DeltaNet (arXiv 2412.06464): a recurrent layer that takes the place
of a window layer's attention in the layers the order names
(ModelConfig.delta_layers).

Each head keeps a matrix S (c x c) that every token rewrites: the old
value S stores under the token's key is moved towards the token's value,
and the whole matrix decays,

    S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T,    o_t = S_t^T q_t

with q and k of unit length, b_t in (0, 1) how far the value moves and
a_t = exp(g_t) in (0, 1] how much of S is kept, both made from the token.
A token so reads every token before it for the price of a fixed state,
where a window layer reads only its last WINDOW tokens; the decay gives it
the window's bias to what is near. q, k and v first pass through short
causal convolutions, the output through a norm per head and a SiLU gate,
as in the paper.

How it runs: by chunks of C tokens, chosen per pass (chunk_for): the
largest power of two no bigger than MAX_CHUNK and about a quarter of the
pass's length (at least CHUNK) that divides the length, or CHUNK when none
does (the paper's chunkwise form, in PyTorch). Within a chunk, the
rewrites of its tokens are gathered by the
inverse of a unit lower-triangular matrix (the WY form), and the chunk's
outputs are one product with S as the chunks before left it plus one over
the chunk's own tokens; S then moves to the chunk's end. A pass's length
is padded to whole chunks with tokens that change nothing.

What it passes on (carry.py): each convolution's last inputs, and S
("state", a State): segments of a window and a generation that reads its
tokens in several calls give what the whole text gives. A window split
across processes cannot run it, since a slice's S needs the slices before
it. In the generation cache, rows of different lengths read in one call
each leave S at their own last token, and a call is taken back only whole.

Documents: S does not start over at an end of document, as a window layer
reads across one.

A log-linear Gated DeltaNet (loglinear.py) cuts S into a matrix per level
of a hierarchy, through mix() and state_size()."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .carry import State
from .layers import EPS, ShortConv
from .loop_lora import lora_apply, make_adapters
from .sequence import WHOLE

CHUNK = 64  # the smallest chunk of the chunkwise form; see chunk_for for a pass's own
MAX_CHUNK = 64  # the largest chunk: with the state recurrence in one kernel, longer chunks cost more than they save


def chunk_for(length: int) -> int:
    """The chunk size delta_chunks uses for a pass of `length` tokens: CHUNK while MAX_CHUNK is CHUNK, else the
    largest power of two not above MAX_CHUNK and about a quarter of the length, no smaller than CHUNK, that divides
    the length, or CHUNK when none does."""
    limit = min(MAX_CHUNK, max(CHUNK, length // 4))
    chunk = 1 << (limit.bit_length() - 1)
    while chunk > CHUNK and length % chunk:
        chunk //= 2
    return chunk if length % chunk == 0 else CHUNK


class GatedDeltaNet(nn.Module):
    def __init__(self, config, looped=False):
        super().__init__()
        D, H, c = config.d_model, config.attention_heads, config.attention_head_dim
        self.heads, self.head_dim = H, c
        self.q, self.k, self.v = (nn.Linear(D, H * c, bias=False) for _ in range(3))
        self.q_conv, self.k_conv, self.v_conv = (ShortConv(H * c) for _ in range(3))
        self.b = nn.Linear(D, H, bias=False)  # b_t = sigmoid: how far a value moves
        self.a = nn.Linear(D, H, bias=False)  # g_t = -exp(a_log) softplus(a x + a_bias): the log of the decay
        self.a_log = nn.Parameter(torch.log(torch.empty(H).uniform_(1, 16)))  # the paper's initialization
        self.a_bias = nn.Parameter(torch.log(torch.expm1(torch.empty(H).uniform_(1e-3, 0.1))))
        self.norm = nn.RMSNorm(c, eps=EPS)
        self.gate = nn.Linear(D, H * c, bias=False)
        self.out = nn.Linear(H * c, D, bias=False)
        self.delta_loop = None  # DeltaLoop applies to softmax/attention blocks, not GatedDeltaNet
        self.loop_lora = make_adapters(
            {"q": (D, H * c), "k": (D, H * c), "v": (D, H * c), "gate": (D, H * c), "out": (H * c, D)},
            config.most_passes, config.loop_lora if looped else 0)

    def passes_on(self):
        return {"state": State()}

    def forward(self, x, sequence=WHOLE, memory=None, first=None, loop=0):
        """(B, T, D) -> (B, T, D). sequence: where these tokens sit
        (sequence.py). memory and first, a window layer's, are not taken."""
        if memory is not None or first is not None:
            raise ValueError("a Gated DeltaNet layer takes neither loop KV's memory nor value_residual's values")
        B, T, _ = x.shape
        H, c = self.heads, self.head_dim

        def conv(module, y):
            return F.silu(module(y, sequence.before(module, "inputs", y)))

        def heads(y):
            return y.view(B, T, H, c).transpose(1, 2).float()  # (B, H, T, c)

        q = F.normalize(heads(conv(self.q_conv, lora_apply(self, "q", x, loop))), dim=-1) * c ** -0.5
        k = F.normalize(heads(conv(self.k_conv, lora_apply(self, "k", x, loop))), dim=-1)
        v = heads(conv(self.v_conv, lora_apply(self, "v", x, loop)))
        b = torch.sigmoid(self.b(x).float()).transpose(1, 2)  # (B, H, T)
        g = (-self.a_log.float().exp() * F.softplus(self.a(x).float() + self.a_bias.float())).transpose(1, 2)
        counts = getattr(sequence, "counts", None)  # a cache's reading: row b's first counts[b] tokens are its own
        if counts is None:
            count = x.new_full((B, 1, 1), T, dtype=torch.float32)  # the tokens the pass reads (carry.State)
        else:  # the padding after a row's own tokens changes nothing, so S is the one its last own token leaves
            own = torch.arange(T, device=x.device) < counts.to(x.device)[:, None]  # (B, T)
            b, g = b * own[:, None], g * own[:, None]
            count = counts.to(x.device, torch.float32).view(B, 1, 1)
        state = sequence.before(self, "state", torch.cat([x.new_zeros(B, 1, self.state_size(), dtype=torch.float32),
                                                          count], -1))  # S before the pass
        o, last = self.mix(x, q, k, v, b, g, state.float(), sequence, counts)
        sequence.before(self, "state", torch.cat([last.reshape(B, 1, -1), count], -1))  # what it leaves
        o = self.norm(o.transpose(1, 2).to(x.dtype))  # (B, T, H, c)
        return lora_apply(self, "out", (o * F.silu(lora_apply(self, "gate", x, loop)).view(B, T, H, c)).flatten(2), loop)

    def state_size(self):
        """The numbers of the state one row passes on: S, H matrices c x c."""
        return self.heads * self.head_dim * self.head_dim

    def mix(self, x, q, k, v, b, g, state, sequence, counts):
        """The heads' outputs (B, H, T, c) and the state the pass leaves,
        from the state before it (B, state_size()). x, sequence and counts
        (the tokens of each row that are its own, None for all) are for a
        form that reads more than q, k, v, b and g (loglinear.py)."""
        B, H, c = x.shape[0], self.heads, self.head_dim
        return delta_chunks(q, k, v, b, g, state.view(B, H, c, c))


def delta_chunks(q, k, v, b, g, S):
    """The gated delta rule by chunks, FP32. q, k, v (B, H, T, c), b and g
    (B, H, T), S (B, H, c, c) the state before the first token ->
    (outputs (B, H, T, c), the state after the last token)."""
    T, C = q.shape[2], chunk_for(q.shape[2])
    pad = -T % C
    if pad:  # tokens that change nothing: no key, no value, no decay
        q, k, v = (F.pad(y, (0, 0, 0, pad)) for y in (q, k, v))
        b, g = F.pad(b, (0, pad)), F.pad(g, (0, pad))
    B, H, n = q.shape[0], q.shape[1], q.shape[2] // C
    q, k, v = (y.reshape(B, H, n, C, -1) for y in (q, k, v))
    b, g = b.reshape(B, H, n, C), g.reshape(B, H, n, C).cumsum(-1)  # g: the decay since the chunk began
    below = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(~below, float("-inf")).exp()  # token j to token i
    kb = k * b[..., None]
    strictly = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(-1)
    lower = (kb @ k.transpose(-1, -2) * decay).masked_fill(~strictly, 0)  # strictly below the diagonal
    rhs = torch.cat([v * b[..., None], kb * g.exp()[..., None]], -1)  # (B, H, n, C, 2c)
    solved = None
    if lower.is_cuda and lower.dtype == torch.float32 and 1 <= C <= 64:
        try:
            from .delta_kernels import solve_unit_lower as _solve_unit_lower
        except ImportError:
            _solve_unit_lower = None
        if _solve_unit_lower is not None:
            solved = _solve_unit_lower(lower, rhs)
    if solved is None:
        solved = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    u, w = solved[..., :q.shape[-1]], solved[..., q.shape[-1]:]
    inner = (q @ k.transpose(-1, -2) * decay).masked_fill(~below, 0)
    outputs, S = _across_chunks(q, k, g, u, w, inner, S)
    return outputs.reshape(B, H, n * C, -1)[:, :, :T], S


def _across_chunks(q, k, g, u, w, inner, S):
    """The chunks one after the other, each reading S as the ones before it left it: run as it comes, since
    torch.compile would unroll one step per chunk, which at long windows takes longer to compile than to train.
    Each chunk's read and move are precomputed as an affine map on S (P, R, M, N) in one batched pass, so the
    loop makes two matrix products a chunk; a kernel of the whole loop would still save its launches."""
    Q = q * g.exp()[..., None]
    K = k * (g[..., -1:] - g).exp()[..., None]
    decay = g[..., -1].exp()
    P = Q - inner @ w
    R = inner @ u
    eye = torch.eye(q.shape[-1], dtype=S.dtype, device=S.device)
    M = decay[..., None, None] * eye - K.transpose(-1, -2) @ w
    N = K.transpose(-1, -2) @ u
    states = []
    if S.is_cuda and S.dtype == torch.float32 and 16 <= q.shape[-1] <= 128:
        try:
            from .delta_kernels import states as _states
        except ImportError:
            _states = None
        if _states is not None:
            found, S = _states(M, N, S)
            return P @ found + R, S
    for i in range(q.shape[2]):
        states.append(S)
        S = M[:, :, i] @ S + N[:, :, i]
    outputs = P @ torch.stack(states, 2) + R
    return outputs, S


def delta_steps(q, k, v, b, g, S):
    """The gated delta rule one token at a time, as its formula says: what
    delta_chunks must give."""
    outputs = []
    for t in range(q.shape[2]):
        S = S * g[:, :, t].exp()[..., None, None]
        kt = k[:, :, t]
        stored = (S * kt[..., None]).sum(-2)  # S^T k
        S = S + b[:, :, t, None, None] * kt[..., None] * (v[:, :, t] - stored)[..., None, :]
        outputs.append((S * q[:, :, t, :, None]).sum(-2))
    return torch.stack(outputs, 2), S
