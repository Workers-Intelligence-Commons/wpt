"""HySparse2's attention (arXiv 2609.26368):
three kinds of layer. Every one has a single key-value head shared by all
its query heads (MQA), normalizes each query head and each key by RMSNorm
before comparing them (QK-norm, IMU-1, arXiv 2602.02522), and scales the
scores by 1 / sqrt(head width).

    WindowAttention  each query reads its last WINDOW tokens, itself
                     included; rotary position encoding (base ROPE_BASE) on
                     the last ROPE_DIMS dimensions of each query and key, the
                     only position encoding in the model; with
                     ModelConfig.attention_start "poisson", learned query
                     and key biases added before the rotation
                     (poisson_start)
    ExactAttention   each query reads every token up to itself, without
                     position encoding, and picks its TOP_K tokens among
                     those at least WINDOW tokens back (kernels.py); it
                     hands its keys and values and those choices to the
                     sparse layers after it. An exact layer no sparse layer
                     follows (the first half's) picks none. Its keys and
                     values come from
                     the input it is given: its own, or in the model's
                     second half the first half's output (KV bridging)
    SparseAttention  no keys or values of its own: each query reads the
                     exact layer's at its TOP_K chosen tokens plus its last
                     WINDOW tokens, through the layer's own query
                     projection; no position encoding

With differential attention (ModelConfig.differential; Differential
Transformer, arXiv 2410.05258), the heads go in pairs: a pair's output is
RMSNorm(o_a - lambda o_b) (1 - lambda_init), and since both heads read
the same values, o_a - lambda o_b is (softmax_a - lambda softmax_b) V,
the difference of the two maps the paper takes, its two maps differing
here by their queries alone (one key-value head). lambda = exp(l_q1 .
l_k1) - exp(l_q2 . l_k2) + lambda_init, learned, with lambda_init = 0.8 -
0.6 exp(-0.3 (l - 1)) at layer l. The output projection and the gate
read H / 2 heads.

With Parallax (ModelConfig.parallax, arXiv 2605.29157, its Eq. 8) in a
kind of layer, each query head i also makes a probe rho_i (Probe), and
the weight of row j, its softmax probability p_ij, becomes
p_ij (1 - t_ij + tbar_i), t_ij = rho_i . (k_j - q_i), tbar_i = sum_j p_ij
t_ij. The query's part of t cancels against tbar's and the corrected
weights still sum to the softmax's, so the output is the paper's Eq. 14,

    o_i (1 + sum_j p_ij r_ij) - sum_j p_ij r_ij v_j,    r_ij = rho_i . k_j,

with o_i the softmax attention's output: one more dot product per pair
and one more weighted sum of the values, about twice the attention's
work. The weights may go below zero. The sink counts as a row whose key
and value are zero, which the paper, without sinks, leaves open. To first
order this is the softmax attention of the query q_i - rho_i / scale:
the correction is that shift's derivative, so it reaches outside the
values' convex hull where a moved query cannot. An exact layer still
chooses its rows by the softmax's weights alone.

With the forget gate (ModelConfig.forget_gate, Forgetting Transformer,
arXiv 2503.02130) in a kind of layer, each query head h makes at every
token t a scalar f_t = sigmoid(w_h . x_t + b_h) of the layer's input
(Forget), and the logit of query i on row j gets D_ij = c_i - c_j, c_t
the sum of log f over the tokens up to t: the sum of log f over the
tokens after j up to i. As the paper's basic FoX: b starts at zero, w is
drawn as nn.Linear's, D is added after the 1 / sqrt(head width) scale.
A layer passes on its log f per token (a window layer the last WINDOW - 1,
an exact or sparse layer every one) and sums them over the table it
reads, in FP32, so a pass in parts or through the cache gives the
differences the whole text gives. A sparse layer makes its own gates of
its own input and reads c at each chosen row's own position. The sink,
which sits at no token, gets no D. The exact layer's queries and gates
read x, never the source its keys read in the second half. The order
with the other changes of the logits: attention_start's biases move the
queries and keys before the dot product, D is then added to the scaled
logit, the softmax or Softpick (with its sink) normalizes, and Parallax
corrects the weights it gives; an exact layer chooses its rows by those
gated weights, before Parallax's correction. The Triton kernels add the
bias themselves from c at the queries and at the rows, so a gated layer
runs as an ungated one does (a window layer through them where it would
be); with the TileLang kernels, kernels.py sends gated exact and sparse
calls to the PyTorch form (softpick.py's with Softpick).

The window and sparse layers multiply their output by a sigmoid gate of
their input, per dimension of each head (Qiu et al., 2025), and add a
learned sink logit per head to the softmax's denominator, as HySparse2
says of its sparse and window layers. The exact layer has neither: the
paper names them for those two kinds only, and this reading of it is open
to review.

A window layer passes on (carry.py) the keys and values of its last
WINDOW - 1 tokens, an exact layer the key and value of every token; a pass
may follow earlier tokens (sequence.py: a segment or a slice of a training
window, or new tokens read through a generation cache), and the same
forward computes every case. Positions count from the text's first token.

With Softpick (ModelConfig.softpick, softpick.py), every kind of layer
weighs its rows by Softpick's rectified weights in place of the
softmax's: they may sum to less than 1. The sink logit stays, as one more
column of zero value, and Parallax corrects Softpick's weights as it
corrects the softmax's. The Triton kernels compute it, its exact and
sparse operations and a window layer's pass through them, but not with a
loop KV pass's own key and value: kernels.py sends those to softpick.py's
PyTorch form. With the forget gate too, its bias is added
to the scaled logits before Softpick weighs them, in every kind of layer.

The window layers' attention is a sparse layer's with no chosen rows: on
a GPU where kernels.py runs the attention through kernels, outside
torch.compile (which fuses the PyTorch form by itself), a pass whose
tokens all sit at one place runs it through kernels.py's sparse_attention,
which keeps no scores. Elsewhere it runs here in PyTorch
(window_attention), in blocks of WINDOW queries that each read two blocks
of keys (a pass of fewer tokens, such as generation's new ones, one block
of those tokens alone), so its cost grows with the text times WINDOW, and the scores of a
block stay in memory for the backward pass. The exact and sparse layers'
attention runs in kernels.py.

Taps (taps.py), under each layer's attention module: entropy, rows, sink,
parallax and weights, each query head's weights, which attention_taps.py
recomputes in PyTorch only when they are wanted (no kernel keeps them),
in every kind of layer but a pass of latent steps and a window layer with
a window memory; and with the forget gate, its Forget's gate, f (B, T, H)
of each query head at each token.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_taps import NAMES as WEIGHTS, weigh
from .carry import Entries, State, Tail
from .delta_loop import DeltaLoop
from .kernels import exact_attention, forget_only, kernels, sparse_attention
from .layers import EPS, linear, rescaled, scaled
from .loop_lora import lora_apply, make_adapters
from .sequence import WHOLE
from .taps import tap, wanted
from . import softpick as picked

WINDOW = 128      # tokens a window layer reads, itself included; a sparse layer reads them too
TOP_K = 1024      # tokens an exact layer picks for each query, outside its last WINDOW
ROPE_DIMS = 64    # rotary dimensions at the end of each query and key of a window layer
ROPE_BASE = 10000


def rotate(x, positions, bias=None):
    """Rotary position encoding of the last ROPE_DIMS dimensions of x (B, T,
    d) or (B, T, H, d), in adjacent pairs, at positions (T,), or (B, T) for
    rows at different places. bias: added in FP32 to those dimensions before
    they turn, (ROPE_DIMS,) or (H, ROPE_DIMS) (poisson_start), or None."""
    pairs = torch.arange(ROPE_DIMS // 2, dtype=torch.float32, device=x.device)
    angles = positions.float()[..., None] / ROPE_BASE ** (2 * pairs / ROPE_DIMS)
    cos, sin = angles.cos(), angles.sin()
    if x.ndim == 4:
        cos, sin = cos[..., None, :], sin[..., None, :]
    rest, turning = x[..., :-ROPE_DIMS], x[..., -ROPE_DIMS:].float()
    if bias is not None:
        turning = turning + bias.float()
    even, odd = turning[..., 0::2], turning[..., 1::2]
    turned = torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)
    return torch.cat([rest, turned.to(x.dtype)], -1)


def _picking(on):
    """softpick=True as keyword arguments when on, else none: a model without
    Softpick calls the attention's functions as it did before it existed."""
    return {"softpick": True} if on else {}


def dense_attention(q, k, v, sink, visible, scale, own=None, probe=None, bias=None, softpick=False):
    """Attention of q (..., Q, H, c) over k and v (..., K, c), each query
    reading the keys visible (..., Q, K) shows it, with sink (H,) added to
    each head's softmax denominator: (..., Q, H, c). Scores and softmax in
    FP32. own: (keys, values) (..., Q, c), one more key and value for each
    query alone (Loop KV), or None. probe: each query head's Parallax probe
    rho (..., Q, H, c), which corrects the weights (the module's
    docstring), or None; never with own. bias: the forget gate's D (...,
    H, Q, K) in FP32, added to the scaled scores, or None. softpick:
    Softpick's weights in place of the softmax's (softpick.py), of the
    scores with the bias added."""
    z = torch.einsum("...qhc,...kc->...hqk", q, k).float() * scale
    if bias is not None:
        z = z + bias
    z = z.masked_fill(~visible[..., None, :, :], float("-inf"))
    if softpick:
        mine = None if own is None else (torch.einsum("...qhc,...qc->...hq", q, own[0]).float() * scale, own[1])
        r = None if probe is None else torch.einsum("...qhc,...kc->...hqk", probe, k).float()
        return picked.dense(z, v, sink, mine, r)
    if own is None:
        lse = torch.logaddexp(torch.logsumexp(z, -1), sink.float()[:, None])
        p = (z - lse[..., None]).exp()
        if probe is not None:  # p (1 + sum p r - r): the corrected weights
            r = torch.einsum("...qhc,...kc->...hqk", probe, k).float()
            p = p * (1 + (p * r).sum(-1, keepdim=True) - r)
        return torch.einsum("...hqk,...kc->...qhc", p.to(v.dtype), v)
    own_k, own_v = own
    mine = torch.einsum("...qhc,...qc->...hq", q, own_k).float() * scale
    lse = torch.logaddexp(torch.logaddexp(torch.logsumexp(z, -1), mine), sink.float()[:, None])
    return (torch.einsum("...hqk,...kc->...qhc", (z - lse[..., None]).exp().to(v.dtype), v)
            + torch.einsum("...hq,...qc->...qhc", (mine - lse).exp().to(v.dtype), own_v))


def window_attention(q, k, v, sink, positions, scale, own=None, probe=None, forget=None, softpick=False):
    """q (B, T, H, c) at positions (T,) or (B, T); k and v (B, m + T, c):
    the m <= WINDOW - 1 tokens before the pass's first, then its own (fewer
    than WINDOW - 1 when the others are before every row's text, as a
    generation cache gives them). Each block of WINDOW queries reads the
    block of keys before it and its own, and each query the last WINDOW of
    them, itself included, none before the text: (B, T, H, c). own: (keys,
    values) (B, T, c), each query's own key and value, read in place of its
    own row of k and v (Loop KV), or None. forget: c (B, m + T, H), the
    forget gate's sums of log f at the table's rows in FP32 (the module's
    docstring), or None. probe and softpick: as dense_attention's.

    A pass of at most WINDOW tokens (generation's new tokens, a short
    window) is one block of its T queries alone over the table as it is,
    never padded: T x (m + T) scores per head."""
    B, T, H, c = q.shape
    W = WINDOW
    m = k.shape[1] - T
    if T <= W:  # one block: query s sits at row m + s of the table
        distance = m + torch.arange(T, device=q.device)[:, None] - torch.arange(m + T, device=q.device)
        visible = ((distance >= (0 if own is None else 1)) & (distance < W)
                   & (positions[..., None] >= distance))  # (T, m + T) or (B, T, m + T)
        bias = None if forget is None else _differences(forget[:, m:], forget)
        return dense_attention(q, k, v, sink, visible, scale, own, probe, bias, **_picking(softpick))
    R = W  # queries per block
    n = -(-T // W)
    pad, padded = n * R - T, n * W - T  # the queries' padding, and the table's past its last block

    def blocks(table):  # (B, m + T, c) -> (B, n, 2W, c): for block i, the table's blocks i and i + 1
        table = F.pad(table, (0, 0, W - m, padded)).view(B, n + 1, W, -1)
        return torch.cat([table[:, :-1], table[:, 1:]], 2)

    q = F.pad(q, (0, 0, 0, 0, 0, pad)).view(B, n, R, H, c)
    if probe is not None:
        probe = F.pad(probe, (0, 0, 0, 0, 0, pad)).view(B, n, R, H, c)
    later = positions[..., -1:] + 1 + torch.arange(pad, device=positions.device)
    places = torch.cat([positions, later.expand(*positions.shape[:-1], pad)], -1)
    places = places.view(*positions.shape[:-1], n, R)  # (n, R) or (B, n, R)
    steps = torch.arange(R, device=q.device)
    distance = W + steps[:, None] - torch.arange(2 * W, device=q.device)  # (R, 2W): how far back each key is
    visible = (distance >= (0 if own is None else 1)) & (distance < W) & (places[..., None] >= distance)
    if own is not None:
        own = tuple(F.pad(x, (0, 0, 0, pad)).view(B, n, R, c) for x in own)
    bias = None
    if forget is not None:  # each block's queries' c against the c of the two blocks of rows it reads
        bias = _differences(F.pad(forget[:, m:], (0, 0, 0, pad)).view(B, n, R, -1), blocks(forget))
    return dense_attention(q, blocks(k), blocks(v), sink, visible, scale, own, probe, bias,
                           **_picking(softpick)).reshape(B, n * R, H, c)[:, :T]


def _differences(queries, rows):
    """The forget gate's D (..., H, Q, K) = c_i - c_j from the queries' c
    (..., Q, H) and the rows' c (..., K, H)."""
    return queries.transpose(-1, -2)[..., :, None] - rows.transpose(-1, -2)[..., None, :]


# latent steps (latent.py): a table of every step so far, the steps of each token one after the other


def interleave(tables):
    """k tables (B, N, ...) -> (B, N k, ...): row t k + j is table j's row t."""
    return torch.stack(tables, 2).flatten(1, 2)


def query_rows(positions, steps):
    """The row of each query of the last of `steps` steps at token rows positions."""
    return positions * steps + (steps - 1)


def stepped_window_attention(q, k, v, sink, positions, scale, steps, m, softpick=False):
    """A window layer's attention at latent step `steps`: q (B, T, H, c) at
    positions (T,) or (B, T); k and v (B, (m + T) steps, c), interleaved
    (interleave): the m tokens before the pass's first, then its own. Each
    query reads every step of its last WINDOW tokens, itself included,
    none before the text: (B, T, H, c). In blocks of WINDOW queries, each
    reading the rows of the tokens its queries see, so that a block's
    scores stay small. softpick: as dense_attention's."""
    B, T, H, c = q.shape
    W = WINDOW
    found = []
    for a in range(0, T, W):
        b = min(a + W, T)
        first, end = max(0, m + a - (W - 1)), m + b  # the table's tokens the block reads
        token = first + torch.arange((end - first) * steps, device=q.device) // steps
        distance = (m + torch.arange(a, b, device=q.device))[:, None] - token  # (R, rows)
        visible = (distance >= 0) & (distance < W) & (positions[..., a:b, None] >= distance)
        rows = slice(first * steps, end * steps)
        found.append(dense_attention(q[:, a:b], k[:, rows], v[:, rows], sink, visible, scale,
                                     **_picking(softpick)))
    return torch.cat(found, 1)


def poisson_start(heads, head_dim, block_size):
    """The starting rotary query-key biases of a window layer and the factor
    of each head's slice of its output projection, under attention_start
    "poisson" (Poisson-Kernel Attention Initialization, arXiv 2612.12933,
    its Eqs. 2, 8, 10 and 13): (query biases (heads, ROPE_DIMS), the key
    bias (ROPE_DIMS,), gamma (heads,)).

    Each rotary plane f, turning at theta_f = rho^-f with rho =
    ROPE_BASE^(1/P), P = ROPE_DIMS / 2, gets the key bias (a, 0), shared by
    every head as the one key-value head is (the paper turns it by a phase
    phi_f, the query biases with it, which cancels in the scores: 0 here),
    and head h the query bias
    exp(-tau_h theta_f) (a, 0), with a^2 = 2 sqrt(head_dim) ln rho and
    tau_h = ROPE_BASE^(h / heads). The biases alone then score a key Delta
    tokens back s_h(Delta) = 2 ln rho sum_f exp(-tau_h theta_f) cos(theta_f
    Delta) after the 1 / sqrt(head_dim) scale: about a Poisson kernel
    tau_h / (tau_h^2 + Delta^2) whose median lookback is tau_h tokens, from
    1 token for head 0 to wide heads. Without them, purely positional
    scoring starts at a saddle where its gradient is zero.

    gamma_h = min(1, sqrt(N_h / N_u)) shrinks the sharp heads' output to the
    variance a uniform attention's would have: N_h = 1 / sum p_h(Delta)^2,
    p_h the softmax of s_h over the keys a query at t_mid = block_size // 2
    + 1 reads, N_u = T / sum_t 1 / t over the T = block_size queries. Choices
    of this reading, open to review: a window layer reads at most WINDOW
    keys, so the query at t reads min(t, WINDOW) of them, in N_h and in N_u
    (the paper's full causal attention has no such cap); p_h leaves out the
    layer's sink logit, which the paper's attention has not."""
    P = ROPE_DIMS // 2
    log_rho = math.log(ROPE_BASE) / P
    theta = torch.exp(-log_rho * torch.arange(P, dtype=torch.float64))  # rotate's angles per token
    a = math.sqrt(2 * math.sqrt(head_dim) * log_rho)
    key = torch.stack([torch.full((P,), a, dtype=torch.float64), torch.zeros(P, dtype=torch.float64)], -1)
    tau = ROPE_BASE ** (torch.arange(heads, dtype=torch.float64) / heads)
    decay = torch.exp(-tau[:, None] * theta)  # (heads, P)
    query = decay[..., None] * key  # (heads, P, 2): each plane's pair, adjacent as rotate turns them
    t_mid = block_size // 2 + 1
    delta = torch.arange(min(t_mid, WINDOW), dtype=torch.float64)
    s = 2 * log_rho * (decay[:, None, :] * torch.cos(delta[:, None] * theta)).sum(-1)  # (heads, keys)
    N_h = 1 / (torch.softmax(s, -1) ** 2).sum(-1)
    t = torch.arange(1, block_size + 1, dtype=torch.float64)
    N_u = block_size / (1 / t.clamp(max=WINDOW)).sum()
    gamma = torch.clamp(torch.sqrt(N_h / N_u), max=1.0)
    return query.flatten(1).float(), key.flatten().float(), gamma.float()


class Memory(nn.Module):
    """A loop KV layer's projections of the pass before's output into the
    keys and values its later passes read of the earlier tokens
    (Mixture-of-Loops' memory KV, its Eq. 4): a key with its own RMSNorm,
    and a value."""

    def __init__(self, width, head_dim):
        super().__init__()
        self.k = nn.Linear(width, head_dim, bias=False)
        self.k_norm = nn.RMSNorm(head_dim, eps=EPS)
        self.v = nn.Linear(width, head_dim, bias=False)

    def forward(self, z, positions=None, bias=None):
        """Each token's key and value, side by side (B, T, 2c), made of z
        (B, T, D); the key rotated at positions, unless None, with the
        layer's rotary key bias, if any (poisson_start)."""
        k = self.k_norm(self.k(z))
        return torch.cat([k if positions is None else rotate(k, positions, bias), self.v(z)], -1)


def _memory(config):
    """A layer's Memory when the model is loop KV (ModelConfig.loop_kv), else None."""
    return Memory(config.d_model, config.attention_head_dim) if config.loop_kv else None


def _mix():
    """The two weights a layer's values and the first layer's are summed with
    (ResFormer's learnable form, arXiv 2410.17897), each starting at 0.5."""
    return nn.Parameter(torch.full((2,), 0.5))


class Differential(nn.Module):
    """A layer's pairs of heads as one (the module's docstring): o (B, T,
    H, c) -> (B, T, H / 2, c)."""

    def __init__(self, head_dim, number):
        super().__init__()
        self.lambdas = nn.Parameter(torch.randn(4, head_dim) * 0.1)  # l_q1, l_k1, l_q2, l_k2
        self.norm = nn.RMSNorm(head_dim, eps=EPS)
        self.start = 0.8 - 0.6 * math.exp(-0.3 * (number - 1))  # lambda_init

    def forward(self, o):
        l = self.lambdas.float()
        lam = torch.exp((l[0] * l[1]).sum()) - torch.exp((l[2] * l[3]).sum()) + self.start
        return self.norm(o[:, :, 0::2] - lam.to(o.dtype) * o[:, :, 1::2]) * (1 - self.start)


def _paired(config, number):
    """(the heads the output reads, a layer's Differential or None)."""
    if not config.differential:
        return config.attention_heads, None
    return config.attention_heads // 2, Differential(config.attention_head_dim, number)


def _mixed(mix, values, first):
    """values, or with mix and the first layer's values given, their sum
    weighted by mix."""
    if mix is None or first is None:
        return values
    return mix[0] * values + mix[1] * first


def _out_scale(attention, config, width):
    """With rebalance, the scales of the output projection's inputs,
    out_scale (width,): one per dimension of each head it reads, which only
    rebalancing changes (rebalance.py); None without."""
    attention.register_buffer("out_scale", torch.ones(width) if config.rebalance else None)


def _project(attention, o):
    """The output projection of the heads o (B, T, width), each input
    times its scale with rebalance."""
    if attention.out_scale is None:
        return attention.out(o)
    return F.linear(o, rescaled(scaled(attention.out), attention.out_scale, 1))


class Probe(nn.Module):
    """A Parallax layer's probe (the module's docstring): rho = RMSNorm(W_R
    x), one per query head, as wide as a query head and grouped as the
    queries are (the paper's appendix 11.1), normalized head by head as the
    paper's section 4.2 says. A window layer turns it by its rotary
    encoding as its queries (the paper's best variant turns rho with the
    queries' base); the exact and sparse layers, which encode no position,
    do not. The paper does not say how the norm's gain starts, nor W_R
    outside post-training, where W_R = 0 makes the layer softmax attention:
    here W_R is drawn as the queries' projection and the gain starts at
    zero, so the layer starts as softmax attention and both learn. With
    W_R at zero instead, RMSNorm would multiply its first gradient by
    1 / sqrt(eps), and the first update would bring rho to full size at
    once."""

    def __init__(self, D, H, c):
        super().__init__()
        self.heads, self.head_dim = H, c
        self.weight_r = nn.Linear(D, H * c, bias=False)
        self.norm = nn.RMSNorm(c, eps=EPS)
        nn.init.zeros_(self.norm.weight)

    def forward(self, x):
        """x (B, T, D) -> rho (B, T, H, c)."""
        B, T, _ = x.shape
        return self.norm(self.weight_r(x).view(B, T, self.heads, self.head_dim))


def _probe(config, kind, D, H, c):
    """A layer's Probe when the model's parallax names its kind, else None."""
    return Probe(D, H, c) if kind in config.parallax else None


class Forget(nn.Module):
    """A layer's forget gate (the module's docstring): log f (B, T, H) in
    FP32 of its input x (B, T, D), one scalar per query head and token,
    the bias starting at zero as the paper's."""

    def __init__(self, D, H):
        super().__init__()
        self.gate = nn.Linear(D, H)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            gates = F.logsigmoid(F.linear(x.float(), self.gate.weight.float(), self.gate.bias.float()))
        if wanted(self, "gate"):
            tap(self, "gate", gates.exp())
        return gates


def _forget(config, kind, D, H):
    """A layer's Forget when the model's forget_gate names its kind, else None."""
    return Forget(D, H) if kind in getattr(config, "forget_gate", ()) else None


def _sums(sequence, module, carried, gates):
    """c (B, N, H): the cumulative sums of log f over the table a gated
    layer reads, sequence's place carrying gates (B, T, H) as module's
    `carried` ("joined" for a tail, "everything" for entries)."""
    return getattr(sequence, carried)(module, "forget", gates).cumsum(1)


class Matching(nn.Module):
    """What a layer's queries and keys read of each token's own row of the
    vocabulary table (ModelConfig.token_matching), added to what they read
    of the stream: the row, RMS-normalized, through a product of its own.
    Both products start at zero, so the layer starts as it would without
    them."""

    def __init__(self, D, H, c, keys=True):
        super().__init__()
        self.q = nn.Linear(D, H * c, bias=False)
        self.k = nn.Linear(D, c, bias=False) if keys else None
        for product in (self.q, self.k):
            if product is not None:
                nn.init.zeros_(product.weight)

    @staticmethod
    def _rows(rows):
        return F.rms_norm(rows, (rows.shape[-1],), eps=EPS)

    def queries(self, rows):
        return self.q(self._rows(rows))

    def keys(self, rows):
        return self.k(self._rows(rows))


def _matching(config, D, H, c, keys=True, matches=True):
    return Matching(D, H, c, keys) if matches and config.token_matching else None


def _plus(made, matching, rows, part):
    """made, plus what matching's part (queries or keys) reads of rows when
    the layer matches tokens and rows are given."""
    return made if matching is None or rows is None else made + getattr(matching, part)(rows).to(made.dtype)


class WindowAttention(nn.Module):
    """A window layer's attention (see the module's docstring)."""

    def __init__(self, config, memory=True, mixes=False, number=1, matches=True, retains=True, looped=False):
        """memory: whether it has a Memory in a loop KV model (the
        multi-token prediction block's has none). retains: whether it reads
        the chunks the model keeps when it has a window memory
        (ModelConfig.window_memory, window_memory.py; the multi-token
        prediction block's does not). mixes: whether its values
        mix in the first layer's (ModelConfig.value_residual). number: its
        layer's, which sets a differential pair's lambda_init. matches:
        whether its queries and keys read the token's row when the model
        matches tokens (ModelConfig.token_matching)."""
        super().__init__()
        D, H, c = config.d_model, config.attention_heads, config.attention_head_dim
        self.heads, self.head_dim = H, c
        read, self.differential = _paired(config, number)
        m = config.multiplier("attention")
        self.q = linear(D, H * c, m)
        self.q_norm = nn.RMSNorm(c, eps=EPS)
        self.k = linear(D, c, m)
        self.k_norm = nn.RMSNorm(c, eps=EPS)
        self.v = linear(D, c, m)
        self.gate = linear(D, read * c, m)
        self.sink = nn.Parameter(torch.zeros(H))  # one sink logit per head, starting at 0
        self.out = linear(read * c, D, m)
        _out_scale(self, config, read * c)
        self.memory = _memory(config) if memory else None
        self.mix = _mix() if mixes else None
        self.matching = _matching(config, D, H, c, matches=matches)
        self.q_bias = self.k_bias = None
        if config.attention_start == "poisson":  # rotary query-key biases, and the output's start rescaled
            query, key, gamma = poisson_start(H, c, config.block_size)
            self.q_bias, self.k_bias = nn.Parameter(query), nn.Parameter(key)
            with torch.no_grad():
                self.out.weight.mul_(gamma.repeat_interleave(c))  # head h's columns h c .. (h + 1) c - 1
        self.probe = _probe(config, "window", D, H, c)
        self.picking = _picking(getattr(config, "softpick", False))  # Softpick's weights in place of the softmax's
        self.forget = _forget(config, "window", D, H)
        # g: a learned key per slot of the window memory, starting at zero; None without the memory
        M = getattr(config, "window_memory", 0) if retains else 0
        self.slot_keys = nn.Parameter(torch.zeros(M, c)) if M else None
        self.delta_loop = DeltaLoop(read, c, config.delta_loop) if looped and getattr(config, "delta_loop", 0) else None
        self.loop_lora = make_adapters(
            {"q": (D, H * c), "k": (D, c), "v": (D, c), "gate": (D, read * c), "out": (read * c, D)},
            config.most_passes, getattr(config, "loop_lora", 0) if looped else 0)

    def passes_on(self):
        """The keys and values of its last WINDOW - 1 tokens, side by side;
        in a loop KV model, also those its Memory made of them. With a
        window memory, those of its last WINDOW tokens, where the next
        candidate is taken from, and those of its slots (carry.State)."""
        if self.slot_keys is not None:
            return {"window": Tail(WINDOW), "slots": State()}
        return {"window": Tail(WINDOW - 1), **({} if self.memory is None else {"memory": Tail(WINDOW - 1)}),
                **({} if self.forget is None else {"forget": Tail(WINDOW - 1)})}

    def queries(self, x, positions, rows=None, loop=0):
        """rows: the tokens' rows of the vocabulary table (B, T, D), which a
        layer that matches tokens reads too, or None."""
        B, T, _ = x.shape
        q = _plus(lora_apply(self, "q", x, loop), self.matching, rows, "queries")
        return rotate(self.q_norm(q.view(B, T, self.heads, self.head_dim)), positions, self.q_bias)

    def entries(self, x, positions, first=None, rows=None, loop=0):
        """Each token's key and value, side by side (B, T, 2c). first: the
        first layer's values at these tokens, which a layer that mixes
        mixes in. rows: as queries'."""
        k = _plus(lora_apply(self, "k", x, loop), self.matching, rows, "keys")
        return torch.cat([rotate(self.k_norm(k), positions, self.k_bias),
                          _mixed(self.mix, lora_apply(self, "v", x, loop), first)], -1)

    def output(self, o, x, loop=0, delta_prev=None, return_delta=False):
        """The gated heads o (B, T, H, c), paired when differential,
        projected back to the width (with optional DeltaLoop write control)."""
        if self.differential is not None:
            o = self.differential(o)
        gated = o * torch.sigmoid(lora_apply(self, "gate", x, loop)).view(o.shape)
        next_p = None
        if self.delta_loop is not None:
            flat, next_p = self.delta_loop(gated, delta_prev)
        else:
            flat = gated.flatten(2)
        y = _project(self, flat)
        if self.loop_lora is not None:
            y = y + self.loop_lora["out"].delta(flat, loop)
        return (y, next_p) if return_delta else y

    def forward(self, x, sequence=WHOLE, memory=None, first=None, rows=None, retained=None,
                loop=0, delta_prev=None, return_delta=False):
        """(B, T, D) -> (B, T, D). retained: the model's decisions of which
        chunks its window memory keeps (window_memory.Retention), which a
        layer with slot keys reads. first: the first layer's values at these
        tokens (entries). rows: the tokens' rows of the vocabulary table, or
        None (queries). sequence: where these tokens sit in the
        window (sequence.py). memory: in a pass after the first of a loop KV
        model, the pass before's output at these tokens (B, T, D): each query
        then reads the keys and values the Memory makes of it at its WINDOW -
        1 tokens before, and its own key and value, made of x, in place of its
        own row."""
        positions = sequence.positions(x.shape[1], x.device)
        entries = self.entries(x, positions, first, rows, loop)
        if memory is None:
            name, made, own = "window", entries, None
        else:  # Loop KV: the Memory's keys and values before, its own at the token
            name, made, own = "memory", self.memory(memory, positions, self.k_bias), entries
        c = self.head_dim
        q = self.queries(x, positions, rows, loop)
        if getattr(sequence, "steps", 0):  # a latent step (latent.py)
            return self.output(self._stepped(q, entries, sequence, positions), x, loop, delta_prev, return_delta)
        if self.slot_keys is not None:
            return self.output(self._remembered(q, entries, positions, sequence, retained), x, loop, delta_prev,
                               return_delta)
        start = sequence.start
        probe = None if self.probe is None else rotate(self.probe(x), positions)  # turned as the queries are
        if (isinstance(start, int) and (start == 0 or start >= WINDOW - 1) and x.is_cuda
                and not torch.compiler.is_compiling() and kernels(x.device, loop_kv=own is not None) is not None):
            # the kernels read token p's key at row p of their table: the pass's own entries from the text's
            # start, else the WINDOW - 1 entries before them too, the positions counted from that table's first row
            if start == 0:
                sequence.before(self, name, made)  # what the pass passes on, recorded
                table = made
            else:
                table = sequence.joined(self, name, made)
            rows = positions - start + (table.shape[1] - x.shape[1])
            chosen = positions.new_empty((x.shape[0], x.shape[1], 0))
            forget = None
            if self.forget is not None:  # c at the table's rows, which hold no tail from the text's start
                forget = _sums(sequence, self, "joined", self.forget(x))
                forget = forget[:, forget.shape[1] - table.shape[1]:]
            o = sparse_attention(q, table[..., :c], table[..., c:], self.sink, chosen, rows, c ** -0.5, WINDOW, own,
                                 probe, forget, **self.picking)
        else:
            table = sequence.joined(self, name, made)
            if self.forget is not None and not torch.compiler.is_compiling():
                forget_only(x.device)
            forget = None if self.forget is None else _sums(sequence, self, "joined", self.forget(x))
            o = window_attention(q, table[..., :c], table[..., c:], self.sink, positions, c ** -0.5,
                                 None if own is None else (own[..., :c], own[..., c:]), probe, forget, **self.picking)
        if wanted(self, *WEIGHTS):
            T = x.shape[1]
            weigh(self, q, table[..., :c], table.shape[1] - T + torch.arange(T, device=x.device), positions,
                  c ** -0.5, self.sink, WINDOW, own_k=None if own is None else own[..., :c], forget=forget,
                  probe=probe, **self.picking)
        return self.output(o, x, loop, delta_prev, return_delta)

    def _stepped(self, q, entries, sequence, positions):
        """The heads' output at a latent step (latent.py): each query reads
        every step so far of its last WINDOW tokens. On a GPU where the
        kernels run, outside torch.compile, a pass whose tokens all sit at
        one place reads them through sparse_attention's rows."""
        tables = sequence.stepped(self, "window", entries)
        steps, T, c = len(tables), q.shape[1], self.head_dim
        m = tables[0].shape[1] - T  # the tokens before the pass's first in each table
        start = sequence.start
        if isinstance(start, int) and start == 0:  # nothing before the text: no row of it
            tables, m = [table[:, m:] for table in tables], 0
        table = interleave(tables)
        if (isinstance(start, int) and (start == 0 or m >= WINDOW - 1) and q.is_cuda
                and not torch.compiler.is_compiling() and kernels(q.device) is not None):
            rows = query_rows(positions - start + m, steps)
            chosen = positions.new_empty((q.shape[0], T, 0))
            return sparse_attention(q, table[..., :c], table[..., c:], self.sink, chosen, rows, c ** -0.5,
                                    steps * WINDOW, **self.picking)
        return stepped_window_attention(q, table[..., :c], table[..., c:], self.sink, positions, c ** -0.5, steps, m,
                                        **self.picking)

    def _remembered(self, q, entries, positions, sequence, retained):
        """The heads (B, T, H, c) of a layer with a window memory
        (window_memory.memory_attention), and what it leaves its slots."""
        from .window_memory import CHUNK, left, memory_attention
        B, T = entries.shape[:2]
        c, width = self.head_dim, self.slot_keys.shape[0] * CHUNK * 2 * self.head_dim
        counts = getattr(sequence, "counts", None)  # a cache's reading: row b's first counts[b] tokens are its own
        count = (entries.new_full((B, 1, 1), T, dtype=torch.float32) if counts is None
                 else counts.to(entries.device, torch.float32).view(B, 1, 1))
        slots = sequence.before(self, "slots", torch.cat([entries.new_zeros(B, 1, width, dtype=torch.float32), count],
                                                         -1)).view(B, -1, 2 * c).to(entries.dtype)
        table = sequence.joined(self, "window", entries)
        positions = positions.expand(B, T)
        start = positions[:, 0]
        o = memory_attention(q, table, slots, positions, start, retained, self.slot_keys, self.sink, c ** -0.5)
        if sequence is not WHOLE:  # what the pass leaves its slots, for the next one
            kept = left(table, slots, start, retained).flatten(1).float()[:, None]
            sequence.before(self, "slots", torch.cat([kept, count], -1))
        return o


class ExactAttention(nn.Module):
    """An exact layer's attention (see the module's docstring)."""

    def __init__(self, config, chooses=True, mixes=False, number=1, looped=False):
        """chooses: whether sparse layers follow it and read its choice of
        tokens. mixes: whether its values mix in the first layer's
        (ModelConfig.value_residual). number: its layer's."""
        super().__init__()
        D, H, c = config.d_model, config.attention_heads, config.attention_head_dim
        self.heads, self.head_dim = H, c
        read, self.differential = _paired(config, number)
        m = config.multiplier("attention")
        self.chooses = chooses
        self.q = linear(D, H * c, m)
        self.q_norm = nn.RMSNorm(c, eps=EPS)
        self.k = linear(D, c, m)
        self.k_norm = nn.RMSNorm(c, eps=EPS)
        self.v = linear(D, c, m)
        self.out = linear(read * c, D, m)
        _out_scale(self, config, read * c)
        self.memory = _memory(config)
        self.mix = _mix() if mixes else None
        self.matching = _matching(config, D, H, c)
        self.probe = _probe(config, "exact", D, H, c)
        self.picking = _picking(getattr(config, "softpick", False))
        self.forget = _forget(config, "exact", D, H)
        self.delta_loop = DeltaLoop(read, c, config.delta_loop) if looped and getattr(config, "delta_loop", 0) else None
        self.loop_lora = make_adapters(
            {"q": (D, H * c), "k": (D, c), "v": (D, c), "out": (read * c, D)},
            config.most_passes, getattr(config, "loop_lora", 0) if looped else 0)

    def passes_on(self):
        """The key and value of every token, side by side; in a loop KV
        model, also those its Memory made; with the forget gate, its log f."""
        return {"entries": Entries(), **({} if self.memory is None else {"memory": Entries()}),
                **({} if self.forget is None else {"forget": Entries()})}

    def forward(self, x, source, sequence=WHOLE, memory=None, first=None, rows=None,
                loop=0, delta_prev=None, return_delta=False):
        """x (B, T, D), the queries' input, and source (B, T, D), the keys'
        and values' (first: the first layer's values at these tokens, which
        it mixes in when it mixes) -> (output (B, T, D), (keys, values, chosen)): every
        token's key and value so far (B, N, c), token p's at row p, and each
        query's chosen rows (B, T, K), what the sparse layers after it
        read. memory: in a pass after the first of a loop KV model, the pass
        before's output at these tokens (B, T, D). Each query then reads the
        keys and values the Memory makes of it at the tokens before its own,
        and its own key and value, made of source, in place of its own row,
        and hands the sparse layers after it that key and value too
        (keys, values, chosen, own). rows: the tokens' rows of the
        vocabulary table, which its queries and keys read too when the model
        matches tokens, or None."""
        B, T, _ = x.shape
        H, c = self.heads, self.head_dim
        positions = sequence.positions(T, x.device)
        q = self.q_norm(_plus(lora_apply(self, "q", x, loop), self.matching, rows, "queries").view(B, T, H, c))
        k = _plus(lora_apply(self, "k", source, loop), self.matching, rows, "keys")
        new = torch.cat([self.k_norm(k), _mixed(self.mix, lora_apply(self, "v", source, loop), first)], -1)
        probe = None if self.probe is None else self.probe(x)
        gates = None if self.forget is None else self.forget(x)
        if memory is not None:
            o, handoff = sequence.outside(self._attend, q, self.memory(memory), positions, new)
        elif probe is None and gates is None:
            o, handoff = sequence.outside(self._attend, q, new, positions)
        else:
            o, handoff = sequence.outside(self._attend, q, new, positions, None, probe, gates)
        if self.differential is not None:
            o = self.differential(o)
        next_p = None
        if self.delta_loop is not None:
            flat, next_p = self.delta_loop(o, delta_prev)
        else:
            flat = o.flatten(2)
        y = _project(self, flat)
        if self.loop_lora is not None:
            y = y + self.loop_lora["out"].delta(flat, loop)
        return (y, handoff, next_p) if return_delta else (y, handoff)

    def _attend(self, sequence, q, new, positions, own=None, probe=None, gates=None):
        """(the attention's output, what the sparse layers read): the work
        whose shapes follow the number of tokens read so far. own: in a pass
        after the first of a loop KV model, these tokens' own keys and
        values, new then being the Memory's. probe: the queries' Parallax
        probes, or None. gates: these tokens' log f (B, T, H), or None."""
        c = self.head_dim
        steps = getattr(sequence, "steps", 0)
        if steps:  # a latent step (latent.py): every step so far, each query at its step's row
            table = interleave(sequence.stepped(self, "entries", new))
            keys, values = table[..., :c], table[..., c:]
            o, chosen = exact_attention(q, keys, values, query_rows(positions, steps), c ** -0.5,
                                        steps * TOP_K if self.chooses else 0, steps * WINDOW, **self.picking)
            return o, (keys, values, chosen)
        table = sequence.everything(self, "entries" if own is None else "memory", new)
        keys, values = table[..., :c], table[..., c:]
        top_k = TOP_K if self.chooses else 0
        forget = None if gates is None else _sums(sequence, self, "everything", gates)
        if probe is None and forget is None:
            o, chosen = exact_attention(q, keys, values, positions, c ** -0.5, top_k, WINDOW, own,
                                        **self.picking)
        else:
            o, chosen = exact_attention(q, keys, values, positions, c ** -0.5, top_k, WINDOW, probe=probe,
                                        forget=forget, **self.picking)
        if wanted(self, *WEIGHTS):
            weigh(self, q, keys, positions, positions, c ** -0.5, own_k=None if own is None else own[..., :c],
                  forget=forget, probe=probe, **self.picking)
        return o, (keys, values, chosen) + (() if own is None else (own,))


class SparseAttention(nn.Module):
    """A sparse layer's attention (see the module's docstring)."""

    def __init__(self, config, number=1, looped=False):
        super().__init__()
        D, H, c = config.d_model, config.attention_heads, config.attention_head_dim
        self.heads, self.head_dim = H, c
        read, self.differential = _paired(config, number)
        m = config.multiplier("attention")
        self.q = linear(D, H * c, m)
        self.q_norm = nn.RMSNorm(c, eps=EPS)
        self.gate = linear(D, read * c, m)
        self.sink = nn.Parameter(torch.zeros(H))  # one sink logit per head, starting at 0
        self.out = linear(read * c, D, m)
        _out_scale(self, config, read * c)
        self.matching = _matching(config, D, H, c, keys=False)  # its keys are the exact layer's
        self.probe = _probe(config, "sparse", D, H, c)
        self.picking = _picking(getattr(config, "softpick", False))
        self.forget = _forget(config, "sparse", D, H)
        self.delta_loop = DeltaLoop(read, c, config.delta_loop) if looped and getattr(config, "delta_loop", 0) else None
        self.loop_lora = make_adapters(
            {"q": (D, H * c), "gate": (D, read * c), "out": (read * c, D)},
            config.most_passes, getattr(config, "loop_lora", 0) if looped else 0)

    def passes_on(self):
        """Nothing, or with the forget gate its log f at every token."""
        return {} if self.forget is None else {"forget": Entries()}

    def forward(self, x, handoff, sequence=WHOLE, rows=None, loop=0, delta_prev=None, return_delta=False):
        """x (B, T, D), handoff: what the exact layer before it gave
        (ExactAttention.forward) -> (B, T, D). rows: the tokens' rows of the
        vocabulary table, which its queries read too when the model matches
        tokens, or None."""
        B, T, _ = x.shape
        H, c = self.heads, self.head_dim
        positions = sequence.positions(T, x.device)
        q = self.q_norm(_plus(lora_apply(self, "q", x, loop), self.matching, rows, "queries").view(B, T, H, c))
        probe = None if self.probe is None else self.probe(x)
        gates = None if self.forget is None else self.forget(x)
        if probe is None and gates is None:
            o, _ = sequence.outside(self._attend, q, handoff, positions)
        else:
            o, _ = sequence.outside(self._attend, q, handoff, positions, probe, gates)
        if self.differential is not None:
            o = self.differential(o)
        gated = o * torch.sigmoid(lora_apply(self, "gate", x, loop)).view(o.shape)
        next_p = None
        if self.delta_loop is not None:
            flat, next_p = self.delta_loop(gated, delta_prev)
        else:
            flat = gated.flatten(2)
        y = _project(self, flat)
        if self.loop_lora is not None:
            y = y + self.loop_lora["out"].delta(flat, loop)
        return (y, next_p) if return_delta else y

    def _attend(self, sequence, q, handoff, positions, probe=None, gates=None):
        """(the attention's output, nothing): the work whose shapes follow
        the number of tokens read so far. The handoff of a pass after the
        first of a loop KV model also holds the exact layer's own key and
        value at each query's token, read in place of its row. probe: the
        queries' Parallax probes, or None. gates: these tokens' log f (B, T,
        H), or None: c is read at each chosen row's own position."""
        keys, values, chosen, *own = handoff
        steps = getattr(sequence, "steps", 0)
        if steps:  # a latent step (latent.py): the exact layer's rows of every step so far
            return sparse_attention(q, keys, values, self.sink, chosen, query_rows(positions, steps),
                                    self.head_dim ** -0.5, steps * WINDOW, **self.picking), None
        scale = self.head_dim ** -0.5
        forget = None if gates is None else _sums(sequence, self, "everything", gates)
        if probe is not None or forget is not None:
            o = sparse_attention(q, keys, values, self.sink, chosen, positions, scale, WINDOW, probe=probe,
                                 forget=forget, **self.picking)
        else:
            o = sparse_attention(q, keys, values, self.sink, chosen, positions, scale, WINDOW, *own, **self.picking)
        if wanted(self, *WEIGHTS):
            weigh(self, q, keys, positions, positions, scale, self.sink, WINDOW, chosen,
                  own[0][..., :self.head_dim] if own else None, forget, probe, **self.picking)
        return o, None
