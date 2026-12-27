"""Log-linear Gated DeltaNet (Log-Linear Attention, Guo et al., arXiv
2506.04761) and its bilateral form (Bilateral Log-Linear Attention, arXiv
2611.18974): a Gated DeltaNet (delta.py) in the layers the order names
(ModelConfig.loglinear_layers) whose one matrix per head is cut into a
matrix per level, so that a token reads what is near it finely and what is
far coarsely, for a state that grows with the logarithm of the text.

Forward (loglinear_mode "forward"). Token t reads token s <= t at level

    level(t, s) = bit_length(t XOR s)          (0 for s = t)

of their positions in the text: the tokens of level l are the 2^(l-1)
before t's own block of 2^(l-1), a Fenwick tree's buckets (the paper's
lssb rule, the "weak" levels of its code). Each level keeps a matrix S_l
that every token rewrites as the Gated DeltaNet rewrites its S, and the
output weighs them,

    o_t = sum_l lambda_t^(l) S_l^T q_t,   lambda_t = softplus(W_lambda x_t + b_lambda)

so that with every lambda at 1 the levels add up to the Gated DeltaNet's
one S. As the text goes on, levels merge: once token t is read, a level
below bit_length(t' XOR t) is read by any later t' at that level, so the
matrices of a pass hold the states of the token before it, and a token
reads them as max(l, bit_length(t XOR before)).

Bilateral (loglinear_mode "bilateral") adds a second hierarchy anchored at
the text's start, read with the same q, k and v: token s goes once and for
all to level floor(log2(s + 1)), the levels 1, 2, 4, 8, ... tokens long
from the start, each a plain sum with no decay and no delta rule (the
paper's branch is linear attention),

    R_l = sum_{s in level l, s <= t} eta_s k_s v_s^T,   o^r_t = sum_l mu_t^(l) R_l^T q_t,
    eta = 2 sigmoid(w_eta x + b_eta),  mu_t = softplus(W_mu x_t + b_mu).

Each branch's output is normed by its RMS over a head's channels, without
a gain, and the two are mixed per head by a softmax of two scores made
from the token, (rho^f, rho^r) = softmax(W_rho x + b_rho), before the
Gated DeltaNet's norm and gate.

The paper's choices this code makes where it leaves them open:
- LEVELS = 16 levels in each hierarchy, whatever the window: 2^15 =
  32,768 tokens, the longest training window. Tokens further apart than
  that share the last level (forward), and the tokens from 2^15 - 1 on
  share the origin's last level (bilateral). A pass computes only the
  levels its positions reach, ceil(log2 T) + 1 for a window of T tokens
  from the start, as the paper's L.
- Every lambda starts at 1 (W_lambda at zero, b_lambda at log(e - 1)), so
  the forward form starts as the Gated DeltaNet it extends; mu the same,
  eta at 1 (the paper's), the mix at 1/2 each (the paper's).
- The bilateral's origin branch is put on a Gated DeltaNet, which the
  paper leaves to future work: its forward branch is the log-linear Gated
  DeltaNet above, its origin branch the paper's linear attention on the
  Gated DeltaNet's q, k (of unit length) and v.
- The RMS of each branch is taken with EPS (layers.py).

How it runs: by the Gated DeltaNet's chunks of CHUNK tokens, in PyTorch.
Within a chunk, each token's read of each token before it is the Gated
DeltaNet's (its WY form) times lambda of their level. The chunks before
are read through the level matrices as the chunk before left them, each
token weighing them by its own lambdas; the matrices then move through
the chunk (one c x c product per level), the chunk's tokens are written
into the level they have from its last token, and the levels merge.
About ceil(log2 T) + 1 times the Gated DeltaNet's products with its state,
for as many times its memory of states.

What it passes on is the Gated DeltaNet's State, holding every level's
matrices (each hierarchy's LEVELS x H matrices c x c), levelled from the
pass's last token: segments of a window and generation through the cache
give what the whole text gives, rows of different lengths too."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .delta import CHUNK, GatedDeltaNet
from .layers import EPS

LEVELS = 16  # levels of each hierarchy: tokens up to 2^15 = 32,768 apart get their own
FORWARD, BILATERAL = "forward", "bilateral"
ONE = math.log(math.e - 1)  # softplus(ONE) = 1


class LogLinearDeltaNet(GatedDeltaNet):
    """A Gated DeltaNet whose state is a hierarchy of levels (the module's
    docstring); bilateral adds the hierarchy anchored at the text's start."""

    def __init__(self, config, looped=False):
        super().__init__(config, looped=looped)
        D, H = config.d_model, config.attention_heads
        self.bilateral = config.loglinear_mode == BILATERAL
        self.level = nn.Linear(D, H * LEVELS)  # lambda: each level's weight, per head
        _start(self.level, ONE)
        if self.bilateral:
            self.origin_level = nn.Linear(D, H * LEVELS)  # mu: each origin level's weight, per head
            self.write = nn.Linear(D, H)  # eta = 2 sigmoid: how much of a token the origin branch writes
            self.route = nn.Linear(D, 2 * H)  # each head's mix of the two branches
            _start(self.origin_level, ONE)
            _start(self.write, 0.0)
            _start(self.route, 0.0)

    def state_size(self):
        """Every level's matrices: LEVELS x H matrices c x c per hierarchy."""
        return (2 if self.bilateral else 1) * LEVELS * super().state_size()

    def mix(self, x, q, k, v, b, g, state, sequence, counts):
        B, T, _ = x.shape
        H, c = self.heads, self.head_dim
        positions = sequence.positions(T, x.device).expand(B, T)
        count = torch.full((B,), T, device=x.device) if counts is None else counts.to(x.device)
        last = positions[:, 0] + count - 1  # the position of each row's last own token
        start = sequence.start
        # the levels the pass reaches: those of its last position, or all of them when the rows sit at places the
        # host does not read (the generation cache)
        L = min(LEVELS, (start + T - 1).bit_length() + 1) if isinstance(start, int) else LEVELS

        def weights(linear):  # softplus of a projection -> (B, H, T, L)
            return F.softplus(linear(x).float()).view(B, T, H, LEVELS)[..., :L].transpose(1, 2)

        states = state.view(B, -1, H, LEVELS, c, c)[:, :, :, :L]
        if not self.bilateral:
            o, S = loglinear_chunks(q, k, v, b, g, weights(self.level), states[:, 0], positions, last)
            return o, _levels_out(S, L)
        own = (torch.arange(T, device=x.device) < count[:, None]).float()  # padding writes nothing
        eta = 2 * torch.sigmoid(self.write(x).float()).transpose(1, 2) * own[:, None]
        o, S, o_r, R = loglinear_chunks(q, k, v, b, g, weights(self.level), states[:, 0], positions, last,
                                        weights(self.origin_level), eta, states[:, 1])
        rho = torch.softmax(self.route(x).float().view(B, T, H, 2), -1).transpose(1, 2)  # (B, H, T, 2)
        o = rho[..., :1] * _rms(o) + rho[..., 1:] * _rms(o_r)
        return o, torch.cat([_levels_out(S, L), _levels_out(R, L)], 1)


def _start(linear, bias):
    """A projection that starts as its bias alone: weight zero, every bias at bias."""
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.fill_(bias)


def _rms(o):
    """o (..., c) over its RMS on the last dimension, without a gain."""
    return o * torch.rsqrt(o.square().mean(-1, keepdim=True) + EPS)


def _levels_out(S, L):
    """S (B, H, L, c, c), the levels a pass reached, as all LEVELS of them, flat (B, H * LEVELS * c * c)."""
    return F.pad(S, (0, 0, 0, 0, 0, LEVELS - L)).flatten(1)


def level(x, L):
    """min(bit_length(x), L - 1) for positions' XOR x >= 0 (long), 0 below
    0: the forward level of two tokens x = t XOR s apart (0 for s = t)."""
    powers = 2 ** torch.arange(L - 1, device=x.device)
    return (x[..., None] >= powers).sum(-1)


def origin_level(p, L):
    """min(floor(log2(p + 1)), L - 1): the origin level of the token at position p."""
    powers = 2 ** torch.arange(1, L, device=p.device)
    return (p[..., None] + 1 >= powers).sum(-1)


def loglinear_chunks(q, k, v, b, g, lam, S, positions, last, mu=None, eta=None, R=None):
    """The log-linear gated delta rule by chunks, FP32. q, k, v (B, H, T,
    c), b and g (B, H, T) as delta.delta_chunks takes them; lam (B, H, T,
    L) each token's weight of each level; S (B, H, L, c, c) the levels'
    states as the token before the pass leaves them; positions (B, T) the
    tokens' places in the text (long); last (B,) the place of each row's
    last own token, the tokens after it changing nothing. With mu (B, H,
    T, L), eta (B, H, T) and R (B, H, L, c, c), the bilateral's origin
    branch too. -> (outputs (B, H, T, c), the states after the last own
    token), and the origin branch's two after them."""
    T, C, L = q.shape[2], CHUNK, S.shape[2]
    bilateral = mu is not None
    pad = -T % C
    if pad:  # tokens that change nothing, at the places after the pass
        q, k, v = (F.pad(y, (0, 0, 0, pad)) for y in (q, k, v))
        b, g = F.pad(b, (0, pad)), F.pad(g, (0, pad))
        lam = F.pad(lam, (0, 0, 0, pad))
        positions = torch.cat([positions, positions[:, -1:] + torch.arange(1, pad + 1, device=q.device)], 1)
        if bilateral:
            mu, eta = F.pad(mu, (0, 0, 0, pad)), F.pad(eta, (0, pad))
    B, H, n = q.shape[0], q.shape[1], q.shape[2] // C
    q, k, v = (y.reshape(B, H, n, C, -1) for y in (q, k, v))
    b, g = b.reshape(B, H, n, C), g.reshape(B, H, n, C).cumsum(-1)
    lam, P = lam.reshape(B, H, n, C, L), positions.reshape(B, n, C)
    # the Gated DeltaNet's chunk (delta.delta_chunks): token j's value as token i reads it, A[i, j]
    below = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(~below, float("-inf")).exp()
    kb = k * b[..., None]
    strictly = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(-1)
    lower = (kb @ k.transpose(-1, -2) * decay).masked_fill(~strictly, 0)
    eye = torch.eye(C, device=q.device).expand_as(lower)
    gather = torch.linalg.solve_triangular(eye + lower, eye, upper=False, unitriangular=True)
    w = gather @ (kb * g.exp()[..., None])
    inner = (q @ k.transpose(-1, -2) * decay).masked_fill(~below, 0)
    within = lam.gather(-1, level(P[..., :, None] ^ P[..., None, :], L)[:, None].expand(B, H, n, C, C))
    outputs = (inner @ gather * b[..., None, :] * within) @ v  # each read times lambda of its level
    # the chunks before: q's read of the state before the chunk, the state's move through it, the key each token's
    # value is written under at its end
    reads = q * g.exp()[..., None] - inner @ w
    end = g[..., -1]
    ends = k * (end[..., None] - g).exp()[..., None]
    moves = end.exp()[..., None, None] * torch.eye(q.shape[-1], device=q.device) - ends.transpose(-1, -2) @ w
    keys = ends.transpose(-1, -2) @ gather
    # where the levels are counted from: the token before each chunk, then the last own token
    refs = torch.cat([torch.minimum(P[..., 0] - 1, last[:, None]), last[:, None]], 1)  # (B, n + 1)
    steps = torch.arange(L, device=q.device)
    merged = torch.maximum(steps, level(P ^ refs[:, :n, None], L)[..., None])  # (B, n, C, L): level l as read at i
    weighed = lam.gather(-1, merged[:, None].expand(B, H, n, C, L))
    written = F.one_hot(level(P ^ refs[:, 1:, None], L), L).float()  # (B, n, C, L): each token's level at the end
    merge = F.one_hot(torch.maximum(steps, level(refs[:, 1:] ^ refs[:, :-1], L)[..., None]), L).float()
    values = v * b[..., None]
    if bilateral:
        mu = mu.reshape(B, H, n, C, L)
        own = origin_level(P, L)  # (B, n, C)
        scores = (q @ k.transpose(-1, -2)).masked_fill(~below, 0) * mu.gather(
            -1, own[:, None, :, None, :].expand(B, H, n, C, C))
        written_r = F.one_hot(own, L).float()
        kept = v * eta.reshape(B, H, n, C)[..., None]
        outputs_r = scores @ kept
    else:
        mu = written_r = kept = outputs_r = None
    outputs, S, outputs_r, R = _across_levels(reads, weighed, moves, keys, written, merge, values, outputs, S,
                                              q, mu, written_r, k, kept, outputs_r, R)
    outputs = outputs.reshape(B, H, n * C, -1)[:, :, :T]
    if not bilateral:
        return outputs, S
    return outputs, S, outputs_r.reshape(B, H, n * C, -1)[:, :, :T], R


@torch.compiler.disable
def _across_levels(reads, weighed, moves, keys, written, merge, values, outputs, S, q, mu, written_r, k, kept,
                   outputs_r, R):
    """The chunks one after the other (delta._across_chunks's reason), each
    reading the level states as the ones before it left them."""
    found, found_r = [], []
    for i in range(reads.shape[2]):
        found.append(outputs[:, :, i] + torch.einsum("bhcl,bhck,bhlkv->bhcv", weighed[:, :, i], reads[:, :, i], S))
        moved = torch.einsum("bhkj,bhljv->bhlkv", moves[:, :, i], S)
        S = (torch.einsum("blm,bhlkv->bhmkv", merge[:, i], moved)
             + torch.einsum("bhkj,bjl,bhjv->bhlkv", keys[:, :, i], written[:, i], values[:, :, i]))
        if R is not None:
            found_r.append(outputs_r[:, :, i] + torch.einsum("bhcl,bhck,bhlkv->bhcv", mu[:, :, i], q[:, :, i], R))
            R = R + torch.einsum("bhjk,bjl,bhjv->bhlkv", k[:, :, i], written_r[:, i], kept[:, :, i])
    return torch.stack(found, 2), S, (torch.stack(found_r, 2) if R is not None else None), R


def loglinear_steps(q, k, v, b, g, lam, S, positions, mu=None, eta=None, R=None):
    """The log-linear gated delta rule one token at a time, as the module's
    docstring states it, every token its row's own: what loglinear_chunks
    must give."""
    L = S.shape[2]
    steps = torch.arange(L)
    before = positions[:, 0] - 1
    found, found_r = [], []
    for t in range(q.shape[2]):
        p = positions[:, t]
        merge = F.one_hot(torch.maximum(steps, level(p ^ before, L)[:, None]), L).float()  # (B, L, L)
        S = torch.einsum("blm,bhlkv->bhmkv", merge, S) * g[:, :, t].exp()[..., None, None, None]
        kt = k[:, :, t]
        stored = torch.einsum("bhk,bhlkv->bhlv", kt, S)  # S_l^T k at every level
        S = S - b[:, :, t, None, None, None] * kt[:, :, None, :, None] * stored[..., None, :]
        first = F.one_hot(torch.zeros_like(p), L).float()  # the token itself: level 0
        S = S + torch.einsum("bl,bh,bhk,bhv->bhlkv", first, b[:, :, t], kt, v[:, :, t])
        found.append(torch.einsum("bhl,bhk,bhlkv->bhv", lam[:, :, t], q[:, :, t], S))
        if R is not None:
            R = R + torch.einsum("bl,bh,bhk,bhv->bhlkv", F.one_hot(origin_level(p, L), L).float(), eta[:, :, t], kt,
                                 v[:, :, t])
            found_r.append(torch.einsum("bhl,bhk,bhlkv->bhv", mu[:, :, t], q[:, :, t], R))
        before = p
    if R is None:
        return torch.stack(found, 2), S
    return torch.stack(found, 2), S, torch.stack(found_r, 2), R
