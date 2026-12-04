"""The feed-forward sublayer: 2 shared SiTU-GLU
experts at full width, plus routed experts working in a narrower latent
space,

    z = W_down x;  u = sum over chosen experts i of p_i E_i(z)
    y = sum of the shared experts(x) + W_up RMSNorm(u)

chosen by a fixed hash of the token id in the first 3 layers, and by a
router balanced with Quantile Balancing after. In the layers In-Place TTT
names (ttt.py), the shared experts' down projections, side by side, change
while the text is read.

Quantile Balancing's quantile is read from a histogram of each expert's
s_j - alpha, which processes can add up: 4096 bins within 0.5 of the
expert's previous quantile (-b_j), with values outside counted in the edge
bins. A bin is about 0.00024 wide, and one step moves a bias by at most 0.5.

Every step's dispatch is in a fixed order: each token's k copies are sorted
by expert with a stable sort and put back by the inverse permutation, so
gradients are sums in a fixed order, and every expert runs, even on no
token, so every process has a gradient for every weight. On a CUDA device
with BF16 tokens the experts run as grouped matrix multiplications, one
call for each of the three weights; elsewhere each expert runs on its own
tokens.

A forward pass can record the experts its routers chose for each position
of one sequence (Routes), and a later pass can replay them instead of
choosing again: a learner then scores the tokens through the experts that
wrote them (R3). Replayed weights still come from
the current router scores. Hash-routed layers need no record. A model that
loops routes each pass on its own, so the choices are kept by (Experts
module, pass).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .drawing import drawn_as
from .layers import EPS, FeedForward, expert_forward, grouped_experts, situ_glu
from .sequence import WHOLE
from .ttt import InPlaceTTT

SHARED_EXPERTS = 2
HASH_MULTIPLIER = 2654435761  # h(t) = (t * 2654435761 mod 2^32) mod n
BINS, WINDOW = 4096, 0.5      # balancing histograms: 4096 bins within 0.5 of each expert's previous quantile


class Routes:
    """The experts each routed layer chose for each position of one
    sequence (batch of 1), in position order, by (Experts module, pass): a forward pass given
    record=routes adds the positions it has not recorded yet, one given
    replay=routes routes its positions as recorded. A recording pass must
    start at the sequence's first token. A cache (cache.py) records its
    rows' routes as they are written, each in its own Routes (append), and
    cuts the positions it undoes (keep)."""

    def __init__(self):
        self.chosen = {}  # Experts module -> (positions, k) expert indices

    def record(self, experts, chosen):
        known = self.chosen.get(experts)
        if known is None:
            self.chosen[experts] = chosen.detach().clone()
        elif len(chosen) > len(known):
            self.chosen[experts] = torch.cat([known, chosen[len(known):].detach()])

    def append(self, experts, chosen):
        """Adds the choices of the positions that follow those recorded."""
        known = self.chosen.get(experts)
        self.chosen[experts] = chosen.detach().clone() if known is None else torch.cat([known, chosen.detach()])

    def keep(self, positions):
        """Forgets every choice after the first `positions` positions."""
        self.chosen = {experts: known[:positions] for experts, known in self.chosen.items()}

    def copy(self):
        routes = Routes()
        routes.chosen = dict(self.chosen)  # tensors are replaced, never changed in place
        return routes

    def replay(self, experts, positions):
        """The recorded choices of the first `positions` positions;
        ValueError when fewer were recorded."""
        known = self.chosen.get(experts)
        if known is None or len(known) < positions:
            raise ValueError(f"{positions} positions to replay, {0 if known is None else len(known)} recorded")
        return known[:positions]


class Experts(nn.Module):
    """ttt: the shared experts' down projections change while a text is
    read (ttt.py)."""

    def __init__(self, config, hashed, ttt=False):
        super().__init__()
        D, L, E, n = config.d_model, config.latent_width, config.expert_width, config.n_experts
        self.n, self.k, self.hashed = n, config.top_k, hashed
        with drawn_as("shared"):
            self.shared = nn.ModuleList(FeedForward(D, config.shared_width) for _ in range(SHARED_EXPERTS))
        with drawn_as("ttt"):
            self.ttt = InPlaceTTT(D) if ttt else None
        with drawn_as("latent"):
            self.down = nn.Linear(D, L, bias=False)
            self.up = nn.Linear(L, D, bias=False)
        self.latent_norm = nn.RMSNorm(L, eps=EPS)
        # routed experts, stacked: expert j is w_gate[j], w_up[j], w_down[j]
        with drawn_as("routed"):
            self.w_gate = nn.Parameter(torch.empty(n, E, L).uniform_(-L ** -0.5, L ** -0.5))
            self.w_up = nn.Parameter(torch.empty(n, E, L).uniform_(-L ** -0.5, L ** -0.5))
            self.w_down = nn.Parameter(torch.empty(n, L, E).uniform_(-E ** -0.5, E ** -0.5))
        if not hashed:
            with drawn_as("router"):
                self.router = nn.Linear(D, n, bias=False)
            self.register_buffer("bias", torch.zeros(n))  # Quantile Balancing's b; saved, frozen for inference
            self.histogram = None  # this step's counts so far; not a buffer, which DDP would overwrite

    def route(self, x, ids, collect=True, record=None, replay=None, loop=0):
        """(chosen experts (m, k), their weights (m, k)) for m tokens; in
        training with collect, the scores also go into the histogram. With
        replay (Routes), the chosen experts are the recorded ones and nothing
        is collected; with record, the choices are added to it. loop: the
        pass of a looping model, under which they are kept."""
        if self.hashed:
            h = (ids * HASH_MULTIPLIER) % 2**32 % self.n
            spread = torch.arange(self.k, device=ids.device) * self.n // self.k
            return (h[:, None] + spread) % self.n, torch.full((len(ids), self.k), 1 / self.k, device=ids.device)
        with torch.autocast(x.device.type, enabled=False):
            s = torch.sigmoid(self.router(x.float()))  # routing scores in FP32
            if replay is not None:
                chosen = replay.replay((self, loop), len(x)).to(x.device)
                weights = s.gather(1, chosen)
                return chosen, weights / weights.sum(-1, keepdim=True)
            top = torch.topk(s + self.bias, self.k + 1)
            chosen = top.indices[:, :self.k]
            weights = s.gather(1, chosen)
            if self.training and collect:
                self._count(s.detach(), top.values[:, self.k].detach())
            if record is not None and collect:
                record.record((self, loop), chosen)
            return chosen, weights / weights.sum(-1, keepdim=True)

    def _count(self, s, cutoff):
        """Add this batch's s_j - alpha_i to each expert's histogram, whose
        bins are centred on the previous quantile -b_j; alpha_i is token i's
        (k+1)-th largest biased score."""
        offset = s - cutoff[:, None] + self.bias  # s_j - alpha_i minus the previous quantile -b_j
        bins = ((offset + WINDOW) * (BINS / (2 * WINDOW))).floor().long().clamp(0, BINS - 1)
        flat = (bins + torch.arange(self.n, device=s.device) * BINS).reshape(-1)
        if self.histogram is None:
            self.histogram = torch.zeros(self.n, BINS, dtype=torch.long, device=s.device)
        # added up in place into the step's histogram (a CUDA graph's replay adds into the one it was recorded
        # with: model.py), with no size for the host to read (as torch.bincount's)
        self.histogram.view(-1).index_add_(0, flat, torch.ones_like(flat))

    @torch.no_grad()
    def balance(self, reduce):
        """After a step: each expert's bias becomes -quantile_{1-k/n} of its
        s_j - alpha over the step's tokens on every process, then the biases
        are shifted to mean 0. They route the next step."""
        if self.hashed or self.histogram is None:
            return
        counts = reduce(self.histogram, "sum").double()
        self.histogram = None
        below = counts.cumsum(-1)
        target = (1 - self.k / self.n) * below[:, -1:]
        index = (below < target).sum(-1, keepdim=True).clamp(max=BINS - 1)
        before = torch.where(index > 0, below.gather(1, (index - 1).clamp(min=0)), 0.0)
        inside = (target - before) / counts.gather(1, index).clamp(min=1)
        quantile = -self.bias + (-WINDOW + (index + inside.clamp(0, 1)) * (2 * WINDOW / BINS)).squeeze(1)
        bias = -quantile
        self.bias.copy_(bias - bias.mean())

    def forward(self, x, ids, collect=True, record=None, replay=None, loop=0, embedding=None, sequence=WHOLE):
        """x (B, T, D) -> (B, T, D). embedding: the tokens' embeddings, and
        sequence: where these tokens sit (sequence.py), which In-Place TTT
        reads."""
        B, T, D = x.shape
        if B != 1 and (isinstance(record, Routes) or replay is not None):  # a cache's recorder takes rows
            raise ValueError("routes are recorded and replayed for one sequence at a time")
        flat = x.reshape(-1, D)
        if self.ttt is None:
            first, *others = self.shared
            y = first(flat)
            for expert in others:
                y = y + expert(flat)
        else:  # the two down projections as one matrix, which In-Place TTT changes
            z = torch.cat([situ_glu(expert.gate(flat), expert.up(flat)) for expert in self.shared], -1)
            y = F.linear(z, torch.cat([expert.down.weight for expert in self.shared], 1))
            change, _ = sequence.outside(self._changed, z.view(B, T, -1), embedding, ids)
            y = y + change.reshape(-1, D).to(y.dtype)
        u = self._routed(flat, self.down(flat), ids.reshape(-1), collect, record, replay, loop)
        return (y + self.up(self.latent_norm(u))).view(B, T, D)

    def _changed(self, sequence, z, embedding, ids):
        """(In-Place TTT's change, nothing): its chunks follow the tokens
        read so far (sequence.Place.outside)."""
        return self.ttt(z, embedding, ids, sequence), None

    @torch.compiler.disable
    def _routed(self, x, z, ids, collect, record, replay, loop):
        """u for the m tokens x and their latents z: the choice, the dispatch
        and the experts, whose sizes depend on the tokens, stay out of a
        compiled pass."""
        chosen, weights = self.route(x, ids, collect, record, replay, loop)
        m, k = chosen.shape
        order = chosen.reshape(-1).argsort(stable=True)  # the m * k copies, grouped by expert
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(len(order), device=order.device)
        copies = _Rows.apply(z, order // k, inverse, k)  # copy i of token i // k, in the experts' order
        # where each expert's copies end: no count whose size the host must read (as torch.bincount's)
        ends = torch.searchsorted(chosen.reshape(-1)[order], torch.arange(self.n, device=order.device), right=True)
        if copies.is_cuda and copies.dtype == torch.bfloat16:  # grouped matrix multiplications: no wait for the sizes
            out = grouped_experts(copies, ends.to(torch.int32), self.w_gate, self.w_up, self.w_down)
        else:
            out = torch.cat([expert_forward(part, self.w_gate[j], self.w_up[j], self.w_down[j])
                             for j, part in enumerate(copies.split(ends.diff(prepend=ends[:1] * 0).tolist()))])
        return (_Rows.apply(out, inverse, order, 1).view(m, k, -1) * weights[..., None].to(out.dtype)).sum(1)


class _Rows(torch.autograd.Function):
    """x[index], whose gradient is the incoming one's rows `back`, every
    `copies` rows of it summed: index puts each row of x in `copies` places
    and back is the permutation that takes those places back in order. A
    gather both ways, where indexing's backward pass would add its rows in
    place, by a sort of the indices on a GPU."""

    @staticmethod
    def forward(ctx, x, index, back, copies):
        ctx.save_for_backward(back)
        ctx.copies = copies
        return x[index]

    @staticmethod
    def backward(ctx, grad):
        back, = ctx.saved_tensors
        rows = grad[back]
        if ctx.copies > 1:
            rows = rows.view(-1, ctx.copies, grad.shape[-1]).sum(1)
        return rows, None, None, None
