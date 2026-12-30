"""The feed-forward sublayer: 2 shared SiTU-GLU
experts at full width, plus routed experts working in a narrower latent
space,

    z = W_down x;  u = sum over chosen experts i of p_i E_i(z)
    y = sum of the shared experts(x) + W_up RMSNorm(u)

chosen by a fixed hash of the token id in the first hash_layers layers
(ModelConfig), and by a router balanced with Quantile Balancing after. With expert_groups G above
1 (Grouped Mixture-of-Experts, arXiv 2611.36205), the latent z is cut
into G slices, each with n experts of its own working on it and its own
choice of k of them, the router scoring the n experts of every slice and
each slice balanced on its own; at the same n, k and expert width, the
experts hold and compute what one group does, and the router G times as
much. With null_experts Z, each group's router also scores Z choices
that compute nothing (MoE++, arXiv 2410.07348): a chosen null keeps its
share of the weights and adds nothing, so a token uses from k - Z to k
experts, and k n / (n + Z) on average once balancing gives every choice
the same load. In the layers In-Place TTT
names (ttt.py), the shared experts' down projections, side by side, change
while the text is read.

With shared_capacity c below 1 (Mixture-of-Depths, arXiv 2404.02258, on
the feed-forward sublayer), a router-balanced layer sends only part of
its tokens through the shared experts: a router of its own scores each
token s = sigmoid(w . x), the token goes through when s + b >= 1/2, and
the shared experts' output is multiplied by s there and is 0 elsewhere.
b is set after each step so that a share c of the step's tokens passes,
from a histogram of s that processes add up; each token's choice depends
on itself alone, so a text is read the same whole or token by token.
The skipped tokens' shared experts are computed and dropped here: the
saving is in what a kernel would skip, as the counts take it.

Quantile Balancing's quantile is read from a histogram of each expert's
s_j - alpha, which processes can add up: 4096 bins within 0.5 of the
expert's previous quantile (-b_j), with values outside counted in the edge
bins. A bin is about 0.00024 wide, and one step moves a bias by at most 0.5.

With mixed_activations K above 1 (Mixture of Activations, arXiv
2605.26647, its one-sided form, Eq. 8), every expert's up branch mixes K
activations with weights of the token's own (layers.glu): each shared
expert has K weights per token, and each group's routed experts K more,
all sigmoid(u . x) of the sublayer's input x through one projection
(activation_gates), whose rows start from N(0, 0.02^2) as the paper's do,
and which "complete" (transfer.py) treats as a router.
The routed experts of a group share their weights, so the projection holds
(2 + G) K d_model parameters a layer. The mixed form has no kernel:
it runs in PyTorch, on a GPU too.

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

Taps (taps.py), under each layer's experts: choices (m G, n), how many
times each row (a token's slice of the latent) chose each routed expert,
nulls left out; and in a router-balanced layer scores (m G, n + Z), the
router's sigmoid scores of each row's choices, before balancing's biases.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .drawing import drawn_as
from .layers import EPS, FeedForward, Multipliers, expert_forward, grouped_experts, linear, rescaled, scaled
from .sequence import WHOLE
from .taps import tap, wanted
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


class ExpertPool(nn.Module):
    """The routed experts that `sharers` neighbouring layers share
    (config.expert_pool, MoRE, arXiv 2609.18176): n_experts for each of
    them, stacked as an Experts' own. Each layer routes among all of them
    with its own router and reads them through its own latent projections,
    so the combinations a layer can choose grow with the pool while the
    held parameters stay those of separate experts."""

    def __init__(self, config, sharers):
        super().__init__()
        n, E, S = sharers * config.n_experts, config.expert_width, config.latent_width
        self.n, self.sharers = n, sharers
        with drawn_as("routed"):
            self.w_gate = nn.Parameter(torch.empty(n, E, S).uniform_(-S ** -0.5, S ** -0.5))
            self.w_up = nn.Parameter(torch.empty(n, E, S).uniform_(-S ** -0.5, S ** -0.5))
            self.w_down = nn.Parameter(torch.empty(n, S, E).uniform_(-E ** -0.5, E ** -0.5))
        self.multipliers = _routed_multipliers(config, self)
        _scales(self, config, n)

    def weights(self):
        """(w_gate, w_up, w_down) as the experts compute with them: through
        their multipliers, if any, each hidden unit's gate and up rows times
        its scales with rebalance."""
        return _scaled(self)


def _scales(owner, config, n):
    """The scales of each routed expert's hidden units, gate_scale and
    up_scale (n, E), on the module that holds the experts' weights, with
    rebalance (rebalance.py); None without."""
    for name in ("gate_scale", "up_scale"):
        owner.register_buffer(name, torch.ones(n, config.expert_width) if config.rebalance else None)


def _routed_multipliers(config, holder):
    """The Multipliers of the routed experts' three stacks holder holds (gate, up, down), one per expert, or
    None (ModelConfig.multiplied's "routed")."""
    kind = config.multiplier("routed")
    if kind is None:
        return None
    return nn.ModuleList(Multipliers(kind, w.shape) for w in (holder.w_gate, holder.w_up, holder.w_down))


def _scaled(holder):
    """holder's (w_gate, w_up, w_down) through its multipliers, if any, the
    gate and up rows times their scales with rebalance."""
    weights = (holder.w_gate, holder.w_up, holder.w_down)
    if holder.multipliers is not None:
        weights = tuple(multipliers(w) for multipliers, w in zip(holder.multipliers, weights))
    w_gate, w_up, w_down = weights
    return rescaled(w_gate, holder.gate_scale, 1), rescaled(w_up, holder.up_scale, 1), w_down


class Experts(nn.Module):
    """ttt: the shared experts' down projections change while a text is
    read (ttt.py). pool: an ExpertPool whose experts this layer routes
    among, held by the model, instead of experts of its own."""

    def __init__(self, config, hashed, ttt=False, pool=None, looped=False):
        super().__init__()
        D, L, E, n = config.d_model, config.latent_width, config.expert_width, config.n_experts
        n = pool.n if pool is not None else n
        object.__setattr__(self, "pool", pool)  # not a submodule: the model holds it once for its sharers
        self.sharers = pool.sharers if pool is not None else 1
        G = config.expert_groups
        self.groups, self.per, self.k, self.hashed = G, n, config.top_k, hashed
        self.n = G * n  # every group's experts, group g's from g * per on
        self.slots = n if hashed else n + config.null_experts  # a group's choices: its experts, then its nulls
        S = L // G  # the width of a group's slice of the latent
        lora = config.loop_lora if looped else 0
        with drawn_as("shared"):
            self.shared = nn.ModuleList(FeedForward(D, config.shared_width, config.multiplier("shared"), config.rebalance,
                                                    lora, config.most_passes)
                                        for _ in range(SHARED_EXPERTS))
        with drawn_as("ttt"):
            self.ttt = InPlaceTTT(D) if ttt else None
        with drawn_as("latent"):
            self.down = linear(D, L, config.multiplier("latent"))
            self.up = linear(L, D, config.multiplier("latent"))
        self.latent_norm = nn.RMSNorm(L, eps=EPS)
        # routed experts, stacked: expert j is w_gate[j], w_up[j], w_down[j]
        self.multipliers = None  # theirs, when they are this layer's own and multiplied
        if pool is None:
            with drawn_as("routed"):
                self.w_gate = nn.Parameter(torch.empty(G * n, E, S).uniform_(-S ** -0.5, S ** -0.5))
                self.w_up = nn.Parameter(torch.empty(G * n, E, S).uniform_(-S ** -0.5, S ** -0.5))
                self.w_down = nn.Parameter(torch.empty(G * n, S, E).uniform_(-E ** -0.5, E ** -0.5))
            self.multipliers = _routed_multipliers(config, self)
            _scales(self, config, G * n)
        self.own_router = bool(looped and config.loop_own_router and not hashed)
        if not hashed:
            if self.own_router:
                P = config.most_passes
                with drawn_as("router"):
                    self.routers = nn.ModuleList(nn.Linear(D, G * self.slots, bias=False) for _ in range(P))
                self.register_buffer("bias", torch.zeros(P, G * self.slots))  # per-pass Quantile Balancing's b
                self.histograms = [None] * P  # per-pass counts so far; not a buffer
            else:
                with drawn_as("router"):
                    self.router = nn.Linear(D, G * self.slots, bias=False)
                self.register_buffer("bias", torch.zeros(G * self.slots))  # Quantile Balancing's b; saved, frozen for inference
                self.histogram = None  # this step's counts so far; not a buffer, which DDP would overwrite
        # with context_routing, the router reads its input less the token's normalized embedding, scaled per
        # dimension: what the context added, so that the choice is not the token's alone
        self.token_norm = nn.RMSNorm(D, eps=EPS) if config.context_routing and not hashed else None
        self.mixed = config.mixed_activations if config.mixed_activations > 1 else 0
        self.activation_gates = None  # with mixed_activations, (shared experts + groups) x K weights per token
        if self.mixed:
            with drawn_as("activation gates"):
                self.activation_gates = nn.Linear(D, (SHARED_EXPERTS + G) * self.mixed, bias=False)
                nn.init.normal_(self.activation_gates.weight, 0, 0.02)
        self.capacity = 1.0 if hashed else config.shared_capacity
        self.passing = None  # this step's histogram of the depth router's scores
        if self.capacity < 1:
            with drawn_as("router"):
                self.depth = nn.Linear(D, 1, bias=False)
            self.register_buffer("depth_bias", torch.zeros(1))  # b of the depth router, set by balance

    def weights(self):
        """(w_gate, w_up, w_down) of the routed experts this layer chooses
        among, its own or its pool's, as they compute: through their
        multipliers, if any, each hidden unit's gate and up rows times its
        scales with rebalance."""
        return _scaled(self) if self.pool is None else self.pool.weights()

    def route(self, x, ids, collect=True, record=None, replay=None, loop=0):
        """(chosen experts (m G, k), their weights (m G, k)) for m tokens,
        row i G + g for token i's slice g, a choice counted among every
        group's (group g's from g * slots on, its experts then its nulls:
        _experts maps them to experts); in training with collect, the
        scores also go into the histogram. With
        replay (Routes), the chosen experts are the recorded ones and nothing
        is collected; with record, the choices are added to it. loop: the
        pass of a looping model, under which they are kept."""
        G, n, k = self.groups, self.slots, self.k
        start = (torch.arange(len(ids) * G, device=ids.device) % G * n)[:, None]  # each row's group's first choice
        if self.hashed:  # group g hashes the token as group 0 hashes token + g
            h = ((ids[:, None] + torch.arange(G, device=ids.device)) * HASH_MULTIPLIER) % 2**32 % n
            spread = torch.arange(k, device=ids.device) * n // k
            return (h.reshape(-1, 1) + spread) % n + start, torch.full((len(ids) * G, k), 1 / k, device=ids.device)
        router = self.routers[loop] if self.own_router else self.router
        bias_row = self.bias[loop] if self.own_router else self.bias
        with torch.autocast(x.device.type, enabled=False):
            s = torch.sigmoid(router(x.float())).view(-1, n)  # routing scores in FP32, a row per slice
            tap(self, "scores", s)
            if replay is not None:
                chosen = replay.replay((self, loop), len(x) * G).to(x.device)
                weights = s.gather(1, chosen - start)
                return chosen, weights / weights.sum(-1, keepdim=True)
            bias = bias_row.view(G, n).repeat(len(x), 1)
            top = torch.topk(s + bias, k + 1)
            chosen = top.indices[:, :k]
            weights = s.gather(1, chosen)
            if self.training and collect:
                self._count(s.detach(), top.values[:, k].detach(), bias, start, loop)
            chosen = chosen + start
            if record is not None and collect:
                record.record((self, loop), chosen)
            return chosen, weights / weights.sum(-1, keepdim=True)

    def _count(self, s, cutoff, bias, start, loop=0):
        """Add this batch's s_j - alpha_i to each expert's histogram, whose
        bins are centred on the previous quantile -b_j; alpha_i is row i's
        (k+1)-th largest biased score. s, bias: (rows, per), a row per
        token's slice; start: each row's group's first expert."""
        if self.own_router:
            if self.histograms[loop] is None:
                self.histograms[loop] = torch.zeros(self.groups * self.slots, BINS, dtype=torch.long, device=s.device)
            hist = self.histograms[loop]
        else:
            if self.histogram is None:
                self.histogram = torch.zeros(self.groups * self.slots, BINS, dtype=torch.long, device=s.device)
            hist = self.histogram
        if s.is_cuda:
            try:
                from .count_kernel import count as _count_kernel
            except ImportError:
                pass
            else:
                _count_kernel(s, cutoff, bias, start, hist, BINS, WINDOW)
                return
        offset = s - cutoff[:, None] + bias  # s_j - alpha_i minus the previous quantile -b_j
        bins = ((offset + WINDOW) * (BINS / (2 * WINDOW))).floor().long().clamp(0, BINS - 1)
        flat = (bins + (start + torch.arange(self.slots, device=s.device)) * BINS).reshape(-1)
        # added up in place into the step's histogram (a CUDA graph's replay adds into the one it was recorded
        # with: model.py), with no size for the host to read (as torch.bincount's)
        hist.view(-1).index_add_(0, flat, torch.ones_like(flat))

    def _apply_balance(self, hist, bias_row, reduce):
        counts = reduce(hist, "sum").double()
        below = counts.cumsum(-1)
        target = (1 - self.k / self.slots) * below[:, -1:]
        index = (below < target).sum(-1, keepdim=True).clamp(max=BINS - 1)
        before = torch.where(index > 0, below.gather(1, (index - 1).clamp(min=0)), 0.0)
        inside = (target - before) / counts.gather(1, index).clamp(min=1)
        quantile = -bias_row + (-WINDOW + (index + inside.clamp(0, 1)) * (2 * WINDOW / BINS)).squeeze(1)
        bias = -quantile.view(self.groups, self.slots)
        bias_row.copy_((bias - bias.mean(1, keepdim=True)).view(-1))

    @torch.no_grad()
    def balance(self, reduce):
        """After a step: each expert's bias becomes -quantile_{1-k/n} of its
        s_j - alpha over the step's tokens on every process (n: its group's
        choices, nulls included), then each group's biases are shifted to
        mean 0. They route
        the next step."""
        self._balance_depth(reduce)
        if self.hashed:
            return
        if self.own_router:
            for p, hist in enumerate(self.histograms):
                if hist is not None:
                    self.histograms[p] = None
                    self._apply_balance(hist, self.bias[p], reduce)
            return
        if self.histogram is None:
            return
        hist = self.histogram
        self.histogram = None
        self._apply_balance(hist, self.bias, reduce)

    @torch.no_grad()
    def _balance_depth(self, reduce):
        """After a step: the depth router's b becomes 1/2 minus the
        (1 - capacity) quantile of the step's scores, so that a share
        capacity of them passes."""
        if self.passing is None:
            return
        counts = reduce(self.passing, "sum").double()
        self.passing = None
        below = counts.cumsum(0)
        index = int((below < (1 - self.capacity) * below[-1]).sum().clamp(max=BINS - 1))
        self.depth_bias.fill_(0.5 - index / BINS)

    def drop(self):
        """Forgets the step's statistics without balancing."""
        if self.own_router:
            self.histograms = [None] * len(self.routers)
        else:
            self.histogram = None
        self.passing = None

    def _passes(self, flat, collect):
        """Each token's weight on the shared experts' output (m,): its
        depth router's score where it passes, 0 elsewhere."""
        with torch.autocast(flat.device.type, enabled=False):
            s = torch.sigmoid(self.depth(flat.float())).squeeze(-1)
        if self.training and collect:
            bins = (s.detach() * BINS).long().clamp(0, BINS - 1)
            if self.passing is None:
                self.passing = torch.zeros(BINS, dtype=torch.long, device=s.device)
            self.passing.index_add_(0, bins, torch.ones_like(bins))
        return torch.where(s + self.depth_bias >= 0.5, s, 0)

    def forward(self, x, ids, collect=True, record=None, replay=None, loop=0, embedding=None, sequence=WHOLE):
        """x (B, T, D) -> (B, T, D). embedding: the tokens' embeddings, and
        sequence: where these tokens sit (sequence.py), which In-Place TTT
        reads."""
        B, T, D = x.shape
        if B != 1 and (isinstance(record, Routes) or replay is not None):  # a cache's recorder takes rows
            raise ValueError("routes are recorded and replayed for one sequence at a time")
        flat = x.reshape(-1, D)
        mix = routed_mix = None  # each token's weights of the activations it mixes (layers.glu), with mixed_activations
        mixes = [None] * SHARED_EXPERTS
        if self.activation_gates is not None:
            mix = torch.sigmoid(self.activation_gates(flat)).view(len(flat), SHARED_EXPERTS + self.groups, self.mixed)
            mixes, routed_mix = mix.unbind(1)[:SHARED_EXPERTS], mix[:, SHARED_EXPERTS:].reshape(-1, self.mixed)
        if self.ttt is None:
            first, *others = self.shared
            y = first(flat, mixes[0], loop=loop)
            for expert, own in zip(others, mixes[1:]):
                y = y + expert(flat, own, loop=loop)
        else:  # the two down projections as one matrix, which In-Place TTT changes
            hiddens = [expert.hidden(flat, own, loop=loop) for expert, own in zip(self.shared, mixes)]
            z = torch.cat(hiddens, -1)
            y = F.linear(z, torch.cat([scaled(expert.down) for expert in self.shared], 1))
            for expert, h in zip(self.shared, hiddens):
                if expert.loop_lora is not None:
                    y = y + expert.loop_lora["down"].delta(h, loop)
            change, _ = sequence.outside(self._changed, z.view(B, T, -1), embedding, ids)
            y = y + change.reshape(-1, D).to(y.dtype)
        if self.capacity < 1:
            y = y * self._passes(flat, collect)[:, None].to(y.dtype)
        routed_on = flat if self.token_norm is None else flat - self.token_norm(embedding.reshape(-1, D)).to(flat.dtype)
        u = self._routed(routed_on, self.down(flat), ids.reshape(-1), collect, record, replay, loop, routed_mix)
        return (y + self.up(self.latent_norm(u))).view(B, T, D)

    def _changed(self, sequence, z, embedding, ids):
        """(In-Place TTT's change, nothing): its chunks follow the tokens
        read so far (sequence.Place.outside)."""
        return self.ttt(z, embedding, ids, sequence), None

    @torch.compiler.disable
    def _routed(self, x, z, ids, collect, record, replay, loop, mix=None):
        """u for the m tokens x and their latents z: the choice, the dispatch
        and the experts, whose sizes depend on the tokens, stay out of a
        compiled pass. mix: each row of z's weights of the activations its
        experts mix (layers.glu), or None."""
        chosen, weights = self.route(x, ids, collect, record, replay, loop)
        chosen = self._experts(chosen)
        rows, k = chosen.shape
        if wanted(self, "choices"):
            picks = torch.zeros(rows, self.n + 1, device=chosen.device).scatter_add_(1, chosen, torch.ones_like(
                chosen, dtype=torch.float32))
            tap(self, "choices", picks[:, :self.n])
        z = z.reshape(rows, -1)  # a row per token's slice of the latent
        flat_chosen = chosen.reshape(-1)
        order = flat_chosen.to(torch.int32).argsort(stable=True)  # the m * k copies, grouped by expert
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(len(order), device=order.device)
        copies = _Rows.apply(z, order // k, inverse, k)  # copy i of token i // k, in the experts' order
        mixes = None if mix is None else _Rows.apply(mix, order // k, inverse, k)  # each copy's, alongside
        sorted_chosen = flat_chosen[order]
        # where each expert's copies end: no count whose size the host must read (as torch.bincount's)
        ends = torch.searchsorted(sorted_chosen, torch.arange(self.n, device=order.device), right=True)
        if copies.is_cuda and copies.dtype == torch.bfloat16:  # grouped matrix multiplications: no wait for the sizes
            out = grouped_experts(copies, ends.to(torch.int32), *self.weights(), mixes)
        else:
            sizes = ends.diff(prepend=ends[:1] * 0).tolist()
            parts = copies.split(sizes + [len(copies) - sum(sizes)])  # the nulls' copies last
            owns = [None] * len(parts) if mixes is None else mixes.split(sizes + [len(copies) - sum(sizes)])
            w_gate, w_up, w_down = self.weights()
            out = torch.cat([expert_forward(part, w_gate[j], w_up[j], w_down[j], owns[j])
                             for j, part in enumerate(parts[:-1])] + [parts[-1] * 0])
        if self.slots > self.per:  # a null's copies, sorted after every expert's, give nothing
            out = torch.where((sorted_chosen < self.n)[:, None], out, 0)
        u = (_Rows.apply(out, inverse, order, 1).view(rows, k, -1) * weights[..., None].to(out.dtype)).sum(1)
        return u.view(len(x), -1)


    def _experts(self, chosen):
        """route's choices as experts: group g's j-th choice is expert
        g n + j when j < n, and a null, numbered self.n, after."""
        if self.slots == self.per:
            return chosen
        g, j = chosen // self.slots, chosen % self.slots
        return torch.where(j < self.per, g * self.per + j, self.n)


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
