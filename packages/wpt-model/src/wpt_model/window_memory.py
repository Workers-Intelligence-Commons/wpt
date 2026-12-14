"""State Space Attention's memory for the window layers
(ModelConfig.window_memory; "State Space Attention: Learning
Context-Dependent Memory Retention", arXiv 2611.33625).

A window layer reads its last WINDOW tokens. With window_memory = M, it
also reads M chunks of CHUNK tokens kept from before its window: a bounded
memory, so a text of any length costs each token the same. The window
layer is the case M = 0, the paper's fixed-context transformer that keeps
the most recent tokens.

Which chunks stay is decided once per chunk, for every window layer and
head alike (the paper's shared membership), by a small transformer of
its own, the scorer (Scorer). When the queries reach chunk t, chunk t -
WINDOW_CHUNKS has just left their window and becomes the candidate. While
a slot is empty it takes it; once the M slots are full, the scorer reads
the token embeddings of the M residents, of the candidate and of the
WINDOW_CHUNKS - 1 chunks between the candidate and chunk t (the new
context), gives each resident and the candidate a keep score s, and the
lowest of the M + 1 leaves: the evicted chunk's slot goes to the
candidate, or the candidate is dropped. A chunk keeps its slot while it
stays. The queries of chunk t read the retained chunks' keys at their own
positions (the window layer's rotary keys), plus q . g_slot / sqrt(d_h),
a learned key per slot (the paper's segment embedding), where they lie
outside their window; the keys inside it they read as before.

The scorer reads nothing the reader computes, only the vocabulary table's
rows of the tokens, so its decisions over a whole window are one sweep,
chunk after chunk, without gradients (retain), and the reader's attention
then runs over the whole window at once.

Training (WPT.memory_phase, which the next-token method's memory_soft
sets update by update):

- soft: every chunk outside the window stays readable, its logits plus
  log omega_c, omega_c the product over the decisions c took part in of
  (1 - lambda p_c), p = softmax(-s / tau) over the M + 1; lambda rises
  from 0 to 1 and tau falls from 1 to 0.05 as the soft phase goes (the
  paper's Appendix E.3). The decisions themselves evict the lowest score.
- hard: only the retained chunks are read; the chunk evicted is drawn
  with probability softmax(-s / T_e), T_e starting at 1 and times 0.99
  every 128 updates; the logits of a retained chunk get, for each
  decision it took part in, sg(p_c) - p_c, which is 0 forward and the
  centered straight-through estimator's gradient (the paper's Appendix
  A, log(1 - p + sg(p)) to first order).

The scorer learns through these log weights alone, from the next-token
loss: the paper's pretraining recipe. Its recovery (replays of failed
examples with an evicted chunk forced back, then a margin loss) and its
attention distillation are post-training tools and are not built here.

Choices the paper leaves open, made here: the scorer is SCORER_BLOCKS
blocks of half the model's width (the paper: 2 blocks of 640 at width
1024), SCORER_HEADS heads, a SwiGLU 4 times as wide; it reads the
vocabulary table's rows without moving them (their gradient stops);
in the hard phase p uses the sampling temperature T_e; the decisions of
the soft phase evict the lowest score. Every window layer of the model
reads the memory, the multi-token prediction block's does not.

Generation (cache.py) keeps, per row, the scorer's slots and the ids of
their tokens, the last WINDOW ids, and per window layer the M x CHUNK keys
and values of its slots and its last WINDOW keys and values: a memory that
does not grow with the text. Training reads whole windows only (no
segments, no split across processes), and the generation cache cannot take
back some of a reading's tokens (carry.State).

This is a plain PyTorch form: the reader's attention is dense over the
window and its memory, its time growing with the square of the tokens of
a pass. Its memory grows with the tokens alone: the attention runs
QUERIES queries at a time and the scorer's decisions EVENTS at a time,
each block's work done again in the backward pass rather than kept.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import WINDOW
from .carry import State, Tail
from .layers import EPS

CHUNK = 16  # tokens per chunk (the paper's 400M runs)
SCORER_BLOCKS = 2  # the scorer's transformer blocks (the paper's 400M scorer)
SCORER_HEADS = 4
SOFT_TAU = 0.05  # the temperature the soft phase ends at (tau_min)
HARD_DECAY, HARD_EVERY = 0.99, 128  # T_e is multiplied by HARD_DECAY every HARD_EVERY hard updates
WINDOW_CHUNKS = WINDOW // CHUNK  # chunks of a window layer's window
QUERIES = 256  # queries whose scores memory_attention holds at once
EVENTS = 32  # decisions whose scores retain computes at once with their gradient


def scorer_width(d_model):
    """The scorer's width: half the model's."""
    return d_model // 2


@dataclass(frozen=True)
class Phase:
    """How a training pass reads the memory (the module's docstring): soft,
    with lam and tau; or hard, with the eviction temperature temperature."""
    soft: bool = False
    lam: float = 1.0
    tau: float = 1.0
    temperature: float = 1.0


HARD = Phase()


def phase(soft_updates, update):
    """The Phase of update (from 1) of a step whose first soft_updates
    updates are soft."""
    if update <= soft_updates:
        progress = update / soft_updates
        return Phase(soft=True, lam=progress, tau=SOFT_TAU ** progress)
    return Phase(temperature=HARD_DECAY ** ((update - soft_updates - 1) // HARD_EVERY))


class _Block(nn.Module):
    """A pre-norm block: attention over every token without a mask, then a
    SwiGLU. queries: only the first that many tokens are read on (the
    paper's last block, where only the summaries ask)."""

    def __init__(self, width):
        super().__init__()
        self.attention_norm = nn.RMSNorm(width, eps=EPS)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.feed_norm = nn.RMSNorm(width, eps=EPS)
        self.gate = nn.Linear(width, 4 * width, bias=False)
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)

    def forward(self, x, queries=None):
        E, N, d = x.shape
        q, k, v = self.qkv(self.attention_norm(x)).view(E, N, 3, SCORER_HEADS, d // SCORER_HEADS).unbind(2)
        if queries is not None:
            x, q = x[:, :queries], q[:, :queries]
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.out(a.transpose(1, 2).flatten(2))
        y = self.feed_norm(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))


class Scorer(nn.Module):
    """The keep scores of a decision (the module's docstring, the paper's
    Appendix C): each token x = W_in e + pi_i + u_role, e its row of the
    vocabulary table, pi_i its place in its chunk, u_role its chunk's
    role (slot j, the candidate, or the new context); each resident and
    the candidate also gets a summary token z + u_role; the blocks read
    them all, and a linear head turns each summary into its score."""

    def __init__(self, config):
        super().__init__()
        D, M = config.d_model, config.window_memory
        d = scorer_width(D)
        self.slots = M
        self.read = nn.Linear(D, d, bias=False)  # W_in
        self.places = nn.Parameter(torch.randn(CHUNK, d) * d ** -0.5)  # pi
        self.roles = nn.Parameter(torch.randn(M + 2, d) * d ** -0.5)  # u: the slots, the candidate, the new context
        self.summary = nn.Parameter(torch.randn(d) * d ** -0.5)  # z
        self.blocks = nn.ModuleList(_Block(d) for _ in range(SCORER_BLOCKS))
        self.norm = nn.RMSNorm(d, eps=EPS)
        self.head = nn.Linear(d, 1, bias=False)

    def passes_on(self):
        """The ids of the last WINDOW tokens, the source of the next
        candidates and of the new context; the slots' chunks and their ids
        (carry.State)."""
        return {"ids": Tail(WINDOW), "state": State()}

    def forward(self, rows):
        """rows (E, M + WINDOW_CHUNKS, CHUNK, D): the vocabulary rows of the
        M residents' tokens, the candidate's, then the new context's ->
        (E, M + 1) keep scores, FP32, the residents' then the candidate's."""
        E, M = rows.shape[0], self.slots
        role = torch.cat([torch.arange(M + 1, device=rows.device),
                          torch.full((WINDOW_CHUNKS - 1,), M + 1, device=rows.device)])
        x = (self.read(rows) + self.places + self.roles[role][:, None]).flatten(1, 2)
        z = (self.summary + self.roles[:M + 1]).expand(E, M + 1, -1).to(x.dtype)
        h = torch.cat([z, x], 1)
        for number, block in enumerate(self.blocks, 1):
            h = block(h, M + 1 if number == len(self.blocks) else None)
        return self.head(self.norm(h)).squeeze(-1).float()


@dataclass
class Retention:
    """What the window layers read of the decisions of one pass (retain).
    held (B, S, M): each slot's chunk (-1 empty) at the pass's start
    (state 0) and after each decision; state (B, T): the state each query
    reads; rounds (B,): each row's decisions, its last state; weights
    (B, S, n) or None: the log weights each chunk 0 .. n - 1 has in each
    state (a training pass over a whole window); soft: every chunk outside
    the window is read (the soft phase)."""
    held: torch.Tensor
    state: torch.Tensor
    rounds: torch.Tensor
    weights: torch.Tensor | None
    soft: bool


def _starts(sequence, B, device):
    start = sequence.start
    return torch.full((B,), start, device=device) if isinstance(start, int) else start.to(device)


def _counts(sequence, B, T, device):
    counts = getattr(sequence, "counts", None)  # a cache's reading: row b's first counts[b] tokens are its own
    return torch.full((B,), T, device=device) if counts is None else counts.to(device)


def retain(scorer, ids, sequence, embed, phase, whole, grads):
    """The decisions of a pass over ids (B, T) at sequence's place
    (Retention). embed: ids -> their vocabulary rows, without gradient.
    phase: a Phase in training, None to evict the lowest score. whole: the
    pass is a whole window (sequence.Whole); grads: the log weights are
    computed with their gradient (a training pass over a whole window)."""
    B, T = ids.shape
    M, C, A = scorer.slots, CHUNK, WINDOW_CHUNKS
    device = ids.device
    table = sequence.joined(scorer, "ids", ids)  # the last WINDOW ids before the pass, then its own
    m = table.shape[1] - T
    start, counts = _starts(sequence, B, device), _counts(sequence, B, T, device)
    count = counts.float().view(B, 1, 1)
    width = M + M * C
    stored = sequence.before(scorer, "state", torch.cat([ids.new_zeros(B, 1, width, dtype=torch.float32), count], -1))
    slots = stored[:, :M].round().long() - 1  # stored as chunk + 1, so that a cache's zeros are empty slots
    kept = stored[:, M:].round().long().view(B, M, C)  # their ids
    first = ((start + C - 1) // C).clamp(min=A)  # the first chunk a decision opens: its first token in the pass
    rounds = ((start + counts - 1) // C - first + 1).clamp(min=0)
    places = torch.arange(C, device=device)

    def at(positions):  # the ids at positions (B, L)
        return table.gather(1, (positions - start[:, None] + m).clamp(0, m + T - 1))

    held, events = [slots.clone()], []
    for k in range(int(rounds.max()) if B else 0):
        candidate = first + k - A
        active = k < rounds
        new = at(candidate[:, None] * C + places)
        context = at((candidate[:, None] + 1) * C + torch.arange((A - 1) * C, device=device)).view(B, A - 1, C)
        empty = slots < 0
        free = active & empty.any(1)
        if free.any():  # a free slot takes the candidate: the first empty one
            rows = free.nonzero()[:, 0]
            j = empty[rows].float().argmax(1)
            slots[rows, j], kept[rows, j] = candidate[rows], new[rows]
        full = active & ~empty.any(1)
        if full.any():
            rows = full.nonzero()[:, 0]
            inputs = torch.cat([kept[rows], new[rows, None], context[rows]], 1)  # (E, M + A, C)
            with torch.no_grad():
                scores = scorer(embed(inputs))
            if phase is not None and not phase.soft:  # hard training: the evicted chunk is drawn
                evicted = torch.multinomial(torch.softmax(-scores / phase.temperature, -1), 1)[:, 0]
            else:
                evicted = scores.argmin(-1)
            events.append((rows, k + 1, torch.cat([slots[rows], candidate[rows, None]], 1), inputs))
            stays = evicted < M
            rows, j = rows[stays], evicted[stays]
            slots[rows, j], kept[rows, j] = candidate[rows], new[rows]
        held.append(slots.clone())
    left_state = torch.cat([(slots + 1).float(), kept.flatten(1).float()], -1)[:, None]
    sequence.before(scorer, "state", torch.cat([left_state, count], -1))  # what the pass leaves
    held = torch.stack(held, 1)
    positions = start[:, None] + torch.arange(T, device=device)
    state = torch.minimum((positions // C - first[:, None] + 1).clamp(min=0), rounds[:, None])
    weights = None
    if whole and phase is not None:
        n = -(-T // C)
        weights = torch.zeros(B, held.shape[1], n, device=device)
        if events and grads:
            rows = torch.cat([rows for rows, _, _, _ in events])
            k = torch.cat([torch.full_like(rows, k) for rows, k, _, _ in events])
            chunks = torch.cat([chunks for _, _, chunks, _ in events])
            every = torch.cat([inputs for _, _, _, inputs in events])
            temperature = phase.tau if phase.soft else phase.temperature

            def probabilities(inputs):
                return torch.softmax(-scorer(embed(inputs)) / temperature, -1)

            # EVENTS decisions at a time, each kept as its ids alone and scored again in the backward pass: the
            # scorer's activations over every decision of a long window would outgrow the window layers'
            p = torch.cat([checkpoint(probabilities, every[a:a + EVENTS], use_reentrant=False)
                           for a in range(0, len(every), EVENTS)])
            # soft: log(1 - lambda p); hard: the straight-through estimator's sg(p) - p, 0 forward
            term = torch.log1p(-phase.lam * p).clamp(min=-30.0) if phase.soft else p.detach() - p
            weights = weights.index_put((rows[:, None].expand_as(chunks), k[:, None].expand_as(chunks), chunks),
                                        term, accumulate=True).cumsum(1)
    return Retention(held, state, rounds, weights, phase is not None and phase.soft)


def memory_attention(q, table, slots, positions, start, retention, slot_keys, sink, scale):
    """A window layer's attention with its memory (the module's docstring).
    q (B, T, H, c) at positions (B, T); table (B, m + T, 2c): the keys and
    values of the m tokens before the pass then its own, row i at position
    start - m + i; slots (B, M x CHUNK, 2c): those of the chunks the slots
    held at the pass's start; slot_keys (M, c): g. Scores and softmax in
    FP32, with sink (H,) added to each head's denominator -> (B, T, H, c).
    QUERIES queries at a time, each block's scores made again in the
    backward pass, so that its memory grows with the tokens, not with
    their square."""
    B, T, H, c = q.shape
    M, C, W = slot_keys.shape[0], CHUNK, WINDOW
    held = retention.held
    N = table.shape[1]
    device = q.device
    begun = held[:, 0]  # (B, M) the slots at the pass's start, read through slots
    places = torch.arange(C, device=device)

    # the table's keys: inside the window, or a retained chunk's outside it
    keys = start[:, None] - (N - T) + torch.arange(N, device=device)  # (B, N) their positions
    chunk = keys.div(C, rounding_mode="floor")
    fresh = ~(begun[:, None, :] == chunk[:, :, None]).any(-1)  # (B, N): not read through slots
    # which slot holds each chunk of the table in each state (B, S, n), -1 for none: chunk chunk[:, 0] + i at i
    low = chunk[:, :1]
    n = int((chunk[:, -1:] - low).max()) + 1
    local = held - low[:, :, None]
    inside = (held >= 0) & (local >= 0) & (local < n)
    holder = torch.full((B, held.shape[1], n + 1), -1, dtype=torch.long, device=device)
    holder.scatter_(2, torch.where(inside, local, n), torch.arange(M, device=device).expand_as(held))
    holder = holder[..., :n]
    column = (chunk - low).clamp(0, n - 1)  # (B, N) each key's chunk in holder

    # the keys of the slots held at the start, while their chunk stays
    at = begun.repeat_interleave(C, 1)  # (B, M C) each key's chunk
    own = torch.arange(M, device=device).repeat_interleave(C)  # (M C,) each key's slot
    k = torch.cat([slots, table], 1)

    def block(q, positions, state):
        Q = q.shape[1]
        distance = positions[:, :, None] - keys[:, None, :]  # (B, Q, N)
        window = (distance >= 0) & (distance < W) & (keys >= 0)[:, None]
        far = (distance >= W) & (keys >= 0)[:, None]
        slot = holder.gather(1, state[:, :, None].expand(-1, -1, n)).gather(2, column[:, None].expand(-1, Q, -1))
        memory = far if retention.soft else far & (slot >= 0) & fresh[:, None]
        reads = held.gather(1, state[:, :, None].expand(-1, -1, M))[:, :, own]  # (B, Q, M C) that slot's chunk then
        kept = (at[:, None] >= 0) & (reads == at[:, None]) & (
            positions[:, :, None] - (at * C + places.repeat(M))[:, None] >= W)
        z = torch.einsum("bqhc,bkc->bhqk", q, k[..., :c].to(q.dtype)).float() * scale
        which = torch.cat([own.expand(B, Q, -1), slot], -1).clamp(min=0)  # (B, Q, M C + N) the slot of each key
        reached = torch.cat([kept, memory & (slot >= 0)], -1)
        g = torch.einsum("bqhc,mc->bhqm", q.float(), slot_keys.float()) * scale  # q . g_slot
        z = z + torch.where(reached[:, None], g.gather(-1, which[:, None].expand(-1, H, -1, -1)), 0.0)
        if retention.weights is not None:  # log omega of each chunk read from memory (a whole window: no slots)
            w = retention.weights.gather(1, state[:, :, None].expand(-1, -1, retention.weights.shape[2]))
            bias = w.gather(2, chunk.clamp(0, w.shape[2] - 1)[:, None].expand(-1, Q, -1))  # (B, Q, N)
            z = torch.cat([z[..., :M * C], z[..., M * C:] + torch.where(memory, bias, 0.0)[:, None]], -1)
        visible = torch.cat([kept, window | memory], -1)
        z = z.masked_fill(~visible[:, None], float("-inf"))
        lse = torch.logaddexp(torch.logsumexp(z, -1), sink.float()[:, None])
        return torch.einsum("bhqk,bkc->bqhc", (z - lse[..., None]).exp().to(q.dtype), k[..., c:].to(q.dtype))

    grads = torch.is_grad_enabled()
    found = []
    for a in range(0, T, QUERIES):
        args = (q[:, a:a + QUERIES], positions[:, a:a + QUERIES], retention.state[:, a:a + QUERIES])
        found.append(checkpoint(block, *args, use_reentrant=False) if grads else block(*args))
    return torch.cat(found, 1)


def left(table, slots, start, retention):
    """The keys and values of the slots once the pass is read (B, M x
    CHUNK, 2c): a slot whose chunk stayed keeps its own, one that took a
    new chunk takes it from table (memory_attention's), an empty one
    zeros."""
    B, N, _ = table.shape
    C, M = CHUNK, retention.held.shape[2]
    T = retention.state.shape[1]
    begun = retention.held[:, 0]
    final = retention.held[torch.arange(B, device=table.device), retention.rounds]  # (B, M)
    rows = (final[:, :, None] * C + torch.arange(C, device=table.device)) - (start[:, None, None] - (N - T))
    taken = table.gather(1, rows.clamp(0, N - 1).flatten(1)[..., None].expand(-1, -1, table.shape[2]))
    same = (final == begun).repeat_interleave(C, 1)[..., None]
    found = torch.where(same, slots, taken)
    return torch.where((final >= 0).repeat_interleave(C, 1)[..., None], found, torch.zeros_like(found))
