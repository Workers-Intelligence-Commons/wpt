"""Training through a store of counted N-grams: the next-token loss of each
place is the loss of the model mixed with the store, as a model with a
store mixes them at use (wpt_model.store), so the weights learn what the
counts fail to predict rather than what they already hold.

The store (ThroughStore) is counted from the step's own training tokens,
the same tokens and the same rule as scripts/build_store.py counts for a
trained model: contexts of 1 to `orders` tokens, the continuations seen at
least `min_count` times. It is built once, on the processor, when the step
begins, and kept there; every pass looks up its windows' places on the
processor and hands the device a weight and a share per place.

Cross-fitting (split). Leave-one-out still leaves a place's text counted
through its other places: a phrase repeated within a document, a copy of
a text in another. So with split, the tokens are cut in two at the end of
a document nearest their middle, each half counted into a store of its
own, and each training place reads the store of the half it is not in:
the store sees no text of the place's own, as a text the model never read
finds it at use. Each store holds half the counts, a little weaker than
the store fitted at use. No place is then left out of a count. A pass
says which half each of its places is in (the environment's
`pass_starts`); a lookup without it (validation) reads the first store.

Leave-one-out. Every training place was itself counted into the store, so
the store's count of the place's (context, target) includes the place
being predicted: read as it is, the store would be trusted for what it
memorized of that very token, and the model would learn to lean on counts
that a text it never read cannot give. So each place reads the store
without itself: a continuation the store kept (count c, context total t)
gives the target (c - 1) / (t - 1); a target the store does not hold (its
pair seen fewer than min_count times, so pruned, and not in t) gives 0 at
the context's total t. The context's bucket of counts is read on that
total too. A context the place alone made (t - 1 = 0, only possible with
min_count 1) is not found, and the place falls back to the longest shorter
context that is. A window whose first token is read as END (text-windows'
`_opened`) is not where the store counted its first places; those few
places read the store as any other, a bias of at most one count there.

The weights. Each place's weight is λ[order, bucket] of its longest
context found (0 where none), as at use. At use they are fitted on
held-out text for the trained model; in training the model changes, so the
table follows it by expectation-maximization: after each update, each
cell moves toward the mean, over its places of the update, of the store's
posterior share of the target, r = λ q / ((1 - λ) p + λ q), p the model's
probability of the target (λ ← λ + RATE (mean r - λ)). The posterior is
read from the gradient of the loss with respect to the weights, which the
backward pass gives at no cost: with g the gradient of a place's mixed
loss -log((1 - λ) p + λ q) with respect to λ, r = λ - λ (1 - λ) g. Under
leave-one-out this is a fair estimate of how much the store helps text the
counts did not see.
"""

import numpy as np
import torch

from wpt_model.store import BEFORE, BUCKETS, build, context_hashes
from wpt_model.ttt import END_OF_DOCUMENT as END

START = 0.3  # every weight before the first update: the store trusted a little, so its posterior is not 0
RATE = 0.05  # each update moves a weight this share of the way to its posterior mean: about 20 updates' memory
HIGHEST = 0.95  # a weight's ceiling, so the model's own share of a place, (1 - λ) p, never vanishes
PAIR = 1 << 16  # a (context, token) pair's key: the context's number times this, plus the token (ids < 32,768)


class ThroughStore:
    """The store of the training tokens, its leave-one-out lookups (mix)
    and its weights, updated after each update (update)."""

    def __init__(self, tokens, orders: int, min_count: int, split: bool = False):
        tokens = np.asarray(tokens)
        if len(tokens) and int(tokens.max()) >= PAIR // 2:
            raise ValueError(f"the store keeps token ids under {PAIR // 2:,}, and the training tokens reach "
                             f"{int(tokens.max()):,}")
        self.orders, self.split = orders, split
        if split:
            self.middle = middle(tokens)
            halves = (tokens[:self.middle], tokens[self.middle:])
        else:
            self.middle, halves = len(tokens), (tokens,)
        self.stores = [_Counts(build(half, orders, min_count)) for half in halves]
        self.edges = torch.tensor(BUCKETS)
        self.cells = (orders + 1) * (len(BUCKETS) + 1)  # cell order * (buckets) + bucket; order 0 is no context
        self.weights = torch.full((self.cells,), START, dtype=torch.float64)
        self.weights[:len(BUCKETS) + 1] = 0.0
        self.sums = torch.zeros(2, self.cells, dtype=torch.float64)  # the update's posterior sums and places

    @property
    def keys(self):
        return torch.cat([store.keys for store in self.stores])

    @property
    def pairs(self):
        return torch.cat([store.pairs for store in self.stores])

    def lookup(self, x, y, places=None):
        """(cell, share) of each place of windows x and their targets y (B,
        T), on the processor: the cell (order and bucket) of the longest
        context found, 0 where none, and the store's probability of the
        target there (module docstring). places (B, T): where each place's
        target sits in the training tokens, which picks the store of the
        other half when split; without, the first store."""
        x, y = x.long().cpu(), y.long().cpu()
        if not self.split:
            return self.stores[0].lookup(x, y, self.orders, self.edges, leave_out=True)
        if places is None:
            return self.stores[0].lookup(x, y, self.orders, self.edges, leave_out=False)
        other = (places.cpu() < self.middle).long()  # a place of the first half reads the second store
        cell = torch.zeros_like(x)
        share = torch.zeros(x.shape, dtype=torch.float64)
        for index, store in enumerate(self.stores):
            rows = (other == index).any(1)
            if not bool(rows.any()):
                continue
            c, q = store.lookup(x[rows], y[rows], self.orders, self.edges, leave_out=False)
            mine = other[rows] == index
            cell[rows] = torch.where(mine, c, cell[rows])
            share[rows] = torch.where(mine, q, share[rows])
        return cell, share

    def table(self, device, grads: bool):
        """The weights as a device tensor, a leaf whose gradient reads the
        posteriors (seen) when grads."""
        return self.weights.float().to(device).requires_grad_(grads)

    def seen(self, cell, table, scale: float):
        """Adds the posteriors of a pass's places to the update's sums, from
        the gradient its backward pass left on table (table): scale is
        what the loss divides each place's mixed loss by (module
        docstring)."""
        if table.grad is None:
            return
        places = torch.bincount(cell.reshape(-1), minlength=self.cells).double()
        w = self.weights
        g = table.grad.double().cpu() * scale  # the sum, over the cell's places, of each place's gradient
        self.sums[0] += places * w - w * (1 - w) * g
        self.sums[1] += places

    def update(self, reduce):
        """After an update: each weight toward its places' posterior mean,
        the sums over every process (reduce sums a tensor)."""
        sums = reduce(self.sums)
        places = sums[1]
        moved = places > 0
        moved[:len(BUCKETS) + 1] = False  # no context: weight 0
        mean = sums[0] / places.clamp(min=1)
        self.weights = torch.where(moved, self.weights + RATE * (mean - self.weights), self.weights)
        self.weights = self.weights.clamp(0.0, HIGHEST)
        self.sums.zero_()

    def state_dict(self):
        return {"weights": self.weights.tolist()}

    def load_state_dict(self, state):
        self.weights = torch.tensor(state["weights"], dtype=torch.float64)


def middle(tokens) -> int:
    """Where the tokens are cut in two: just after the end of a document
    nearest their middle, so no document is in both halves; the middle
    itself when no document ends."""
    ends = np.flatnonzero(np.asarray(tokens) == END) + 1
    half = len(tokens) // 2
    if not len(ends):
        return half
    return int(ends[np.abs(ends - half).argmin()])


class _Counts:
    """One store's contexts and continuations, sorted for lookups."""

    def __init__(self, found):
        self.keys = torch.from_numpy(found["keys"])
        starts = torch.from_numpy(found["starts"]).long()
        self.totals = torch.from_numpy(found["totals"]).long()
        self.counts = torch.from_numpy(found["next_counts"]).long()
        context = torch.repeat_interleave(torch.arange(len(self.keys)), starts.diff())
        self.pairs = context * PAIR + torch.from_numpy(found["next_tokens"]).long()
        if len(self.pairs) > 1 and not bool((self.pairs.diff() > 0).all()):
            raise ValueError("the store's continuations are not in the order of their contexts and tokens")

    def lookup(self, x, y, orders, edges, leave_out):
        """(cell, share) of each place, each place left out of the counts
        with leave_out (module docstring)."""
        known = torch.cat([torch.full((x.shape[0], orders - 1), BEFORE, dtype=torch.long), x], 1)
        cell = torch.zeros_like(x)
        share = torch.zeros(x.shape, dtype=torch.float64)
        C, P = len(self.keys), len(self.pairs)
        if C == 0 or P == 0:
            return cell, share
        out = int(leave_out)
        for order, (key, inside) in enumerate(context_hashes(known, orders), 1):
            at = torch.searchsorted(self.keys, key).clamp(max=C - 1)
            hit = inside & (self.keys[at] == key)
            pair = at * PAIR + y
            spot = torch.searchsorted(self.pairs, pair).clamp(max=P - 1)
            held = hit & (self.pairs[spot] == pair)
            total = self.totals[at] - held.long() * out  # the context's total, without this place under leave_out
            count = torch.where(held, self.counts[spot] - out, 0)
            found = hit & (total > 0)
            bucket = torch.bucketize(total, edges, right=True)
            cell = torch.where(found, order * (len(BUCKETS) + 1) + bucket, cell)
            share = torch.where(found, count.double() / total.clamp(min=1).double(), share)
        return cell, share
