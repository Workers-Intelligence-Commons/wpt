"""A store of counted N-grams read at use: what followed each context of 1
to store_orders tokens in a text, counted once and never trained.

At each place, the longest context of the last tokens that the store holds
gives a distribution over the next token, each continuation's count over the
context's total; the model's next-token probabilities and that distribution
are mixed by a weight of the context's order and count, lambdas[order,
bucket], so the scores become log((1 - λ) p_model + λ p_store). Where no
context is found, λ is 0 and the scores are the model's own.

The store is built from tokens (build), the pairs of a context and its next
token seen fewer than min_count times left out. It is laid out by context:
the contexts' keys sorted (keys, 64 bits), where each one's continuations
start in next_tokens (16 bits, so a vocabulary of at most 32,767 ids) and
next_counts (starts, one more than the contexts), and their total (totals):
16 bytes a context and 6 a continuation. A context's key is a 64-bit hash of its tokens and order
(context_hashes), the same in numpy and in torch, whose integer products
wrap around alike. Two contexts may share a key: a 64-bit hash makes that
rare enough to leave.

The store lives in the model folder apart from the weights (FILE), in the
storage the usage footprint counts at its own rate (wpt.eval.cost_adjusted);
its tensors are buffers the model reads, never parameters, and training
never reads them. A model with a store reads it through every scoring pass,
whole windows (forward) and the generation cache (extend) alike, with the
last store_orders - 1 tokens carried from one call to the next."""

import numpy as np
import torch
from torch import nn

from .carry import Tail

FILE = "store/ngram.safetensors"  # the store's tensors, in the model folder
MULTIPLIER = 0x9E3779B97F4A7C15  # the hash's multiplier, as an unsigned 64-bit integer
BUCKETS = (2, 4, 16, 128)  # a context's total falls in 1, 2-3, 4-15, 16-127 or 128 and more
BEFORE = -1  # the id of the places before the text, which no context holds


def _signed(value: int) -> int:
    return value - (1 << 64) if value >= 1 << 63 else value


def context_hashes(known, orders):
    """For each order k from 1, the key of the context of the k tokens that
    end at each place and whether that context lies inside the text: known
    (B, orders - 1 + T) int64 ids, the orders - 1 before the T places first,
    BEFORE where the text has not started. A list of (keys (B, T), inside
    (B, T)) in order."""
    T = known.shape[1] - (orders - 1)
    key = torch.zeros(known.shape[0], T, dtype=torch.int64, device=known.device)
    inside = torch.ones_like(key, dtype=torch.bool)
    found = []
    for k in range(1, orders + 1):
        token = known[:, orders - k:orders - k + T]  # the token k - 1 places back
        inside = inside & (token >= 0)
        key = key * _signed(MULTIPLIER) + token + k
        found.append((key, inside))
    return found


def _numpy_keys(stream, k):
    """The key of the context of the k tokens ending at each place of stream (uint64), as context_hashes gives
    it; meaningful from place k - 1 on."""
    key = np.zeros(len(stream), dtype=np.uint64)
    for back in range(k):  # the last token first, as context_hashes folds them
        token = np.zeros(len(stream), dtype=np.uint64)
        token[back:] = stream[:len(stream) - back]
        key = key * np.uint64(MULTIPLIER) + token + np.uint64(back + 1)
    return key


def build(tokens, orders: int, min_count: int) -> dict:
    """The store's tensors (keys, starts, totals, next_tokens, next_counts)
    as numpy arrays, from tokens (a 1-D array of ids read in order): every
    context of 1 to orders tokens, with the continuations seen at least
    min_count times after it; a context left with none is left out."""
    stream = np.asarray(tokens).astype(np.uint64)
    keys, lengths, nexts, counts = [], [], [], []
    for k in range(1, orders + 1):
        context = _numpy_keys(stream, k)[k - 1:-1].view(np.int64)  # contexts that have a next token
        following = stream[k:].astype(np.int64)
        order = np.lexsort((following, context))
        context, following = context[order], following[order]
        del order
        cut = np.r_[0, np.flatnonzero((np.diff(context) != 0) | (np.diff(following) != 0)) + 1]
        pair_context, pair_next = context[cut], following[cut]
        pair_count = np.diff(np.r_[cut, len(context)])
        del context, following, cut
        kept = pair_count >= min_count
        pair_context, pair_next, pair_count = pair_context[kept], pair_next[kept], pair_count[kept]
        if len(pair_context):
            first = np.r_[0, np.flatnonzero(np.diff(pair_context) != 0) + 1]
            keys.append(pair_context[first])
            lengths.append(np.diff(np.r_[first, len(pair_context)]))
            nexts.append(pair_next)
            counts.append(pair_count)
    if not keys:
        return {"keys": np.zeros(0, np.int64), "starts": np.zeros(1, np.int32), "totals": np.zeros(0, np.int32),
                "next_tokens": np.zeros(0, np.int16), "next_counts": np.zeros(0, np.int32)}
    keys, lengths = np.concatenate(keys), np.concatenate(lengths)
    nexts, counts = np.concatenate(nexts), np.concatenate(counts)
    starts = np.r_[0, np.cumsum(lengths)][:-1]
    order = np.argsort(keys, kind="stable")
    keys, starts, lengths = keys[order], starts[order], lengths[order]
    new_starts = np.r_[0, np.cumsum(lengths)]
    entries = np.repeat(starts - new_starts[:-1], lengths) + np.arange(new_starts[-1])
    nexts, counts = nexts[entries], counts[entries]
    totals = np.add.reduceat(counts, new_starts[:-1]) if len(keys) else np.zeros(0, np.int64)
    return {"keys": keys, "starts": new_starts.astype(np.int32), "totals": totals.astype(np.int32),
            "next_tokens": nexts.astype(np.int16), "next_counts": counts.astype(np.int32)}


class Store(nn.Module):
    """The store's tensors as buffers, sized by the config (store_orders,
    store_contexts, store_entries) so that loading fills them, and its
    reading (mix)."""

    def __init__(self, config):
        super().__init__()
        self.orders, C, P = config.store_orders, config.store_contexts, config.store_entries
        self.register_buffer("keys", torch.zeros(C, dtype=torch.int64))
        self.register_buffer("starts", torch.zeros(C + 1, dtype=torch.int32))
        self.register_buffer("totals", torch.zeros(C, dtype=torch.int32))
        self.register_buffer("next_tokens", torch.zeros(P, dtype=torch.int16))
        self.register_buffer("next_counts", torch.zeros(P, dtype=torch.int32))
        self.register_buffer("lambdas", torch.zeros(self.orders + 1, len(BUCKETS) + 1))
        self.register_buffer("edges", torch.tensor(BUCKETS, dtype=torch.int64))

    def passes_on(self):
        """Its last store_orders - 1 ids, BEFORE before the text."""
        return {"ids": Tail(self.orders - 1, lambda empty: empty.fill_(BEFORE))}

    def found(self, ids, sequence):
        """(order, context) of each place of ids (B, T) at its place in
        sequence: the order of the longest context the store holds, 0 where
        none, and that context's number among the keys (0 where none)."""
        known = torch.cat([sequence.before(self, "ids", ids).to(ids.dtype), ids], 1)
        order = torch.zeros_like(ids)
        number = torch.zeros_like(ids)
        C = self.keys.numel()
        if C == 0:
            return order, number
        for k, (key, inside) in enumerate(context_hashes(known, self.orders), 1):
            at = torch.searchsorted(self.keys, key).clamp(max=C - 1)
            hit = inside & (self.keys[at] == key)
            order = torch.where(hit, k, order)
            number = torch.where(hit, at, number)
        return order, number

    def distribution(self, order, number, vocab_size):
        """The store's next-token distribution at each place (..., vocab_size),
        zeros where no context was found."""
        flat_order, flat_number = order.reshape(-1), number.reshape(-1)
        found = torch.zeros(flat_order.numel(), vocab_size, device=order.device)
        places = torch.nonzero(flat_order > 0).squeeze(1)
        if places.numel():
            context = flat_number[places]
            begin = self.starts[context].long()
            lengths = self.starts[context + 1].long() - begin
            place = torch.repeat_interleave(places, lengths)
            before = torch.cumsum(lengths, 0) - lengths
            entry = torch.repeat_interleave(begin - before, lengths) + torch.arange(int(lengths.sum()),
                                                                                  device=order.device)
            share = self.next_counts[entry].float() / torch.repeat_interleave(self.totals[context], lengths).float()
            found[place, self.next_tokens[entry].long()] = share
        return found.view(*order.shape, vocab_size)

    def mix(self, scores, ids, sequence):
        """scores (B, T, V) of ids (B, T) at their place -> the mixed
        log-probabilities, in FP32 (the module's docstring)."""
        order, number = self.found(ids, sequence)
        bucket = torch.bucketize(self.totals[number].long(), self.edges, right=True) if self.keys.numel() else order
        weight = torch.where(order > 0, self.lambdas[order, bucket], 0.0)[..., None]
        logs = torch.log_softmax(scores.float(), -1)
        store = self.distribution(order, number, scores.shape[-1])
        return torch.logaddexp(torch.log1p(-weight) + logs, torch.log(weight) + torch.log(store))
