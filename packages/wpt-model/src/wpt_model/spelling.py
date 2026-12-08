"""Spelling: what a token's bytes say about it, shared between the tokens
that share them (ModelConfig.spelling).

A vocabulary table gives each token a row of its own, which learns only
from the places that token appears, so a rare token learns from few
examples even when its letters are common. Spelling adds to a token's
row the mean of the rows of its byte n-grams: its bytes framed by a start
and an end mark, every n-gram of 1 to GRAMS of them, each hashed to one of
spelling_buckets rows of one shared table. Two tokens that share letters
then share part of what they learn, the way fastText composes a word from
its character n-grams. The table starts at zero, so a model starts as it
would without it.

The n-grams come from the vocabulary (spelling_grams), once, and are kept
with the weights, as Engram's canonical ids are. "input" adds the spelling
to what the layers read of each token; "both" adds it to the vocabulary
table itself, so that with one shared table (tied_tables) the output
head's rows are spelled as well."""

import torch
import torch.nn as nn
import torch.nn.functional as F

GRAMS = 3  # the longest byte n-gram
WIDTH = 48  # the n-grams kept per token, in order of length, then of place; the rest padding
START, END = 256, 257  # the marks around a token's bytes
MULTIPLIER = 2654435761  # odd, below 2^32: hashes stay inside 64-bit integers


def spelling_grams(decode, vocab_size, buckets) -> torch.Tensor:
    """(vocab_size, WIDTH) long: each token's hashed byte n-grams, then
    `buckets`, the padding row, where it has fewer. decode: list of ids ->
    bytes; a token it cannot decode has its marks alone."""
    rows = []
    for token in range(vocab_size):
        try:
            text = decode([token])
        except (ValueError, KeyError, IndexError):
            text = b""
        framed = (START, *text, END)
        found = []
        for n in range(1, GRAMS + 1):
            for at in range(len(framed) - n + 1):
                value = n
                for byte in framed[at:at + n]:
                    value = (value * 263 + byte) % 2**31
                found.append(value * MULTIPLIER % 2**32 % buckets)
        found = found[:WIDTH]
        rows.append(found + [buckets] * (WIDTH - len(found)))
    return torch.tensor(rows, dtype=torch.long)


class Spelling(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.buckets = config.spelling_buckets
        self.table = nn.Embedding(self.buckets + 1, config.d_model)  # the last row: padding, never read
        nn.init.zeros_(self.table.weight)
        # each token's n-grams, every one the padding row until set_spelling gives the vocabulary's
        self.register_buffer("grams", torch.full((config.vocab_size, WIDTH), self.buckets, dtype=torch.long))

    def forward(self, ids):
        """(...) token ids -> (..., d_model): the mean of their n-grams' rows."""
        flat = self.grams[ids.reshape(-1)]
        return F.embedding_bag(flat, self.table.weight, mode="mean",
                               padding_idx=self.buckets).view(*ids.shape, -1)

    def rows(self):
        """(vocab_size, d_model): every token's spelling, the vocabulary in order."""
        return F.embedding_bag(self.grams, self.table.weight, mode="mean", padding_idx=self.buckets)


class Spelled(nn.Module):
    """A parametrization of a vocabulary table (V, d_model): the table plus
    each token's spelling (spelling "both")."""

    def __init__(self, spelling):
        super().__init__()
        object.__setattr__(self, "spelling", spelling)  # read, not owned: its table is the model's

    def forward(self, table):
        return table + self.spelling.rows().to(table.dtype)
