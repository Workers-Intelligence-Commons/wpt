"""Engram memory: embeddings of the last
tokens' N-grams, read from hashed tables, added to the input of its layer's
attention through a learned gate. With engram_word, it also reads the word
so far: the tokens since the last one that starts a word (word_starts), at
most engram_word of them, hashed into tables of their own.

The hash is multiplicative-XOR, as DeepSeek describes it; DeepSeek does not
publish its constants, so HASH_MULTIPLIERS are WPT's. Each (order, head)
pair has its own table, of a distinct prime size.
"""

import math
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

from .carry import Tail
from .layers import CONV_KERNEL, EPS, ShortConv

# odd constants below 2^32, one per hash head (WPT's own): with table sizes
# below 2^31, every product stays inside 64-bit integers
HASH_MULTIPLIERS = (2654435761, 2246822519, 3266489917, 668265263, 374761393, 2870177453, 3624381961, 1597334677,
                    2034339539, 3337309187, 1181783497, 4022958977, 2479686631, 1013904223, 1664525143, 2891336453)


def canonical_ids(decode, vocab_size) -> torch.Tensor:
    """Each token id's canonical id: tokens whose decoded text is the same
    after NFKC normalization and lowercasing share the smallest of their
    ids; a token that is not whole UTF-8 text, or is empty, keeps its own.
    decode: list of ids -> bytes."""
    first, ids = {}, []
    for token in range(vocab_size):
        try:
            text = decode([token]).decode("utf-8")
        except UnicodeDecodeError:
            text = ""
        ids.append(first.setdefault(unicodedata.normalize("NFKC", text).lower(), token) if text else token)
    return torch.tensor(ids, dtype=torch.long)


def word_starts(decode, vocab_size) -> torch.Tensor:
    """(vocab_size + 1,) bool: whether each token id starts a word, its text
    beginning with whitespace; the last entry, the padding id before the text,
    starts one too, and so does a token with no text, such as END.
    decode: list of ids -> bytes."""
    def starts_word(token):
        try:
            text = decode([token])
        except (ValueError, KeyError, IndexError):
            return True
        return not text or text[:1].isspace()
    starts = [starts_word(token) for token in range(vocab_size)]
    return torch.tensor(starts + [True], dtype=torch.bool)


def primes_from(start, count) -> list[int]:
    """The count smallest primes at or above start."""
    found, n = [], max(start, 2)
    while len(found) < count:
        if all(n % p for p in range(2, math.isqrt(n) + 1)):
            found.append(n)
        n += 1
    return found


class Grams:
    """The hashed tables of the last tokens' N-grams (and with engram_word
    the word so far) and their lookup, for a module that reads them:
    Engram, MemoryHead. _grams(config) makes them on the module."""

    def _grams(self, config):
        """Makes the tables on self (an nn.Module); returns the width of a lookup's rows side by side."""
        self.order, heads = config.engram_order, config.engram_heads
        if heads > len(HASH_MULTIPLIERS):
            raise ValueError(f"model config: engram_heads is at most {len(HASH_MULTIPLIERS)}")
        self.pad = config.vocab_size  # the canonical id of the tokens before the window
        self.word, self.heads = config.engram_word, heads
        self.reach = max(self.order, self.word) - 1  # the earlier ids a lookup reads
        self.sizes = primes_from(config.engram_table_size, (self.order - 1 + (self.word > 0)) * heads)
        if self.word:  # by canonical id (canonical ids keep a token's leading whitespace); set from the vocabulary
            self.register_buffer("starts", torch.arange(config.vocab_size + 1) == config.vocab_size)
        self.tables = nn.ModuleList(nn.Embedding(size, config.engram_dim) for size in self.sizes)
        return len(self.sizes) * config.engram_dim

    def lookup(self, canonical, earlier):
        """(B, T) canonical ids -> e_t (B, T, tables * row width). earlier:
        the reach ids before them (B, reach), the padding id where the text
        has not started."""
        T, rows, table, reach = canonical.shape[1], [], 0, self.reach
        known = torch.cat([earlier, canonical], 1)
        back_ids = lambda back: known[:, reach - back:reach - back + T]
        for n in range(2, self.order + 1):
            gram = [(back_ids(back), None) for back in range(n - 1, -1, -1)]
            for head in range(self.heads):
                rows.append(self.tables[table](self._hashed(gram, head, self.sizes[table])))
                table += 1
        if self.word:  # token t - back is in the word so far when no token after it, up to t, starts a word
            inside, kept = torch.ones_like(canonical, dtype=torch.bool), []
            for back in range(self.word):
                kept.append((back_ids(back), inside))
                inside = inside & ~self.starts[back_ids(back)]
            for head in range(self.heads):
                rows.append(self.tables[table](self._hashed(kept[::-1], head, self.sizes[table])))
                table += 1
        return torch.cat(rows, -1)

    @staticmethod
    def _hashed(gram, head, size):
        """The table row of each place: the ids of gram, oldest first, folded into one index by the head's
        multiplier; an id whose mask is False is left out."""
        index = torch.zeros_like(gram[0][0])
        for ids, mask in gram:
            folded = ((index * HASH_MULTIPLIERS[head]) ^ ids) % size
            index = folded if mask is None else torch.where(mask, folded, index)
        return index

    def passes_on(self):
        """Its last reach canonical ids (the pad id before the text)."""
        return {"ids": Tail(self.reach, lambda empty: empty.fill_(self.pad))}


class Engram(nn.Module, Grams):
    def __init__(self, config):
        super().__init__()
        D = config.d_model
        width = self._grams(config)
        self.value = nn.Linear(width, D, bias=False)  # W_V
        self.key = nn.Linear(width, D, bias=False)    # W_K
        self.hidden_norm, self.key_norm, self.value_norm = (nn.RMSNorm(D, eps=EPS) for _ in range(3))
        self.conv = ShortConv(D, kernel=CONV_KERNEL, dilation=self.order)
        nn.init.zeros_(self.conv.conv.weight)  # the module starts as nothing

    def forward(self, hidden, canonical, sequence):
        """hidden (B, T, D) -> Y (B, T, D), what Engram adds to it.
        sequence: where these tokens sit (sequence.py), which gives the
        earlier ids and convolution inputs."""
        e = self.lookup(canonical, sequence.before(self, "ids", canonical))
        scale = hidden.shape[-1] ** -0.5
        a = torch.sigmoid((self.hidden_norm(hidden) * self.key_norm(self.key(e))).sum(-1, keepdim=True) * scale)
        V = a * self.value(e)
        normed = self.value_norm(V)
        return F.silu(self.conv(normed, sequence.before(self.conv, "inputs", normed))) + V


class MemoryHead(nn.Module, Grams):
    """The memory head (ModelConfig.memory_head, of rank r): scores added
    to the output head's, read from the last tokens' N-grams (and with
    engram_word the word so far) alone, through tables of its own: the
    rows e, a code c = RMSNorm(P e) of width r, the scores W₂ c. The
    output head's log-probabilities have a rank of at most the width
    plus one; these add up to r more, where the memory says what comes
    next, such as the end of a word already started. W₂ starts at zero,
    so the model starts as it would without it."""

    def __init__(self, config):
        super().__init__()
        width, r = self._grams(config), config.memory_head
        self.down = nn.Linear(width, r, bias=False)  # P
        self.norm = nn.RMSNorm(r, eps=EPS)
        self.out = nn.Linear(r, config.vocab_size, bias=False)  # W₂
        nn.init.zeros_(self.out.weight)

    def code(self, canonical, sequence):
        """(B, T) canonical ids at their place in sequence -> c (B, T, r)."""
        return self.norm(self.down(self.lookup(canonical, sequence.before(self, "ids", canonical))))

    def scores(self, code):
        """c (..., r) -> the scores it adds (..., vocab_size), in FP32."""
        return self.out(code).float()
