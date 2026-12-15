"""Narrower rows for the rarer tokens of the one vocabulary table
(ModelConfig.table_bands), as adaptive input and adaptive softmax give
them (Baevski & Auli 2019, arXiv 1809.10853; Grave et al. 2017, arXiv
1609.04309), the table still shared between the input and the output.

The vocabulary is cut into bands of ids at edges, each a share of the
vocabulary: band 0 the ids below the first edge, band k the ids from edge
k on. A byte-pair vocabulary's ids follow its merges, and each merge joins
the most frequent pair left, so a later id is a rarer token
(docs/knowledge/vocabulary-tables.md, measured on one vocabulary: its
rarest half carries 8.7% of the tokens): the ids' order is the frequency's
order, with no count to keep. Band 0's rows have d_model numbers; band
k's rows have d_model / factor^k, and a matrix P_k (d_model, d_model /
factor^k) of the band maps them to d_model. The table the model reads is
made of them: band 0's rows as they are, then each band's rows times
P_k^T. So a rare token's embedding is P_k e, and its score h · P_k e is
(P_k^T h) · e: the same projection takes the hidden state down to score
the band's rows, the tie of adaptive input and adaptive softmax.

Banded is a parametrization of the output head's weight: head.weight is
that whole table (vocab_size, d_model), made again at each read, and every
part that reads the table (the embedding, the scores, the fused loss, the
multi-token prediction block, the drafter) reads it as it reads a plain
one. The head's own parameter holds band 0's rows; Banded holds the other
bands' rows and their projections. The table made costs vocab_size x
d_model numbers in memory while the model runs, as a plain one does: what
the bands save is parameters, held and trained, not the scores' work.

Band k's rows start as a plain row's numbers do (each uniform in ±1 /
sqrt(d_model), the output head's draw) and P_k's numbers at a standard
deviation of 1 / sqrt(d_model / factor^k), so a rare token's row starts
with the numbers of a common one's.
"""

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F


def edges(vocab_size: int, shares) -> list[int]:
    """[0, each share's id, vocab_size]: where each band starts, then the
    vocabulary's end; a share's id is share x vocab_size, rounded."""
    return [0, *(round(share * vocab_size) for share in shares), vocab_size]


def widths(d_model: int, bands: int, factor: int) -> list[int]:
    """Each band's row width: d_model / factor^k for band k of bands + 1."""
    return [d_model // factor ** k for k in range(bands + 1)]


def problems(vocab_size: int, d_model: int, shares, factor) -> list[str]:
    """Why these bands cannot cut that table, one sentence each."""
    if type(factor) is not int or factor < 2:
        return [f"table_factor {factor!r}: an integer of 2 or more, each band's rows that many times narrower"]
    found = []
    if any(not 0 < share < 1 for share in shares) or list(shares) != sorted(set(shares)):
        found.append(f"table_bands {list(shares)!r}: shares of the vocabulary above 0 and below 1, rising")
    else:
        cut = edges(vocab_size, shares)
        if any(b <= a for a, b in zip(cut, cut[1:])):
            found.append(f"table_bands {list(shares)!r} cut a vocabulary of {vocab_size} into a band with no id")
    if d_model % factor ** len(shares):
        found.append(f"d_model {d_model} must divide by table_factor^{len(shares)} ({factor ** len(shares)}), the "
                     "narrowest band's ratio")
    return found


def _exact(device_type):
    """A context in which matrix products keep their inputs' dtype: autocast off on a device that has it."""
    return torch.autocast(device_type, enabled=False) if device_type in ("cuda", "cpu", "xpu") else (
        contextlib.nullcontext())


class Banded(nn.Module):
    """A parametrization of the output head's weight (vocab_size,
    d_model): its own tensor band 0's rows, the table it gives every
    band's (the module's docstring)."""

    def __init__(self, config):
        super().__init__()
        D, cut = config.d_model, edges(config.vocab_size, config.table_bands)
        self.edges = cut
        wide = widths(D, len(config.table_bands), config.table_factor)[1:]
        self.rows = nn.ParameterList(
            nn.Parameter(torch.empty(b - a, width).uniform_(-D ** -0.5, D ** -0.5))
            for a, b, width in zip(cut[1:], cut[2:], wide))
        self.projections = nn.ParameterList(nn.Parameter(torch.randn(D, width) * width ** -0.5) for width in wide)

    def forward(self, common):
        """(edges[1], d_model) band 0's rows -> (vocab_size, d_model) the table, in common's dtype; each band's
        rows through its projection in FP32, outside autocast."""
        with _exact(common.device.type):
            made = [F.linear(rows.float(), projection.float()).to(common.dtype)
                    for rows, projection in zip(self.rows, self.projections)]
        return torch.cat([common, *made], 0)

    def right_inverse(self, table):
        """The head's tensor of a whole table: its band 0's rows."""
        return table[:self.edges[1]]
