"""The vocabulary's rows made from the rows of the tokens each merge joins.

A byte-pair vocabulary is an ordered list of merges: id 513 + i joins the
two tokens of merge i, each a byte (0 to 255) or an earlier merge. So a
row of the vocabulary's tables can be made from its two parts' rows, and a
vocabulary's first n entries are a vocabulary of their own, every later
token a combination of theirs.

A token's parts are combined as LEFT times the left part's row plus RIGHT
times the right one's (compose). LEFT² + RIGHT² = 1, so a token made of
parts whose rows are of one norm and far from parallel keeps that norm, and
LEFT ≠ RIGHT, so two tokens of the same parts in another order ("ab",
"ba") get different rows.

Two uses (wpt_training's next-token method, its settings parts_start,
parts_rows and parts_free):

- start_from_parts: at a model's start, each learned row turns toward its
  parts' combination, in merge order, so that the rows of a token and of
  its parts start close: the direction halfway between the combination's
  and the row's own random draw, at the drawn row's norm. The draw's half
  keeps rows apart that the parts alone would make equal or near, and the
  norm keeps the table's scale that of the usual start.
- Parts: a model whose rows from n on are not free. Its table keeps every
  row, the rows from n on equal to compose's combination of the first n
  (project), so the forward pass is the model's own and reads them as it
  reads any row; before each optimizer step the gradient of those rows is
  given to the rows they are made from (fold, the chain rule of
  rows[n:] = matrix @ rows[:n]) and set to zero, and after it they are
  made again (project). The free rows then learn from every token that
  contains them, and when the rows are freed (the model's free_table) each
  later row starts from its parts' trained rows, the model unchanged.
"""

import numpy as np
import torch

LEFT, RIGHT = 0.8, 0.6  # each part's weight in its token's row: LEFT² + RIGHT² = 1, and LEFT ≠ RIGHT
FIRST_MERGE = 513  # wpt_tokenizer: 0 to 255 the bytes, 256 END, 257 to 512 reserved, merges from 513


def compose(left, right):
    """A token's row from its two parts' rows."""
    return LEFT * left + RIGHT * right


def matrix(merges, vocab_size: int, free: int) -> torch.Tensor:
    """(vocab_size - free, free) float32: row t - free gives token t's row
    as a combination of the first free rows, each merge's row composed of
    its parts' (compose), the tokens under free their own rows. merges:
    (left, right) pairs, merge i making token FIRST_MERGE + i."""
    if not FIRST_MERGE <= free <= vocab_size:
        raise ValueError(f"the free rows ({free}) are at least the {FIRST_MERGE} that no merge makes and at most "
                         f"the vocabulary's {vocab_size}")
    if len(merges) < vocab_size - FIRST_MERGE:
        raise ValueError(f"{len(merges)} merges make no vocabulary of {vocab_size} tokens")
    made = np.zeros((vocab_size - free, free), dtype=np.float32)

    def row(token):
        if token < free:
            one = np.zeros(free, dtype=np.float32)
            one[token] = 1
            return one
        return made[token - free]

    for token in range(free, vocab_size):
        left, right = merges[token - FIRST_MERGE]
        made[token - free] = compose(row(left), row(right))
    return torch.from_numpy(made)


@torch.no_grad()
def start_from_parts(table: torch.Tensor, merges) -> None:
    """Turns each learned row of table (vocab_size, d), in merge order,
    halfway toward its parts' combination, at its own norm (the module's
    docstring)."""
    for token in range(FIRST_MERGE, table.shape[0]):
        left, right = merges[token - FIRST_MERGE]
        drawn = table[token].clone()
        parts = compose(table[left], table[right])
        direction = parts / parts.norm().clamp_min(1e-12) + drawn / drawn.norm().clamp_min(1e-12)
        table[token] = direction * (drawn.norm() / direction.norm().clamp_min(1e-12))


class Parts:
    """The rows from free on of tables (each (vocab_size, d), the same
    parameter once when the tables are tied) made from the first free
    (the module's docstring)."""

    def __init__(self, tables, merges, free: int):
        self.tables, self.free = tables, free
        self.matrix = matrix(merges, tables[0].shape[0], free).to(tables[0].device)
        self.project()

    @torch.no_grad()
    def project(self):
        for table in self.tables:
            table[self.free:] = (self.matrix @ table[:self.free].float()).to(table.dtype)

    @torch.no_grad()
    def fold(self):
        for table in self.tables:
            if table.grad is not None:
                grad = table.grad
                grad[:self.free] += (self.matrix.T @ grad[self.free:].float()).to(grad.dtype)
                grad[self.free:] = 0
