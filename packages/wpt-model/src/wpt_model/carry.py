"""What a layer passes on to later tokens, said once per module. Every module that reads earlier tokens
has passes_on(): {name: what}, each one of

    Tail(steps, fill)  the last `steps` time steps of a value each token
                       has: a window layer's keys and values, Engram's
                       convolution inputs and canonical ids, the tokens of
                       In-Place TTT's unfinished chunk; before the text,
                       fill's value
    Entries()          one entry per token, every one kept: an exact
                       layer's keys and values
    Fold()             a running value that changes at some tokens only:
                       In-Place TTT's sum of chunk updates since the
                       document began
    State()            a value every token rewrites: a Gated DeltaNet's
                       matrices; segments carry it, a split window and
                       the generation cache cannot

Training's places (sequence.py: a window in segments, or split across
processes) carry these from one part of a window to the next, and the
generation cache (cache.py) keeps them from one call to the next; both read
what comes before the text, what a pass leaves (follow), what it leaves
when each process holds one slice (across), and how to take tokens back
(undo) from here.
"""

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class Tail:
    """The last `steps` time steps of a value each token has (B, T, ...).
    fill(zeros) gives the steps before the text from zeros of their shape;
    zeros when None."""
    steps: int
    fill: Callable | None = None

    def start(self, x, rows, steps=None):
        """What comes before the text, for rows rows of values like x:
        `steps` steps of it (all of the tail's by default)."""
        empty = x.new_zeros(rows, self.steps if steps is None else steps, *x.shape[2:])
        return empty if self.fill is None else self.fill(empty)

    def follow(self, earlier, x):
        """The tail once x's steps follow the tail earlier: a tensor of its
        own, so that holding it holds neither x nor earlier whole."""
        if 0 < self.steps <= x.shape[1]:
            return x[:, x.shape[1] - self.steps:].clone()
        return torch.cat([earlier.to(x.dtype), x], 1)[:, -self.steps:].clone()

    def share(self, x):
        """What one process's slice x hands the others: its last steps (all
        of it when it is shorter than the tail)."""
        return x[:, max(0, x.shape[1] - self.steps):]

    def across(self, earlier, shares, rank):
        """(what comes before slice rank, what the last slice leaves), given
        earlier, the tail before the first slice, and shares (world, B, m,
        ...), every slice's share in order. The same operations on every
        process: only the place read depends on rank."""
        found = torch.cat([earlier.to(shares.dtype), *shares], 1)
        return found.narrow(1, rank * shares.shape[2], self.steps), found[:, -self.steps:]

    def undo(self, before, new, kept):
        """The tail once the first kept[b] of row b's new steps follow the
        tail before them (left)."""
        return self.left(torch.cat([before, new], 1), before.shape[1], kept)

    def left(self, table, earlier, counts):
        """What a pass leaves of table (B, earlier + n, ...), a tail of
        `earlier` steps and then the pass's n steps, once row b's first
        counts[b] steps are read: each row's last min(steps, earlier + n)
        steps, the steps before its text filled. A tail may hold fewer than
        `steps` steps while the text is shorter (generation's cache keeps no
        steps before every row's text); what it lacks is before the text."""
        size = min(self.steps, table.shape[1])
        if size > earlier:  # the tail grows: the steps it lacks are before the text
            table = torch.cat([self.start(table, len(table), size - earlier), table], 1)
            earlier = size
        index = (earlier - size) + counts[:, None] + torch.arange(size, device=table.device)
        return table[torch.arange(len(table), device=table.device)[:, None], index]

    def whole(self, table, n):
        """table (B, m + n, ...), m <= steps earlier steps and then n, with
        the steps it lacks before the text filled in front: (B, steps + n,
        ...), for a reader that takes exactly `steps` earlier steps."""
        missing = self.steps + n - table.shape[1]
        return table if missing <= 0 else torch.cat([self.start(table, len(table), missing), table], 1)


@dataclass(frozen=True)
class Entries:
    """One entry per token, token p's at row p; every one is kept. Taking
    tokens back needs nothing: an entry past a row's tokens is never read,
    and is written again when the row reaches it."""


@dataclass(frozen=True)
class Fold:
    """A running value (B, K) that a pass changes at some of its tokens,
    each change an element of x (B, n, 2 + K): the offset of the token,
    within the pass, after which it applies; r, 1 when the value starts
    over from zero first, else 0; and d, what is then added. Before the
    text, zeros (FP32)."""

    def start(self, x, rows):
        return torch.zeros(rows, x.shape[-1] - 2, dtype=torch.float32, device=x.device)

    def follow(self, earlier, x):
        """The value after every change of x, in order."""
        value = earlier.float()
        for element in x.unbind(1):
            value = self.step(value, element[:, 1:2], element[:, 2:])
        return value

    def step(self, value, restart, change):
        """The value (B, K) after one change: restart (B, 1) and change (B,
        K) are the change's r and d, given apart."""
        return torch.addcmul(change.float(), value, 1 - restart.float())

    def share(self, x):
        return x

    def across(self, earlier, shares, rank):
        values = [earlier.float()]
        for x in shares:
            values.append(self.follow(values[-1], x))
        return torch.stack(values[:-1])[rank], values[-1]

    def undo(self, before, new, kept):
        """The value once only the changes at row b's first kept[b] tokens
        follow before."""
        applied = (new[..., 0] < kept[:, None]).to(new.dtype)[..., None]
        return self.follow(before, torch.cat([new[..., :1], new[..., 1:] * applied], -1))


@dataclass(frozen=True)
class State:
    """A value (B, K) that every token rewrites, in a way no sum of changes
    states (a Gated DeltaNet's matrices, delta.py). A pass reads it, then
    gives the value its last token leaves by a second call, x (B, 1, K + 1):
    the value, then the number of tokens the pass read. A segment passes it
    on; the generation cache keeps it when every row read all of the pass's
    tokens. Before the text, zeros (FP32). A window split across processes
    cannot carry it, since a slice's value needs every slice before it, nor
    can the cache take tokens back from it. The pass gives each row's value
    at its own last token, so rows of different lengths read in one pass."""

    def start(self, x, rows):
        return torch.zeros(rows, x.shape[-1] - 1, dtype=torch.float32, device=x.device)

    def follow(self, earlier, x):
        return x[:, -1, :-1].float()

    def share(self, x):
        raise ValueError("a value every token rewrites cannot be carried across processes: run the window whole "
                         "or in segments")

    def across(self, earlier, shares, rank):
        self.share(shares)

    def can_undo(self, new, kept) -> bool:
        """Whether undo(before, new, kept) can restore the state after kept[b]
        tokens: always when one state per token was kept (shape[1] > 1), else
        only when every row keeps all tokens of the pass or none."""
        kept = kept.to(new.device)
        if new.shape[1] > 1:
            return bool(((kept >= 0) & (kept <= new.shape[1])).all())
        return bool(((kept == new[:, -1, -1]) | (kept == 0)).all())

    def undo(self, before, new, kept):
        """The value once row b's first kept[b] tokens are read: any count when
        each token's state was saved (shape[1] > 1), else only when each row
        keeps all the pass's tokens, or none (then the value before the pass).
        Inside a CUDA graph's capture, where the host cannot read the GPU, the
        check is an assertion on the device."""
        kept = kept.to(new.device)
        none = kept == 0
        if new.shape[1] > 1:
            rows = torch.arange(len(kept), device=new.device)
            return torch.where(none[:, None], before, new[rows, (kept - 1).clamp(min=0), :-1].float())
        whole = ((kept == new[:, -1, -1]) | none).all()
        if new.is_cuda and torch.cuda.is_current_stream_capturing():
            torch._assert_async(whole, "a value every token rewrites cannot be taken back to an earlier token")
        elif not bool(whole):
            raise ValueError("a value every token rewrites cannot be taken back to an earlier token: read every "
                             "row's tokens in full, one length per pass, or undo the whole pass")
        return torch.where(none[:, None], before, self.follow(before, new))


def described(module, name):
    """What module's passes_on() says it passes on under name."""
    found = module.passes_on().get(name)
    if found is None:
        raise KeyError(f"{type(module).__name__} passes on no {name!r}")
    return found

