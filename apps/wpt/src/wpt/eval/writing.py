"""What the model writes after many prompts, and the progress of a test's
long parts.

written() asks the model (context.model.written, wpt_worker.evaluation.written)
for ROWS prompts at a time, side by side in one generation cache, the
longest first so that the prompts of one call have close lengths: each
pass then writes one token for every row of the call, where writing them
one prompt at a time took one pass per token of each prompt. A sampled row
draws from its own seed (seed_of), so what it writes does not depend on the
other prompts asked, beyond the rounding of a pass that reads them beside
it.

Progress logs a line each time another tenth of a long part's items is
done, with the seconds since it began, so that a slow run can be projected
from its first lines.
"""

import hashlib
import time

ROWS = 256  # prompts written side by side in one call: the passes of a call are ROWS times fewer


class Progress:
    """Logs, through the run's record, how much of `total` items of a test's
    part `what` is done: a line at each tenth passed, at most one per
    call of add."""

    def __init__(self, context, what: str, total: int):
        self.log, self.total = context.telemetry.log, total
        self.what = f"{context.name}: {what}" if context.name else what
        self.done = self.tenths = 0
        self.started = time.monotonic()

    def add(self, count: int):
        self.done += count
        tenths = 10 if not self.total else self.done * 10 // self.total
        if tenths > self.tenths:
            self.tenths = tenths
            self.log(f"{self.what}: {self.done:,} of {self.total:,} after {time.monotonic() - self.started:.0f} s")


def seed_of(*names) -> int:
    """A seed made of names (a test's seed, an item's id, a row's number):
    the same names give the same seed, whatever else is written."""
    return int.from_bytes(hashlib.sha256(":".join(str(one) for one in names).encode()).digest()[:8], "big") >> 1


def written(context, prompts: list[list[int]], steps: int, seeds: list[int] | None = None, *, temperature=None,
            top_k=None, stops=(), what: str = "writing") -> list[list[int]]:
    """The tokens the model writes after each of prompts: at most steps, a
    row ending at the first of stops it writes, that token included; the
    likeliest each time when seeds is None, otherwise drawn as wpt chat
    samples (temperature, top_k), prompt i from seeds[i]."""
    order = sorted(range(len(prompts)), key=lambda number: (-len(prompts[number]), number))
    found, progress = [None] * len(prompts), Progress(context, what, len(prompts))
    for start in range(0, len(order), ROWS):
        part = order[start:start + ROWS]
        tokens = context.model.written([prompts[number] for number in part], steps,
                                       None if seeds is None else [seeds[number] for number in part],
                                       temperature=temperature, top_k=top_k, stops=list(stops))
        for number, one in zip(part, tokens):
            found[number] = one
        progress.add(len(part))
    return found
