"""Context curve: how the model's prediction of the held-out text gets
better with the tokens before it, the use of long context.

From the held-out reading (wpt.eval.held_out), bits per byte of the tokens
at each band of positions in their window, a position being how many
tokens of the text come before the token (1 right after the text starts):
1-16, 17-128, 129-1,024, 1,025-8,192 and 8,193-32,768, up to the model's
context. A model that uses its context gets lower figures in the later
bands; a stage of longer windows that taught nothing leaves its band no
better than the one before. Each band's gain is its bits per byte less
that of the band before, the same tokens' texts being of every length.
"""

import math

import numpy as np

from wpt.eval import Result
from wpt.eval.held_out import reading
from wpt.eval.scores import Score, from_items, paired

BY_SPLIT = True
BANDS = ((1, 16), (17, 128), (129, 1_024), (1_025, 8_192), (8_193, 32_768))


def bands(read) -> list:
    bits, sizes = read.loss / math.log(2), read.bytes.astype(np.float64)
    scores, items = [], []
    for low, high in BANDS:
        if low > read.block_size:
            break
        mask = (read.position >= low) & (read.position <= high)
        one = read.chunk_items(bits, sizes, mask)
        items.append(one)
        scores.append(from_items(f"context_curve.{low}-{high}", one, unit="bits per byte", better="lower",
                                 about=f"the tokens at positions {low} to {high} of their window"))
    for (low, high), before, after in zip(BANDS[1:], items, items[1:]):
        gap = paired(after, before)
        if gap is not None:
            scores.append(Score(f"context_curve.gain.{low}-{high}", gap["gap"], gap["error"], unit="bits per byte",
                                better="lower", chance=0.0,
                                about=f"bits per byte at {low}-{high} less the band before, on the chunks both hold"))
    return scores


def run(context) -> Result:
    read = reading(context)
    scores = bands(read)
    lines = ["Bits per byte of the held-out text by the position of each token in its window (how many tokens of "
             "its text come before it), and each band's gain over the band before (below 0: the context helps).", "",
             "| positions | bits per byte | error |", "| --- | --- | --- |"]
    lines += [f"| {one.name.split('context_curve.')[1]} | {one.value:.4f} | {one.error or 0:.4f} |" for one in scores
              if one.value is not None]
    return Result({"split": read.split, "figures": {one.name: one.value for one in scores}}, "\n".join(lines),
                  tuple(scores))
