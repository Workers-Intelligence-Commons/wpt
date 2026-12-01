"""Own context: whether the model uses *this* text to predict how it goes
on, and how far back, on the held-out texts (wpt.eval.held_out).

From each of up to TEXTS texts of the split with at least SHORTEST tokens,
the continuation is its CONTINUATION tokens after a prefix of p tokens (p
its length less the continuation, at most LONGEST and within the model's
context). The continuation's bits per byte is measured after:

- its true prefix (true);
- the prefix of another text of the same split, its first p tokens
  (swapped): the gain swapped - true says how much the model draws from
  this very text rather than from text in general;
- the last k tokens of its true prefix, for each k of CUTS below p
  (truncated): the gain truncated - true says how far back the context
  still helps;
- nothing but the start of a document (none).

Each gain is paired text by text ([bits of the continuation in the variant
less in the true one, its bytes]), so what the continuation itself costs
cancels; chance is 0, a model that reads only its last tokens.
"""

import math

import numpy as np

from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.held_out import CHUNK_BYTES, in_calls, split_of, texts
from wpt.eval.scores import from_items

BY_SPLIT = True
TEXTS = 200
CONTINUATION = 256
SHORTEST = 512 + CONTINUATION
LONGEST = 4096
CUTS = (64, 512, 4096)


def chosen(found, split: str, block_size: int) -> list:
    """(text, p) of up to TEXTS texts of the split, each long enough, in the texts' order."""
    picked = []
    for text in found.texts:
        if len(text.tokens) < SHORTEST or split_of(text.start // CHUNK_BYTES) != split:
            continue
        p = min(len(text.tokens) - CONTINUATION, LONGEST, block_size - CONTINUATION - 1)
        if p >= 512:
            picked.append((text, p))
        if len(picked) == TEXTS:
            break
    return picked


def variants(picked) -> list[tuple[str, int, list[int]]]:
    """(variant, the text's number in picked, window) of every variant of every text."""
    found = []
    for number, (text, p) in enumerate(picked):
        prefix, continuation = text.tokens[:p].tolist(), text.tokens[p:p + CONTINUATION].tolist()
        other_text, _ = picked[(number + 1) % len(picked)]
        other = other_text.tokens[:p].tolist()
        found.append(("true", number, [Tokenizer.END] + prefix + continuation))
        found.append(("swapped", number, [Tokenizer.END] + other + continuation))
        found.append(("none", number, [Tokenizer.END] + continuation))
        for cut in CUTS:
            if cut < p:
                found.append((f"truncated_{cut}", number, prefix[-cut:] + continuation))
    return found


def figures(picked, windows, losses) -> list:
    """The scores from each variant's losses (losses: one array per window, in the order of windows)."""
    bits = {}
    for (variant, number, window), loss in zip(windows, losses):
        text, p = picked[number]
        tail = np.asarray(loss[-CONTINUATION:], dtype=np.float64) / math.log(2)
        sizes = text.bytes[p:p + CONTINUATION]
        bits[(variant, number)] = (float(tail.sum()), float(sizes.sum()))
    true = {number: bits[("true", number)] for number in range(len(picked))}
    scores = [from_items("own_context.true", {picked[n][0].id: list(true[n]) for n in true}, unit="bits per byte",
                         better="lower", about=f"bits per byte of {CONTINUATION} tokens after their true prefix")]
    for variant in ["swapped", "none"] + [f"truncated_{cut}" for cut in CUTS]:
        items = {picked[number][0].id: [bits[(name, number)][0] - true[number][0], true[number][1]]
                 for (name, number) in bits if name == variant}
        if items:
            scores.append(from_items(f"own_context.{variant}_gain", items, unit="bits per byte", better="higher",
                                     chance=0.0, about=f"bits per byte of the continuation, {variant} less true"))
    return scores


def run(context) -> Result:
    found = texts(context)
    picked = chosen(found, context.split, context.model.config.block_size)
    if not picked:
        return Result({"texts": 0}, f"No held-out text of this split holds {SHORTEST} tokens: nothing measured.")
    windows = variants(picked)
    losses = in_calls(context.model.losses, [window for _, _, window in windows])
    scores = figures(picked, windows, losses)
    lines = [f"{len(picked)} held-out texts: the bits per byte of {CONTINUATION} tokens after their true prefix, and "
             "how much more they cost after another text's prefix (swapped), after nothing (none), or after only "
             "the last k tokens of the true prefix (truncated): above 0, the model uses that part of its context.",
             "", "| | bits per byte | error |", "| --- | --- | --- |"]
    lines += [f"| {one.name} | {one.value:.4f} | {one.error or 0:.4f} |" for one in scores if one.value is not None]
    return Result({"texts": len(picked), "split": context.split, "figures": {one.name: one.value for one in scores}},
                  "\n".join(lines), tuple(scores))
