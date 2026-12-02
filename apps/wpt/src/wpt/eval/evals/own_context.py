"""Own context: whether the model uses *this* text to predict how it goes
on, and how far back, on the held-out texts (wpt.eval.held_out).

From each of TEXTS held-out texts long enough for SHORTEST tokens in any
vocabulary (wpt.eval.held_out.long_enough), the same for every model, the
continuation is its CONTINUATION tokens after a prefix of p tokens (p
its length less the continuation, at most LONGEST and within the model's
context). The continuation's bits per byte is measured after:

- its true prefix (true);
- the prefix of another text of the held-out text, its first p tokens
  (swapped): the gain swapped - true says how much the model draws from
  this very text rather than from text in general;
- the last k tokens of its true prefix, for each k of CUTS below p
  (truncated): the gain truncated - true says how far back the context
  still helps;
- nothing but the start of a document (none).

Each gain is paired text by text ([bits of the continuation in the variant
less in the true one, its bytes]), so what the continuation itself costs
cancels; chance is 0, a model that reads only its last tokens. The texts
are picked once from those long enough, in the order drawn from a seed,
one of each share and language first (wpt.eval.sets); their seed spread
is taken as the validation loss's.

Why 64 texts: the gains vary by about 0.24 bits per byte from one text to
the next (measured on a 32M model: swapped 0.23, none 0.24, truncated at
64 tokens 0.19), so 64 texts give each an error of about 0.03, a tenth of
the swapped gain of that model (0.28); each text is read in up to six
windows of up to LONGEST + CONTINUATION tokens.
"""

import math

import numpy as np

from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.held_out import in_calls, long_enough, texts
from wpt.eval.scores import from_items
from wpt.eval.sets import described, published_spread, read

TEXTS = 64  # the module's docstring says why that many
CONTINUATION = 256
SHORTEST = 512 + CONTINUATION
LONGEST = 4096
CUTS = (64, 512, 4096)


def chosen(found, block_size: int) -> list:
    """(text, p) of every text long enough (long_enough), in the texts' order."""
    picked = []
    for text in found.texts:
        if not long_enough(text, SHORTEST):
            continue
        p = min(len(text.tokens) - CONTINUATION, LONGEST, block_size - CONTINUATION - 1)
        if p >= 512:
            picked.append((text, p))
    return picked


def variants(picked, numbers=None) -> list[tuple[str, int, list[int]]]:
    """(variant, the text's number in picked, window) of every variant of these texts (all when None); a text's
    swapped prefix is the next text's in picked."""
    found = []
    for number in range(len(picked)) if numbers is None else numbers:
        text, p = picked[number]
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


def measured(picked, windows, losses) -> dict:
    """{(variant, number): (bits of the continuation, its bytes)} from each variant's losses (one array per
    window, in the order of windows)."""
    bits = {}
    for (variant, number, window), loss in zip(windows, losses):
        text, p = picked[number]
        tail = np.asarray(loss[-CONTINUATION:], dtype=np.float64) / math.log(2)
        sizes = text.bytes[p:p + CONTINUATION]
        bits[(variant, number)] = (float(tail.sum()), float(sizes.sum()))
    return bits


def figures(picked, bits, numbers) -> list:
    """The scores of the texts numbers from their bits (measured)."""
    bits = {key: value for key, value in bits.items() if key[1] in set(numbers)}
    true = {number: bits[("true", number)] for number in numbers}
    tokens = len(true) * CONTINUATION
    spread = published_spread("bits per byte", "loss", tokens / sum(b for _, b in true.values()) if true else None)
    scores = [from_items("own_context.true", {picked[n][0].id: list(true[n]) for n in true}, unit="bits per byte",
                         better="lower", spread=spread,
                         about=f"bits per byte of {CONTINUATION} tokens after their true prefix")]
    for variant in ["swapped", "none"] + [f"truncated_{cut}" for cut in CUTS]:
        items = {picked[number][0].id: [bits[(name, number)][0] - true[number][0], true[number][1]]
                 for (name, number) in bits if name == variant}
        if items:
            scores.append(from_items(f"own_context.{variant}_gain", items, unit="bits per byte", better="higher",
                                     chance=0.0, spread=spread, about=f"bits per byte of the continuation, {variant} less true"))
    return scores


def run(context) -> Result:
    found = texts(context)
    picked = chosen(found, context.model.config.block_size)
    if not picked:
        return Result({"texts": 0}, f"No held-out text holds {SHORTEST} tokens: nothing measured.")
    number_of = {text.id: number for number, (text, _) in enumerate(picked)}
    bits = {}

    def measure(ids):
        windows = variants(picked, [number_of[one] for one in ids])
        if windows:
            bits.update(measured(picked, windows, in_calls(context.model.losses, [w for _, _, w in windows])))

    scores, summary = read(context, [(text.id, (text.share, text.language)) for text, _ in picked], measure,
                           lambda ids: figures(picked, bits, [number_of[one] for one in ids]), count=TEXTS)
    lines = [f"{summary['read']} held-out texts: the bits per byte of {CONTINUATION} tokens after their true prefix, and "
             "how much more they cost after another text's prefix (swapped), after nothing (none), or after only "
             "the last k tokens of the true prefix (truncated): above 0, the model uses that part of its context. "
             + described(summary), "", "| | bits per byte | error |", "| --- | --- | --- |"]
    lines += [f"| {one.name} | {one.value:.4f} | {one.error or 0:.4f} |" for one in scores if one.value is not None]
    return Result({"texts": summary["read"], "reading": summary, "figures": {one.name: one.value for one in scores}},
                  "\n".join(lines), tuple(scores))
