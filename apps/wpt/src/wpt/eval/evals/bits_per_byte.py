"""Bits per byte: how well the model predicts texts no training read
(local prediction), on the held-out text (wpt.eval.held_out): the
held-out part of the corpus delivery wpt.eval.corpus names, the same for
every model. For a fine-tuned model, it measures what it forgot of plain
text.

Bits per byte is the nats of every token counted, over ln 2, over the bytes
those tokens decode to: a token's bytes are those of tokenizer.decode on it
alone (none for END), so the bytes counted are every byte of the texts of
the held-out text, the same for two vocabularies, and two models of
different vocabularies on the same held-out text are compared. The loss of
each END that closes a text is counted, with no byte: the model pays for
not knowing where a text ends. Each text is read from its start, in
windows of the model's context.

Scores, each over the chunks of 64 KiB of the held-out text it is paired
on:

- bits_per_byte, its chance (log2 of the vocabulary's size per token,
  what a model that learned nothing gives) and its error from the spread
  between chunks;
- the same for each share's tag, each language (wpt.eval.text.language:
  fr, en, other) and each band of token frequency (the tokens' ranks
  among the measured tokens' commonest: 1-100, 101-1,000, 1,001-10,000,
  past 10,000), as diagnostics; the bands depend on the vocabulary, so
  they compare models of one vocabulary only;
- end_of_text: the mean loss in nats of the END that closes each text, how
  well the model knows where a document ends;
- nats_per_token, for models of one vocabulary.

It reads the fixed set of CHUNKS chunks every test of the held-out text
shares (wpt.eval.held_out.read_held_out): 128 chunks of 64 KiB, about 2.6
million tokens read in windows of 4.4 million, give bits per byte an error of about 0.05, under 3% of a
32M model's 1.86, its chunks varying by 0.58 from one to the next; four
times as many would only halve that error (wpt.eval.held_out). The scores'
seed spread is the validation loss's (wpt.eval.sets.published_spread).
"""

import math

import numpy as np

from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.held_out import read_held_out
from wpt.eval.scores import from_items
from wpt.eval.sets import described, published_spread

BANDS = ((1, 100), (101, 1_000), (1_001, 10_000), (10_001, None))  # ranks of tokens by frequency, from 1


def frequency_ranks(tokens: np.ndarray) -> np.ndarray:
    """Each token's rank among the token ids by how often they occur in tokens (1: the commonest)."""
    ids, counts = np.unique(tokens, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    rank_of = np.empty(len(ids), dtype=np.int64)
    rank_of[order] = np.arange(1, len(ids) + 1)
    return rank_of[np.searchsorted(ids, tokens)]


def figures(read, vocab_size: int) -> list:
    """The scores of the module's docstring from a held-out reading."""
    bits = read.loss / math.log(2)
    sizes = read.bytes.astype(np.float64)
    chance = None
    if sizes.sum():
        chance = len(bits) * math.log2(vocab_size) / sizes.sum()
    common = {"unit": "bits per byte", "better": "lower", "chance": chance}
    spread = published_spread("bits per byte", "loss", len(bits) / sizes.sum() if sizes.sum() else None)
    parts = {**common, "diagnostic": True}
    scores = [from_items("bits_per_byte", read.chunk_items(bits, sizes), about="the whole held-out text",
                         spread=spread, **common)]
    shares = [text.share for text in read.texts.texts]
    languages = [text.language for text in read.texts.texts]
    share_of = np.array([shares[number] for number in read.text]) if len(read.text) else np.array([])
    language_of = np.array([languages[number] for number in read.text]) if len(read.text) else np.array([])
    for share in sorted(set(shares)):
        scores.append(from_items(f"bits_per_byte.share.{share or 'none'}",
                                 read.chunk_items(bits, sizes, share_of == share),
                                 about=f"the texts of the share {share or '(none)'}", **parts))
    for language in sorted(set(languages)):
        scores.append(from_items(f"bits_per_byte.language.{language}",
                                 read.chunk_items(bits, sizes, language_of == language),
                                 about=f"the texts in {language}", **parts))
    ranks = frequency_ranks(read.token) if len(read.token) else read.token
    for low, high in BANDS:
        mask = (ranks >= low) & ((ranks <= high) if high else True)
        scores.append(from_items(f"bits_per_byte.frequency.{low}-{high or 'up'}", read.chunk_items(bits, sizes, mask),
                                 about=f"the tokens ranked {low} to {high or 'past'} by frequency (one vocabulary "
                                       "only)", **parts))
    ends = read.token == Tokenizer.END
    scores.append(from_items("end_of_text", read.chunk_items(read.loss, np.ones(len(bits)), ends), unit="nats",
                             better="lower", chance=math.log(vocab_size), spread=published_spread("nats", "loss"),
                             about="the loss of the END that closes each text"))
    scores.append(from_items("nats_per_token", read.chunk_items(read.loss, np.ones(len(bits))), unit="nats",
                             better="lower", chance=math.log(vocab_size), spread=published_spread("nats", "loss"),
                             about="one vocabulary only"))
    return scores


def run(context) -> Result:
    scores, read, summary = read_held_out(context, lambda one: figures(one, context.model.config.vocab_size))
    whole = scores[0]
    source = read.texts.source
    data = {"held_out": source, "chunks": read.chunks, "tokens": int(len(read.loss)),
            "bytes": int(read.bytes.sum()), "block_size": read.block_size,
            "texts": len(set(read.text.tolist())), "reading": summary,
            "figures": {one.name: one.value for one in scores}}
    if not data["bytes"]:
        return Result(data, "The held-out text holds nothing: nothing measured.", tuple(scores))
    start = source.get("start")
    what = f"the held-out part of corpus delivery {source.get('delivery')}" + (
        "" if start is None else f", the corpus of the start model {start['model']} (weights sha256 "
                                 f"{start['sha256']})")
    lines = [f"{data['texts']:,} texts of {what} ({read.chunks:,} chunks of 64 KiB, "
             f"{data['bytes']:,} bytes, {data['tokens']:,} tokens): {whole.value:.4f} ± {whole.error or 0:.4f} bits "
             f"per byte (chance {whole.chance:.2f}). {described(summary)}", "", "| part | bits per byte | error |", "| --- | --- | --- |"]
    lines += [f"| {one.name} | {one.value:.4f} | {one.error or 0:.4f} |" for one in scores[1:] if one.value is not None]
    return Result(data, "\n".join(lines), tuple(scores))
