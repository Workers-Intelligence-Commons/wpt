"""The fixed texts the tests of fixed_depot_texts and fixed_written_texts read: sets of texts kept in the
repository's data/eval-texts/, outside every corpus, the same for every model whatever corpus it learned
from (docs/evaluation.md, "Fixed texts").

    rows(name, file=None)            the JSON objects of the set's .jsonl files (of that file only when given)
    measured(context, fixed, source, group)
                                     the result of a test that reads every text of fixed: bits per byte on
                                     the whole set, and by language and by group as diagnostics

Each text is read as the held-out text is (wpt.eval.held_out): END, its tokens, the END that closes it, in
windows of the model's context from its start, and bits per byte is counted the same way
(wpt.eval.held_out.counted_in_bits). Two models are paired text by text: a score's items are the texts.
"""

import json
from dataclasses import dataclass

import numpy as np

from wpt_orders import Orders, OrderError
from wpt_tokenizer import Tokenizer

from . import EvalError, Result
from .held_out import Reader, Text, Texts, byte_sizes, counted_in_bits
from .scores import from_items
from .sets import described, read


@dataclass(frozen=True)
class Fixed:
    id: str
    language: str
    group: str  # the depot's domain, or the kind of a written text: what the diagnostics besides language split by
    text: str


def rows(name: str, file: str | None = None) -> list[dict]:
    """The JSON objects, one a line, of the .jsonl files of the set name (of the file named file only), files in
    the order of their names; EvalError when the checkout from the current folder up holds no such set or file."""
    try:
        found = Orders.find().eval_texts(name)
    except OrderError as error:
        raise EvalError(f"the fixed texts {name} cannot be read: {error}") from None
    if file is not None:
        if file not in found:
            raise EvalError(f"the fixed texts {name} hold no file {file}")
        found = {file: found[file]}
    return [{**json.loads(line), "file": one} for one, data in found.items()
            for line in data.decode("utf-8").split("\n") if line.strip()]


def _texts(context, fixed: list[Fixed], source: dict) -> Texts:
    """The texts in the model's tokens, each closed by END, one stream of bytes in the order of fixed."""
    texts, at, sizes_of = [], 0, byte_sizes(context.tokenizer)
    for one in fixed:
        tokens = np.array(context.tokenizer.encode(one.text.encode("utf-8")) + [Tokenizer.END], dtype=np.int64)
        sizes = sizes_of[tokens]
        texts.append(Text(one.id, one.group, one.language, tokens, sizes, at))
        at += int(sizes.sum())
    return Texts(texts, source, at)


def _figures(reading, vocab_size: int, group: str) -> list:
    """bits_per_byte over every text, then bits_per_byte.language.<language> and bits_per_byte.<group>.<value>
    as diagnostics; each score's items are its texts."""
    bits, sizes, fields = counted_in_bits(reading, vocab_size)
    parts = {**fields, "spread": None, "diagnostic": True}
    scores = [from_items("bits_per_byte", reading.text_items(bits, sizes), about="every text of the set", **fields)]
    for name, values in (("language", [one.language for one in reading.texts.texts]),
                         (group, [one.share for one in reading.texts.texts])):
        of_token = np.array(values)[reading.text] if len(reading.text) else np.array([])
        for value in sorted(set(values)):
            items = reading.text_items(bits, sizes, of_token == value)
            scores.append(from_items(f"bits_per_byte.{name}.{value}", items, about=f"the texts of {name} {value}",
                                     **parts))
    return scores


def measured(context, fixed: list[Fixed], source: dict, group: str) -> Result:
    """The result of reading every text of fixed (source: what the set is, which the result records; group: what
    Fixed.group holds, the name of its diagnostics)."""
    found = _texts(context, fixed, source)
    reader = Reader(context, found, what=f"the fixed texts {source['set']}")
    kept = {}

    def measure(ids):
        kept["reading"] = reader.reading()  # every text is read: ids are all of them

    scores, summary = read(context, [(f"text:{one.id}", (one.share, one.language)) for one in found.texts],
                           measure, lambda ids: _figures(kept["reading"], context.model.config.vocab_size, group))
    reading, whole = kept["reading"], scores[0]
    data = {"fixed_texts": source, "texts": len(found.texts), "tokens": int(len(reading.loss)),
            "bytes": int(reading.bytes.sum()), "block_size": reading.block_size, "reading": summary,
            "figures": {one.name: one.value for one in scores}}
    if not data["bytes"]:
        return Result(data, "The fixed texts hold nothing: nothing measured.", tuple(scores))
    lines = [f"{data['texts']:,} fixed texts {source['set']} ({data['bytes']:,} bytes, {data['tokens']:,} tokens): "
             f"{whole.value:.4f} ± {whole.error or 0:.4f} bits per byte (chance {whole.chance:.2f}). "
             f"{described(summary)}", "", "| part | bits per byte | error |", "| --- | --- | --- |"]
    lines += [f"| {one.name} | {one.value:.4f} | {one.error or 0:.4f} |" for one in scores[1:] if one.value is not None]
    return Result(data, "\n".join(lines), tuple(scores))
