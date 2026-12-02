"""The jobs WPT sends the freight, each one program the freight runs on a
snapshot (docs/api/freight.md): the entry of a request's code is one of
CORPUS, VOCABULARY and MEASURE, a function that takes no argument and
talks to the freight on its standard input and output
(wpt_corpus.exchange).

    corpus       the parts of a corpus, one after the other, each written as texts (wpt_corpus.writing)
    vocabulary   a vocabulary learned from a sample of the plain texts (wpt_corpus.vocabulary)
    measure      the bytes per token of the vocabulary of the input `vocabulary`, on a sample of the plain texts

Each part, and the sample of a vocabulary or a measure, is chosen by WPT's
rule (wpt_corpus.parts.shares) from its settings: kinds, shares [{tag,
share}], alpha and bytes (None: no limit). A part leaves out every text an
earlier part of the same job took (wpt_corpus.parts.part).

The settings of each:

    corpus       {parts: [{name, kinds, shares, alpha, bytes, tokens}], shard_bytes}: tokens is the size in
                 tokens the bytes were reckoned from, which the job does not read; shard_bytes, the bytes of
                 content a text file holds (wpt_corpus.writing.SHARD_BYTES when none)
    vocabulary   {shares, alpha, bytes, vocab_size}
    measure      {shares, alpha, bytes}

What each answers with `done`, which the delivery note keeps as its
result:

    corpus       {parts: [what each part holds, in order (wpt_corpus.writing.PartWriter.finish)],
                 tables {licenses, notices}: the paths of those files}
    vocabulary   {sha256, size, tokenizer_version, bytes_per_token, measure, selection}
    measure      {sha256 (of the vocabulary file), bytes_per_token, texts, bytes, measured, selection}

The jobs keep no state of their own: what a part took stays in the job's
store, and the files they write go to the freight as they are made. So
the same answers make the same calls, which is how the freight resumes a
job.
"""

import hashlib
import re
import sys

from wpt_tokenizer import Tokenizer

from . import exchange
from .measure import Sample
from .parts import shares
from .parts.balance import ALPHA
from .parts.part import Part
from .vocabulary import FILE, learn
from .writing import KINDS, SHARD_BYTES, Credits, PartWriter

CORPUS = "wpt_corpus.jobs:corpus"
VOCABULARY = "wpt_corpus.jobs:vocabulary"
MEASURE = "wpt_corpus.jobs:measure"
PLAIN = "plain"
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")  # a part's name, which names its folder
PART = {"name", "kinds", "shares", "alpha", "bytes", "tokens"}
SAMPLE = {"shares", "alpha", "bytes"}
INPUT = "vocabulary"  # the measure's one input
BATCH = 4096  # texts read at a time


def corpus():
    """The corpus job."""
    sys.exit(exchange.run(corpus_job))


def vocabulary():
    """The vocabulary job."""
    sys.exit(exchange.run(vocabulary_job))


def measure():
    """The measure job."""
    sys.exit(exchange.run(measure_job))


def _settings(settings: dict, allowed: set, what: str):
    if set(settings) - allowed:
        raise ValueError(f"no setting {', '.join(sorted(set(settings) - allowed))}: {what} takes "
                         f"{', '.join(sorted(allowed))}")


def corpus_job(freight) -> dict:
    """Fill each part of the settings, in order, and write it: what the job answers."""
    settings = freight.settings
    _settings(settings, {"parts", "shard_bytes"}, "a corpus")
    shard_bytes = settings.get("shard_bytes", SHARD_BYTES)
    if not isinstance(shard_bytes, int) or isinstance(shard_bytes, bool) or shard_bytes < 1:
        raise ValueError(f"shard_bytes is a whole number above 0: {shard_bytes!r}")
    parts = settings.get("parts") or []
    names = [one.get("name") for one in parts]
    if not parts or any(not isinstance(one, str) or not NAME.fullmatch(one) for one in names):
        raise ValueError(f"a corpus has parts, each named by 1 to 64 letters, digits, _ or -: {names!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"a corpus names a part twice: {', '.join(names)}")
    credits, made = Credits(), []
    for at, one in enumerate(parts):
        _settings(one, PART, "a part")
        writer = PartWriter(freight, one["name"], credits, shard_bytes)
        part = Part(freight, one["name"], names[:at], KINDS, writer.take)
        said = shares.take(part, one.get("kinds"), one.get("shares"), one.get("bytes"), one.get("alpha", ALPHA))
        made.append(writer.finish(said))
        if at < len(parts) - 1:
            part.keep()
        freight.log(f"{one['name']}: {made[-1]['items']['texts']:,} texts, {made[-1]['plain_bytes']:,} bytes of plain "
                    f"text, {made[-1]['items_bytes']:,} of conversations and tasks")
    return {"parts": made, "tables": credits.write(freight)}


def _sample(freight, settings: dict) -> tuple[list[dict], dict]:
    """(the plain texts the sample takes, in order, what the rule said of itself)."""
    if settings.get("bytes") is None:
        raise ValueError("a sample has a size in bytes")
    chosen = []
    part = Part(freight, "sample", [], [PLAIN], chosen.extend)
    said = shares.take(part, [PLAIN], settings.get("shares"), settings["bytes"], settings.get("alpha", ALPHA))
    return chosen, said


def _texts(freight, chosen: list[dict]):
    """The content of each item chosen, in order, read BATCH at a time."""
    for start in range(0, len(chosen), BATCH):
        yield from freight.contents([[one["id"], one["revision"], one["piece"]] for one in chosen[start:start + BATCH]])


def vocabulary_job(freight) -> dict:
    """Learn a vocabulary from the sample and write vocabulary.json: what the job answers."""
    settings = freight.settings
    _settings(settings, SAMPLE | {"vocab_size"}, "a vocabulary")
    if settings.get("vocab_size") is None:
        raise ValueError("a vocabulary has a vocab_size")
    chosen, said = _sample(freight, settings)
    data, result = learn(_texts(freight, chosen), settings["vocab_size"])
    freight.write(FILE, data)
    return {**result, "selection": said}


def measure_job(freight) -> dict:
    """Measure the bytes per token of the vocabulary of the input INPUT on the sample: what the job answers."""
    settings = freight.settings
    _settings(settings, SAMPLE, "a measure")
    if INPUT not in freight.inputs:
        raise ValueError(f"a measure measures the vocabulary of its input {INPUT}, which the request names none of")
    data = freight.input(INPUT, FILE)
    tokenizer = Tokenizer.from_bytes(data)
    chosen, said = _sample(freight, settings)
    sample = Sample()
    for content in _texts(freight, chosen):
        sample.add(content)
    return {"sha256": hashlib.sha256(data).hexdigest(), **sample.measure(tokenizer), "selection": said}
