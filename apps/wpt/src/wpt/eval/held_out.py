"""The held-out text every test of real text reads, read once per run
(docs/evaluation.md, "The held-out text").

    read_by_this_test(context)  the held-out text's source when the test running now read it
    texts(context)     the texts measured: the held-out part wpt.eval.corpus finds (the model's
                       corpus's, or the one --held-out-from names), each text with its share,
                       language, tokens in the model's vocabulary and bytes, cut into chunks
                       of CHUNK_BYTES
    reader(context)    its chunks, measured as the tests ask for them: every figure of
                       wpt_worker.evaluation.MEASURES of every token of a chunk, its texts read
                       from their start in windows of the model's context
    reading(context, chunk_ids)          those chunks' tokens measured (every chunk when None)
    read_held_out(context, figures)      a test's scores on the fixed set of CHUNKS chunks every
                                         test of the held-out text shares (wpt.eval.sets)
    counted_in_bits(reading, vocab_size) each token's loss in bits and bytes, and the fields of a
                                         score in bits per byte: how every test counts bits per byte
    long_enough(text, tokens)            whether a text holds that many tokens in any vocabulary

Both are kept in context.shared, so the tests of one run read the texts
once and each chunk once.

The tests of the held-out text read CHUNKS chunks of 64 KiB, about 8 MiB
or 2.6 million tokens of a vocabulary of 16,384 entries (read in windows
of 4.4 million tokens, from their texts' start), picked once by a
fixed seed, one of each share and language first. Bits per byte varies
from chunk to chunk by 0.58 (one standard deviation, measured for a 32M
model on the 1,002 chunks of the held-out part: from 0.9 to 3.4 for 98% of
them), so 128 chunks give it an error of about 0.05, under 3% of that
model's 1.86; four times as many would only halve that error. Two
models are compared on the same chunks, where the chunks' own difficulty
cancels in the gap.

The texts form one stream of bytes, in the order of their document ids. Chunk n is
bytes n CHUNK_BYTES to (n + 1) CHUNK_BYTES of that stream, and a token
belongs to the chunk of its first byte: chunks are the items two models
are paired on, whatever their vocabularies, since both read the same
bytes. A run reads the windows of the texts that hold the chunks asked
for, each text read from its start, so a token's context is the same
whichever chunks are read.

Each text is read as training reads a document: END, its tokens, the END
that closes it, in windows of block_size + 1 tokens from its first token,
each starting on the last token of the window before it. A token's
position is how many tokens of its window come before it (1 for the token
right after END).
"""

import math
import tempfile
from dataclasses import dataclass

import numpy as np

from wpt_corpus.files import DockFiles
from wpt_corpus.shards import read_verified, shard_file
from wpt_tokenizer import Tokenizer

from .corpus import held_out_part
from .sets import published_spread, read
from .text import language
from .writing import Progress

CHUNK_BYTES = 1 << 16  # bytes of the stream a chunk holds
CALL_TOKENS = 1 << 16  # tokens sent to the model in one call, about
READ_BY = "held_out_read_by"  # context.shared: the names of the tests of the run that read the held-out text
CHUNKS = 128  # the chunks every test of the held-out text reads: the module's docstring
MOST_BYTES_PER_TOKEN = 8  # long_enough's bound: a vocabulary's tokens hold fewer bytes than this on average


@dataclass
class Text:
    id: str
    share: str
    language: str
    tokens: np.ndarray  # its tokens, the END that closes it last
    bytes: np.ndarray  # the bytes each token decodes to alone
    start: int  # the place of its first byte in the stream


@dataclass
class Texts:
    texts: list
    source: dict  # what the texts are, which a result records: {"kind": "held-out part", "delivery", "start": the
    # start model whose corpus it is or None, "named": whether --held-out-from named the delivery}
    total_bytes: int


def token_bytes(tokenizer, tokens: np.ndarray) -> np.ndarray:
    """The bytes each token stands for, decoded alone: none for END."""
    unique, where = np.unique(tokens, return_inverse=True)
    sizes = np.array([len(tokenizer.decode([int(one)])) for one in unique], dtype=np.int64)
    return sizes[where.reshape(-1)]


def byte_sizes(tokenizer) -> np.ndarray:
    """token_bytes of every token of the vocabulary, by id: indexed by a text's tokens, it gives their bytes
    with one decoding of each token for every text."""
    return token_bytes(tokenizer, np.arange(tokenizer.vocab_size, dtype=np.int64))


def _from_part(context) -> Texts:
    """The texts of the held-out part wpt.eval.corpus names in the model's tokens: decoded with the
    tokenizer they were made with and made again with the model's when it is another."""
    key, part, made_with, start = held_out_part(context)
    rows = []
    with tempfile.TemporaryDirectory(prefix="wpt-eval-held-out-") as folder:
        files = DockFiles(context.dock, folder)
        for shard in part["shards"]:
            rows += read_verified(files, shard)
            files.release(shard_file(shard))
    found = {}
    for tokens, _, document, pool, _ in rows:
        found.setdefault(document, (pool, np.asarray(tokens, dtype=np.int64)))  # a document repeated comes once
    texts, at, sizes_of = [], 0, byte_sizes(context.tokenizer)
    for document in sorted(found):
        pool, tokens = found[document]
        written = made_with.decode([int(one) for one in tokens if one != Tokenizer.END])
        if made_with is not context.tokenizer:
            tokens = np.array(context.tokenizer.encode(written) + [Tokenizer.END], dtype=np.int64)
        sizes = sizes_of[tokens]
        texts.append(Text(document, pool, language(written.decode("utf-8", "replace")), tokens, sizes, at))
        at += int(sizes.sum())
    source = {"kind": "held-out part", "delivery": key, "start": start, "named": context.held_out_from is not None}
    return Texts(texts, source, at)


def texts(context) -> Texts:
    """The texts the model is measured on (the module's docstring), read once a run; the test running now
    (context.name) is counted among those that read them."""
    if "texts" not in context.shared:
        context.shared["texts"] = _from_part(context)
    context.shared.setdefault(READ_BY, set()).add(context.name)
    return context.shared["texts"]


def read_by_this_test(context) -> dict | None:
    """The source of the held-out text (Texts.source) when the test running now read it, else None."""
    return context.shared["texts"].source if context.name in context.shared.get(READ_BY, ()) else None


@dataclass
class Reading:
    """Every token measured, as parallel arrays: its text (index into texts), its window (a number for each window
    read), its chunk, its position in its window, its token id, its bytes, and each figure of MEASURES; texts: the
    Texts read."""
    texts: Texts
    text: np.ndarray
    window: np.ndarray
    chunk: np.ndarray
    position: np.ndarray
    token: np.ndarray
    bytes: np.ndarray
    loss: np.ndarray
    rank: np.ndarray
    entropy: np.ndarray
    top_probability: np.ndarray
    block_size: int
    chunks: int  # the chunks measured

    def chunk_items(self, values: np.ndarray, weights: np.ndarray, mask=None) -> dict:
        """{chunk id: [sum of values, sum of weights]} over the tokens mask keeps (every token when None)."""
        return _items(self.chunk, [f"chunk:{n}" for n in range(int(self.chunk.max()) + 1 if len(self.chunk) else 0)],
                      values, weights, mask)

    def text_items(self, values: np.ndarray, weights: np.ndarray, mask=None) -> dict:
        """{"text:" and the text's id: [sum of values, sum of weights]} over the tokens mask keeps (every token
        when None)."""
        return _items(self.text, [f"text:{one.id}" for one in self.texts.texts], values, weights, mask)


def _items(groups: np.ndarray, names: list, values: np.ndarray, weights: np.ndarray, mask) -> dict:
    """{names[group]: [sum of values, sum of weights]} over the tokens mask keeps, for each group holding one."""
    keep = np.ones(len(values), bool) if mask is None else mask
    kept = groups[keep]
    sums = np.bincount(kept, weights=values[keep], minlength=len(names))
    totals = np.bincount(kept, weights=weights[keep], minlength=len(names))
    present = np.bincount(kept, minlength=len(names)) > 0
    return {names[n]: [float(sums[n]), float(totals[n])] for n in np.nonzero(present)[0]}


def counted_in_bits(reading: Reading, vocab_size: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """How every test counts bits per byte: (each token's loss in bits, the bytes it decodes to alone, none for
    END, and the fields of a score in bits per byte over every token: unit, better, chance, log2 of the
    vocabulary's size per token, what a model that learned nothing gives, and spread, the validation loss's seed
    spread in bits per byte). A score in bits per byte is the sum of its tokens' bits over the sum of their
    bytes; the END that closes a text counts its loss with no byte."""
    bits = reading.loss / math.log(2)
    sizes = reading.bytes.astype(np.float64)
    total = sizes.sum()
    chance = len(bits) * math.log2(vocab_size) / total if total else None
    spread = published_spread("bits per byte", "loss", len(bits) / total if total else None)
    return bits, sizes, {"unit": "bits per byte", "better": "lower", "chance": chance, "spread": spread}


def windows_of(length: int, block_size: int) -> list[tuple[int, int]]:
    """(start, end) of the windows of a text read as `length` tokens (END first): block_size + 1 tokens from 0,
    block_size, ..., the last one shorter, each starting on the last token of the one before it. A window after a
    text's first starts mid-text, without END: a model that leans on END at position 0, as one trained with every
    window opening on it does, loses more there."""
    return [(start, min(start + block_size + 1, length)) for start in range(0, length - 1, block_size)]


COLUMNS = ("text", "window", "chunk", "position", "token", "bytes", "loss", "rank", "entropy", "top_probability")


class Reader:
    """The held-out text (or the texts found, what naming them in the run's lines), measured chunk by chunk as
    the tests ask for chunks: the windows that hold
    a chunk's tokens (the module's docstring), each window measured once a run, whichever chunk asked for it
    first, and every token it holds kept for every test of the run."""

    def __init__(self, context, found: Texts, what: str = "the held-out text"):
        self.context, self.texts, self.what = context, found, what
        self.block = context.model.config.block_size
        self.windows = []  # (text number, start, end) of every window holding a measured token
        self.chunk_windows = {}  # chunk number -> the windows holding its tokens
        self.stratum = {}  # chunk number -> (share, language) of the text of its first token
        self.streams = []  # per text: (stream, sizes, chunk of each token), None when it holds no measured token
        self.measured = {}  # window -> {column: array} of the measured tokens it holds
        for number, text in enumerate(found.texts):
            stream = np.concatenate([[Tokenizer.END], text.tokens])
            sizes = np.concatenate([[0], text.bytes])
            offsets = text.start + np.concatenate([[0], np.cumsum(sizes)[:-1]])  # each token's first byte
            chunk = offsets // CHUNK_BYTES
            wanted = np.ones(len(chunk), dtype=bool)
            wanted[0] = False  # the first END has no loss
            if not wanted.any():
                self.streams.append(None)
                continue
            self.streams.append((stream, sizes, chunk, wanted))
            for n in np.unique(chunk[wanted]):
                self.stratum.setdefault(int(n), (text.share, text.language))
            for start, end in windows_of(len(stream), self.block):
                keep = wanted[start + 1:end]
                if not keep.any():
                    continue
                for n in np.unique(chunk[start + 1:end][keep]):
                    self.chunk_windows.setdefault(int(n), []).append(len(self.windows))
                self.windows.append((number, start, end))

    def units(self) -> list[tuple[str, tuple]]:
        """(chunk id, its stratum) of every chunk."""
        return [(f"chunk:{n}", self.stratum[n]) for n in sorted(self.chunk_windows)]

    def measure(self, chunk_ids) -> None:
        """Measure the windows of these chunks not measured yet, sent about CALL_TOKENS tokens at a time."""
        needed = {w for one in chunk_ids for w in self.chunk_windows[int(one.split(":")[1])]} - set(self.measured)
        pending, pending_tokens = [], 0
        progress = Progress(self.context, f"reading the windows of {self.what}", len(needed))

        def send():
            figures = self.context.model.measures([window for window, _ in pending])
            progress.add(len(pending))
            for (_, meta), measured in zip(pending, figures):
                number, window, start, end = meta
                stream, sizes, chunk, kept = self.streams[number]
                keep = kept[start + 1:end]
                count = int(keep.sum())
                one = {"text": np.full(count, number), "window": np.full(count, window),
                       "chunk": chunk[start + 1:end][keep], "position": np.arange(1, end - start)[keep],
                       "token": stream[start + 1:end][keep], "bytes": sizes[start + 1:end][keep]}
                for name in ("loss", "rank", "entropy", "top_probability"):
                    one[name] = np.asarray(measured[name])[keep]
                self.measured[window] = one

        for window in sorted(needed):
            number, start, end = self.windows[window]
            stream = self.streams[number][0]
            pending.append(([int(one) for one in stream[start:end]], (number, window, start, end)))
            pending_tokens += end - start
            if pending_tokens >= CALL_TOKENS:
                send()
                pending, pending_tokens = [], 0
        if pending:
            send()

    def reading(self, chunk_ids=None) -> "Reading":
        """The Reading of these chunks (every chunk when None), measuring those not measured yet."""
        ids = [f"chunk:{n}" for n in sorted(self.chunk_windows)] if chunk_ids is None else list(chunk_ids)
        self.measure(ids)
        numbers = {int(one.split(":")[1]) for one in ids}
        windows = sorted({w for n in numbers for w in self.chunk_windows[n]})
        joined = {name: (np.concatenate([self.measured[w][name] for w in windows]) if windows else np.zeros(0))
                  for name in COLUMNS}
        keep = np.isin(joined["chunk"], list(numbers)) if windows else np.zeros(0, bool)
        kinds = {"loss": np.float64, "entropy": np.float64, "top_probability": np.float64}
        columns = {name: joined[name][keep].astype(kinds.get(name, np.int64)) for name in COLUMNS}
        return Reading(self.texts, **columns, block_size=self.block, chunks=len(numbers))


def reader(context) -> Reader:
    """The Reader, made once a run."""
    key, found = ("reader",), texts(context)
    if key not in context.shared:
        context.shared[key] = Reader(context, found)
    return context.shared[key]


def reading(context, chunk_ids=None) -> Reading:
    """Every token of these chunks (all of them when None), measured (the module's docstring)."""
    return reader(context).reading(chunk_ids)


def read_held_out(context, figures):
    """Read the fixed set of CHUNKS chunks every test of the held-out text shares (wpt.eval.sets.read):
    figures(reading) gives the test's scores. (scores, the reading, the set's summary)."""
    found = reader(context)
    last = {}

    def scored(ids):
        last["reading"] = found.reading(ids)
        return figures(last["reading"])

    scores, summary = read(context, found.units(), found.measure, scored, count=CHUNKS, key="held_out")
    return scores, last["reading"], summary


def long_enough(text, tokens: int) -> bool:
    """Whether the text holds at least that many tokens in any vocabulary whose tokens hold fewer than
    MOST_BYTES_PER_TOKEN bytes on average: decided on its bytes, so every model picks the same texts."""
    return int(text.bytes.sum()) >= tokens * MOST_BYTES_PER_TOKEN


def bits(nats):
    return np.asarray(nats) / math.log(2)


def in_calls(call, windows: list[list[int]], tokens: int = CALL_TOKENS, progress=None) -> list:
    """call(windows) for windows sent a group of about `tokens` tokens at a time, the answers in order;
    progress (wpt.eval.writing.Progress), when given, counts the windows answered."""
    found, group, size = [], [], 0
    for window in windows:
        group.append(window)
        size += len(window)
        if size >= tokens:
            found += call(group)
            if progress is not None:
                progress.add(len(group))
            group, size = [], 0
    if group:
        found += call(group)
        if progress is not None:
            progress.add(len(group))
    return found
