"""The held-out text every test of real text reads, read once per run
(docs/evaluation.md, "The held-out text").

    texts(context)     the texts measured: the held-out part of the model's corpus (or of its
                       start's), each with its share, language, tokens and bytes, cut into
                       chunks of CHUNK_BYTES; NotMeasured when the corpus has none
    reading(context)   every figure of wpt_worker.evaluation.MEASURES of every token of the
                       texts of context.split, each text read from its start in windows of the
                       model's context

Both are kept in context.shared, so the tests of one run read the texts
once and the model once a split.

The texts form one stream of bytes, in the order of their document ids. Chunk n is
bytes n CHUNK_BYTES to (n + 1) CHUNK_BYTES of that stream, and a token
belongs to the chunk of its first byte: chunks are the items two models
are paired on, whatever their vocabularies, since both read the same
bytes. A chunk is of the dev split or of the test split by its number
(split_of); a run measures the tokens of its split's chunks only, reading
every text that holds one of them whole from its start, so a token's
context is the same in either split.

Each text is read as training reads a document: END, its tokens, the END
that closes it, in windows of block_size + 1 tokens from its first token,
each starting on the last token of the window before it. A token's
position is how many tokens of its window come before it (1 for the token
right after END).
"""

import hashlib
import math
import tempfile
from dataclasses import dataclass

import numpy as np

from wpt_corpus.files import DockFiles
from wpt_corpus.shards import read_verified, shard_file
from wpt_tokenizer import Tokenizer

from . import NotMeasured
from .corpus import held_out_part
from .text import language

CHUNK_BYTES = 1 << 16  # bytes of the stream a chunk holds
CALL_TOKENS = 1 << 16  # tokens sent to the model in one call, about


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
    source: dict  # what the texts are: {"kind": "held-out part", "delivery", "start"}, which a result records
    total_bytes: int


def split_of(chunk: int) -> str:
    """dev or test: by the first byte of the sha256 of the chunk's number, even for dev."""
    return "dev" if hashlib.sha256(f"chunk:{chunk}".encode()).digest()[0] % 2 == 0 else "test"


def token_bytes(tokenizer, tokens: np.ndarray) -> np.ndarray:
    """The bytes each token stands for, decoded alone: none for END."""
    unique, where = np.unique(tokens, return_inverse=True)
    sizes = np.array([len(tokenizer.decode([int(one)])) for one in unique], dtype=np.int64)
    return sizes[where.reshape(-1)]


def _from_part(context) -> Texts:
    key, part, start = held_out_part(context)
    rows = []
    with tempfile.TemporaryDirectory(prefix="wpt-eval-held-out-") as folder:
        files = DockFiles(context.dock, folder)
        for shard in part["shards"]:
            rows += read_verified(files, shard)
            files.release(shard_file(shard))
    found = {}
    for tokens, _, document, pool, _ in rows:
        found.setdefault(document, (pool, np.asarray(tokens, dtype=np.int64)))  # a document repeated comes once
    texts, at = [], 0
    for document in sorted(found):
        pool, tokens = found[document]
        sizes = token_bytes(context.tokenizer, tokens)
        written = context.tokenizer.decode([int(one) for one in tokens if one != Tokenizer.END])
        texts.append(Text(document, pool, language(written.decode("utf-8", "replace")), tokens, sizes, at))
        at += int(sizes.sum())
    source = {"kind": "held-out part", "delivery": key, "start": start}
    return Texts(texts, source, at)


def texts(context) -> Texts:
    """The texts the model is measured on (the module's docstring); NotMeasured when there are none."""
    if "texts" not in context.shared:
        try:
            context.shared["texts"] = _from_part(context)
        except NotMeasured as error:
            raise NotMeasured(f"no held-out part in this corpus ({error})") from None
    return context.shared["texts"]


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
    split: str
    block_size: int
    chunks: int  # the chunks of the split measured

    def chunk_items(self, values: np.ndarray, weights: np.ndarray, mask=None) -> dict:
        """{chunk id: [sum of values, sum of weights]} over the tokens mask keeps (every token when None)."""
        keep = np.ones(len(values), bool) if mask is None else mask
        chunks = self.chunk[keep]
        top = int(chunks.max()) + 1 if len(chunks) else 0
        sums = np.bincount(chunks, weights=values[keep], minlength=top)
        totals = np.bincount(chunks, weights=weights[keep], minlength=top)
        present = np.bincount(chunks, minlength=top) > 0
        return {f"chunk:{n}": [float(sums[n]), float(totals[n])] for n in np.nonzero(present)[0]}


def windows_of(length: int, block_size: int) -> list[tuple[int, int]]:
    """(start, end) of the windows of a text read as `length` tokens (END first): block_size + 1 tokens from 0,
    block_size, ..., the last one shorter, each starting on the last token of the one before it."""
    return [(start, min(start + block_size + 1, length)) for start in range(0, length - 1, block_size)]


def reading(context) -> Reading:
    """Every token of the split's chunks, measured (the module's docstring)."""
    key = ("reading", context.split)
    if key in context.shared:
        return context.shared[key]
    found = texts(context)
    block = context.model.config.block_size
    columns = {name: [] for name in ("text", "window", "chunk", "position", "token", "bytes", "loss", "rank", "entropy",
                                     "top_probability")}
    chunks_seen = set()
    pending, pending_tokens, windows_read = [], 0, 0

    def send():
        measured = context.model.measures([window for window, _ in pending])
        for (_, meta), figures in zip(pending, measured):
            number, window, keep, positions, tokens, sizes, chunk = meta
            for name, values in (("text", np.full(keep.sum(), number)), ("window", np.full(keep.sum(), window)),
                                 ("chunk", chunk[keep]),
                                 ("position", positions[keep]), ("token", tokens[keep]), ("bytes", sizes[keep])):
                columns[name].append(values)
            for name in ("loss", "rank", "entropy", "top_probability"):
                columns[name].append(np.asarray(figures[name])[keep])

    for number, text in enumerate(found.texts):
        stream = np.concatenate([[Tokenizer.END], text.tokens])
        sizes = np.concatenate([[0], text.bytes])
        offsets = text.start + np.concatenate([[0], np.cumsum(sizes)[:-1]])  # each token's first byte
        chunk = offsets // CHUNK_BYTES
        inside = np.array([split_of(int(n)) == context.split for n in range(int(chunk.min()), int(chunk.max()) + 1)])
        wanted = inside[chunk - chunk.min()]
        wanted[0] = False  # the first END has no loss
        if not wanted.any():
            continue
        chunks_seen.update(int(n) for n in chunk[wanted])
        for start, end in windows_of(len(stream), block):
            keep = wanted[start + 1:end]
            if not keep.any():
                continue
            windows_read += 1
            meta = (number, windows_read, keep, np.arange(1, end - start), stream[start + 1:end], sizes[start + 1:end],
                    chunk[start + 1:end])
            pending.append(([int(one) for one in stream[start:end]], meta))
            pending_tokens += end - start
            if pending_tokens >= CALL_TOKENS:
                send()
                pending, pending_tokens = [], 0
    if pending:
        send()
    joined = {name: (np.concatenate(values) if values else np.zeros(0)) for name, values in columns.items()}
    result = Reading(found, joined["text"].astype(np.int64), joined["window"].astype(np.int64), joined["chunk"].astype(np.int64),
                     joined["position"].astype(np.int64), joined["token"].astype(np.int64),
                     joined["bytes"].astype(np.int64), joined["loss"].astype(np.float64),
                     joined["rank"].astype(np.int64), joined["entropy"].astype(np.float64),
                     joined["top_probability"].astype(np.float64), context.split, block, len(chunks_seen))
    context.shared[key] = result
    return result


def bits(nats):
    return np.asarray(nats) / math.log(2)


def in_calls(call, windows: list[list[int]], tokens: int = CALL_TOKENS) -> list:
    """call(windows) for windows sent a group of about `tokens` tokens at a time, the answers in order."""
    found, group, size = [], [], 0
    for window in windows:
        group.append(window)
        size += len(window)
        if size >= tokens:
            found += call(group)
            group, size = [], 0
    return found + (call(group) if group else [])
