"""A vocabulary learned from plain texts, which the vocabulary job
(wpt_corpus.vocabulary_job) writes as its delivery.

Each text goes to the tokenizer's training as it comes
(wpt_tokenizer.Tokenizer.train, which reads its documents once, as a
stream, in the order given), and a bounded, evenly spread part of it is
kept to measure the vocabulary on (wpt_corpus.measure.Sample). The result
is vocabulary.json, the canonical vocabulary file, and {sha256, size,
tokenizer_version, bytes_per_token, measure}: bytes_per_token, how many
bytes of the sample a token of the vocabulary stands for, and measure,
what it was measured on (texts, bytes, and the bytes and tokens of the
blocks kept). The same texts in the same order give the same file and the
same measure.

    learn(texts, vocab_size)   (the vocabulary file's bytes, what it says of itself)
"""

import hashlib

from wpt_tokenizer import BASE_SIZE, Tokenizer
from wpt_tokenizer import VERSION as TOKENIZER_VERSION

from .measure import Sample

FILE = "vocabulary.json"


def learn(texts, vocab_size: int, chunking: str = "words") -> tuple[bytes, dict]:
    """(the vocabulary file, {sha256, size, tokenizer_version, bytes_per_token, measure}) learned from texts, an
    iterable of UTF-8 bytes, at vocab_size entries, cutting text into chunks by the rule chunking
    (wpt_tokenizer.CHUNKINGS). ValueError for a vocab_size under BASE_SIZE or no text."""
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < BASE_SIZE:
        raise ValueError(f"vocab_size is a whole number of at least {BASE_SIZE}: {vocab_size!r}")
    sample = Sample()

    def fed():
        for one in texts:
            sample.add(one)
            yield one

    tokenizer = Tokenizer.train(fed(), vocab_size, chunking=chunking)
    if not sample.texts:
        raise ValueError("no text to learn a vocabulary from: a vocabulary learns from at least one")
    data = tokenizer.to_bytes()
    measured = sample.measure(tokenizer)
    return data, {"sha256": hashlib.sha256(data).hexdigest(), "size": tokenizer.vocab_size,
                  "tokenizer_version": TOKENIZER_VERSION, "bytes_per_token": measured.pop("bytes_per_token"),
                  "measure": measured}
