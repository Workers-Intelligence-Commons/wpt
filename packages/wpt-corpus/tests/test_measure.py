"""Bytes per token, measured on a bounded part of the texts fed (wpt_corpus.measure)."""

import random

from wpt_formats.plain import tokens
from wpt_tokenizer import END, Tokenizer

from wpt_corpus.measure import Sample, blocks

WORDS = ["the", "fox", "jumps", "over", "a", "lazy", "dog", "def", "return", "(x)", "{", "}", "\n", "\n\n", "  "]
TOKENIZER = Tokenizer.train([" ".join(WORDS).encode() * 50], vocab_size=600)


def texts(count: int, seed: int = 7) -> list[bytes]:
    draw = random.Random(seed)
    return [" ".join(draw.choice(WORDS) for _ in range(draw.randint(10, 3000))).encode() for _ in range(count)]


def exact(found: list[bytes]) -> float:
    """Bytes per token of the texts as training makes their tokens: each text's tokens and END."""
    return sum(map(len, found)) / sum(len(tokens(TOKENIZER, one)) for one in found)


def test_a_text_s_blocks_make_its_own_tokens():
    # each block ends where the tokenizer's chunks always break, so measuring blocks counts the text's tokens
    for text in texts(20):
        cut = list(blocks(text, 256))
        assert b"".join(cut) == text and len(cut) > 1
        assert sum(len(TOKENIZER.encode(one)) for one in cut) == len(TOKENIZER.encode(text))


def test_texts_that_fit_the_budget_are_measured_exactly():
    found, sample = texts(40), Sample()
    for one in found:
        sample.add(one)
    measured = sample.measure(TOKENIZER)
    assert measured["bytes_per_token"] == round(exact(found), 4)
    assert (measured["texts"], measured["bytes"]) == (40, sum(map(len, found))) == (40, measured["measured"]["bytes"])
    assert END not in TOKENIZER.encode(found[0])


def test_more_texts_than_the_budget_keep_it_and_measure_close_to_every_byte():
    found = texts(400)
    sample = Sample(budget=40_000, block=512)
    for one in found:
        sample.add(one)
    measured = sample.measure(TOKENIZER)
    assert measured["measured"]["bytes"] <= 40_000 < measured["bytes"]
    assert abs(measured["bytes_per_token"] - exact(found)) / exact(found) < 0.02
    again = Sample(budget=40_000, block=512)
    for one in found:
        again.add(one)
    assert again.measure(TOKENIZER) == measured  # the same texts in the same order keep the same blocks
