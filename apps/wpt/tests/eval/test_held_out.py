"""The held-out text every test of real text reads (wpt.eval.held_out), on
texts small enough to work out by hand: which tokens a split reads, in
which windows, in which chunks, each split read once a run; and the
figures bits_per_byte gives from that reading."""

import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import pytest

from wpt.eval import BUILT_IN, Context
from wpt.eval import held_out
from wpt.eval.held_out import Text, Texts, reading, split_of, token_bytes
from wpt_tokenizer import Tokenizer

END = Tokenizer.END
BYTES = Tokenizer([])  # no merge: a token is a byte


class OneBitEach:
    """A model whose every token costs one bit, and which keeps the windows it was asked to read."""

    def __init__(self, block_size):
        self.config = SimpleNamespace(block_size=block_size)
        self.windows = []

    def measures(self, windows):
        self.windows += windows
        return [{"loss": np.full(len(window) - 1, math.log(2)), "rank": np.ones(len(window) - 1, int),
                 "entropy": np.zeros(len(window) - 1), "top_probability": np.ones(len(window) - 1)}
                for window in windows]


def made(*documents, share="en"):
    """Texts of the documents, one after another in the stream."""
    found, at = [], 0
    for number, document in enumerate(documents):
        tokens = np.array(BYTES.encode(document.encode()) + [END])
        sizes = token_bytes(BYTES, tokens)
        found.append(Text(f"t-{number}", share, "en", tokens, sizes, at))
        at += int(sizes.sum())
    return Texts(found, {"kind": "made here"}, at)


def context_of(found, block_size, split, tmp_path, **fields):
    context = Context(tmp_path, OneBitEach(block_size), BYTES, "cpu", {}, "", split=split, **fields)
    context.shared["texts"] = found
    return context


def test_each_text_is_read_from_its_start_in_windows_of_the_model_s_context_each_token_once(tmp_path):
    split = split_of(0)  # every byte here is in chunk 0
    context = context_of(made("ab", "c€"), 3, split, tmp_path)
    read = reading(context)
    # END a b END, then END c and the three bytes of €, END: windows of 4 tokens, each starting on the last
    # token of the one before, the first END of each text never measured
    assert context.model.windows == [[END, 97, 98, END], [END, 99, 226, 130], [130, 172, END]]
    assert read.token.tolist() == [97, 98, END, 99, 226, 130, 172, END]
    assert read.position.tolist() == [1, 2, 3, 1, 2, 3, 1, 2] and read.bytes.tolist() == [1, 1, 0, 1, 1, 1, 1, 0]
    assert read.text.tolist() == [0, 0, 0, 1, 1, 1, 1, 1] and read.chunks == 1


def test_the_two_splits_read_every_token_once_by_the_chunk_of_its_first_byte(tmp_path, monkeypatch):
    monkeypatch.setattr(held_out, "CHUNK_BYTES", 4)
    found = made("abcdefghij", "€klmnopq", "rstuvwxyz0123")
    both = [reading(context_of(found, 5, split, tmp_path)) for split in ("dev", "test")]
    stream = np.concatenate([text.tokens for text in found.texts])
    offsets = np.concatenate([text.start + np.concatenate([[0], np.cumsum(text.bytes)[:-1]]) for text in found.texts])
    assert sum(len(read.token) for read in both) == len(stream)
    for read in both:
        assert all(split_of(int(chunk)) == read.split for chunk in read.chunk)
    # each token's chunk is its first byte's
    assert sorted(int(c) for read in both for c in read.chunk) == sorted((offsets // 4).tolist())
    assert {read.split for read in both if len(read.token)} == {"dev", "test"}  # 11 chunks: both splits have some


def test_each_split_is_read_once_and_kept_for_the_tests_of_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(held_out, "CHUNK_BYTES", 4)
    context = context_of(made("abcdefghij", "€klmnopq"), 5, "dev", tmp_path)
    dev = reading(context)
    read = len(context.model.windows)
    again = reading(context)
    assert len(context.model.windows) == read  # the same split: not read again
    assert again.token.tolist() == dev.token.tolist() and again.loss.tolist() == dev.loss.tolist()
    context.split = "test"
    test = reading(context)
    assert test.split == "test" and len(context.model.windows) > read
    assert not set(dev.chunk.tolist()) & set(test.chunk.tolist())


def test_chunks_read_in_batches_give_each_token_the_figures_of_one_pass_over_the_split(tmp_path, monkeypatch):
    monkeypatch.setattr(held_out, "CHUNK_BYTES", 4)
    found = made("abcdefghijklmnop", "€klmnopqrstu", "vwxyz0123456789")

    class ByPlace(OneBitEach):
        """Each token costs its place in its window, so a token read in another window would cost otherwise."""

        def measures(self, windows):
            self.windows += windows
            return [{"loss": np.arange(1, len(window), dtype=float), "rank": np.ones(len(window) - 1, int),
                     "entropy": np.zeros(len(window) - 1), "top_probability": np.ones(len(window) - 1)}
                    for window in windows]

    whole = Context(tmp_path, ByPlace(5), BYTES, "cpu", {}, "", split="dev")
    whole.shared["texts"] = found
    once = reading(whole)
    batched = Context(tmp_path, ByPlace(5), BYTES, "cpu", {}, "", split="dev")
    batched.shared["texts"] = found
    chunks = [one for one, _ in held_out.reader(batched).units()]
    reading(batched, chunks[::2])  # every other chunk first, then the rest
    again = reading(batched, chunks)
    for name in ("token", "loss", "position", "window", "chunk"):
        assert getattr(again, name).tolist() == getattr(once, name).tolist()


def test_bits_per_byte_is_every_measured_token_s_bits_over_the_text_s_bytes(tmp_path):
    spec = importlib.util.spec_from_file_location("bits_per_byte_under_test", BUILT_IN / "bits_per_byte.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    found = made("ab", "c€")
    found.texts[1].share = "fr"
    read = reading(context_of(found, 3, split_of(0), tmp_path))
    scores = {one.name: one for one in module.figures(read, BYTES.vocab_size)}
    # 8 tokens measured, one bit each, over the 6 bytes of "ab" and "c€"; END costs a bit and holds no byte
    assert scores["bits_per_byte"].value == pytest.approx(8 / 6)
    assert scores["bits_per_byte"].items == {"chunk:0": [8.0, 6.0]}
    assert scores["bits_per_byte.share.en"].value == pytest.approx(3 / 2)
    assert scores["bits_per_byte.share.fr"].value == pytest.approx(5 / 4)
    # chance: every token at log2 of the vocabulary's size
    assert scores["bits_per_byte"].chance == pytest.approx(8 * math.log2(BYTES.vocab_size) / 6)
    assert scores["end_of_text"].value == pytest.approx(math.log(2)) and scores["end_of_text"].items["chunk:0"][1] == 2
