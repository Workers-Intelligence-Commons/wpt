"""How many bytes of plain text a token of a vocabulary stands for
(docs/tokenizer.md, "Bytes per token"), which the vocabulary job measures
on its sample and the measure job (wpt_corpus.jobs.measure) on a sample of
its own, for a vocabulary that holds no measure.

    Sample               a bounded, evenly spread part of the plain texts fed to it, a block at a time
    Sample.add(content)  one more text
    Sample.measure(tokenizer)   {bytes_per_token, texts, bytes, measured: {bytes, tokens}}

A Sample cuts each text into blocks of about BLOCK bytes, each ending where
the tokenizer's chunks always break (wpt_formats.plain.boundary), so a
block's tokens are those it has within its text. It keeps every block whose
number, counted over every text fed, is a multiple of its stride, the
stride doubling whenever the blocks kept pass BUDGET bytes: what it keeps
spreads evenly over the bytes fed, in proportion to them, and the same
texts in the same order keep the same blocks. Bytes per token is the bytes
fed over the tokens they make as plain texts: the tokens of the kept
blocks scaled to every byte fed, and the end of a document after each
text. 64 MiB of blocks puts it within a fraction of a percent of what the
whole of a large sample gives.
"""

from wpt_formats.plain import boundary

BUDGET = 64 * 1024 * 1024  # the most bytes of blocks a Sample keeps
BLOCK = 64 * 1024  # about how many bytes a block holds


def blocks(data: bytes, size: int = BLOCK):
    """data in runs of about size bytes, each ending where the tokenizer's chunks always break (a run with no such
    place within size bytes runs on to the next one, or to the end)."""
    at = 0
    while at < len(data):
        end = at + size
        while end < len(data):
            cut = boundary(data[at:end], data[at - 1] if at else None)
            if cut:
                end = at + cut
                break
            end += size
        yield data[at:end]
        at = end


class Sample:
    """A bounded, evenly spread part of the plain texts fed to it (the module's docstring)."""

    def __init__(self, budget: int = BUDGET, block: int = BLOCK):
        self.budget, self.block = budget, block
        self.kept, self.kept_bytes, self.stride, self.number = {}, 0, 1, 0
        self.texts = self.bytes = 0

    def add(self, content: bytes):
        self.texts += 1
        self.bytes += len(content)
        for piece in blocks(content, self.block):
            if self.number % self.stride == 0:
                self.kept[self.number] = piece
                self.kept_bytes += len(piece)
                while self.kept_bytes > self.budget and len(self.kept) > 1:
                    self.stride *= 2
                    for number in [one for one in self.kept if one % self.stride]:
                        self.kept_bytes -= len(self.kept.pop(number))
            self.number += 1

    def measure(self, tokenizer) -> dict:
        """{bytes_per_token (rounded to 4 places), texts, bytes, measured: {bytes, tokens} of the kept blocks}.
        ValueError when no byte was fed."""
        if not self.bytes:
            raise ValueError("no byte of plain text to measure a vocabulary on")
        tokens = sum(len(tokenizer.encode(piece)) for piece in self.kept.values())
        made = tokens * self.bytes / self.kept_bytes + self.texts  # every byte's tokens, and END after each text
        return {"bytes_per_token": round(self.bytes / made, 4), "texts": self.texts, "bytes": self.bytes,
                "measured": {"bytes": self.kept_bytes, "tokens": tokens}}
