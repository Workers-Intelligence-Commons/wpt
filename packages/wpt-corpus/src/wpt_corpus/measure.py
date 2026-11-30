"""How many bytes of plain text a token of a vocabulary stands for
(docs/tokenizer.md, "Bytes per token"), and the program wpt-measure, which
the freight runs to measure it for a vocabulary that holds no measure of
its own (docs/api/preparation.md).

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

wpt-measure takes one input, `vocabulary`, the folder of a vocabulary
delivery that holds vocabulary.json, and no setting. It prepares plain
texts only, weighs nothing and writes no file: it answers {sha256 (of the
vocabulary file), bytes_per_token, texts, bytes, measured}. It measures
every text at once, so a job cut short cannot go on: the program refuses a
start that resumes, and the freight starts the job over. An erasure that
reaches a text it read changes no measure that matters (on_erasure
"note").
"""

import hashlib
import sys
from pathlib import Path

from wpt_formats.plain import boundary
from wpt_tokenizer import Tokenizer

from . import channel
from .encoding import PLAIN

NAME = "wpt-measure"
VERSION = "1"  # raised whenever the same texts give another measure
BUDGET = 64 * 1024 * 1024  # the most bytes of blocks a Sample keeps
BLOCK = 64 * 1024  # about how many bytes a block holds
VOCABULARY = "vocabulary"  # the one input
FILE = "vocabulary.json"  # the vocabulary file of that input


class Failed(Exception):
    """The program cannot do its part: the reason goes to the freight."""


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


def wpt_measure():
    """The program wpt-measure."""
    sys.exit(run(sys.stdin.buffer, sys.stdout.buffer))


def run(stdin, stdout) -> int:
    """Answer the freight's messages read from stdin on stdout: the exit code."""
    def send(message: dict):
        channel.write(stdout, message)
        stdout.flush()

    try:
        first = channel.read(stdin, channel.CONTENT)
        if first is None:
            return 0
        data = _start(first[0])
        tokenizer = Tokenizer.from_bytes(data)
        send({"type": "ready", "name": NAME, "version": VERSION, "unit": None, "kinds": [PLAIN],
              "weighs": False, "on_erasure": "note"})
        sample = Sample()
        while (found := channel.read(stdin, channel.CONTENT)) is not None:
            message, content = found
            if message["type"] == "end":
                send({"type": "done", "result": {"sha256": hashlib.sha256(data).hexdigest(),
                                                 **sample.measure(tokenizer)}})
                return 0
            if message["type"] != "take":
                raise Failed(f"{NAME} weighs nothing and answers no {message['type']} message")
            if message.get("kind") != PLAIN:
                raise Failed(f"{NAME} measures plain texts only, not an item of kind {message.get('kind')}")
            sample.add(content)
            send({"type": "taken", "ref": message["ref"]})
        return 0  # the freight closed the channel before end: it wants nothing more
    except (Failed, channel.BadMessage, OSError, ValueError, KeyError) as error:
        send({"type": "failed", "reason": f"{type(error).__name__}: {error}"})
        return 1


def _start(start: dict) -> bytes:
    """The bytes of the vocabulary file the freight's start message names as the input VOCABULARY."""
    if start["type"] != "start":
        raise Failed(f"the first message is {start['type']}, not start")
    if start.get("resume"):
        raise Failed(f"{NAME} measures every text at once and cannot go on after a stop: start the job over")
    if start.get("settings"):
        raise Failed(f"no setting {', '.join(sorted(start['settings']))}: {NAME} takes none")
    folder = (start.get("inputs") or {}).get(VOCABULARY)
    if folder is None:
        raise Failed(f"{NAME} measures the vocabulary of its input {VOCABULARY}, which the request names none of")
    return (Path(folder) / FILE).read_bytes()
