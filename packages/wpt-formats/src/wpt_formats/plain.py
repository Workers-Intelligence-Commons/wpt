"""A plain text as its tokens: the text's tokens followed by END, encoded
a block at a time (Encoder) so that a text of any size is never held whole.

Each block ends right before a line's first byte that is not whitespace, a
place where the tokenizer's chunks always break, so the tokens are those of
the whole text.
"""

import numpy as np
from wpt_tokenizer import END

WHITESPACE = b" \t\n\r\x0b\x0c"  # the bytes the tokenizer's chunks treat as whitespace (wpt_tokenizer)
WHITESPACE_BYTES = np.frombuffer(WHITESPACE, np.uint8)


def tokens(tokenizer, content: bytes | str) -> np.ndarray:
    """The tokens of a plain text, END after them, as uint32."""
    encoder = Encoder(tokenizer)
    encoder.feed(content)
    return np.concatenate([encoder.finish(), np.array([END], np.uint32)])


class Encoder:
    """The tokens of a plain text fed a part at a time (UTF-8 bytes or str):
    each part is encoded up to its last place where the tokenizer's chunks
    always break (boundary), so the tokens are those of the whole text, and
    only the bytes after that place are held, whatever the text's lines."""

    def __init__(self, tokenizer):
        self.tokenizer, self.pending, self.last, self.tokens = tokenizer, [], None, []

    def feed(self, value: bytes | str):
        data = value.encode("utf-8") if isinstance(value, str) else value
        if not data:
            return
        cut = boundary(data, self.last)
        if cut is None:
            self.pending.append(data)
        else:
            left = b"".join(self.pending) + data[:cut]
            if left:
                self.tokens.append(np.asarray(self.tokenizer.encode(left), np.uint32))
            self.pending = [data[cut:]]
        self.last = data[-1]

    def finish(self) -> np.ndarray:
        left = b"".join(self.pending)
        if left:
            self.tokens.append(np.asarray(self.tokenizer.encode(left), np.uint32))
        return np.concatenate(self.tokens) if self.tokens else np.zeros(0, np.uint32)


def boundary(data: bytes, last: int | None) -> int | None:
    """The last place of data, read right after the bytes that end with
    last (None at a text's start), where a byte that is not whitespace is
    followed by whitespace (WHITESPACE): the tokenizer's chunk of that byte
    ends there whatever follows, so the bytes before it encode as they would
    within the whole text. None for no such place."""
    spaces = np.isin(np.frombuffer(data, np.uint8), WHITESPACE_BYTES)
    found = np.flatnonzero(~spaces[:-1] & spaces[1:])
    if len(found):
        return int(found[-1]) + 1
    if last is not None and last not in WHITESPACE and spaces[0]:
        return 0
    return None
