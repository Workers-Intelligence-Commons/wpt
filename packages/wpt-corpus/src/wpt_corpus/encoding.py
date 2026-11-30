"""One item of a corpus as its tokens (docs/data-selection.md, "Tokens at
training time"), through the model's formats (wpt_formats.render): a
plain text or a piece of one, its tokens and END; a conversation, the chat
format. A task is kept as one JSON line of tasks.jsonl, never a token file.

    tokens(tokenizer, kind, content)       a plain text's or a conversation's tokens, as an array
"""

import json

import numpy as np
from wpt_formats import CONVERSATION, PLAIN, TASK, render

__all__ = ["CONVERSATION", "PLAIN", "TASK", "tokens"]


def tokens(tokenizer, kind: str, content: bytes) -> np.ndarray:
    """The tokens of a plain text or a piece (END after it), or of a
    conversation (its JSON as UTF-8 bytes), as uint32."""
    if kind == TASK:
        raise ValueError(f"an item of kind {kind} is not tokenized")
    element = content if kind == PLAIN else json.loads(content)
    return np.asarray(render(tokenizer, element, kind).ids, np.uint32)
