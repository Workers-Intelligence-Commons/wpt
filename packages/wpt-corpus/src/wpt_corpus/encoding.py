"""One item of a corpus as its tokens (docs/data-selection.md, "Corpora"),
through the model's formats (wpt_formats.render): a plain text or a piece
of one, its tokens and END; a conversation, the chat format. A task is kept
as one JSON line of tasks.jsonl, never tokenized, and weighs the tokens of
its content as that JSON text (wpt_formats.task_text).

    tokens(tokenizer, kind, content)       a plain text's or a conversation's tokens, as an array
    weight(tokenizer, kind, content)       the tokens an item counts for a corpus's size
"""

import json

import numpy as np
from wpt_formats import CONVERSATION, PLAIN, TASK, render, task_text

KINDS = (CONVERSATION, PLAIN, TASK)  # the kinds a corpus prepares
TOKEN_KINDS = (PLAIN, CONVERSATION)  # the kinds kept as token files, each apart
__all__ = ["CONVERSATION", "KINDS", "PLAIN", "TASK", "TOKEN_KINDS", "task_text", "tokens", "weight"]


def tokens(tokenizer, kind: str, content: bytes) -> np.ndarray:
    """The tokens of a plain text or a piece (END after it), or of a
    conversation (its JSON as UTF-8 bytes), as uint32."""
    if kind == TASK:
        raise ValueError(f"an item of kind {kind} is not tokenized")
    element = content if kind == PLAIN else json.loads(content)
    return np.asarray(render(tokenizer, element, kind).ids, np.uint32)


def weight(tokenizer, kind: str, content: bytes) -> int:
    """The tokens an item counts for a corpus's size: a plain text's and a
    conversation's tokens, a task's tokens of its content as JSON text."""
    if kind == TASK:
        return len(render(tokenizer, json.loads(content), TASK).ids)
    return len(tokens(tokenizer, kind, content))
