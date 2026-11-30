"""render: an element (a plain text, a conversation, a task) as the token
ids a model reads, with the tokens it learns.

    plain          its tokens and END (wpt_formats.plain), every token learned
    conversation   the chat format (wpt_formats.chat), the replies learned
    task           its content as JSON text (task_text), nothing learned: a step plays a task, never reads it
"""

import json
from typing import NamedTuple

from . import chat, plain
from .checking import check

PLAIN, CONVERSATION, TASK = "plain", "conversation", "task"
KINDS = (PLAIN, CONVERSATION, TASK)


class Rendered(NamedTuple):
    ids: list[int]
    learn: list[bool]  # for each id, whether the model learns to predict it


def render(tokenizer, element, kind: str = CONVERSATION, *, prompt: bool = False, effort=None,
           reasoning_effort: str | None = None, stored_levels: bool = True) -> Rendered:
    """The element's tokens, checked first (check; Refused when it does not
    hold). For a conversation, its last turn, when it is not an assistant
    turn, closes with the level effort or reasoning_effort names
    (chat.level; ValueError for another word), and prompt adds the start of
    the assistant turn that answers; without stored_levels every turn before
    an assistant turn takes the default level. A conversation's texts
    between two tokens are encoded at once, as a tokenizer reads the text of
    the exported template, except the `assistant\\n` that opens a reply,
    encoded apart from it (wpt_formats.chat)."""
    check(element, kind)
    if kind == PLAIN:
        ids = plain.tokens(tokenizer, element).tolist()
        return Rendered(ids, [True] * len(ids))
    if kind == TASK:
        ids = tokenizer.encode(task_text(element).encode("utf-8"))
        return Rendered(ids, [False] * len(ids))
    asked = chat.level(effort, reasoning_effort)
    ids, learn, words, learned = [], [], [], False

    def flush():
        if words:
            found = tokenizer.encode("".join(words).encode("utf-8"))
            ids.extend(found)
            learn.extend([learned] * len(found))
            words.clear()

    for piece, marked in chat.pieces(element, asked, prompt, stored_levels):
        if isinstance(piece, str):
            if words and marked != learned:
                flush()
            words.append(piece)
            learned = marked
        else:
            flush()
            ids.append(piece)
            learn.append(marked)
    flush()
    return Rendered(ids, learn)


def task_text(content) -> str:
    """A task's content as JSON text, its keys sorted."""
    return json.dumps(content, ensure_ascii=False, sort_keys=True)
