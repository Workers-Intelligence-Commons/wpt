"""Token ids and the text that names their tokens: what a tokenizer of an
export reads from the text of the chat template, and what a server returns.

    segments(tokenizer, ids)   the ids as a list of token ids (END and those of wpt_formats.tokens) and texts
    parse(tokenizer, text)     the ids of a text whose token names are those tokens, the text between encoded at once
    show(tokenizer, ids)       the text of the ids with each token written as its name
    learned(ids)               for each id of a rendered conversation, whether the model learns it
    default_levels(ids)        the ids with every assistant turn's reasoning level made the default

Rendering a conversation (wpt_formats.render) never makes a token of text
typed in it; parse does, as a tokenizer reading a template's text does.
"""

import re

from .tokens import ASSISTANT, DEFAULT_EFFORT, EFFORT, LEVEL_OF, NAME, TURN_END

_NAMES = re.compile("|".join(re.escape(name) for name in sorted(NAME.values(), key=len, reverse=True)))
_IDS = {name: number for number, name in NAME.items()}


def segments(tokenizer, ids) -> list:
    out, pending = [], []
    for number in ids:
        number = int(number)
        if number in NAME:
            if pending:
                out.append(tokenizer.decode(pending).decode("utf-8", errors="replace"))
                pending = []
            out.append(number)
        else:
            pending.append(number)
    if pending:
        out.append(tokenizer.decode(pending).decode("utf-8", errors="replace"))
    return out


def split(text: str) -> list:
    """The text as a list of token ids and texts, each token name found in it a token."""
    out, at = [], 0
    for found in _NAMES.finditer(text):
        if found.start() > at:
            out.append(text[at:found.start()])
        out.append(_IDS[found.group()])
        at = found.end()
    if at < len(text):
        out.append(text[at:])
    return out


def parse(tokenizer, text: str) -> list[int]:
    ids = []
    for piece in split(text):
        ids += [piece] if isinstance(piece, int) else tokenizer.encode(piece.encode("utf-8"))
    return ids


def show(tokenizer, ids) -> str:
    return "".join(NAME[piece] if isinstance(piece, int) else piece for piece in segments(tokenizer, ids))


def learned(ids) -> list[bool]:
    """True from the token after an assistant turn's reasoning level to its closing <|end|>, both included."""
    learn, state = [False] * len(ids), None
    for at, number in enumerate(ids):
        if state == "reply":
            learn[at] = True
            state = None if number == TURN_END else state
        elif number == ASSISTANT:
            state = "level"
        else:
            state = "reply" if state == "level" and number in LEVEL_OF else None
    return learn


def default_levels(ids) -> list[int]:
    """The ids with the reasoning level of every assistant turn made DEFAULT_EFFORT: the tokens rendering
    the same conversation without its stored levels gives."""
    out = [int(number) for number in ids]
    for at in range(1, len(out)):
        if out[at - 1] == ASSISTANT and out[at] in LEVEL_OF:
            out[at] = EFFORT[DEFAULT_EFFORT]
    return out
