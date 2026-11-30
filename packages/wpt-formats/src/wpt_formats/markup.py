"""Token ids and the text that names their tokens: what a tokenizer of an
export reads from the text of the chat template, and what a server returns.

    segments(tokenizer, ids)   the ids as a list of token ids (END and those of wpt_formats.tokens) and texts
    parse(tokenizer, text)     the ids of a text whose token names are those tokens, the text between encoded at once
    show(tokenizer, ids)       the text of the ids with each token written as its name
    learned(tokenizer, ids)    for each id of a rendered conversation, whether the model learns it
    default_levels(ids)        the ids with every reasoning level made the default

Rendering a conversation (wpt_formats.render) never makes a token of text
typed in it; parse does, as a tokenizer reading a template's text does.
"""

import re

from .chat import OPENING
from .tokens import DEFAULT_EFFORT, EFFORT, LEVEL_OF, NAME, TURN_END, TURN_START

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


def learned(tokenizer, ids) -> list[bool]:
    """True from the token after an assistant turn's opening (<|im_start|>
    and the tokens of `assistant\\n`, which wpt_formats.chat encodes apart) to
    its closing <|im_end|>, both included."""
    opening = [TURN_START, *tokenizer.encode(OPENING.encode("utf-8"))]
    ids = [int(number) for number in ids]
    learn, at = [False] * len(ids), 0
    while at < len(ids):
        if ids[at:at + len(opening)] != opening:
            at += 1
            continue
        at += len(opening)
        while at < len(ids):
            learn[at] = True
            at += 1
            if ids[at - 1] == TURN_END:
                break
    return learn


def default_levels(ids) -> list[int]:
    """The ids with every reasoning level made DEFAULT_EFFORT: the tokens rendering the same conversation without
    its stored levels gives, at the default level asked."""
    return [EFFORT[DEFAULT_EFFORT] if int(number) in LEVEL_OF else int(number) for number in ids]
