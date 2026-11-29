"""The model's side of the formats: what an element the depot delivers (a
plain text, a conversation, a task) becomes for a model, and back
(docs/chat-format.md). The depot owns the records and their JSON Schemas;
this package takes them as they come and owns what turns them into tokens.

    check(element, kind)                 None when the element holds what its format needs, else Refused (its place)
    render(tokenizer, element, kind, ...)   Rendered(ids, learn): the one way an element becomes tokens, for
                                         training, inference, evaluation and the drafter alike
    read(tokenizer, output, tools)       a reply the model wrote (token ids or text) as its assistant message
    export(folder)                       chat_template.jinja and tokenizer_config.json, for tools outside WPT

    show(tokenizer, ids)                 the text of ids, each token written as its name
    learned(ids)                         for each id of a rendered conversation, whether the model learns it
    default_levels(ids)                  the same ids with every turn's reasoning level the default
    level(effort, reasoning_effort)      the reasoning level a request names
    fingerprint()                        what decides the tokens of every element, hashed

TOKENS names the tokens of the formats with their fixed ids (wpt_formats.tokens).
"""

from .chat import WORDS, level
from .checking import Refused, check
from .export import RESPONSE_TEMPLATE, export
from .export import fingerprint as _fingerprint
from .markup import default_levels, learned, parse, show
from .reading import read
from .rendering import CONVERSATION, KINDS, PLAIN, TASK, Rendered, render, task_text
from .tokens import DEFAULT_EFFORT, EFFORTS, END_NAME, TOKENS, TURN_END

VERSION = "1"  # raised whenever the same element gives other tokens

__all__ = ["CONVERSATION", "DEFAULT_EFFORT", "EFFORTS", "END_NAME", "KINDS", "PLAIN", "RESPONSE_TEMPLATE", "TASK",
           "TOKENS", "TURN_END", "VERSION", "WORDS", "Refused", "Rendered", "check", "default_levels", "export",
           "fingerprint", "learned", "level", "parse", "read", "render", "show", "task_text"]


def fingerprint() -> str:
    return _fingerprint(VERSION)
