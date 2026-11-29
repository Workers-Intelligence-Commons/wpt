"""The tokens the formats give a meaning to, with their fixed ids
(docs/tokenizer.md, docs/chat-format.md, "Tokens").

END (256) ends a document. The tokenizer reserves ids 257 to 512, which
encoding text never produces; TOKENS names the ones in use. An id once given
never changes and a new token takes the next free id: 257 and 258 (the
ChatML turn tags) and 265 and 266 (Hermes's tool-response tags) stay reserved
and unused.

`special` says how a Hugging Face export declares the token: the role, turn,
effort and harness tokens are special (a server that skips special tokens
leaves them out of the text it returns), while the markers the model writes
in its replies are not, so that text keeps them and a Qwen3-Coder parser
reads it.
"""

from typing import NamedTuple

from wpt_tokenizer import END, FIRST_MERGE

END_NAME = "<|endoftext|>"  # END's text in an export, where every token has one
FIRST_RESERVED, LAST_RESERVED = END + 1, FIRST_MERGE - 1
DEFAULT_EFFORT = 50  # the reasoning level of a turn that names none
EFFORT_STEP = 5
EFFORTS = tuple(range(0, 101, EFFORT_STEP))  # the reasoning levels, one token each


class Token(NamedTuple):
    name: str
    id: int
    special: bool  # declared special in a Hugging Face export


def _table() -> dict[str, Token]:
    given = [
        (257, "<|im_start|>", True), (258, "<|im_end|>", True),  # reserved, unused
        (259, "<think>", False), (260, "</think>", False),
        (261, "<tools>", True), (262, "</tools>", True),
        (263, "<tool_call>", False), (264, "</tool_call>", False),
        (265, "<tool_response>", True), (266, "</tool_response>", True),  # reserved, unused
        (267, "<json>", True), (268, "</json>", True),
        (269, "<|system|>", True), (270, "<|user|>", True), (271, "<|assistant|>", True), (272, "<|tool|>", True),
        (273, "<|end|>", True),
        (274, "<|harness|>", True), (275, "<|/harness|>", True),
        (276, "<function=", False), (277, "</function>", False),
        (278, "<parameter=", False), (279, "</parameter>", False),
    ]
    given += [(280 + at, f"<|effort_{level}|>", True) for at, level in enumerate(EFFORTS)]
    table = {name: Token(name, number, special) for number, name, special in given}
    numbers = [token.id for token in table.values()]
    assert numbers == list(range(FIRST_RESERVED, FIRST_RESERVED + len(numbers))), "ids follow each other"
    assert numbers[-1] <= LAST_RESERVED, "every id is one the tokenizer reserves"
    return table


TOKENS = _table()  # name: Token, in the order of their ids
UNUSED = ("<|im_start|>", "<|im_end|>", "<tool_response>", "</tool_response>")  # reserved, written by no format
ID = {name: token.id for name, token in TOKENS.items()}
NAME = {token.id: name for name, token in TOKENS.items()} | {END: END_NAME}

SYSTEM, USER, ASSISTANT, TOOL = ID["<|system|>"], ID["<|user|>"], ID["<|assistant|>"], ID["<|tool|>"]
TURN_END = ID["<|end|>"]
HARNESS, HARNESS_END = ID["<|harness|>"], ID["<|/harness|>"]
THINK, THINK_END = ID["<think>"], ID["</think>"]
TOOLS, TOOLS_END = ID["<tools>"], ID["</tools>"]
CALL, CALL_END = ID["<tool_call>"], ID["</tool_call>"]
FUNCTION, FUNCTION_END = ID["<function="], ID["</function>"]
PARAMETER, PARAMETER_END = ID["<parameter="], ID["</parameter>"]
JSON, JSON_END = ID["<json>"], ID["</json>"]
EFFORT = {level: ID[f"<|effort_{level}|>"] for level in EFFORTS}
LEVEL_OF = {number: level for level, number in EFFORT.items()}
ROLE = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT, "tool": TOOL}
OUTPUT = (THINK, THINK_END, CALL, CALL_END, FUNCTION, FUNCTION_END, PARAMETER, PARAMETER_END)  # what a reply holds
