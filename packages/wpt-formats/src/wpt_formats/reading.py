"""read: what a model wrote for an assistant turn, as its message
(docs/chat-format.md): thinking, text and tool calls, each argument typed
from the JSON Schema of the tool's parameters.

A reply is read from its token ids, or from its text as a server returns
it, up to and without the <|im_end|> that closes it. What does not follow the
Qwen3-Coder form exactly (an unclosed tag, a call without its function)
stays text, its tokens written as their names, and so does any other token
of the format. An argument whose parameter the schema types as anything but
a string is read as JSON when it parses; every other one stays the text the
model wrote.
"""

import json

from .markup import segments, split
from .tokens import CALL, CALL_END, FUNCTION, FUNCTION_END, NAME, PARAMETER, PARAMETER_END, THINK, THINK_END


def read(tokenizer, output, tools=None) -> dict:
    """{"role": "assistant", "content": blocks} of a reply, given as token ids or as text; tools, the tools
    offered (each {name, parameters}), type the arguments of the calls."""
    found = split(output) if isinstance(output, str) else segments(tokenizer, output)
    schemas = {tool["name"]: ((tool.get("parameters") or {}).get("properties") or {}) for tool in tools or []}
    return {"role": "assistant", "content": _blocks(found, schemas)}


def _blocks(found: list, schemas: dict) -> list:
    blocks, text, before, at, calls = [], [], None, 0, 0

    def words(pieces) -> str:
        return "".join(NAME[one] if isinstance(one, int) else one for one in pieces)

    def close_text(upcoming):
        """The text before a block (upcoming its type) or the reply's end (None), its separators left out."""
        written = seen = words(text)
        text.clear()
        if before == "tool_call" and written.startswith("\n"):
            written = written[1:]
        separator = {"tool_call": "\n\n", "thinking": "\n"}.get(upcoming, "")
        if written and separator and written.endswith(separator):
            written = written[:-len(separator)]
        if written or (seen and upcoming is None):  # an empty text after a call still wrote its line break
            blocks.append({"type": "text", "text": written})

    while at < len(found):
        piece = found[at]
        if piece in (THINK, CALL):
            close = THINK_END if piece == THINK else CALL_END
            end = next((n for n in range(at + 1, len(found)) if found[n] == close), None)
            block = None if end is None else (_thinking(found[at + 1:end]) if piece == THINK
                                              else _call(found[at + 1:end], schemas, calls + 1))
            if block is not None:
                close_text(block["type"])
                blocks.append(block)
                calls += block["type"] == "tool_call"
                before, at = block["type"], end + 1
                if piece == THINK and at < len(found) and isinstance(found[at], str):
                    following = found[at]
                    found = [*found[:at], following[2:] if following.startswith("\n\n") else following,
                             *found[at + 1:]]
                continue
            if end is None:  # an unclosed tag: what was written stays text
                text.extend(found[at:])
                break
            text.extend(found[at:end + 1])
            at = end + 1
            continue
        text.append(piece)
        at += 1
    close_text(None)
    return blocks


def _thinking(inner: list) -> dict | None:
    if len(inner) != 1 or not isinstance(inner[0], str) or len(inner[0]) < 2 or inner[0][0] != "\n" \
            or inner[0][-1] != "\n":
        return None if inner else {"type": "thinking", "text": ""}
    return {"type": "thinking", "text": inner[0][1:-1]}


def _call(inner: list, schemas: dict, number: int) -> dict | None:
    """A tool call of the pieces between <tool_call> and </tool_call>, None when they do not follow its form."""
    named = {"type": "tool_call", "id": f"call-{number}"}
    if len(inner) == 1 and isinstance(inner[0], str) and len(inner[0]) >= 2 and inner[0][0] == inner[0][-1] == "\n":
        return {**named, "raw": inner[0][1:-1]}
    if (len(inner) < 5 or inner[0] != "\n" or inner[1] != FUNCTION or not isinstance(inner[2], str)
            or inner[-2] != FUNCTION_END or inner[-1] != "\n"):
        return None
    name, mark, rest = inner[2].partition(">\n")
    if not mark or not name or ">" in name or "\n" in name:
        return None
    middle = inner[3:-2]
    if not middle:
        if not rest:
            return {**named, "name": name, "arguments": {}}
        return {**named, "name": name, "raw": rest[:-1]} if rest.endswith("\n") else None
    if rest or len(middle) % 4:
        return None
    arguments, schema = {}, schemas.get(name) or {}
    for start in range(0, len(middle), 4):
        opening, body, closing, line = middle[start:start + 4]
        if opening != PARAMETER or closing != PARAMETER_END or line != "\n" or not isinstance(body, str):
            return None
        key, mark, value = body.partition(">\n")
        if not mark or not key or "\n" in key or not value.endswith("\n"):
            return None
        arguments[key] = typed(value[:-1], schema.get(key))
    return {**named, "name": name, "arguments": arguments}


def typed(value: str, schema) -> object:
    """An argument's text as its value: JSON when the parameter's schema names a type other than string and
    the text parses, else the text."""
    kind = schema.get("type") if isinstance(schema, dict) else None
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    if not kinds or kinds == ["string"]:
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value
