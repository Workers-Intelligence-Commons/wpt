"""A conversation (docs/chat-format.md) as the pieces of the chat format: a
run of tokens and texts, each token one of wpt_formats.tokens, each text
encoded at once with the texts next to it. The exported Jinja template
(chat_template.jinja) writes the same pieces as text.

    END
    <|system|>{system text}\\n\\n<tools>\\n{each tool as JSON, one per line}\\n</tools><|end|>
    <|user|>{text}\\n<|harness|>{text the harness added}<|/harness|>\\n<json>\\n{value}\\n</json><|end|>
    <|assistant|><|effort_50|><think>\\n{thinking}\\n</think>\\n\\n{text}\\n\\n<tool_call>\\n<function={name}>\\n<parameter={key}>\\n{value}\\n</parameter>\\n</function>\\n</tool_call><|end|>
    <|tool|>{the called tool's name}\\n{result}<|end|>

A turn's blocks keep their order; blocks after the first are separated by a
line break, a thinking block ends with a blank line, and a tool call after
text by a blank line, as Qwen3-Coder writes a reply. Each tool result is a
turn of its own. Every assistant turn opens with the token of its reasoning
level: the message's own `effort`, else DEFAULT_EFFORT; only the turn a
prompt asks for takes the level the request names, so the tokens of the
turns before never depend on the request.

The model learns its replies: an assistant turn's content and its closing
<|end|>, never the turn's tokens before them.
"""

import json

from wpt_tokenizer import END

from .tokens import (ASSISTANT, CALL, CALL_END, DEFAULT_EFFORT, EFFORT, EFFORT_STEP, FUNCTION, FUNCTION_END,
                     HARNESS, HARNESS_END, JSON, JSON_END, PARAMETER, PARAMETER_END, SYSTEM, THINK, THINK_END, TOOL,
                     TOOLS, TOOLS_END, TURN_END, USER)

WORDS = {"none": 0, "minimal": 10, "low": 25, "medium": 50, "high": 75, "xhigh": 90, "max": 100}  # reasoning_effort
INPUT_BLOCKS = ("text", "excerpt", "json", "tools")  # what a system, user or tool turn writes; the rest is recorded only
OUTPUT_BLOCKS = ("text", "thinking", "tool_call")  # what an assistant turn writes


def level(effort=None, reasoning_effort: str | None = None) -> int:
    """The reasoning level a request names: effort, a number rounded to the
    nearest step of 5 within 0 to 100, else reasoning_effort, one of WORDS,
    else DEFAULT_EFFORT. ValueError for another word."""
    if effort is not None:
        return min(100, max(0, int((effort + EFFORT_STEP / 2) / EFFORT_STEP) * EFFORT_STEP))
    if reasoning_effort is not None:
        if reasoning_effort not in WORDS:
            raise ValueError(f"reasoning_effort {reasoning_effort!r}: one of {', '.join(WORDS)}")
        return WORDS[reasoning_effort]
    return DEFAULT_EFFORT


def value_text(value) -> str:
    """An argument's value as a call writes it: a string as it is, any other value as JSON."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def pieces(conversation: dict, prompt: int | None = None, stored_levels: bool = True) -> list:
    """[(piece, learned)]: each piece a token id or a text. prompt, a
    reasoning level, adds the start of the assistant turn that answers;
    without stored_levels every earlier assistant turn takes DEFAULT_EFFORT."""
    out = [(END, False)]

    def add(*found, learned=False):
        out.extend((one, learned) for one in found)

    tools = conversation.get("tools") or []
    messages = conversation["messages"]
    if tools and (not messages or messages[0]["role"] != "system"):
        add(SYSTEM, *_listing(tools), TURN_END)
    names = {}  # call id: the name of the last call of that id so far
    for at, message in enumerate(messages):
        role = message["role"]
        if role in ("system", "user"):
            body = _inputs(message["content"])
            if at == 0 and role == "system" and tools:
                body += (["\n\n"] if any(one != "" for one in body) else []) + _listing(tools)
            add(SYSTEM if role == "system" else USER, *body, TURN_END)
        elif role == "assistant":
            stored = message.get("effort") if stored_levels else None
            add(ASSISTANT, EFFORT[level(stored)])
            add(*_outputs(message["content"]), TURN_END, learned=True)
            for block in message["content"]:
                if block["type"] == "tool_call":
                    names[block["id"]] = block.get("name", "")
        else:
            for result in message["content"]:
                add(TOOL, names.get(result["call"], "") + "\n", *_inputs(result["content"]), TURN_END)
    if prompt is not None:
        add(ASSISTANT, EFFORT[prompt])
    return out


def _listing(tools) -> list:
    return [TOOLS, "\n" + "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools) + "\n", TOOLS_END]


def _inputs(blocks) -> list:
    """A system, user or tool turn's blocks, one per line."""
    out = []
    for block in (one for one in blocks if one["type"] in INPUT_BLOCKS):
        if out:
            out.append("\n")
        kind = block["type"]
        if kind == "text" and block.get("by") == "harness":
            out += [HARNESS, block["text"], HARNESS_END]
        elif kind == "text":
            out.append(block["text"])
        elif kind == "excerpt":
            out.append(block["selector"]["exact"])
        elif kind == "json":
            out += [JSON, "\n" + json.dumps(block["value"], ensure_ascii=False) + "\n", JSON_END]
        else:
            out += _listing(block["tools"])
    return out


def _outputs(blocks) -> list:
    """An assistant turn's blocks in the Qwen3-Coder form."""
    out, before = [], None
    for block in (one for one in blocks if one["type"] in OUTPUT_BLOCKS):
        kind = block["type"]
        if before is not None and before != "thinking":
            out.append("\n\n" if kind == "tool_call" and before == "text" else "\n")
        if kind == "thinking":
            out += [THINK, "\n" + block["text"] + "\n", THINK_END, "\n\n"]
        elif kind == "text":
            out.append(block["text"])
        else:
            out += call(block)
        before = kind
    return out


def call(block) -> list:
    """A tool call's pieces: its name and each argument; a call kept raw
    writes its raw text in the place of the arguments, under its name when
    it has one."""
    if "name" not in block:
        return [CALL, "\n" + block["raw"] + "\n", CALL_END]
    if "raw" in block:
        return [CALL, "\n", FUNCTION, block["name"] + ">\n" + block["raw"] + "\n", FUNCTION_END, "\n", CALL_END]
    out = [CALL, "\n", FUNCTION, block["name"] + ">\n"]
    for key, value in block["arguments"].items():
        out += [PARAMETER, key + ">\n" + value_text(value) + "\n", PARAMETER_END, "\n"]
    return out + [FUNCTION_END, "\n", CALL_END]
