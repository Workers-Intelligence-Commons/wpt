"""check: whether an element holds what the model's format needs to write
it, the place that does not named exactly.

The depot checks an item against its kind's JSON Schema when it is added
(packages/depot/src/depot/kinds); a conversation the depot holds therefore
passes, and check adds what writing it as tokens needs besides: a tool
call's name and its arguments' keys hold no `>` and no line break (the
reply format closes them with `>` and a line break), and an assistant
message's `effort`, a field the depot does not hold, is one of the
reasoning levels.
"""

from .tokens import EFFORTS

PLAIN, CONVERSATION, TASK = "plain", "conversation", "task"
ROLES = ("system", "user", "assistant", "tool")
BLOCKS = {"system": ("text", "json", "file", "tools"), "user": ("text", "json", "file", "excerpt"),
          "assistant": ("text", "thinking", "tool_call", "json", "file"), "tool": ("tool_result",)}
RESULT_BLOCKS = ("text", "json", "file", "excerpt", "tools")


class Refused(ValueError):
    """An element the format cannot write: place, where (such as
    messages[2].content[0].name), and rule, what it breaks."""

    def __init__(self, place: str, rule: str):
        super().__init__(f"{place or 'the element'}: {rule}")
        self.place, self.rule = place, rule


def check(element, kind: str = CONVERSATION):
    """None when the element of that kind holds what its format needs, else Refused."""
    if kind == PLAIN:
        if isinstance(element, bytes):
            try:
                element.decode("utf-8")
            except UnicodeDecodeError as error:
                raise Refused(f"byte {error.start}", "a plain text is UTF-8") from None
        elif not isinstance(element, str):
            raise Refused("", "a plain text is text or its UTF-8 bytes")
    elif kind == TASK:
        if not isinstance(element, dict):
            raise Refused("", "a task is a JSON object")
    elif kind == CONVERSATION:
        _conversation(element)
    else:
        raise Refused("", f"no kind {kind!r}: the kinds are {PLAIN}, {CONVERSATION} and {TASK}")


def _conversation(conversation):
    if not isinstance(conversation, dict):
        raise Refused("", "a conversation is a JSON object")
    _tools(conversation.get("tools") or [], "tools")
    messages = conversation.get("messages")
    if not isinstance(messages, list):
        raise Refused("messages", "a list of messages")
    for at, message in enumerate(messages):
        place = f"messages[{at}]"
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise Refused(f"{place}.role", f"one of {', '.join(ROLES)}")
        role = message["role"]
        content = message.get("content")
        if not isinstance(content, list):
            raise Refused(f"{place}.content", "a list of blocks")
        if "effort" in message and (role != "assistant" or message["effort"] not in EFFORTS
                                    or isinstance(message["effort"], bool)):
            raise Refused(f"{place}.effort", "only an assistant message has one, a reasoning level: a whole "
                                             "number from 0 to 100 in steps of 5")
        for number, block in enumerate(content):
            _block(block, BLOCKS[role], role, f"{place}.content[{number}]")


def _block(block, allowed, role, place):
    if not isinstance(block, dict) or block.get("type") not in allowed:
        raise Refused(f"{place}.type", f"a {role} message holds blocks of type {', '.join(allowed)}")
    kind = block["type"]
    if kind in ("text", "thinking"):
        _text(block.get("text"), f"{place}.text")
        if "by" in block and (kind != "text" or role == "assistant" or block["by"] != "harness"):
            raise Refused(f"{place}.by", "\"harness\", on a text block outside an assistant message")
    elif kind == "excerpt":
        _text((block.get("selector") or {}).get("exact"), f"{place}.selector.exact")
    elif kind == "json" and "value" not in block:
        raise Refused(f"{place}.value", "a json block holds a value")
    elif kind == "tools":
        _tools(block.get("tools"), f"{place}.tools")
    elif kind == "tool_call":
        _call(block, place)
    elif kind == "tool_result":
        if not isinstance(block.get("call"), str):
            raise Refused(f"{place}.call", "the id of the call it answers")
        if not isinstance(block.get("content"), list):
            raise Refused(f"{place}.content", "a list of blocks")
        for number, inner in enumerate(block["content"]):
            _block(inner, RESULT_BLOCKS, "tool result", f"{place}.content[{number}]")


def _call(block, place):
    if not isinstance(block.get("id"), str):
        raise Refused(f"{place}.id", "a tool call has an id")
    if ("arguments" in block) == ("raw" in block):
        raise Refused(place, "a tool call holds exactly one of arguments and raw")
    if "name" in block:
        _name(block["name"], f"{place}.name")
    elif "arguments" in block:
        raise Refused(f"{place}.name", "a tool call with arguments has a name")
    if "raw" in block:
        _text(block["raw"], f"{place}.raw")
        return
    if not isinstance(block["arguments"], dict):
        raise Refused(f"{place}.arguments", "a JSON object")
    for key in block["arguments"]:
        _name(key, f"{place}.arguments.{key}")


def _tools(tools, place):
    if not isinstance(tools, list):
        raise Refused(place, "a list of tools")
    for at, tool in enumerate(tools):
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"]:
            raise Refused(f"{place}[{at}].name", "a tool has a name")


def _name(name, place):
    if not isinstance(name, str) or not name or ">" in name or "\n" in name:
        raise Refused(place, "a name of at least one character, without > or a line break")


def _text(text, place):
    if not isinstance(text, str):
        raise Refused(place, "text")
