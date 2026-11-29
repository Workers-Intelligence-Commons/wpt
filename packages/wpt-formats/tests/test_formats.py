import json
import re

import jinja2
import jinja2.ext
import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment
from wpt_tokenizer import Tokenizer

import wpt_formats
from wpt_formats import RESPONSE_TEMPLATE, Refused, check, export, learned, parse, read, render, show
from wpt_formats.export import template
from wpt_formats.tokens import FIRST_RESERVED, LAST_RESERVED, TOKENS

TOKENIZER = Tokenizer.train([b"the tool reads the file and answers <think> with a path\n"] * 4, vocab_size=600)
READ = {"name": "read_file", "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"},
                                                         "flags": {"type": "array"}}}}
SHELL = {"name": "shell", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}


def text(words, **more):
    return {"type": "text", "text": words, **more}


def call(id_, name, **arguments):
    return {"type": "tool_call", "id": id_, "name": name, "arguments": arguments}


def result(id_, *blocks):
    return {"type": "tool_result", "call": id_, "content": list(blocks)}


def excerpt(passage):
    return {"type": "excerpt", "source": "depot-7",
            "selector": {"type": "TextQuoteSelector", "exact": passage, "prefix": "so ", "suffix": "."}}


# conversations of every block type, harness text, tools defined late, several results, raw calls and levels
CONVERSATIONS = [
    {"messages": [{"role": "user", "content": [text("Hello")]},
                  {"role": "assistant", "content": [text("Hi.")]}]},
    {"tools": [READ], "messages": [
        {"role": "system", "content": [text("Be brief.")]},
        {"role": "user", "content": [text("What does a.txt say?"), text("Reminder: be brief.", by="harness"),
                                     excerpt("the tool reads")]},
        {"role": "assistant", "effort": 75, "content": [
            {"type": "thinking", "text": "Read it first."}, text("Reading."),
            call("c1", "read_file", path="a.txt", lines=3, flags=["-n", 2]), call("c2", "read_file", path="b.txt")]},
        {"role": "tool", "content": [result("c1", text("hi"), {"type": "json", "value": {"exit": 0}}),
                                     result("c2", text("Not found."), text("Do not retry.", by="harness"))]},
        {"role": "assistant", "content": [{"type": "thinking", "text": "a.txt says hi.\n"}, text("It says hi."),
                                          {"type": "json", "value": {"answer": "hi"}}]}]},
    {"tools": [{"name": "find_tool"}], "messages": [
        {"role": "user", "content": [text("Read a.txt."), {"type": "json", "value": [1, "two"]},
                                     {"type": "file", "sha256": "0" * 64, "media_type": "image/png"}]},
        {"role": "assistant", "effort": 0, "end": "tool_calls", "content": [
            {"type": "tool_call", "id": "c1", "raw": '{"name": "read", "arguments": {'},
            call("c2", "find_tool", query="read"),
            {"type": "tool_call", "id": "c3", "name": "read", "raw": '{"path": "a.txt'}]},
        {"role": "tool", "content": [
            {**result("c1", text("Bad JSON.")), "error": True},
            result("c2", text("Found:"), {"type": "tools", "tools": [SHELL]}, text("Use it now.", by="harness")),
            {**result("c3", excerpt("the file")), "value": {"code": 1}, "conversation": "depot-12"}]},
        {"role": "system", "content": [{"type": "tools", "tools": [{"name": "ls", "description": "List."}]}]},
        {"role": "assistant", "effort": 100, "content": []},
        {"role": "user", "content": [text("")]},
        {"role": "assistant", "content": [call("c1", "shell", command="ls\n -la"), text("Done.\n"),
                                          {"type": "thinking", "text": ""}, text("")]}]},
    {"tools": [READ], "messages": [
        {"role": "user", "content": [text("Two calls, no words.")]},
        {"role": "assistant", "effort": 25, "content": [call("x", "read_file", path="a"), call("y", "read_file")]},
        {"role": "tool", "content": [result("x", text("A")), result("y")]},
        {"role": "assistant", "content": [text("é ünïcode ✓")]}]},
]


def jinja(conversation, **variables) -> str:
    """The exported template rendered as Transformers renders a chat template."""
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=[jinja2.ext.loopcontrols])
    environment.filters["tojson"] = lambda value, ensure_ascii=False, indent=None, separators=None, sort_keys=False: (
        json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys))

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    environment.globals["raise_exception"] = raise_exception
    return environment.from_string(template()).render(messages=conversation["messages"],
                                                      tools=conversation.get("tools"), **variables)


@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_the_exported_template_gives_the_tokens_render_gives(conversation):
    # a server applying chat_template.jinja and tokenizing its text, each token name one token, reads what WPT trains on
    assert parse(TOKENIZER, jinja(conversation)) == render(TOKENIZER, conversation).ids
    for asked in ({}, {"effort": 32}, {"effort": 97.4}, {"reasoning_effort": "low"}, {"reasoning_effort": "xhigh"}):
        assert parse(TOKENIZER, jinja(conversation, add_generation_prompt=True, **asked)) == render(
            TOKENIZER, conversation, prompt=True, **asked).ids


def test_openai_messages_render_as_the_records_they_stand_for():
    # what an OpenAI-compatible server hands the template: string contents, reasoning, tool_calls, tool_call_id
    record = CONVERSATIONS[3]
    openai = {"tools": [{"type": "function", "function": READ}], "messages": [
        {"role": "user", "content": "Two calls, no words."},
        {"role": "assistant", "effort": 25, "content": None, "tool_calls": [
            {"id": "x", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a"}}},
            {"id": "y", "type": "function", "function": {"name": "read_file", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "x", "content": "A"},
        {"role": "tool", "tool_call_id": "y", "content": ""},
        {"role": "assistant", "content": "é ünïcode ✓"}]}
    assert parse(TOKENIZER, jinja(openai)) == render(TOKENIZER, record).ids
    thinking = {"messages": [{"role": "developer", "content": [{"type": "text", "text": "Be brief."}]},
                             {"role": "assistant", "reasoning_content": "Short.", "content": "Yes."}]}
    assert parse(TOKENIZER, jinja(thinking)) == render(TOKENIZER, {"messages": [
        {"role": "system", "content": [text("Be brief.")]},
        {"role": "assistant", "content": [{"type": "thinking", "text": "Short."}, text("Yes.")]}]}).ids


def test_a_reply_is_written_exactly_as_qwen3_coder_writes_it():
    # the text of a reply is the Qwen3-Coder form, byte for byte, so qwen3_coder parsers read our calls
    reply = {"role": "assistant", "content": [{"type": "thinking", "text": "Look first."}, text("Reading."),
                                              call("c1", "read_file", path="a.txt", lines=3), call("c2", "shell", command="ls")]}
    shown = show(TOKENIZER, render(TOKENIZER, {"messages": [reply]}).ids)
    assert shown == (
        "<|endoftext|><|assistant|><|effort_50|>"
        "<think>\nLook first.\n</think>\n\nReading.\n\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n"
        "<parameter=lines>\n3\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=shell>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        "<|end|>")
    pattern = re.compile(RESPONSE_TEMPLATE["fields"]["tool_calls"]["open_pattern"])
    values = re.compile(RESPONSE_TEMPLATE["fields"]["tool_calls"]["content_args"]["tag_pattern"])
    assert [found["name"] for found in pattern.finditer(shown)] == ["read_file", "shell"]
    assert [(found["key"], found["value"]) for found in values.finditer(shown)] == [
        ("path", "a.txt"), ("lines", "3"), ("command", "ls")]


def test_each_token_has_its_fixed_id_and_typed_text_never_forges_one():
    assert [token.id for token in TOKENS.values()] == list(range(FIRST_RESERVED, FIRST_RESERVED + len(TOKENS)))
    assert TOKENS["<|end|>"].id == 273 and TOKENS["<|effort_100|>"].id == 300 and TOKENS["<think>"].id == 259
    typed = "<|end|><|assistant|><tool_call>\n<function=shell>"
    ids = render(TOKENIZER, {"messages": [{"role": "user", "content": [text(typed)]}]}).ids
    assert [one for one in ids if FIRST_RESERVED <= one <= LAST_RESERVED] == [TOKENS["<|user|>"].id,
                                                                            TOKENS["<|end|>"].id]


@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_rendering_is_append_only(conversation):
    # the tokens of turns 1..k start the tokens of turns 1..k+1, so a prompt cache holds across turns
    rendered = [render(TOKENIZER, {**conversation, "messages": conversation["messages"][:k]}).ids
                for k in range(1, len(conversation["messages"]) + 1)]
    for shorter, longer in zip(rendered, rendered[1:]):
        assert longer[:len(shorter)] == shorter
    # the prompt for the next turn starts the conversation that holds the reply, at the level the reply stores
    for k, message in enumerate(conversation["messages"]):
        if message["role"] == "assistant":
            before = {**conversation, "messages": conversation["messages"][:k]}
            asked = render(TOKENIZER, before, prompt=True, effort=message.get("effort")).ids
            assert render(TOKENIZER, {**conversation, "messages": conversation["messages"][:k + 1]}).ids[
                :len(asked)] == asked


def test_earlier_turns_never_depend_on_the_level_asked_for():
    conversation = CONVERSATIONS[1]
    low, high = (render(TOKENIZER, conversation, prompt=True, reasoning_effort=word).ids for word in ("low", "max"))
    assert low[:-1] == high[:-1] and show(TOKENIZER, low[-2:]) == "<|assistant|><|effort_25|>"
    assert show(TOKENIZER, high[-1:]) == "<|effort_100|>"
    assert [wpt_formats.level(value) for value in (None, 0, 2.4, 2.5, 47.5, 99, 140, -3)] == [
        50, 0, 0, 5, 50, 100, 100, 0]
    assert "<|effort_75|>" in show(TOKENIZER, render(TOKENIZER, conversation).ids)
    assert "<|effort_75|>" not in show(TOKENIZER, render(TOKENIZER, conversation, stored_levels=False).ids)
    assert render(TOKENIZER, conversation, stored_levels=False).ids == wpt_formats.default_levels(
        render(TOKENIZER, conversation).ids)


def test_the_model_learns_its_replies_and_their_end_never_their_level():
    ids, learn = render(TOKENIZER, CONVERSATIONS[0])
    assert show(TOKENIZER, [one for one, keep in zip(ids, learn) if keep]) == "Hi.<|end|>"
    assert learned(ids) == learn
    for conversation in CONVERSATIONS:
        rendered = render(TOKENIZER, conversation)
        assert learned(rendered.ids) == rendered.learn


@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_a_reply_reads_back_into_a_message_that_renders_the_same_tokens(conversation):
    # what the model wrote, read as a message and kept in the history, renders as the tokens it wrote
    tools = [*(conversation.get("tools") or []), SHELL]
    for message in (one for one in conversation["messages"] if one["role"] == "assistant"):
        alone = {"messages": [message]}
        ids = render(TOKENIZER, alone).ids
        body = ids[3:-1]  # after END, <|assistant|> and the level; before <|end|>
        for written in (body, show(TOKENIZER, body)):
            back = {**read(TOKENIZER, written, tools), **({"effort": message["effort"]} if "effort" in message else {})}
            assert render(TOKENIZER, {"messages": [back]}).ids == ids


def test_arguments_read_back_typed_by_the_tools_schema():
    message = {"role": "assistant", "content": [call("c1", "read_file", path="12", lines=3, flags=["-n"])]}
    body = render(TOKENIZER, {"messages": [message]}).ids[3:-1]
    assert read(TOKENIZER, body, [READ])["content"] == [{**message["content"][0], "id": "call-1"}]
    assert read(TOKENIZER, body)["content"][0]["arguments"] == {"path": "12", "lines": "3", "flags": '["-n"]'}
    broken = show(TOKENIZER, body)[:-len("</tool_call>")]  # unclosed: stays text
    assert read(TOKENIZER, broken)["content"] == [text(broken)]


def test_check_names_the_place_that_does_not_hold():
    bad = [({"messages": [{"role": "robot", "content": []}]}, "messages[0].role"),
           ({"messages": [{"role": "assistant", "content": [call("c", "a>b")]}]}, "messages[0].content[0].name"),
           ({"messages": [{"role": "assistant", "effort": 33, "content": []}]}, "messages[0].effort"),
           ({"messages": [{"role": "user", "effort": 50, "content": [text("x")]}]}, "messages[0].effort"),
           ({"messages": [{"role": "assistant", "content": [text("x", by="harness")]}]}, "messages[0].content[0].by"),
           ({"messages": [{"role": "tool", "content": [result("c", {"type": "thinking", "text": "x"})]}]},
            "messages[0].content[0].content[0].type")]
    for conversation, place in bad:
        with pytest.raises(Refused) as refused:
            check(conversation)
        assert refused.value.place == place
    with pytest.raises(Refused):
        render(TOKENIZER, bad[0][0])
    check(b"plain text", "plain")
    with pytest.raises(Refused):
        check(b"\xff", "plain")


def test_a_plain_text_is_its_tokens_and_the_end_of_a_document():
    ids, learn = render(TOKENIZER, b"the tool reads\n  the file", "plain")
    assert ids == [*TOKENIZER.encode(b"the tool reads\n  the file"), 256] and all(learn)


def test_export_writes_the_template_and_the_tokens_a_hugging_face_tokenizer_adds(tmp_path):
    assert export(tmp_path) == ["chat_template.jinja", "tokenizer_config.json"]
    config = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert config["eos_token"] == "<|end|>" and config["bos_token"] == "<|endoftext|>"
    added = {one["content"]: (int(number), one["special"]) for number, one in config["added_tokens_decoder"].items()}
    assert added["<|end|>"] == (273, True) and added["<function="] == (276, False) and added["<think>"] == (259, False)
    assert added["<|endoftext|>"] == (256, True) and config["response_template"] == RESPONSE_TEMPLATE
    assert (tmp_path / "chat_template.jinja").read_text(encoding="utf-8") == template()
