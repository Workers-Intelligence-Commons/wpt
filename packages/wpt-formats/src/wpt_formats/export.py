"""export: the files that let tools outside WPT write and read the chat
format (docs/chat-format.md, "Outside WPT"), written into every saved model
folder.

    chat_template.jinja     the chat template, the same tokens as wpt_formats.render once a tokenizer reads its
                            text, each token name one token
    tokenizer_config.json   the tokens a Hugging Face tokenizer adds (added_tokens_decoder, with their special
                            flag), its bos and eos tokens, and response_template, the declarative parser of a reply
                            that Transformers' parse_response and vLLM's response-template parsers read

A reply is written in the Qwen3-Coder form, so a server's qwen3_coder tool
parser reads its calls as well.
"""

import hashlib
import json
from importlib import resources
from pathlib import Path

from .tokens import END_NAME, NAME, TOKENS, TURN_END

TEMPLATE_FILE = "chat_template.jinja"
CONFIG_FILE = "tokenizer_config.json"

RESPONSE_TEMPLATE = {
    "version": 1,
    "defaults": {"role": "assistant"},
    "start_anchor_pattern": r"<\|assistant\|><\|effort_[0-9]+\|>",
    "fields": {
        "reasoning_content": {"open": "<think>", "close": "</think>", "content": "text"},
        "tool_calls": {
            "open_pattern": r"<tool_call>\s*<function=(?P<name>[^>\n]+)>",
            "close": "</tool_call>",
            "repeats": True,
            "content": "xml-inline",
            "content_args": {
                "tag_pattern": r"<parameter=(?P<key>[^>\n]+)>\n(?P<value>(?s:.*?))\n</parameter>",
                "value_parser": {"name": "json", "args": {"allow_non_json": True}},
            },
            "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}},
        },
        "content": {"close": [NAME[TURN_END], END_NAME], "content": "text"},
    },
}


def template() -> str:
    """The text of chat_template.jinja."""
    return resources.files(__package__).joinpath(TEMPLATE_FILE).read_text(encoding="utf-8")


def config() -> dict:
    """What tokenizer_config.json holds."""
    added = {str(number): {"content": name, "special": TOKENS[name].special if name in TOKENS else True,
                           "lstrip": False, "rstrip": False, "normalized": False, "single_word": False}
             for number, name in sorted(NAME.items())}
    return {"added_tokens_decoder": added, "bos_token": END_NAME, "eos_token": NAME[TURN_END],
            "add_bos_token": False, "add_eos_token": False, "response_template": RESPONSE_TEMPLATE}


def export(folder) -> list[str]:
    """Write chat_template.jinja and tokenizer_config.json into folder: their names."""
    folder = Path(folder)
    (folder / TEMPLATE_FILE).write_text(template(), encoding="utf-8", newline="\n")
    (folder / CONFIG_FILE).write_text(json.dumps(config(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                                      newline="\n")
    return [TEMPLATE_FILE, CONFIG_FILE]


def fingerprint(version: str) -> str:
    """What decides the tokens of every element: version (the code's, wpt_formats.VERSION), the token table and
    the template, hashed."""
    table = [[token.name, token.id, token.special] for token in TOKENS.values()]
    return hashlib.sha256(json.dumps([version, table, template()]).encode("utf-8")).hexdigest()
