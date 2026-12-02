"""Assistant replies: how well does the model predict what an assistant
writes, in conversations no model was trained on?

Each conversation of assistant_replies.json is rendered in the chat format
(wpt_formats.render), the way the answer-as-assistant steps read theirs,
and read whole by the model once. Only the tokens the assistant wrote
count (its thinking, text, tool calls and the closing <|im_end|>, as
wpt_formats marks them): the other turns are context. The loss is the
plain next-token loss of those tokens, the same for every model whatever
loss trained it, so the models of several post-training methods are
compared on one measure of what they learned. Scores, each over the
conversations, paired conversation by conversation:

- nats_per_token: the summed loss of the assistant's tokens over their
  number; chance log of the vocabulary's size (a model that learned
  nothing), ceiling 0;
- bits_per_byte: the same loss in bits over the bytes those tokens decode
  to alone (wpt.eval.held_out.token_bytes: none for the format's tokens,
  whose loss still counts); chance the tokens' log2 of the vocabulary's
  size over the bytes;
- the same two for each language and for the conversations with tools and
  without, as diagnostics.

The conversations were written for this test only, by another company's
model (Claude, by Anthropic), in the depot's conversation format
(docs/chat-format.md) and its JSON Schema, following the kind of
conversations the answer-as-assistant steps train on: several languages,
harnesses with tools and without, vague dictated users and precise ones,
noisy tool results, tool errors, questions to the user, two to six
turns. They are for evaluation only: they must never enter a depot or a
training corpus, since no model may learn from another company's model
(docs/licenses.md), and since a model that read them would no longer be
measured on conversations it never read.

How many: every conversation of the file is read (wpt.eval.sets), 64
of them, about 25,000 tokens of the assistant's in a vocabulary of
16,384. The test serves to compare post-training methods on the same
start model, so what decides is the error of the paired gap between two
models, not of each score. On a first 24 of these conversations, between
the models of pocket-256x11 fine-tuned by answer-as-assistant with the
methods assistant-tokens and assistant-tokens-anchored, the two closest of four methods that
differ, a conversation's paired gap in nats per token varied by about
0.09 from one conversation to the next (by about 0.28 against dynamic
fine-tuning's model). 64 conversations give that closest gap an error of
about 0.012 nats, the validation loss's seed spread (0.01 nats,
docs/knowledge/run-to-run-spread.md): the set adds to a comparison about
what one seed does, which the seeds of the runs compared already
measure, and four times as many conversations would only halve it. The
scores' seed spread is the validation loss's
(wpt.eval.sets.published_spread).
"""

import json
import math
from pathlib import Path

import numpy as np

from wpt_formats import render
from wpt.eval import NotMeasured, Result
from wpt.eval.held_out import token_bytes
from wpt.eval.scores import from_items
from wpt.eval.sets import described, published_spread, read

CONVERSATIONS = Path(__file__).with_suffix(".json")


def load() -> list[dict]:
    """The conversations of the file: [{"id", "language", "conversation"}]."""
    return json.loads(CONVERSATIONS.read_text(encoding="utf-8"))


def has_tools(conversation: dict) -> bool:
    """Whether the conversation offers the assistant a tool, from its start or along the way."""
    return bool(conversation.get("tools")) or any(
        block.get("type") == "tool_call" for message in conversation["messages"] for block in message["content"])


def rendered(tokenizer, conversation: dict) -> tuple[list[int], np.ndarray]:
    """(the conversation's token ids, for each of ids[1:], whether the assistant wrote it)."""
    found = render(tokenizer, conversation)
    return list(found.ids), np.array(found.learn[1:], dtype=bool)


def measured(tokenizer, losses: np.ndarray, ids: list[int], learn: np.ndarray) -> dict:
    """The summed loss in nats of the tokens the assistant wrote, their number and their bytes; losses[i] is the
    loss of ids[i + 1]."""
    tokens = np.asarray(ids[1:], dtype=np.int64)[learn]
    return {"nats": float(losses[learn].astype(np.float64).sum()), "tokens": int(learn.sum()),
            "bytes": int(token_bytes(tokenizer, tokens).sum()) if len(tokens) else 0}


def figures(found: dict, vocab_size: int) -> list:
    """The scores of the module's docstring over the conversations found ({id: measured, with language and
    tools})."""
    log_v = math.log(vocab_size)
    groups = {"assistant_replies": list(found)}
    for language in sorted({one["language"] for one in found.values()}):
        groups[f"assistant_replies.language.{language}"] = [key for key, one in found.items()
                                                            if one["language"] == language]
    for tools in (True, False):
        groups[f"assistant_replies.{'with' if tools else 'without'}_tools"] = [
            key for key, one in found.items() if one["tools"] == tools]
    scores = []
    for name, keys in groups.items():
        if not keys:
            continue
        part = name != "assistant_replies"
        tokens = sum(found[key]["tokens"] for key in keys)
        size = sum(found[key]["bytes"] for key in keys)
        about = "the assistant's tokens" + (f" of {name.split('.', 1)[1].replace('_', ' ')}" if part else "")
        scores.append(from_items(f"{name}.nats_per_token", {key: [found[key]["nats"], found[key]["tokens"]]
                                                           for key in keys},
                                 unit="nats", better="lower", chance=log_v, ceiling=0.0, diagnostic=part,
                                 spread=None if part else published_spread("nats", "loss"), about=about))
        scores.append(from_items(f"{name}.bits_per_byte", {key: [found[key]["nats"] / math.log(2), found[key]["bytes"]]
                                                          for key in keys},
                                 unit="bits per byte", better="lower", ceiling=0.0, diagnostic=part,
                                 chance=tokens * math.log2(vocab_size) / size if size else None,
                                 spread=None if part else published_spread("bits per byte", "loss",
                                                                           tokens / size if size else None),
                                 about=about))
    return scores


def run(context) -> Result:
    conversations = {one["id"]: one for one in load()}
    tokenizer, config = context.tokenizer, context.model.config
    found = {}

    def measure(ids):
        windows = {key: rendered(tokenizer, conversations[key]["conversation"]) for key in ids}
        longest = max(len(window) for window, _ in windows.values())
        if longest > config.block_size + 1:
            raise NotMeasured(f"a conversation of the set holds {longest:,} tokens, more than the model's context "
                              f"({config.block_size + 1:,} with the first token)")
        losses = context.model.losses([window for window, _ in windows.values()])
        for (key, (window, learn)), loss in zip(windows.items(), losses):
            one = conversations[key]
            found[key] = {**measured(tokenizer, np.asarray(loss), window, learn), "language": one["language"],
                          "tools": has_tools(one["conversation"])}

    units = [(key, (one["language"], has_tools(one["conversation"]))) for key, one in conversations.items()]
    scores, summary = read(context, units, measure, lambda ids: figures({key: found[key] for key in ids},
                                                                        config.vocab_size))
    whole = {one.name: one for one in scores}
    nats, bits = whole["assistant_replies.nats_per_token"], whole["assistant_replies.bits_per_byte"]
    data = {"conversations": len(found), "tokens": sum(one["tokens"] for one in found.values()),
            "bytes": sum(one["bytes"] for one in found.values()), "reading": summary,
            "figures": {one.name: one.value for one in scores},
            "each": {key: {name: one[name] for name in ("language", "tools", "tokens", "bytes", "nats")}
                     for key, one in found.items()}}
    lines = [f"{data['conversations']} conversations no model trained on, {data['tokens']:,} tokens the assistant "
             f"wrote ({data['bytes']:,} bytes): {nats.value:.4f} ± {nats.error or 0:.4f} nats per token (chance "
             f"{nats.chance:.2f}), {bits.value:.4f} ± {bits.error or 0:.4f} bits per byte (chance {bits.chance:.2f}). "
             f"{described(summary)}", "", "| part | nats per token | error | bits per byte | error |",
             "| --- | --- | --- | --- | --- |"]
    for one in scores:
        if one.name.endswith(".nats_per_token") and one.diagnostic and one.value is not None:
            other = whole[one.name.replace(".nats_per_token", ".bits_per_byte")]
            lines.append(f"| {one.name.removeprefix('assistant_replies.').removesuffix('.nats_per_token')} | "
                         f"{one.value:.4f} | {one.error or 0:.4f} | {other.value or 0:.4f} | {other.error or 0:.4f} |")
    return Result(data, "\n".join(lines), tuple(scores))
