# Chat format

A conversation is always stored as one JSON object. The chat format turns
that object into tokens for a model, with tokens of its own marking its
structure (`wpt_formats`, [The chat format](#the-chat-format)). The object
is the record; the tokens are only one way of reading it.

## Everything is recorded

A conversation holds every element of what happened: the text, the
thinking, each tool call with its arguments, each tool result, and each
structured output. Every element is recorded, even when no training uses
it yet. The chat format decides which elements become tokens, so a later
format can train on an element that an earlier one skipped, without
recording anything again.

Recording everything does not widen what may be recorded: the rules on
what may be trained on still apply to every element. An
`assistant` message in a demonstration is written by a person, never by
another company's model; it may start as a draft of a WPT model that the
person then edits or confirms, and its metadata records that
([Model drafts](#model-drafts)).

## The object

```json
{
  "tools": [
    {"name": "read_file", "description": "Read a file of the project.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
  ],
  "messages": [
    {"role": "user", "content": [{"type": "text", "text": "What does setup.py install?"}]},
    {"role": "assistant", "content": [
      {"type": "thinking", "text": "The answer is in the script itself."},
      {"type": "tool_call", "id": "c1", "name": "read_file", "arguments": {"path": "scripts/setup.py"}}
    ]},
    {"role": "tool", "content": [
      {"type": "tool_result", "call": "c1", "content": [{"type": "text", "text": "..."}]}
    ]},
    {"role": "assistant", "content": [{"type": "text", "text": "The PyTorch build for this machine's GPU."}],
     "metadata": {"draft": {"model": "wpt-small", "weights": {"model.safetensors": "<sha256>"},
                            "sha256": "<sha256 of the draft's content>", "edited": true}}}
  ],
  "metadata": {"step": "finish-tasks", "task": "<task id>", "round": 1}
}
```

- `tools`: the tools offered from the start of the conversation, each with
  its `name`, and with its `description` and the JSON Schema of its
  `parameters` when they are known: a harness may announce a tool by its
  name alone and give the rest later, in a `tools` block
  ([Blocks](#blocks)), or never. Empty or absent when none is offered.
- `messages`: in order. Each message has a `role` (`system`, `user`,
  `assistant` or `tool`) and a `content` list of blocks, in the order they
  happened: thinking, then a call, then more thinking, then text, stays in
  that order. An `assistant` message may have no block: when a model closes
  its turn without writing anything, the record says exactly that. A
  message of any other role holds at least one block. A message may also
  hold `metadata`, a JSON object never written as tokens; its one named
  field is `draft` ([Model drafts](#model-drafts)).
- `end`: optional, on an `assistant` message only. How its turn ended:
  `stop` when the model closed it with no tool call, `tool_calls` when the
  model closed it holding calls, whether they ran or not, and `limit` when
  a limit cut it before the model closed it.
- `effort`: optional, on an `assistant` message only. The reasoning level
  its turn was written at, a whole number from 0 to 100 in steps of 5
  ([Reasoning levels](#reasoning-levels)). WPT's own harness and `wpt chat`
  record it on every message they keep. The depot's schema does not hold it,
  so a conversation of the depot never has one.
- `harness`: optional. The agent harness whose forms the conversation
  follows (Claude Code, OpenCode, Pi), as `name` and, when it is known,
  `version` ([Recorded from a harness](#recorded-from-a-harness)).
- `metadata`: optional. What identifies the conversation where it was
  recorded, as any JSON object: a training attempt's step, task, round
  and score. It is never
  written as tokens.

A conversation without any `metadata`, or whose messages hold none, stays
valid, and so does one without any of the optional fields above.

## Model drafts

An `assistant` message may start as a reply a WPT model drafted, which a
person then edited or confirmed as it is. The message's `metadata.draft`
records where it started:

- `model`: the name of the model folder that wrote the draft.
- `weights`: the sha256 of each weights file of that folder, by file name,
  so the exact model is known even after the folder is renamed.
- `sha256`: the sha256 of the draft's `content` as the model wrote it: the
  JSON text of the block list with sorted keys, no spaces, characters
  outside ASCII kept as they are, and a whole number written as an
  integer (`2.0` as `2`).
- `edited`: whether the person changed it, which is whether the sha256 of
  the message's `content` now differs from `sha256`.

`metadata.draft` is a claim the person who adds the conversation makes.
The depot checks only its shape, through the kind's schema, and refuses a
`draft` on any message but an `assistant` one: nothing checks that a WPT
model wrote the draft, its `model`, `weights` or `sha256`, or that
`edited` matches the content. An unedited confirmed draft is allowed:
confirming it is the person's choice that the reply is right. A message
with no `draft` was written by the person from the start.

## Blocks

| `type` | Fields | What it holds |
| --- | --- | --- |
| `text` | `text`, `by` (optional) | text shown to the other side; `by: "harness"` when the harness added it inside a message of another author |
| `thinking` | `text` | reasoning written before or between other blocks |
| `tool_call` | `id`, `name`, then `arguments` or `raw` | a call to one of the tools; `arguments` is a JSON object that matches the tool's `parameters`; `raw`, in its place, keeps what the model wrote when its arguments could not be parsed: with `name`, the text of its arguments; without `name`, the whole call |
| `tool_result` | `call`, `content`, `error`, `value`, `conversation` (the last three optional) | the answer to the `tool_call` whose `id` is `call`; `content` is a list of blocks, the text the model saw; `error` is `true` when the call failed; `value` is what the tool returned in structured form when it is known, any JSON value; `conversation` is the id of the depot conversation of the sub-agent that produced the result |
| `json` | `value` | a structured value: any JSON value; a harness builds it, the model never writes one ([The chat format](#the-chat-format)) |
| `file` | `sha256`, `media_type` | a media file such as a screenshot, stored next to the record and named by its sha256 |
| `excerpt` | `source`, `selector` | a passage of a plain text of the depot, quoted by its content ([Excerpts](#excerpts)) |
| `tools` | `tools` | the tools defined from this point on, a list of the same shape as the conversation's `tools` |

A new kind of element gets a new block type, and existing blocks keep
their meaning.

## Recorded from a harness

An agent harness wraps a model with its own forms: it announces tools,
adds text of its own, repairs or refuses calls, and runs sub-agents. The
chat format records what each of these did, so a conversation with a
harness is kept without loss:

- `harness` names the harness and its version.
- A tool announced by its name alone is a tool of `tools` with only its
  `name`. Its definition, when the harness gives it later, is a `tools`
  block where it arrived: in the content of a tool result, when a tool
  loads others, or in a system message, when the harness defines tools
  outside any call. The definitions stand in that block, not in the text
  around it.
- Text the harness added inside someone else's message is a text block
  with `by: "harness"`: a reminder after the results of a tool, a notice
  at the head of a result, a reminder at the end of a search result. It
  stands in a user or system message or in a tool result, never in an
  assistant message, whose text is the model's own. Without `by`, a text
  block is the message's author's.
- A call whose arguments the harness could not parse keeps what the model
  wrote in `raw`, instead of `arguments`. When the harness read the
  call's name apart from its arguments, the call keeps that `name` and
  `raw` holds the text of the arguments alone; otherwise the call has no
  `name` and `raw` holds the whole call.
- A tool's structured return (an exit code, a program's output value)
  goes in its result's `value`, and the text the model read stays in
  `content`.
- The result of a sub-agent names the sub-agent's own conversation, a
  conversation of the same depot, in `conversation`.
- Each assistant message says how its turn ended in `end`.

Calls nested inside a tool that runs a program are not calls of the
conversation: the program is the call's argument, and what it returned may
go in `value`. How a call travelled between the model and the harness (a
string or an object, its tags, its chunks), side requests that make a
title, and the quotation marks a harness puts around a person's message
are not recorded. A harness's `developer` role is `system`.

```json
{
  "harness": {"name": "opencode", "version": "1.19.6"},
  "tools": [{"name": "find_tools", "description": "Load the definitions of tools.",
             "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
            {"name": "shell"}, {"name": "subagent"}],
  "messages": [
    {"role": "user", "content": [{"type": "text", "text": "Why does the test fail?"}]},
    {"role": "assistant", "end": "tool_calls", "content": [
      {"type": "tool_call", "id": "c1", "name": "shell", "raw": "{\"command\": \"bun test"},
      {"type": "tool_call", "id": "c2", "name": "find_tools", "arguments": {"query": "shell"}},
      {"type": "tool_call", "id": "c3", "name": "subagent", "arguments": {"prompt": "Find where the test lives."}}
    ]},
    {"role": "tool", "content": [
      {"type": "tool_result", "call": "c1", "error": true,
       "content": [{"type": "text", "text": "The tool input could not be parsed as JSON."}]},
      {"type": "tool_result", "call": "c2", "content": [
        {"type": "tools", "tools": [{"name": "shell", "description": "Run a command.",
                                     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]}]},
      {"type": "tool_result", "call": "c3", "conversation": "my-depot-41",
       "content": [{"type": "text", "text": "test/calc.test.ts"}]}
    ]},
    {"role": "assistant", "end": "tool_calls", "content": [
      {"type": "tool_call", "id": "c4", "name": "shell", "arguments": {"command": "bun test test/calc.test.ts"}}
    ]},
    {"role": "tool", "content": [
      {"type": "tool_result", "call": "c4", "value": {"exitCode": 1}, "content": [
        {"type": "text", "text": "1 failed\n\nExit code: 1"},
        {"type": "text", "text": "Fix the test before going on.", "by": "harness"}]}
    ]},
    {"role": "assistant", "end": "stop", "content": [{"type": "text", "text": "calc.ts subtracts instead of adding."}]}
  ]
}
```

## Excerpts

An `excerpt` block quotes a passage of a plain text of the depot that
holds the conversation instead of copying it in a text block. `source` is
the id of the quoted text. `selector` is a W3C Web Annotation
TextQuoteSelector (https://www.w3.org/TR/annotation-model/#text-quote-selector):

```json
{"type": "excerpt", "source": "my-depot-17",
 "selector": {"type": "TextQuoteSelector", "exact": "the passage itself",
              "prefix": "words right before ", "suffix": " words right after"}}
```

- `exact`: the passage, character for character.
- `prefix` and `suffix`, optional: the characters right before and right
  after it, which tell apart two places of the text that hold the same
  passage.

A place of the text matches the selector when the text holds `prefix`,
`exact` and `suffix` there, one after the other; matches may overlap. A
quote finds its passage by its content, so it still finds it after a
change of the text moves it. An excerpt counts only when its selector
matches exactly one place.

An excerpt stands in a `user` message, or in the content of a
`tool_result`. A system or assistant message holds none, so no
conversation teaches the model to quote.

A conversation depends on every text it quotes, which it never declares:
a corpus holds it only when it holds the passages it quotes. The licenses, credits and erasures of a quoted text reach the
conversation.

## In a depot

A conversation is a depot item of kind `conversation`, its content the
object above. The depot
checks it against the kind's JSON Schema when it is added
(`packages/depot/src/depot/kinds/conversation.schema.json`): only
an `assistant` message holds `thinking` or `tool_call` blocks, a
`draft` or an `end`, only a `tool` message holds `tool_result` blocks,
only a `user` message or a tool result holds `excerpt` blocks, only a
`system` message or a tool result holds `tools` blocks, and an
`assistant` message holds no text block `by` the harness. A tool call
holds exactly one of `arguments` and `raw`. A refusal names the place
that does not match and the rule it breaks.

On an add, and on a change of a conversation's content, the depot also
refuses an excerpt whose `source` is no text of the depot, is an item, or
has a current content version its selector does not match at exactly one
place, or whose `exact` is empty. The quoted text is read as its parts,
so a text of any size is never read whole. It refuses as well a tool
result whose `conversation` is no text of the depot, or a text of another
kind than `conversation`, so a sub-agent's conversation is added before
the conversation that names it. A change of content keeps, unchecked, the
names the version it changes held: an erasure that removes a sub-agent's
conversation whole leaves its name in the conversations that name it,
which then names no text, and those conversations can still change. A
conversation never depends on the sub-agent's conversation it names: a
corpus takes each on its own, and nothing of one reaches the other.

A conversation is never a plain text that the `read-text` step reads. A
corpus keeps every conversation it takes from its snapshot as its JSON, in
text files of their own; training makes their tokens in the chat format
below, and the `answer-as-assistant` step reads them.

## The chat format

The chat format is how WPT turns a conversation into tokens. Training,
writing, evaluation and the drafter all read a conversation through it,
so a model always reads what it was trained on.

The model never writes JSON but its tool calls: it writes text and the
format's tokens, and the harness builds every structured value in the
records.

A conversation is written as:

```text
END
<|im_start|>system\n{text}\n\n<tools>\n{each tool as JSON, one per line}\n</tools><|im_end|>\n
<|im_start|>user\n{text}\n<|harness|>{text the harness added}<|/harness|>\n<json>\n{value}\n</json><|effort_50|><|im_end|>\n
<|im_start|>assistant\n<think>\n{thinking}\n</think>\n\n{text}\n\n<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n
<|im_start|>user\n<tool_response>\n{the called tool's name}\n{result}\n</tool_response>\n<|effort_50|><|im_end|>\n
<|im_start|>assistant\n
```

The lines above only separate the turns: one turn follows the other with
nothing between them but the line break written after each `<|im_end|>`.

- Turns are ChatML, as Qwen3-Coder's chat template writes them, so tools
  built for that template read WPT's models.
- A turn's blocks keep their order.
- Thinking of earlier assistant turns stays in the history.
- Tool results are a user turn. Each result starts with the name of the
  call it answers, so the model knows which tool answered without
  matching the order of its calls.
- Text the harness added is marked as such, so the model tells the
  harness's words from its author's.
- An excerpt is written as the passage it quotes.
- A tool's definition is written where it arrived, before the calls that
  use it.
- Files, a tool result's structured value and the harness's name are
  recorded but not written as tokens. The metadata never is.

A model learns to predict only its replies: an assistant turn's content
and its closing `<|im_end|>`. The other turns are context it reads.

Text typed inside a message never becomes a token of the format, so a
message cannot imitate the structure.

Rendering only adds to the end: the tokens of a conversation's first
turns start the tokens of the same conversation with more turns. A client
that keeps every earlier message as it sent it keeps its cache of the
model's reading valid from one turn to the next.

## Reasoning levels

Each of 21 tokens, `<|effort_0|>` to `<|effort_100|>` in steps of 5, is a
reasoning level. The level of an assistant turn is the last token of the
turn that hands over to it, right before its `<|im_end|>`. The model
never learns to write a level.

A turn already read always closes with the level its assistant message
stored, else 50, so the tokens of the history never depend on the
request. The last turn closes with the level the request names: a number
from 0 to 100, or one of OpenAI's `reasoning_effort` words.

The model learns to answer both at the stored levels and at the default
level, so a request that names none still gets a fitting answer.

## Tokens

The tokens of the format have fixed ids, the same in every vocabulary,
so the format never depends on a vocabulary ([tokenizer.md](tokenizer.md)).
An id once given never changes. A new token takes the next free id among
the reserved ones, and needs no new vocabulary.

| Id | Token | Special | Use |
| --- | --- | --- | --- |
| 256 | `<\|endoftext\|>` | yes | the start and end of a document |
| 257 | `<\|im_start\|>` | yes | the start of every turn, before its role |
| 258 | `<\|im_end\|>` | yes | the end of every turn |
| 259 | `<think>` | no | a reply's thinking |
| 260 | `</think>` | no | |
| 261 | `<tools>` | yes | tool definitions |
| 262 | `</tools>` | yes | |
| 263 | `<tool_call>` | no | a reply's tool call |
| 264 | `</tool_call>` | no | |
| 265 | `<tool_response>` | no | a tool result |
| 266 | `</tool_response>` | no | |
| 267 | `<json>` | yes | a structured value |
| 268 | `</json>` | yes | |
| 269 to 273 | `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|tool\|>`, `<\|end\|>` | yes | reserved, unused |
| 274 | `<\|harness\|>` | yes | text the harness added |
| 275 | `<\|/harness\|>` | yes | |
| 276 | `<function=` | no | a call's function, its name written after it |
| 277 | `</function>` | no | |
| 278 | `<parameter=` | no | an argument, its key written after it |
| 279 | `</parameter>` | no | |
| 280 to 300 | `<\|effort_0\|>` to `<\|effort_100\|>` | yes | the reasoning levels |

"Special" is how an export declares a token: a server that skips special
tokens leaves those out of the text it returns, and keeps the markers a
Qwen3-Coder parser reads.

## Outside WPT

Every model folder carries the chat format as a Jinja template
(`chat_template.jinja`) and the settings a Hugging Face tokenizer needs
(`tokenizer_config.json`), including a parser for the model's replies.
The template takes WPT's conversation records or OpenAI chat messages,
and gives the same tokens WPT gives. Servers that read Qwen3-Coder's
format, llama.cpp among them, read the template and parse the replies.
