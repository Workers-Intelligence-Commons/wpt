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

Recording everything does not widen what may be recorded: the rules of
[training.md](training.md) still apply to every element. An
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
  and score ([training.md](training.md), "Runs"). It is never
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
| `json` | `value` | a structured value: any JSON value; a harness builds it, the model never writes one ([The answer](#the-answer)) |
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
a corpus holds it only when it holds the passages it quotes
([data-selection.md](data-selection.md), "Conversations that quote
texts"). The licenses, credits and erasures of a quoted text reach the
conversation ([erasure.md](erasure.md), "What happens once it is
admitted").

## The answer

The model never writes JSON, except its tool calls, which other harnesses
parse as JSON: it writes text and special tokens, and the harness builds
every `json` block and value in the records, in a shape that can later go
back into a depot, as conversations for the `answer-as-assistant` step
for example.

The model's final reply, its last assistant message, one with no tool call,
is its answer, as text. The agent loop (`wpt_agent.loop`) then adds one
user turn that asks for its confidence, a number from 0 to 100 and nothing
else, the same question for every task (`CONFIDENCE` in
`wpt_agent/loop.py`, the one place it is written). The model's reply to it
is read, divided by 100, and the loop builds the attempt's
`metadata.answer`, which the task's check reads
([training.md](training.md), "Scores"):

```json
{"answer": "calc.py adds instead of subtracting; fixed line 12.", "confidence": 0.8}
```

- `answer`: the final reply's text, its text blocks one per line, its
  thinking left out. In a file-changing task it is the reply's text too.
- `confidence`: the reply to the question, from 0 to 100, divided by 100.
  In a file-changing task it is how sure the model is that the task's check
  will pass.

The reply counts when its text, spaces around it aside, is a number from 0
to 100 written with digits and at most one decimal point (`80`, `72.5`),
and nothing else: thinking before it is not part of its text, and a tool
call, a `%`, a word or a number above 100 make it count as none. A final
reply closed by the end of a document instead of `<|im_end|>` is a final
reply too. A reply that is not such a number, or that a limit cuts, scores
the attempt 0; so does an attempt that ends with no
final reply, stopped by a limit or by the end of a document written in a
turn with a tool call: its `metadata.answer` is `null`, the shared check
library that every check calls scores its `correct` part 0, and the step
that learns makes the whole attempt worth 0, whatever its other parts
(training.md, "Rewards"). The confidence turn counts against
`max_tokens` and the context, not against `max_turns`. No task's
instructions ask for a block or say how to answer. There is no way to
abstain: "I don't know" is never a way out that costs nothing.

## In a depot

A conversation is a depot item of kind `conversation`, its content the
object above ([data-selection.md](data-selection.md), "Items"). The depot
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
below, and the `answer-as-assistant` step reads them ([training.md](training.md), "The answer-as-assistant
step").

## The chat format

`wpt_formats` owns how an element the depot delivers becomes tokens. The
depot owns the records and their JSON Schemas; `wpt_formats` takes them as
they come and adds four operations:

- `check`: whether an element holds what its format needs, naming the
  exact place that does not (`Refused`, with its `place`).
- `render`: an element as token ids, with the tokens the model learns. A
  plain text is its tokens and the end of a document; a conversation is the
  chat format below; a task is its content as JSON text, which no step
  learns. Training, inference (`wpt chat`, `wpt_agent`, `wpt_inference`),
  evaluation and the drafter all go through it.
- `read`: what the model wrote for a turn, as its assistant message.
- `export`: the files that let tools outside WPT write and read the format
  ([Outside WPT](#outside-wpt)).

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

- Turns are ChatML, as Qwen3-Coder's chat template writes them: each turn
  opens with `<|im_start|>`, its role (`system`, `user` or `assistant`) and
  a line break, written as text, and closes with `<|im_end|>` and a line
  break. A harness's `developer` role is `system`.
- A turn's blocks keep their order. Blocks after the first are separated
  by a line break.
- Tools offered in a conversation without a system message get a system
  turn of their own.
- An assistant turn writes its blocks exactly as Qwen3-Coder writes a
  reply: a thinking block ends with a blank line, a tool call after text
  follows a blank line, and one call follows another on the next line.
  Each argument is written as it is when it is a string, as JSON
  otherwise, with no escaping.
- Thinking of earlier assistant turns stays in the history.
- Tool results are a user turn, as Qwen writes them: each result between
  `<tool_response>\n` and `\n</tool_response>\n`, and the results of
  consecutive tool messages in one turn. The first line of a result is the
  name of the call it answers (the latest call of that id before it; empty
  for a call with no name), so the model reads which tool answered without
  matching the order of its calls; a template or parser that reads a
  result as plain text keeps that line as part of it.
- A text block `by` the harness is written between `<|harness|>` and
  `<|/harness|>`, so the model tells the harness's words from its author's.
- A `json` block of a system or user message, or of a tool result, is
  written as its JSON text between `<json>` and `</json>`.
- An `excerpt` block is written as the passage it quotes, its `exact`, as
  a text block is: a corpus holds the conversation only where that passage
  is in the quoted text.
- A `tools` block is written in its place as the system turn writes the
  conversation's tools, each tool as JSON, one per line, between `<tools>`
  and `</tools>`: a model reads the definition of a tool where it arrived,
  before the calls that use it. A tool known by its name alone is written
  as `{"name": ...}`.
- A tool call kept `raw` with a `name` is written as a call whose raw text
  stands in the place of its arguments: `<function=shell>\n{raw}\n</function>`.
  One without a `name` is written as its whole raw text between
  `<tool_call>\n` and `\n</tool_call>`.
- The model never writes JSON but its tool calls ([The answer](#the-answer)):
  a `json` block in an assistant message, which only a harness builds, is
  never written as tokens.
- Recorded but not written as tokens: `file` blocks (no model reads
  media yet), a `tool_result`'s `error`, `value` and `conversation`, an
  assistant message's `end` and the conversation's `harness`.
- Never written as tokens: `metadata`.

A model learns to predict only its replies: an assistant turn's content and
its closing `<|im_end|>`, never the `<|im_start|>assistant\n` that opens it,
a reasoning level, or the line break after `<|im_end|>`. The other turns are
context it reads.

The texts between two tokens of the format are encoded at once, as a
tokenizer reads the text of the exported template, with one exception: the
`assistant\n` that opens an assistant turn is encoded apart from the
reply's text, as a server encodes the prompt `<|im_start|>assistant\n` apart
from what the model writes after it. Both give the same tokens unless the
reply starts with whitespace other than one space. Encoding text never
produces a token of the format, so text typed inside a message, such as
`<|im_end|>` or `<tool_call>`, stays text and cannot imitate the structure.

Rendering is append-only, up to the reasoning level of the last turn: the
tokens of a conversation's first turns start the tokens of the conversation
with more turns, except from the level that closes the last of the first
turns, when that turn is not an assistant's. That level is the one the
request names ([Reasoning levels](#reasoning-levels)); in the longer
conversation it is the level the next assistant message stores, or none when
another turn follows, or more tool results join the turn. A client keeps a
cache of the model's reading valid from one turn to the next when it keeps
every earlier message as it sent it, stores on each assistant message the
level it asked for (`effort`), and asks for the same level as the next turn
stores: the tokens of the prompt, `<|im_start|>assistant\n` included, then
start the tokens of the conversation that holds the reply.

## Reasoning levels

Each of 21 tokens, `<|effort_0|>`, `<|effort_5|>`, up to `<|effort_100|>`,
is a reasoning level. The level of an assistant turn is the last token of
the turn that hands over to it, right before that turn's `<|im_end|>`:
`<|im_start|>user\nQuestion<|effort_30|><|im_end|>\n<|im_start|>assistant\n`.
The model never learns to write a level.

Every turn followed by an assistant turn closes with the level that
assistant message stores in `effort`, else 50 (`DEFAULT_EFFORT`), never the
level a request names: the tokens of the turns already read never depend
on the request. The last turn of a conversation, when it is not an
assistant turn, closes with the level the request names: `effort`, a number
rounded to the nearest step of 5 within 0 and 100, or OpenAI's
`reasoning_effort` word: `none` 0, `minimal` 10, `low` 25, `medium` 50,
`high` 75, `xhigh` 90, `max` 100; with neither, 50. It does so whether or
not a prompt for the answer is asked, so that prompt is
`<|im_start|>assistant\n` alone, the generation prompt a Qwen3-Coder
parser expects. An assistant turn right after another assistant turn, or
first in the conversation, has no turn before it to carry a level, and
reads none.

WPT's harness asks for every turn of an attempt at one level and stores it
on each message, and `wpt chat --effort N` does the same.

The `answer-as-assistant` steps train on the stored levels; each time a
conversation goes into an update, with the probability of their
environment's `default_levels` setting, every level of it is 50 instead,
so the model learns to answer under both ([training.md](training.md),
"The answer-as-assistant step").

## Reading a reply

`wpt_formats.read` reads what the model wrote for a turn, from its token
ids or from its text as a server returns it, up to the `<|im_end|>` that
closes it. It gives the message's thinking, text and tool calls, each
call's id `call-1`, `call-2` and on in the turn. An argument whose
parameter the tool's JSON Schema types as anything but a string is read as
JSON when it parses; every other argument stays the text the model wrote.
A call whose content has no function is kept `raw`, and the agent loop
answers it that it could not be read. Anything else that does not follow
the form exactly (an unclosed tag, a broken call) stays text, its tokens
written as their names, and so do `<json>` tags the model writes. A reply
read back renders the same tokens the model wrote whenever it follows the
form.

## Tokens

The tokens of the format have fixed ids, the same in every vocabulary, so
the format never depends on a vocabulary ([tokenizer.md](tokenizer.md)).
The tokenizer reserves ids 257 to 512 and never produces them from text;
`wpt_formats.tokens` names those given. An id once given never changes,
and a new token takes the next free id; a token no format writes stays
reserved and unused. Giving a new id needs no new vocabulary, since every
vocabulary already reserves it.

`Special` is how an export declares the token, as Qwen's tokenizer
settings declare the tokens they share: a server that skips special tokens
leaves those out of the text it returns, and keeps the markers of a reply
and of a tool result, which a Qwen3-Coder parser reads.

| Id | Token | Special | Use |
| --- | --- | --- | --- |
| 256 | `<\|endoftext\|>` | yes | END, the start and end of a document; the name an export gives it |
| 257 | `<\|im_start\|>` | yes | the start of every turn, before its role |
| 258 | `<\|im_end\|>` | yes | the end of every turn; the EOS of an export |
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
| 276 | `<function=` | no | a call's function, its name and `>` written as text after it |
| 277 | `</function>` | no | |
| 278 | `<parameter=` | no | an argument, its key and `>` written as text after it |
| 279 | `</parameter>` | no | |
| 280 to 300 | `<\|effort_0\|>` to `<\|effort_100\|>` | yes | the reasoning levels, in steps of 5 |

## Outside WPT

`wpt train` writes into every model folder what `wpt_formats.export`
gives:

- `chat_template.jinja`, the chat format as a Jinja template. It takes the
  conversation records above or OpenAI chat messages (a string content,
  `reasoning_content`, `tool_calls`, tool messages with `tool_call_id`),
  and the variables `add_generation_prompt`, `effort` and
  `reasoning_effort`. A tokenizer that reads its text, each token name one
  token, gives the ids `render` gives, which a test of `wpt_formats` holds
  for conversations of every block type. A server tokenizing that text
  makes a token of a token name typed in a message, which `render` never
  does.
- `tokenizer_config.json`: the tokens a Hugging Face tokenizer adds
  (`added_tokens_decoder`, each with its special flag), `<|endoftext|>` as
  its bos token, `<|im_end|>` as its eos token, and `response_template`,
  the declarative parser of a reply that Transformers' `parse_response`
  and vLLM's response-template parsers read, anchored on
  `<|im_start|>assistant\n`. It reads JSON from every argument that parses
  as JSON, without the tool's schema.

The template holds `<tool_call>`, `<function=` and `<parameter=`, so
llama.cpp reads it as a Qwen3-Coder template: its generation prompt, what
`add_generation_prompt` adds to the template's text, is
`<|im_start|>assistant\n`, and its Qwen3-Coder parser reads a reply's
thinking, text and calls, each argument typed by the tool's schema. The
`qwen3_coder` tool parsers of other servers read the calls too.
