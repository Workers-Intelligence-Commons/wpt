# Chat format

A conversation is always stored as one JSON object. What the object holds is
the depot's to say:
[wic-depot, docs/chat-format.md](https://github.com/Workers-Intelligence-Commons/wic-depot/blob/main/docs/chat-format.md), "The object", "Blocks", "Recorded
from a harness", "Excerpts" and "Model drafts". The chat format turns that
object into tokens for a model, with tokens of its own marking its structure
(`wpt_formats`). The object is the record; the tokens are only one way of
reading it.

A corpus keeps every conversation it takes from its snapshot as its JSON, in
text files of their own. Training makes their tokens in the chat format, and
the `answer-as-assistant` step reads them. The `read-text` step never reads
a conversation as plain text.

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
