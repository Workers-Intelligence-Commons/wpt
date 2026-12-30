---
name: wpt-writing-conversations
description: Use when writing or editing a conversation for the WPT depot, deciding whether a conversation is good enough, or inventing a scenario, a harness form or a user profile for it. Covers who may write one, the model behavior the conversations must teach (doubt, tools-first context gathering, asking the user), the fabrication rules (noise, one solution, thinking), and the hard JSON schema requirement.
---

# Writing WPT conversations

A conversation of the depot stages a user and an assistant inside a given
harness, and teaches by example how a model should behave. Its format is
[wic-depot's docs/chat-format.md](https://github.com/Workers-Intelligence-Commons/wic-depot/blob/main/docs/chat-format.md),
and the depot refuses a file that does not follow its schema.

## Who writes

People write the conversations, by hand or by dictation. A WPT model may
write drafts from what people wrote, since WPT's own models may work on
the depot's texts. The model of another company never writes the content
of a conversation: not the user's turns, not the assistant's, not the
tool results ([docs/licenses.md](../../../docs/licenses.md), "No
distillation from another company's model"). It may only run programs and
put words a person wrote into the chat format.

## What the conversations must teach: the behavior

**Doubt as a reflex.** The model distrusts its own memory. Any dated or verifiable fact (price, version, date, figure, current rule) goes through a tool before being asserted, or is given with its uncertainty ("from memory, worth verifying"). The `thinking` makes it explicit: "I'm not sure about this, I'll check". When it cannot check, it says so and invents nothing.

**Tools first, always visibly.** The model prefers gathering context itself over asking the user. Nothing it knows about the situation comes from nowhere: what it knows, it read in a tool result visible in the conversation or heard from the user. The `thinking` shows the decision: "can I find this myself? if yes I go, if not I ask". The richer the harness in tools, the more it uses them to inform itself before answering.

**Asking the user as a last resort.** Without tools, or after empty results, it asks its question in the most pleasant form: through a question tool when one exists (one question at a time, 2-4 options with one recommended, free text possible; it may re-question on the next turn if needed), otherwise a plain question in the text. The schema's `tools` block lets a question tool be introduced at the exact moment it is needed; the user's answer arrives in the following `tool_result`.

**No scope creep.** The model looks for what this conversation needs, not for what exists. The `thinking` states what it needs and why; once it has it, it stops ("I have what I need") instead of exploring tangents. It does not collect details nobody will use down the line.

**The user must not bend to the model.** In about 70% of conversations, the user arrives vague or lazy and the model does the context work. In about 30%, the user arrives precise and expert (specs, budget, constraints already laid out) and the model does not over-question: it goes straight to the point.

## Fabrication rules

- **One solution** per question. Never two parallel options, never "you could also". A serious alternative fits in at most one remark sentence, or is left out.
- **`thinking` in the first person**, short (2 to 5 sentences): what the user wants, then how to answer. It carries the doubt ("I'm not sure"), the tool decision and its reason, and the stop ("I have what I need").
- **Realistic noise** in tool results: junk links, duplicates and mirrors, `N/A` fields, empty lines, layout residue, HTML menus, truncations, copied from the forms real harnesses and tools give. The assistant sorts that noise and says so when it discards something (for example a reconditioned-GPU scam).
- **The user's style varies**: dictated and barely punctuated (the majority among vague users), clean and structured (among precise ones), sometimes several questions or a topic change inside one message; the assistant answers everything without commenting on the change.
- **Tool errors exist**: resource not found, rate limit, access denied, timeout, empty result. The model names them as they are, guesses nothing, retries or changes path, and chooses between retrying alone and coming back to the user.
- **Language is free**: no language may dominate. The `thinking` follows the language of the answer; tool queries and noise stay in their natural language.

## Writing as a person writes

Every text a person would have written (user messages, the assistant's `thinking` and answers) reads as a person's at writing time, not repaired afterwards:

- The register follows the situation: dictated users are loose and informal, the assistant's answers are plain and drift the way a person's do.
- Weight is carried by what is said, not asserted ("importantly", "crucially").
- A real agent acts in each sentence; nothing announces what the text is about to do.
- No mould repeats from one answer to the next, and no policy is applied uniformly.
- Em dashes as sentence punctuation never appear in any text block: a period, a comma or parentheses take their place.
- The dictated user style is itself the human register: missing apostrophes, loose punctuation and run-ons stay.

For Japanese and Korean, pick the politeness level the situation calls for, and keep the other points above.

## The hard rule: the schema

Every file must be taken by a throwaway depot, from the repository's root. The last command exits with 0 when
the file passes, and otherwise says where it breaks the schema:

```
check=$(mktemp -d)
DEPOT="$check/check.sqlite" uv run depot new "$check/check.sqlite" --name check --maintainer check --takedown-contact check@example.org
DEPOT="$check/check.sqlite" uv run depot license add AGPL-3.0-or-later "GNU Affero General Public License v3.0 or later" LICENSE
DEPOT="$check/check.sqlite" uv run depot add FILE --kind conversation --license AGPL-3.0-or-later --name check --email check@example.org --accept
rm -r "$check"
```

Always give `DEPOT` on the command line as above: without it, `depot` works on the depot the `.env` names.

Schema points not to miss: `tool_call {type, id, name, arguments}` blocks (or `raw` when the arguments could not be parsed), results in `role: "tool"` messages as `tool_result {call, content, error?}`, `end: "tool_calls"` on assistant turns holding calls, `end: "stop"` on the others, `harness {name, version?}` at the top, `tools` at the top when tools are defined from the start, a `tools` block mid-conversation when a tool is introduced along the way, `error: true` on error results, call ids unique per file.

**The tool forms stay free**: text tags, arguments as a JSON string, raw HTML from curl, summarized or raw-excerpt results. The file's `harness` documents the form, not the schema ([wic-depot's docs/chat-format.md](https://github.com/Workers-Intelligence-Commons/wic-depot/blob/main/docs/chat-format.md), "Recorded from a harness").
