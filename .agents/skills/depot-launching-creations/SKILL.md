---
name: depot-launching-creations
description: Use when launching or organizing the batch creation of WPT conversations (several files, parallel writers, a full pass over the depot), or when writing a brief for the writers. References the depot-writing-conversations skill for the rules each file must follow.
---

# Launching conversation creations

This skill organizes writing conversations in volume. The content and
behavior rules live in the **depot-writing-conversations** skill: every
writer reads it first, along with the schema it points to. The writers are
people or WPT models, never the model of another company (that skill,
"Who writes").

## Organizing the batches

- Split the work into batches of 5 to 10 conversations, one writer per batch.
- **Variety beats theme.** A batch must not be monochrome: vary the contexts (trades, places, life situations), the languages (no dominant one, thinking in the language of the answer), the user profiles (70% vague, 30% precise; dictated or clean), the harnesses (with or without tools, per harness), the lengths (2 to 6 turns), and the luck (tool errors, empty results, questions with no answer). Two conversations of the same batch must not resemble each other on more than one axis.
- Assign each batch its numbering range (`NNN-<slug>.json`, kebab-case slug without accents) to avoid collisions.

## Writing a batch brief

A batch brief invents no rules: it points to the depot-writing-conversations skill and only states what is specific to the batch: the numbering range, suggested scenarios (not imposed), the expected harnesses and languages, and known pitfalls (duplicates across batches, plausible figures, no medical advice, no destructive command).

## Verify before announcing

A batch is not finished when the files are written, but when they have passed:

1. **Schema validation** on every file (command in the depot-writing-conversations skill).
2. **Structural check**: unique call ids, every `tool_result.call` referenced, correct `end`s, no off-schema block.
3. **Behavior check** on a sample: doubt visible in the `thinking`, tools serving context without scope creep, the question to the user (when it comes) single, optioned and recommended, noise present and sorted, one solution per answer.
4. **Writing check** on the same sample, per the depot-writing-conversations skill ("Writing as a person writes"): no em dash as sentence punctuation anywhere, no mould that repeats, no asserted weight, a real agent in each sentence, nothing announced, register drifting the way a person's does. The dictated user styles stay untouched.
5. **Variety check**: at batch level, then over every conversation (languages, profiles, harnesses, lengths: nothing dominates except by a margin decided case by case).

## Reporting

Each writer reports: the list of files (one line each: topic, language, user profile, harness, turns), the small decisions it took, and what deserves a decision above its level, listed, never guessed. The central reviewer validates every file against the schema again before announcing anything.
