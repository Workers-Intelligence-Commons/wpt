---
name: wpt-eval
description: Use before writing or changing an evaluation of a trained model or the framework that runs them (wpt eval), and before comparing two models or drawing a conclusion from their results.
---

# Evaluating a model

## A test is one file

The framework runs the tests and records their results. A new test is one
file added to it, and only that. It reaches the model only through the
context the framework gives it. A battery names the tests that run
together, and a test may be in several.

## A test answers a question about behavior

Each test asks one question about what the model does: does it reuse what
its context says, does it answer from a text it was just given, does it
know what everyone knows.

## Its items come from nowhere the model could have read

A test never reads the depot or the texts of pretraining, in any form.
Its items are made from a seed, written by hand, or taken from a held-out
text. By default that text is the held-out part of one corpus named in the
code, the same for every model. When a model is measured on the held-out
part of its own corpus instead, a model without one is not measured by
the tests that need it: no other text takes its place.

A test leans on what the model outputs. Reading the rest of the model
folder, such as its vocabulary or its printed training lines, is a
choice to justify by the test's question.

## Every model reads the same fixed set

- Each test reads a fixed set of items, the same for every model, picked
  without anything of the model.
- A set is sized by what its error needs for a decision, and no more. The
  test's docstring gives the number and why.

## Every check is deterministic

- No AI model judges an answer. Every check is plain code: an expected
  word at a given place, the exact case, a pattern, a syntax tree.
- Every draw is seeded, so the same weights give the same result. A
  sampled text depends on its own seed, never on the other texts written
  beside it.
- A continuous figure (a margin, a rank, a probability) comes before a
  pass or fail on generated text.

## A figure says what it is worth

- Every score gives its chance level and its ceiling where they exist. For
  a choice between answers, chance is what an untrained model gives.
- A diagnostic figure explains others and never decides.
- A test that cannot measure a model says so (`NotMeasured`), with the
  reason, and gives no figure.

## Results stay beside the model

An evaluation writes its results and its report in the model folder's
`evals/`, and never changes the model's own files.

## Compared fairly

Two models are compared on the same fixed sets, paired item by item, and
only at the end of their training, on the same corpus, as their
provenance shows.
