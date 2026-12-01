---
name: wpt-eval
description: Use before writing or changing an evaluation of a trained model or the framework that runs them (wpt eval), and before comparing two models or drawing a conclusion from their results.
---

# Evaluating a model

## A test is one file

The framework runs the tests and records their results. A new test is one
file added to it, and only that. It reaches the model only through the
context the framework gives it.

## A test answers a question about behavior

Each test asks one question about what the model does: does it reuse what
its context says, does it answer from a text it was just given, does it
know what everyone knows.

## Its items come from nowhere the model could have read

A test never reads the depot or the texts of pretraining, in any form.
Its items are made from a seed, written by hand, or taken from the
held-out part of the model's corpus. Hand-written items are split between
a development set and a test set, and come in large numbers: at least a
few hundred per family and per language. A model without a held-out part
is not measured by the tests that need one: no other text takes its
place.

## Every check is deterministic

- No AI model judges an answer. Every check is plain code: an expected
  word at a given place, the exact case, a pattern, a syntax tree.
- Every draw is seeded, so the same weights give the same result.
- A continuous figure (a margin, a rank, a probability) comes before a
  pass or fail on generated text.

## A figure says what it is worth

- Every score gives its chance level and its ceiling where they exist. For
  a choice between answers, chance is what an untrained model gives.
- A diagnostic figure explains others and never decides.
- A test that cannot measure a model says so (`NotMeasured`), with the
  reason, and gives no figure.

## Complete, and compared fairly

An evaluation always runs every test and always writes its results to a
file: no behavior depends on an option. Two models are compared only at
the end of their training, on the same corpus, as their provenance shows.
