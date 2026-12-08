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

## A pretraining test reads a document, not an order

The pretraining battery compares pretrainings, and the assistant battery
compares how models answer someone. An order addressed to the reader
mostly rewards the share of instruction text in a corpus, not the quality
of its pretraining. So an item of the pretraining battery has a right
answer that follows from what the text already is: a convention the
document set, a fact it stated, a structure it opened, its language or its
genre. A request to the model belongs to the assistant battery, in the
conversation format.

To test an item, remove every sentence written as a request to the
reader, for example an imperative or a ban. If the right answer no longer
follows from the text, the item is an order: write it as a fact of the
document, or move it to the assistant battery.

## Its items come from nowhere the model could have read

A test never reads the depot or the texts of pretraining, in any form,
except the fixed texts of `data/eval-texts/`: texts written by hand for the
evaluation, and texts the public depot refused for this use, so that no
snapshot taken after their refusal holds them. Its other items are made
from a seed, written by hand, or taken from the held-out part of the
model's corpus, or of its nearest start's. A model without a held-out part
is not measured by the tests that need one: no other text takes its place.
A model trained on a snapshot of the public depot taken before the refusals is not measured on the depot's fixed texts; a model of another depot is measured on them without that check. The code
never names a corpus: only the person running the evaluation may name
another one.

A held-out part of a corpus is held out only as far as the corpus holds
nothing of it elsewhere, and text is copied, quoted and translated. What
remains favours the model that memorizes most, so a score on a held-out
part can rise with a model's size for a reason that is not its quality. A
comparison across sizes, and a law fitted across them, therefore rests on
the fixed texts, and the held-out part decides only between models of one
size.

A test text is given bare, as its bytes, with nothing a corpus adds around
its documents, because a model scores best on the presentation its own
corpus used.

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

Two models are compared on the same fixed sets and the held-out part of
the same corpus, paired item by item. A comparison holds only at the end of their training, between models trained
on the same corpus, as their provenance shows; models of different corpora
compare only on the fixed texts. Models of different vocabularies compare only on scores that count bytes, not tokens: the fixed texts and the cost-adjusted score.
