# Evaluation

`wpt eval` measures a trained model: it runs a battery of tests on it,
writes their results beside it, and reports every score as one table,
beside a reference model's when one is named.

```sh
uv run wpt eval runs/new --battery pretraining                       # the tests of a pretrained model
uv run wpt eval runs/new --battery pretraining --reference runs/old  # with the gaps to runs/old
```

- `--battery` names the tests run. A test may be in several batteries.
- `--held-out-from KEY` measures the model on the held-out part of the
  corpus delivery `KEY` instead of its own corpus's.
- `--reference` and `--seeds` add the comparison with models evaluated
  already.

## What a test reads

- A test never reads the depot or the texts a model learned from, in any
  form.
- Its items are written by hand, made from a seed, or taken from the
  held-out text.
- A test leans on what the model outputs. It reads the rest of the model
  folder, such as its vocabulary or its printed training lines, only when
  its question needs it.

### The held-out text

A model is measured on the held-out part of its own corpus, or of its
nearest start's that has one. A model that learned plain text after that
start is not measured on it, since those texts may be among what it read.
A model with no such part is not measured by the tests that need one: no
other text takes its place. The code never names a corpus.

`--held-out-from KEY` measures the model on the held-out part of the
corpus delivery `KEY` instead. Nothing then checks what the model learned of
that corpus. A model of another vocabulary than the corpus's reads its
texts made into its own tokens.

A corpus the freight made before its current contract, without a read
log, is still read for its held-out part, as it is, so the models trained
from it stay measured.

A held-out part the dock no longer holds, or that an erasure reached,
refuses the evaluation.

The held-out text is cut into chunks of its bytes, so models of different
vocabularies read the same chunks. A chunk is the item two models are
paired on.

## Fixed sets

- Every test reads a fixed set of items, the same for every model.
  Nothing is drawn at run time, and nothing of the model picks the items.
- A set holds enough items for the order of magnitude a decision needs,
  and no more. Each test's docstring gives its number and why.
- Every check is deterministic code, and every draw is seeded. No model
  judges another's text.

## Scores

Each score carries its error and its items, so that two models can be
paired on the items they share. Where they exist, it also gives its
chance, what a model that learned nothing gives, its ceiling, and its
human reference, the same figure on the true text. A score within two
errors of its chance tells nothing of the model. A diagnostic explains
other scores and never decides.

The seed spread of a score, how much it moves between two runs of one
order with other seeds, comes from the runs `--seeds` names, else from
the published figures of
[knowledge/run-to-run-spread.md](knowledge/run-to-run-spread.md) where
one fits the score.

A test that cannot measure a model says so, with the reason, and gives no
figure. In a battery the run goes on. A test named alone stops the run.

## Results

Each test's result goes to `evals/<name>.json` in the model folder, and
the report to `evals/report/`. The model's own files, its weights,
licenses, notice and model card, are never changed. A result records the
test file's sha256 and the corpus delivery whose held-out part it read,
so it names the exact code and text that produced it. Training a new model into the folder removes
the old results.

## Comparing two models

Two models are compared on the same fixed sets, item by item, so what an
item's difficulty adds to both cancels in the gap. A gap is significant
only after a correction for the number of scores compared. A score is compared only when both models read the held-out
part of the same corpus delivery and the same test file; otherwise it is
shown and not compared.

The report ends with what differs between the two models without the
comparison controlling it, such as their corpus, code, hardware,
architecture, budgets and seed. Another corpus or vocabulary makes the
comparison invalid.

## Writing a test

A test is one Python file whose `run(context)` returns a `Result`. It
reaches the model only through `context.model`, which runs on a gpu
worker, in token ids. A new file in `apps/wpt/src/wpt/eval/evals/` is a
built-in test, run when a battery in `wpt.eval.BATTERIES` names it. Each
built-in test's docstring says what it measures and how.
