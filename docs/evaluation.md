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
  held-out text or the fixed texts.
- A test leans on what the model outputs. It reads the rest of the model
  folder, such as its vocabulary or its printed training lines, only when
  its question needs it.
- In the pretraining battery, an item's right answer follows from what
  its text already is: a convention it sets, a fact it states, a
  structure it opens, its language or its genre. It never follows from an
  order to the reader, since an order mostly rewards the share of
  instructions in a corpus, not the pretraining. To test an item, remove
  every sentence that asks the reader for something: the right answer
  must still follow.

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

A text longer than the model's block is read in windows, of the
held-out text and of the fixed texts alike. Every window after the first
starts in the middle of the text, without END. A model trained with END
opening every window leans on it, and loses more there. So scores on
texts longer than a block, such as the depot's, compare only models
trained with the same share of windows whose first token is read as END.
Whether the measure should change is open.

### The fixed texts

The fixed texts are sets of texts kept in the repository, under
`data/eval-texts/`, that no corpus holds: texts written by hand for the
evaluation, and texts the public depot refused for this use, which no
snapshot of it taken after their refusal holds. Every model reads the
same ones, whatever its corpus. A model that learned plain text from a
corpus that may hold the depot's texts is not measured on them. Each
text is an item two models are paired on.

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

A test whose items grow harder with a level, such as more hand-overs to
follow or a fact further back, scores the level a model reaches: the
levels it passes, its success at each corrected for guessing and summed.
Its ceiling is the number of levels its set holds. A model at that
ceiling needs a set with more levels, not a reading of the figure.

When the right answer could win whatever the text says, because its
words are common, because it takes fewer tokens, or because the text
states a wrong answer a model may just copy, each item is read beside a
twin that differs only by what the answer depends on. The test then
scores what that change does, the item less its twin, and its chance is
no change.

The seed spread of a score, how much it moves between two runs of one
order with other seeds, comes from the runs `--seeds` names, else from
the published figures of
[knowledge/run-to-run-spread.md](knowledge/run-to-run-spread.md) where
one fits the score.

A test that cannot measure a model says so, with the reason, and gives no
figure, and the run goes on with the next test. When that test was
named, the run still ends in an error naming it, after the other tests
and the report.

## Results

Each test's result goes to `evals/<name>.json` in the model folder, and
the report to `evals/report/`. The model's own files, its weights,
licenses, notice and model card, are never changed. A result records the
test file's sha256 and the corpus delivery whose held-out part it read,
so it names the exact code and text that produced it. Training a new model into the folder removes
the old results.

The battery reads one try per answer, in bits per byte or from what the
model outputs once. Several tries with a check that picks one does not
move bits per byte, so judging it needs a test of answers with a
verifier. Nothing measures it.

## Comparing two models

Two models are compared on the same fixed sets, item by item, so what an
item's difficulty adds to both cancels in the gap. A gap is significant
only after a correction for the number of scores compared. A score is compared only when both models read the held-out
part of the same corpus delivery and the same test file, and learned from
the same corpus and vocabulary; otherwise it is shown and not compared.
The scores of the fixed texts are the exception: they count bytes, not
tokens, and compare models of different corpora and vocabularies.

The report ends with what differs between the two models without the
comparison controlling it, such as their corpus, code, hardware,
architecture, budgets and seed. Another corpus or vocabulary makes the
comparison invalid, but for the fixed texts and the cost-adjusted score.

### The cost-adjusted score

The cost-adjusted score says which of two pretrainings is better once
their size and cost are counted. A bigger model predicts better by being
bigger, so the score adds its size to its bits per byte on the written
fixed texts:

    score = bits per byte + 0.10 × log2(usage footprint) + 0.02 × log2(training compute)

Lower is better. Only the difference between two models means
something: a model wins when its gain in bits per byte pays for 0.10 bit
per byte per doubling of its usage footprint and 0.02 per doubling of its
training compute.

The usage footprint is the geometric mean of the bytes held in memory at
use and of the bytes one token reads. Memory is what the device computes
from: a GPU's memory, or the one memory of a device that shares it between
its processors, system memory included. Each weight counts the bytes of
the precision the model ships at, which its folder records in
`precision.json` as the bits of its vocabulary tables and of the rest of
its body. A folder without that file ships at 16 bits, two bytes a weight.
What the model reads from a disk or flash by a few lookups per token, its
folder's `store/`, counts among the bytes held at a hundredth of a byte of
memory per byte.

The bits per byte are measured on the model as it ships: before the tests
run, its weights are rounded to the precision its folder records. A
coarse model therefore pays in bits per byte for what its precision
loses, and gains in footprint for the bytes it saves.

The training compute is the FLOPs of every training step, the start
models' included. The difference's error is that of the paired bits per
byte, as the size and the compute are counted, not sampled. A start model
that records no training step leaves the compute, and so the score,
unknown.

The count has limits:

- attention counts 12 × width × window per token and per layer, whatever
  the number and width of the query heads: more query heads compute more
  scores that the score does not count;
- the footprint counts the bytes held and the distinct bytes a token
  reads, so running layers again over the same weights (a loop) adds
  nothing to it: a loop is charged only through its training compute;
- vectors (norms, gates, biases) are counted at the body's bits though
  kept at 16 bits: under 1% of a model;
- Engram's lookup tables are counted with the body;
- `wpt chat` loads the weights at full precision: only `wpt eval` rounds
  them;
- the report's list of differences does not name a precision that differs
  between the model and the reference;
- training is not aware of the precision the model ships at.

The weights, and the storage's rate, are provisional, to be set again
once several models are measured and stores are run on real devices. They make the footprint weigh most, because the Pocket series
must run on a small GPU or a CPU.

### The verdict

With a reference, the report ends with a verdict, which `wpt eval` also
prints and which `report.json` holds under `verdict`. It says whether
the model is better than the reference over the whole battery, by one
rule that never sums the scores into one figure, so that a loss on one
test cannot hide behind a gain on another.

The cost-adjusted score is the primary score. Every other score that is
no diagnostic and says which way is better is a guardrail. The bits per
byte the cost-adjusted score starts from is neither, since the
cost-adjusted score stands for it.

A score moves when its gap stands beyond its noise, over the items and
over the seeds. Over the items, the cost-adjusted gap has a p-value of
0.05 or less, and a guardrail stays significant after the correction for
the number of scores compared. Over the seeds, the gap is at least 3
seed spreads of a difference of two runs. A report without `--seeds`
often does not know the spread: a move then counts, and the verdict says
that it rests on one seed.

The spread that `--seeds` gives must be of the kind of gap judged: reruns
at one seed for a gap between two runs of one seed, seeds for a gap
between seeds.

The rule of 3 seed spreads takes the spread as known. Estimated from few
runs it is often too small. Simulated with no effect at all, one score
passes 3 spreads with probability 0.073 when 3 runs give the spread,
0.038 with 4, 0.017 with 6, 0.0075 with 10 and 0.004 with 20 (0.003 for a
known spread). With about 4 runs, a change with no effect moves some
guardrail about 3 times in 10. So name about 10 runs of the reference in
`--seeds`.

| verdict | when |
| --- | --- |
| better | a score gains and none loses |
| trade-off | a score gains and another loses |
| worse | a score loses and none gains |
| not shown | no score moves beyond its noise |
| not judged | the cost-adjusted score has no difference |

Between models of other corpora or vocabularies, the verdict reads only
the scores that still compare, and says so.

The verdict names the scores gained and lost. A model of another usage
footprint is judged the same way: the cost-adjusted score counts its
footprint, and the guardrails are read as they are, so a smaller model
that loses on a test is a trade-off.

## Writing a test

A test is one Python file whose `run(context)` returns a `Result`. It
reaches the model only through `context.model`, which runs on a gpu
worker, in token ids. A new file in `apps/wpt/src/wpt/eval/evals/` is a
built-in test, run when a battery in `wpt.eval.BATTERIES` names it. Each
built-in test's docstring says what it measures and how.
