# Evaluation

`wpt eval` runs tests on a trained model, records their results beside
it, and reports every score they give as one table, beside a
reference model's when one is named.

```sh
uv run wpt eval runs/default --battery pretraining         # the tests of a pretrained model
uv run wpt eval runs/assistant --battery assistant         # the tests of a fine-tuned assistant
uv run wpt eval runs/default --battery pretraining probes path/to/my_test.py   # only these
uv run wpt eval runs/new --battery pretraining --reference runs/old   # with the gaps to runs/old
```

`--battery NAME` is required and names the tests run, as `BATTERIES` in
`wpt.eval` lists them; a test may be in several:

- `pretraining`: what a model learned from plain text: `bits_per_byte`,
  `context_curve`, `own_context`, `recall`, `calibration`, `health`,
  `probes`, `general_knowledge`, `copying`, `answer_from_context` and
  `continuations`;
- `assistant`: what a fine-tuned assistant does, `answer_from_context`,
  `copying` and `general_knowledge`, and `bits_per_byte`, which measures
  what it forgot of plain text.

Tests named after the folder run instead of the battery's.

It reads the model folder that `wpt train` wrote, and the held-out text
from the dock named by `DOCK`; it never reads the depot, nor the texts a
model learned from. Each test runs once, on its fixed set, and its result
goes to
`<model folder>/evals/<name>.json`. The model's own files, its weights,
`LICENSE`, `NOTICE` and model card (`README.md`), are never changed. Then
the run writes the report, the table of
every score of the folder's results, to `<model folder>/evals/report/`,
and prints where. Training a new model into the same folder removes the
old results: they describe other weights.

Every check is deterministic code: an expected word at its place, an exact
count, a regular expression, Python's `ast`, a sum of losses. No model
judges another's text, the model under test included.

## The held-out text

The tests of real text read one held-out text, read once per run and
shared by them (`wpt.eval.held_out`): the held-out part
([data-selection.md](data-selection.md), "The parts of a corpus") of one
corpus delivery that `wpt.eval.corpus.HELD_OUT` names, the same for every
model, whatever corpus it learned from. Nothing of the model folder
chooses it. It is the corpus of the loop45 runs, made from change 32195 of
the public depot: 7,942 texts, 65.6 MB. That corpus was delivered
as tokens (the preparation `wpt-tokens`) of one vocabulary: a model of
that vocabulary reads those tokens, and a model of another one reads the
same texts, decoded and made into tokens again with its own vocabulary.
A held-out part the dock no longer holds, or that an erasure reached,
refuses the evaluation.

Its texts form one stream of bytes, cut into chunks of 64 KiB. A token
belongs to the chunk of its first byte, so two models of different
vocabularies read the same chunks, and a chunk is the item two models are
paired on. A chunk's tokens are read as training reads a document: their
text from its start, END first, in windows of the model's context that
each start on the last token of the window before, so a token's context
is the same whichever chunks are read. One pass gives every token's
loss, rank, entropy and likeliest token's probability
(`model.measures`). The tests of the held-out text share one fixed set of
128 chunks, read once a run.

## Scores

A result holds, beside its `data` and `text`, its scores
(`wpt.eval.scores.Score`). Each score is:

- a value and its standard error;
- its items, the parts it is made of, for pairing: `{id: [numerator,
  denominator]}`, the value being the sum of the numerators over the sum
  of the denominators. The ids are what two models share: a chunk of the
  held-out text, a prompt, a probe;
- its chance (what a model that learned nothing gives) and its ceiling,
  when they exist. Such a model costs every token log V nats (V the
  vocabulary's size), so on a choice between answers it prefers the one
  of fewest tokens: the chance of a margin or of a share of right
  choices comes from the candidates' lengths in tokens
  (`wpt.eval.scores.uniform_choice`), not from their number;
- its human reference: the same statistic on the true text, where there
  is one;
- its mark: at floor within 2 errors of chance, at ceiling within 2
  errors of the ceiling, informative otherwise. A score at floor tells
  nothing of the model, whatever its value;
- whether it is a diagnostic: shown to explain the others, never a
  criterion of a decision.

The error of a ratio comes from the spread of its items. The seed spread,
how much the score moves between two runs of one order with other seeds,
is measured from the runs of other seeds when `--seeds` names them;
otherwise it is the published figure of
[knowledge/run-to-run-spread.md](knowledge/run-to-run-spread.md) where
one fits the score, which the test gives it
(`wpt.eval.sets.published_spread`): 0.01 nats per token for a mean
of losses (bits per byte converted at the tokens per byte read), 2 points
for a share of right answers. Any other score's seed spread is unknown.

## Fixed sets

Every test reads a fixed set of items, the same for every model
(`wpt.eval.sets`): picked once from all it could read, in an order drawn
from one seed that puts one item of every stratum first (a family and
language, a share and language) and then spreads the rest so each part of
the order holds each stratum in its share. Nothing is drawn at run time,
and nothing of the model picks the items, so two models evaluated apart
give scores that compare directly. Every model reads its whole set.

A set holds enough items for an order of magnitude its error makes
reliable, and no more: the error then comes mostly from how much the
items differ from one another, which a larger set barely shrinks. Bits
per byte, for instance, varies by 0.58 from one chunk of the held-out text
to the next, so its 128 chunks give it an error of about 0.05 on a value
near 1.9; four times as many would only halve that error. Each test's
docstring gives its number and why. Two models are compared on the same
set, where what an item's difficulty adds to both cancels in the paired
gap.

A test that writes writes after all its prompts side by side, as the rows
of one generation cache: one pass of the model writes the next token of
every row, where writing after one prompt at a time took a pass per
token of each. A sampled text draws from its own seed, made of the test's
seed, the item's id and the sample's number, so it does not depend on the
other prompts written, beyond the rounding of a pass that reads them
beside it. A long part of a test, reading or writing, logs a line each
time another tenth of its items is done, with the seconds since it began.

| Test | Its fixed set |
| --- | --- |
| `bits_per_byte`, `context_curve`, `recall`, `calibration` | 128 chunks of the held-out text, about 2.6 million tokens read in windows of 4.4 million, shared |
| `own_context` | 64 held-out texts |
| `continuations` | 32 openings written by hand and 64 held-out texts |
| `probes` | 32 items of each family, language and level, about 4,200; 4 of each read again with a changed start, 2 of each written after |
| `general_knowledge` | its 168 questions |
| `copying` | 64 prompts of each measure and kind |
| `answer_from_context` | 50 items of each of its 4 formats |
| `health` | 64 windows of 1,024 tokens |

## The report

Every run writes the table of every score in the folder's results to
`evals/report/report.md`, and the same rows to `evals/report/report.json`.
It opens with the tests not measured and why. Each row gives the score's value and error, mark, chance, ceiling, human
reference, seed spread and the items of its set; the diagnostics come in a table of
their own. `--seeds FOLDER ...` names the runs of the same order with
other seeds, from which the seed spread of each score is worked out.

### Comparing two models

`--reference FOLDER`, a model folder evaluated already, adds to the same
report, for each score, the reference's value and the
gap between the two, paired on the items both hold, the same fixed set:
each model's deviation from its own value is compared item by item, so
what an item's difficulty adds to both cancels. The row gives the gap's
error, its two-sided p-value (`wpt.eval.sets.p_value`), the gap in seed
spreads when the
spread is known, and whether the gap stays significant after the Benjamini-Hochberg
correction over every score that is not a diagnostic (a false discovery
rate of 5%). A score whose test file or held-out text differs
between the two models is shown and not compared.

The report ends with a note of what differs between the two folders
without the comparison controlling it, read from their `provenance.json`,
`config.json`, printed training lines and results
(`wpt.eval.differences`): another corpus, held-out text or vocabulary,
which makes the comparison invalid; another test file; the commit, a
checkout with uncommitted changes, the training code's files; the
hardware, the software and the attention kernels of the training and of
the measure; the architecture; the optimizer and the step settings; the
budgets (parameters, parameters used by one token, plain tokens read,
training compute per token and in all, with the difference in percent);
a learning rate left unchanged while the architecture or the optimizer
changed; the seed, and a run-to-run spread not measured; fewer tokens read
than the stages asked for; loss spikes or a loss that climbed back in the
last stage; no printed training lines to read them from; the scores at
floor for either model; and the tests either model did not measure, and
why.

## The model on a gpu worker

The tests run on the machine that runs `wpt eval`, which holds the
tokenizer, the dock and the sandboxes. The model runs on a gpu worker
(the first key of `WPT_GPU_WORKERS`, else a local worker), which the
command sends the checkout and the folder's weight files; what a test asks
of the model goes through the link, as token ids, and the losses and ranks
come back as numbers
([machines.md](machines.md), "Evaluation").

`--kernels FORM` (or `WPT_KERNELS`) names what computes the model's
attention on the worker: `tilelang`, `triton` or `pytorch`, as for
`wpt train` ([model.md](model.md), "Attention"). A name that is none of
these is refused. The worker decides the form before it loads the model,
and a form that cannot work there refuses the evaluation before any test
runs. Unnamed, the worker chooses by what is installed for its GPU.

## Writing a test

A test is one Python file that defines `run`:

```python
from wpt.eval import Result
from wpt.eval.scores import from_values

def run(context):
    losses = context.model.losses([[1, 2, 3, 4]])
    score = from_values("mean_loss", {"w0": float(losses[0].mean())}, unit="nats", better="lower")
    return Result({"windows": len(losses)}, f"{len(losses)} windows measured", (score,))
```

`context` gives:

- `model`: the model, which runs on a gpu worker: `model.config`,
  `model.generator(seed)`, `model.writer(prompt, rows, temperature=...,
  top_k=..., stops=...)`, `model.written(prompts, steps, seeds,
  temperature=..., top_k=..., stops=...)`, what it writes after many
  prompts at once, greedily or each prompt from its own seed (a test calls
  it through `wpt.eval.writing.written`, which asks it for 256 prompts at a
  time and logs its progress),
  `model.losses(windows)`, the next-token loss in nats of each token of each
  window after its first, read with only the window's earlier tokens before
  it, `model.ranks(windows)`, the rank of each of those tokens among
  the model's scores at its place (1: no token scores higher),
  `model.measures(windows)`, each token's loss, rank, entropy and
  likeliest token's probability in one pass, and `model.health(windows)`,
  what the model's experts, attention heads and Engram do while it reads
  them; all in token ids, and it holds no tensors on this machine;
- `name`, the result being measured, and `reference` and `seeds`, the
  folders `--reference` and `--seeds` name, from which
  `wpt.eval.sets.read` works out each score's seed spread;
- `shared`, what the tests of one run read once: the held-out text and
  its reading;
- `device`: where the model runs, in words;
- `tokenizer`, `folder`, and `provenance` (the folder's
  `provenance.json`);
- `dock`: the URL of the dock holding the corpus, read through `dock.api`
  ([api/dock.md](api/dock.md));
- `telemetry`: the run's record, for the test's own events
  ([observability.md](observability.md)).

Every test returns the same type, `Result`: `data`, numbers and names for
programs (anything JSON can hold), `text`, the same findings written for
people, which the report and a model card written from the folder show,
and `scores`, the figures the report
reads. A test that cannot measure this model raises `NotMeasured(reason)`
(from `wpt.eval`), the reason about the model, never naming a path of this
machine. In a run of a battery (no test named), its result is
`{"measured": false, "reason": ...}` with the text "Not measured: " and the
reason, so no figure is shown for it, and the run goes on; a
test named refuses the model as any failure does, and the run stops. Any
other exception a test raises stops the run, and the results already
written stay.

A test of many items reads them through `wpt.eval.sets.read(context,
units, measure, figures, count)`: `units` are its items' ids with their
strata, `count` the size of its fixed set (all of them when `None`),
`measure(ids)` measures the set, and `figures(ids)` gives its scores; a
score gets its published seed spread from `published_spread`, and the
figures that only explain the others are diagnostics.

A test is plain code, not an order file, so it can measure whatever the
question needs. The result file records the test file's sha256 and
the held-out texts read, so a result names the
exact code and text that produced it.

## The built-in tests

Built-in tests live in `apps/wpt/src/wpt/eval/evals/`; a new file there
is a new built-in test, which runs when a battery of `BATTERIES` names it.
Each file's docstring says what it measures and how.

| Test | What it measures |
| --- | --- |
| `bits_per_byte` | How well the model predicts the held-out text: bits per byte over all, by share, by language and by band of token frequency; the loss of the END that closes a text; nats per token. Its chance is every token at log2 of the vocabulary's size. |
| `context_curve` | Bits per byte by the position of the token in its window, and the gain of each band of positions over the one before: whether the model uses a long context. |
| `own_context` | What a text's continuation costs after its true start, after the start of another text, after none, and after the last few tokens of its start alone. |
| `recall` | How much cheaper a rare token is the second time it appears in a window than the first, by the distance between the two. |
| `calibration` | Whether the probability the model gives its likeliest token matches how often that token is right: the expected calibration error, over-confidence, and the share of likeliest tokens that are right. |
| `health` | A diagnostic: the load of each expert and the dead ones, the router's entropy, each attention head's entropy and the collapsed heads, what the Engram adds, and from the printed training lines the loss spikes, a loss that climbed back, the resumptions and the gradient norms. |
| `probes` | The hand-written probes (below): the margin and the share of right choices over all, by family, by language and by level, the first token's rank and probability, the model's doubt on invented countries, and how much the margin moves when the prompt's start changes; what the model writes after a subset, checked. |
| `general_knowledge` | What everyone knows: the questions of `general_knowledge.json`, in French and in English, each against three wrong answers of the same kind: the margin, the share of right choices, the first token's rank and probability; whether the model writes the answer. |
| `copying` | Whether the model reuses what its context says: how much cheaper a sequence of words is the third time it is read, and a value stated then asked for, against three others; whether it writes them back. |
| `answer_from_context` | Whether the model answers a question with what a short text just told it, in the formats of questions and conversations, against other values of the same kind; the line it writes, greedily and sampled. |
| `continuations` | What the model writes after openings written by hand and after the start of held-out texts across shares and both languages, greedily and sampled, beside the author's true continuation: repeated runs of tokens and loops, the spread between samples, the language and genre kept, code that parses, where a document ends, what the text costs the model, the names of the prompt kept and the years it does not hold, and how much the continuation still follows from its prompt early and late. |

### Probes

The probes are items whose expected words are known, made from templates
and word lists written by hand for them (`wpt.eval.probes`): no item is a
text of the depot. Each family has items in French and in English at
three levels of difficulty, so a small model sits somewhere on each
family's curve instead of at floor everywhere. The families test a rule
the text states (said once, a word it forbids), a structure it announces,
a repetition it asks for, knowledge by difficulty, an invented entity,
the state of a scene, a pronoun resolved by meaning, a fact from far
earlier, a thread taken up again, a stated fact kept, negation,
arithmetic on the text, days in time, regular sequences, what opens and
closes, basic code, the language and the genre kept, grammar in minimal
pairs, the ordinary world, and words and their opposites.

An item's accepted answers and wrong answers of the same kind are each
read as text right after its prompt; the margin is what the cheapest
wrong answer costs less what the cheapest accepted one costs, in nats.
The same items come on every run. The
figures by family, language and level are diagnostics. The model writes
after the first items of each family, language and level, and what it
writes is checked: an accepted answer
present, the forbidden strings absent, a word written exactly as many
times as the item says, what opens closed, Python that parses, the
language and the genre kept.

### Continuations

`continuations` makes the model write 256 tokens, greedily and in four
samples, after 32 openings of documents written by hand
(`wpt.eval.probes.openings`: stories, letters, news, encyclopedia
entries, recipes, dialogues, lists and Python, in French and in English),
which have no true continuation, and after the first 256 tokens of 64
held-out texts, in turn from each share and language. After a held-out text, each figure is measured on the
true continuation too, its human reference; the prompts and the true
texts stay out of the result, which keeps only the texts' ids.
