# Evaluation

`wpt eval` runs tests on a trained model, records their results in its
model card, and reports every score they give as one table, beside a
reference model's when one is named.

```sh
uv run wpt eval runs/default                          # every built-in test
uv run wpt eval runs/default probes path/to/my_test.py   # a built-in test and any Python file
uv run wpt eval runs/new --reference runs/old         # with the gaps to runs/old and the end note
```

It reads the model folder that `wpt train` wrote, and the corpus the model
was trained on from the dock named by `DOCK`, the one its
`provenance.json` names; it never reads the depot. Each result goes to
`<model folder>/evals/<name>.json` and the model card (`README.md`) is
written again to show it. Then the run writes the report, the table of
every score of the folder's results, to `<model folder>/evals/report/`,
and prints where. Training a new model into the same folder removes the
old results: they describe other weights.

Every check is deterministic code: an expected word at its place, an exact
count, a regular expression, Python's `ast`, a sum of losses. No model
judges another's text, the model under test included.

## Splits

The held-out text and the probes are each cut into two splits, `dev` and
`test`. A test whose figures depend on them declares `BY_SPLIT = True`
and runs once for each: its results are `<name>.dev.json` and
`<name>.test.json`, and the report's rows name the split. Loops of trials
choose on the dev split, and the test split checks a choice on scores no
choice saw.

## The held-out text

The tests of real text read one held-out text, read once per run and
shared by them (`wpt.eval.held_out`): the held-out part of the model's
corpus ([data-selection.md](data-selection.md), "The parts of a corpus"),
or, for a model whose corpus has none and that started from another
model ([training.md](training.md), "Starting from a model"), the held-out
part of the nearest start along its chain of starts whose corpus has one.
That holds only while no model after that start learned plain text: such
a model may have read held-out texts of the start's, and is not measured
there. A corpus delivery of the chain the dock no longer holds, and a
held-out part an erasure reached, are refused. A corpus delivered as
tokens (the preparation `wpt-tokens`) holds its held-out part's token
files already; they are read when the vocabulary they were made with is
the model's.

Its texts form one stream of bytes, cut into chunks of 64 KiB. A token
belongs to the chunk of its first byte, so two models of different
vocabularies read the same chunks, and a chunk is the item two models are
paired on. A chunk is of the dev or the test split by a hash of its
number. A chunk's tokens are read as training reads a document: their
text from its start, END first, in windows of the model's context that
each start on the last token of the window before, so a token's context
is the same whichever chunks are read. One pass gives every token's
loss, rank, entropy and likeliest token's probability
(`model.measures`). The chunks are read in one order shared by every test
of the held-out text, each chunk once a run, as far as the test that
needs the most asks.

A corpus the depot built under `corpora/`, or one whose order leaves the
held-out part out, has no held-out part. The tests of the held-out text
then raise `NotMeasured`, and the report opens with them: "no held-out
part in this corpus", the tests not measured, and why.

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
(`wpt.eval.sequential.published_spread`): 0.01 nats per token for a mean
of losses (bits per byte converted at the tokens per byte read), 2 points
for a share of right answers. Any other score's seed spread is unknown.

## How many items a test reads

Every test reads its items in one seeded order (`wpt.eval.sequential`).
A model measured alone reads every item: that full measurement is what a
later comparison pairs with, and never runs again. Beside a reference
(`--reference`), it reads by batches and stops once each gap is decided.
Items are
whatever the test is made of: chunks of the held-out text, probes,
prompts. The order puts one item of every stratum first (a family and
language, a share and language), then spreads the rest so every first
part of it holds each stratum in its share. The seed is fixed, so a model
and its reference read the same items in the same order, and the result
records it. Each split is read the same way and apart.

Beside a reference, after each batch, one rule decides for every score
that is no diagnostic and has a known seed spread s, its decisive scores:
stop once the gap paired on the items both read is decided, its
confidence interval excluding 0 (significant) or lying within s of 0
(smaller than what another seed gives). The reference's per-item results
come from its own result files; its items bound what can be paired, and a
gap still undecided when they run out stops there, and says so. A
reference measured alone holds every item.

Before it, a floor of 50 items, at which the standard error is
itself known to about 10%, and one item of every stratum; at most, every
item. The intervals are a confidence sequence (the normal mixture of
Robbins, as in Waudby-Smith et al., *Time-uniform central limit theory*,
2021): they hold the true value at every batch at once with probability
95%, so looking after each batch is valid, which a z test repeated after
each batch is not. A test stops when all its decisive scores may stop; a
score with no known seed spread decides nothing and is read as far, and
a test with none reads every item. Each score's row says how many items
it read, out of how many, and why the reading stopped. `health`, a
diagnostic, reads a fixed number of windows.

One model's figure on items drawn from a few million tokens moves with the
items far more than with the seed (the loss of a model on its held-out
text has a standard error of about 0.025 bits per byte from its chunks,
against a seed spread of about 0.005), so no early stop could make a model
measured alone reliable to the seed spread: it reads every item. Nor does
a score at chance or at ceiling stop early, since the model may yet be a
reference. Beside a reference, the items' own spread cancels in the paired
gap, and a gap is decided on far fewer.

## The report

Every run writes the table of every score in the folder's results to
`evals/report/report.md`, and the same rows to `evals/report/report.json`.
It opens with the tests not measured and why. Each row gives the score's value and error, mark, chance, ceiling, human
reference, split and seed spread; the diagnostics come in a table of
their own. `--seeds FOLDER ...` names the runs of the same order with
other seeds, from which the seed spread of each score is worked out.

### Comparing two models

`--reference FOLDER`, a model folder evaluated already, adds to the same
report, for each score, the reference's value and the
gap between the two, paired on the items both hold: each model's
deviation from its own value is compared item by item, so what an item's
difficulty adds to both cancels. The row gives the gap's error, a p-value
that stays valid however often the gap was looked at while reading
(`wpt.eval.sequential.anytime_p`), the gap in seed spreads when the
spread is known, and whether the gap stays significant after the Benjamini-Hochberg
correction over every score that is not a diagnostic (a false discovery
rate of 5%). A score whose test file, split or held-out text differs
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

A test is one Python file that defines `run`, and declares `BY_SPLIT =
True` when it reads `context.split`:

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
  top_k=..., stops=...)`, `model.greedy(prompts, steps)`,
  `model.losses(windows)`, the next-token loss in nats of each token of each
  window after its first, read with only the window's earlier tokens before
  it, `model.ranks(windows)`, the rank of each of those tokens among
  the model's scores at its place (1: no token scores higher),
  `model.measures(windows)`, each token's loss, rank, entropy and
  likeliest token's probability in one pass, and `model.health(windows)`,
  what the model's experts, attention heads and Engram do while it reads
  them; all in token ids, and it holds no tensors on this machine;
- `split`, `dev` or `test`, for a test that runs once for each;
- `name`, the result being measured, and `reference` and `seeds`, the
  folders `--reference` and `--seeds` name, which
  `wpt.eval.sequential.read` reads to decide when to stop;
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
people, which the model card shows, and `scores`, the figures the report
reads. A test that cannot measure this model raises `NotMeasured(reason)`
(from `wpt.eval`), the reason about the model, never naming a path of this
machine. In a run of every built-in test (no test named), its result is
`{"measured": false, "reason": ...}` with the text "Not measured: " and the
reason, so the model card shows no figure for it, and the run goes on; a
test named refuses the model as any failure does, and the run stops. Any
other exception a test raises stops the run, and the results already
written stay.

A test of many items reads them through `wpt.eval.sequential.read(context, units,
measure, figures)`: `units` are its items' ids with their strata,
`measure(ids)` measures a batch, and `figures(ids)` gives the scores of
the items read so far; a score gets its published seed spread from
`published_spread`, and the figures that only explain the others are
diagnostics.

A test is plain code, not an order file, so it can measure whatever the
question needs. The result file records the test file's sha256, the
split, and the held-out texts read, so a result names the
exact code and text that produced it.

## The built-in tests

Built-in tests live in `apps/wpt/src/wpt/eval/evals/`; a new file there
is a new built-in test, and a run that names none runs them all.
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
| `continuations` | What the model writes after openings written by hand and, when the corpus has a held-out part, after the start of held-out texts across shares and both languages, greedily and sampled, beside the author's true continuation: repeated runs of tokens and loops, the spread between samples, the language and genre kept, code that parses, where a document ends, what the text costs the model, the names of the prompt kept and the years it does not hold, and how much the continuation still follows from its prompt early and late. |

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
An item is of the dev or the test split by a hash of its prompt and
answers, and the same split gives the same items on every run. The
figures by family, language and level are diagnostics. The model writes
after the first items read of each family, language and level, and what it writes is checked: an accepted answer
present, the forbidden strings absent, a word written exactly as many
times as the item says, what opens closed, Python that parses, the
language and the genre kept.

### Continuations

`continuations` makes the model write 256 tokens, greedily and in four
samples, after 96 openings of documents written by hand
(`wpt.eval.probes.openings`: stories, letters, news, encyclopedia
entries, recipes, dialogues, lists and Python, in French and in English),
which have no true continuation, and, when the corpus has a held-out
part, after the first 256 tokens of held-out texts, in turn from each
share and language. After a held-out text, each figure is measured on the
true continuation too, its human reference; the prompts and the true
texts stay out of the result, which keeps only the texts' ids.
