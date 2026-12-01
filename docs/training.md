# Training and repeatability

## Training

```sh
uv run depot snapshot new           # the texts admitted now, named by the UTC time ("Make a snapshot" on the Snapshots page)
uv run wpt build-resources FAMILY:SIZE   # the vocabulary and corpus of that size of data/orders/FAMILY.json
uv run wpt train FAMILY:SIZE
```

The order's data section names the snapshot by its name, change and
digest, and its vocabulary by its sha256 or as one to learn
([tokenizer.md](tokenizer.md), "A vocabulary in an order"). The
snapshot's page in `depot web` gives its name, change and digest, to
write in the data section of `data/orders/FAMILY.json` and commit
([data-selection.md](data-selection.md), "The data section of a model
order").

A run takes minutes to days, so start it detached from the terminal or SSH
session, which would otherwise end it and lose its output:
`.\scripts\detach.ps1 uv run wpt train ...` on Windows,
`scripts/detach.sh uv run wpt train ...` on Linux and macOS. Both write its
output to `runs/logs/<date-time>.log` and print how to follow and stop it.
In a container, `scripts/detach.sh` also copies the log's lines to the
standard output of the container's main process, which is what a rented
machine's console shows, until the run ends.

`wpt train` takes an order, `FAMILY:SIZE`, a size of a model family
(`data/orders/<family>.json`), or `FAMILY:SIZE:RUN`, another run of that
size ([model.md](model.md), "Model families"), and the id of a corpus, or
a start of it, and never builds. The size resolves to a model order, which
the rest of this document calls the order. `wpt build-resources
FAMILY:SIZE` asks the freight for the order's vocabulary, when it learns one,
then for its corpus, which the freight delivers on the dock, the dock
`DOCK` names. It queues both requests in the freight's folder, which
`FREIGHT_HOME` names in the environment or `.env` like `DOCK`, and runs
that queue itself while no other process does
([api/freight.md](api/freight.md)). Without an id,
`wpt train` reads the corpus delivery whose key the order gives: the key
of the request its data part makes (the snapshot's change and digest, the
code and settings of each of its parts, `data.total_tokens`
the pretraining part's in tokens, the most that any size of the family
sharing the corpus reads, and its bytes at the bytes per token measured
for its vocabulary, [tokenizer.md](tokenizer.md), "Bytes per token", and
the key of its vocabulary's delivery),
worked out from the order and the notes of the dock (`wpt.resources`). It reads no
depot. Without that delivery, an order that names its vocabulary by its
sha256 reads the latest corpus the depot built onto the dock's
`corpora/` from the order's snapshot (its name, change and digest), depot,
shares (taking plain texts) and vocabulary, at its size, under the selection rules
`wpt_corpus.corpora.RULES` names ([data-selection.md](data-selection.md), "Corpora"). With neither, or with a stale one, the run is refused, saying
to run `wpt build-resources`, and nothing is built or queued. A corpus
given by its id (`WPT_CORPUS` or the corpus option), of a delivery or of
the dock's `corpora/`, must be made from the order's snapshot (its name,
change and digest) with the order's parts, shares and vocabulary, at
any size; a corpus without parts (one of `corpora/`) needs the order's shares and plain
texts; any other is refused.

An order that names a dataset instead of a snapshot is refused, and so is
a corpus of the dock's `corpora/` built from a dataset ("Models trained
before snapshots", below). The vocabulary is the corpus's. Everything that changes the
resulting model comes from the order: the architecture's numbers, the
seed, the steps ("Steps", below) with their settings, and the drafter. The
command-line options say only how the hardware runs it; each also comes
from an environment variable (`WPT_` + the option name in capitals,
`--micro-batch` -> `WPT_MICRO_BATCH`; the order and the corpus id from
`WPT_ORDER` and `WPT_CORPUS`). `uv run wpt train --help` lists them.

The corpus holds everything the steps read: its plain texts and its
conversations, each kind's apart, and its tasks. A corpus delivery holds
them as texts, and `wpt train` makes their tokens with the order's
vocabulary before any step runs, or reads them from the dock's cache
where an earlier run made them, and says how long making them took
([data-selection.md](data-selection.md), "Tokens at training time"). The
steps read the token files. Its record gives a fingerprint (a sha256) of
what it holds of each kind, `plain`, `conversation` and `task`, of the
texts, the vocabulary and the formats (`wpt_formats.fingerprint`), which
the steps' fingerprints read ("Step results and reuse", below).

A corpus made of the parts of its order
([data-selection.md](data-selection.md), "The parts of a corpus") gives
training the parts training reads, each by its name
(`wpt.resources.corpus_record`, its `parts`). A step reads the part its
file names (`PART`; `wpt_training.plugins.part_view`): the token files,
tasks, fingerprints and rows of that part alone, so a step that reads text
windows reads the pretraining part and a step that reads conversations or
tasks the fine-tuning one, and two parts may hold texts of the same kind.
The step's record, and so its fingerprint, names its part. The record
names of the held-out part its token files of plain text alone
(`held_out`), which the steps that read text windows measure their
validation loss on and never train on ("The read-text step", below); the
rows of the items tables it reads (the texts a step picks by tag, the
model's `CREDITS`) are those of the parts training reads alone
(`trains_on`), and no step trains on the held-out part
(`apps/wpt/tests/train/test_parts_read.py`). A step whose part the corpus
does not hold refuses the run. One of the corpora under `corpora/` is all
of it its pretraining part, each step reading its kinds there as a whole. A
text added to the depot after the snapshot reaches training only through a
later snapshot and the corpus made from it.

`wpt train` trains through gpu workers, one per machine
([machines.md](machines.md)): each worker's job runs the steps on its GPUs, and `wpt train` answers it from
the dock, the tokenizer and the run's record. The job's main process
records the run on the dock, through that link: what it read, every step
and every update's loss, duration and learning rates, every evaluation and
checkpoint, every step result kept or reused, and every file it wrote
([observability.md](observability.md)). A record the dock refuses stops
the run with exit code 3, which is never restarted. When the training
process's record breaks (a record call refused, or on S3 a group of its
lines refused in the background), it finishes its update unrecorded and
every process stops after it, as for Ctrl+C: the checkpoint is saved, and
`--resume` continues from it without losing an update. The broken record
does not name that checkpoint (nor, with `--run`, the dock's record of it). When
`wpt train`'s own record breaks while the job trains (on S3, a group of
its lines refused in the background), it stops the job as Ctrl+C does: its
processes finish their update and save the checkpoint, and `wpt train`
exits with code 3.

## Steps

An order's `steps` list says what is done to the model, in order, on one
model: each step starts from the weights the one before it left. The order
has one `seed`; each step mixes its number in the list into it, so two
identical steps in one order draw different windows, conversations and
tasks. A step that continues the one before it draws as that step does
("Continued steps").

```json
"seed": 1337,
"steps": [
  {"step": "read-text", "optimizer": {"name": "by-part", "settings": {"lr": 0.002}},
   "settings": {"stages": [{"block_size": 4096, "share": 1}], "tokens_per_update": 1048576,
                "eval_batches": 20},
   "locked": []},
  {"step": "answer-as-assistant"},
  {"step": "finish-tasks", "settings": {"rounds": 4}}
]
```

A step is made of four roles, each a Python file of
`packages/wpt-training/src/wpt_training/`:

- the **method** (`methods/`) makes a loss from a batch of examples;
- the **environment** (`environments/`) gives the examples, batch by
  batch, and says when to evaluate and when the step has failed;
- the **optimizer** (`optimizers/`) moves the weights the loss reaches,
  with its schedule, and judges the evaluations;
- the **step** file (`steps/`) names its method, environment and
  optimizer with that optimizer's settings, the kinds of texts it reads
  (`read-text` reads `plain`, `answer-as-assistant`,
  `answer-as-assistant-dft`, `answer-as-assistant-neftune` and
  `answer-as-assistant-anchored` read `conversation`, `finish-tasks` and `finish-tasks-with-less-writing` read `task`;
  [data-selection.md](data-selection.md), "Kinds and items"), the parts of
  the model it locks, and its own defaults for its method's and
  environment's settings.

The **runner** (`wpt_training.train`) is the training loop every step
shares: it freezes the locked parts, starts the optimizer, asks the
environment for each update's batch, lets the method learn from it,
updates, evaluates, writes checkpoints, and stops on a signal.

An entry is `{"step": NAME}` with, optionally, `optimizer` (`{"name",
"settings"}`), `settings`, `locked` and `continues` ("Continued steps");
each part left out takes the step file's own, and `continues` is false. `NAME` is a built-in step or the path of a Python file. The
settings are the defaults of the step's method and environment, then the
step file's, then the entry's, each of its default's type (an integer
where a number is expected is taken, text is converted;
`wpt_utils.settings.typed`). A setting belongs to the method or to the
environment by its name, never to both. The optimizer the entry names
takes the step file's settings for it when it is the step's own, else its
own defaults, then the entry's. Every step file is read and every setting
checked before any step runs: an unknown step or setting, a value of
another type, settings that cannot go together, a method that reads
another kind of examples than its environment gives, and an unknown part
to lock all refuse the run (exit code 2), naming the file. So do drafter
settings that cannot be. Once the corpus is read, and still before any
step runs, a step whose environment finds nothing to learn from in it
(no conversation, no task, or fewer tokens than its prefix) refuses the run the same way,
naming the step. `provenance.json` records each step: its files and their
sha256, its method, environment, optimizer and their settings, the kind
of examples it reads (`reads`), the kinds of texts it reads (`kinds`),
and its locked parts.

The built-in steps:

| step | method | environment | optimizer | locked |
| --- | --- | --- | --- | --- |
| `read-text` | `next-token` | `text-windows` | `by-part`, its defaults | none |
| `answer-as-assistant` | `assistant-tokens` | `conversations` | `by-part`, lr 1e-4, no weight decay, constant schedule, early stop on (no evaluations, so it never fires), no average | `balancing` |
| `answer-as-assistant-dft` | `assistant-tokens-dft` | `conversations` | as `answer-as-assistant` | `balancing` |
| `answer-as-assistant-neftune` | `assistant-tokens-neftune` | `conversations` | as `answer-as-assistant` | `balancing` |
| `answer-as-assistant-anchored` | `assistant-tokens-anchored` | `conversations` | as `answer-as-assistant` | `balancing` |
| `finish-tasks` | `grpo` | `agent-tasks` | `by-part`, lr 1e-6, no weight decay, constant schedule, early stop on (no evaluations, so it never fires), no average | `routers`, `balancing` |
| `finish-tasks-with-less-writing` | `grpo` | `agent-tasks` | `by-part`, lr 1e-6, no weight decay, constant schedule, early stop on (no evaluations, so it never fires), no average | `routers`, `balancing` |

An order whose steps are `read-text` alone makes a base model. The model's
context (`config.json`'s `block_size`) is the last window length of the
last step that reads text windows. An order with no such step takes its
start model's context ("Starting from a model", below), and without a
start it is refused.

### Locked parts

`locked` names parts of the model by the names the model gives them
([model.md](model.md), "Parts"); a name the model does not give is refused,
naming the parts there are. A locked part's weights do not change during
the step: they are left out of its optimizer and of the processes'
gradient exchange. `balancing` is the routers' balancing biases, which no
gradient trains: locked, they stay as they are after each update. A
method also names the parts its loss never reaches (`Method.unreached`:
the multi-token prediction block for `assistant-tokens` and `grpo`), which
are left out the same way. A step whose locked and unreached parts leave
nothing to train is refused.

### Step results and reuse

After each step, the dock keeps its result as
`cache/steps/<fingerprint>`: a JSON record holding what the run recorded of the
step and its state's file (`{"key", "sha256"}`), the weights (and those of its best
evaluation) with the optimizer's, method's and environment's state: the
step's last checkpoint, as it is. The fingerprint covers the fingerprint
of the step before it (for the first step, the model's shape and
vocabulary size, without the context `block_size`, which no weight
depends on: an order that adds a later step reading longer windows still
reuses the first; for the first step of an order with a start, the
sha256 of the start's weights instead), the step as `provenance.json` records it, the
fingerprints of the kinds it reads (the record's `fingerprints`:
`plain` for `read-text`, `conversation` for `answer-as-assistant`, `task`
for `finish-tasks` and `finish-tasks-with-less-writing`), the seed and the
code (the commit it runs from and a hash of its uncommitted changes;
[architecture.md](architecture.md), "The dock"), so any
commit makes every kept result unknown. A change to the
conversations leaves the fingerprint of `read-text` as it was, and so its kept result stands. The
options, which only say how the hardware runs it, stay out, `--stream` and
`--stream-shards` included.

A run whose first steps have a kept result starts from the result of the
last of them and runs the steps after it. So an order that shares its
first steps with an earlier run reuses them, and a run that failed after
some steps continues from the first step not kept. The main process reads
the result and sends its weights to every process. Reuse means the same
inputs, not the same bits ("What is exactly repeatable", below). Each step
starts its own optimizer, except a step that continues the one before it. `provenance.json` says, for each step, its
fingerprint, its result and whether this run reused it.

A step that cannot do its part, such as one whose loss is not finite or
whose attempts Docker drops every one, fails (`wpt_training.StepFailed`):
the run stops with exit code 2 and the reason, the step keeps no result,
and the results of the steps before it stay on the dock. A checkpoint
the step wrote before it failed stays, and the message names it: the
same command with `--resume` continues the step from it, and deleting it
starts the step over (a run with other settings for that step needs it
deleted, "Checkpoints and resuming", below).

### Continued steps

A step with `continues: true` goes on from the whole state the step before
it left, as one step that stopped and was resumed: its weights, the
optimizer's, method's and environment's state, and its count of updates.
Its first update is the one after the last update of the step before it,
and its schedules (the learning rate, the weight of multi-token
prediction) count its own updates in all. Its draws read the number of the
step it continues, so the two draw the same windows as one step would.
When the step before it is reused, it goes on from that step's kept
state.

It has the same step, method, environment, optimizer and locked parts as
the step before it, the same `readings` ("Readings", below), and, both
listing stages, more updates; an order that
breaks this is refused before any step runs. It forgets the best
evaluation of the steps before it, as a new stage does: it keeps the
weights of its own best evaluation. Its fingerprint chains to the step
before it as every step's does, so two orders that share a step's whole
chain share its kept result. The decay branches of a size of a family
are built this way ([model.md](model.md), "Model families"): each part is
the size's step ended after an update of its schedule (`last_update`,
"The read-text step", below).

### Starting from a model

An order may name a trained model to start from, in `start`: the model's
name and the sha256 of its weights, `model.safetensors`. Its steps then run
on that model's weights, its first step taking them where it would take
weights made from the seed, and no step of the order that trained the start
runs again, whatever commit and corpus trained it.

`wpt train` finds the start on the dock under `models/<model>/`, through
the folder's `files.json`, or in the local folder `--start FOLDER` names
(`WPT_START`). Before it reads the corpus, it refuses the run (exit code 2)
when:

- the folder holds no `model.safetensors`, holds weights split into
  several files, or holds weights of another sha256 than `start.sha256`;
- the folder lacks `config.json`, `provenance.json`, `CREDITS` or its
  vocabulary file (`vocabulary.json`, else `tokenizer.json`), which the new
  model folder reads;
- the order's architecture, its `model` section and its vocabulary size,
  is not the one of the start's `config.json`, each difference named (the
  context `block_size` is left out, since no weight depends on it);
- the order's vocabulary (`data.vocabulary.sha256`) is not the start's
  vocabulary file, or the corpus's tokens were made with another one.

An order with a start names its vocabulary by its sha256 and size: one
that would learn a vocabulary is refused by the check of the orders. A
`--start` with an order that names no start is refused.

The fingerprint of the first step covers the sha256 of the start's
weights in place of the model's shape, so a kept result stands only for
the same start ("Step results and reuse", above). The weights travel to
the gpu worker as every file does: a dock file or a file the manager
offers, checked against its sha256 when it arrives. The main process reads
them and sends them to every process. A reused first step needs no start
weights, and none are sent.

`provenance.json` names the start in `start`: its name, the sha256 of its
weights and its whole `provenance.json`, so a chain of starts nests. The
folder's `CREDITS` holds the texts the new steps learned from, then the
start's `CREDITS` as it is, under the line "Texts the start model M
(weights sha256 S) learned from"; the count of texts in `provenance.json`
counts each text once across both. `NOTICE` and the model card name the
start and what it was trained on.

The corpus of an order with a start needs no held-out part: `wpt eval`'s
`bits_per_byte` measures a model whose corpus has none on the held-out
part of its start's corpus, the nearest along the chain of starts that has
one ([evaluation.md](evaluation.md), "Writing a test"), texts the start
never read. A held-out part drawn from another snapshot could hold texts
the start learned. The measure holds while the steps after the start read
no plain text: a model whose own steps, or those of a model between it and
that start, learned plain text is not measured, since those texts may be
held-out texts of the start's.

### Methods

A method file defines `READS`, the kind of examples it learns from,
`SETTINGS` and `start(settings)`, which returns a `wpt_training.Method`.
Its `learn` runs one pass's forward and backward passes; the runner adds
the passes of an update up, and `update_loss` gives the update's loss,
the same in every process. `begin` may refuse options the
method cannot train with, and `unreached` names the parts its loss never
reaches.

- `next-token` (reads `windows`): the next-token loss of every position,
  plus the multi-token prediction loss at `mtp_weight`, then at
  `mtp_late_weight` after `mtp_switch` of the step's updates (DeepSeek-V3:
  after 10T of 14.8T tokens). Evaluations compare the next-token loss
  alone, and the multi-token prediction block does not run in them. Settings: `mtp_weight` 0.3, `mtp_late_weight`
  0.1, `mtp_switch` 0.676.
- `assistant-tokens` (reads `conversations`): the next-token loss of the
  tokens the assistant wrote only ("The answer-as-assistant step", below).
- `assistant-tokens-dft` (reads `conversations`): the same tokens, each
  one's loss weighed by the probability the model gives it ("The
  answer-as-assistant-dft step", below).
- `assistant-tokens-neftune` (reads `conversations`): the loss of
  `assistant-tokens`, with noise on the input embeddings in its training
  passes ("The answer-as-assistant-neftune step", below). Setting:
  `alpha` 5.
- `assistant-tokens-anchored` (reads `conversations`): Anchored Learning,
  the loss of `assistant-tokens` in a first part, then rounds that distill
  toward a mix of that part's result and the model ("The
  answer-as-assistant-anchored step", below). Settings: `rounds` 5,
  `alpha` 0.5, `space` `logits`.
- `grpo` (reads `attempts`): group relative policy optimization on scored
  attempts ("The finish-tasks step", below).

A method on text windows is a `wpt_training.TextMethod`: its
`loss(model, x, y)` returns the training loss (`model(x, next_tokens=y)`
returns the scores and the multi-token prediction scores). With
`targets=(y, after_next)` in that call, the model returns the two
cross-entropies summed over the tokens instead of the scores (with
`targets=(y,)`, the next-token one alone, which validation reads), 4,096 tokens
at a time: the built-in loss never holds every token's scores at once. On
a GPU where Triton imports, a pass with gradients runs the fused head and
loss on each 4,096 tokens, which computes the gradients in its forward
pass, the losses and the scores' gradients in one kernel. Each chunk's
head gradient is then one BF16 product, as autocast gives any weight's,
and the chunks' add up in one FP32 sum as they come, so memory holds that
sum rather than a BF16 gradient of the whole head per chunk; the head is
cast to BF16 once per pass. Elsewhere
each chunk's scores are computed again in the backward pass.
A method that defines its own `loss` defines `part_loss(model, x, y,
following, window)` too, the share of a part of the windows (`following`:
the token after `y`'s last, or None at the windows' end; `window`: the
windows' length) in what `loss` gives over whole windows, or it trains
whole windows only (the run refuses `--segment` and `split` with it).
`--strategy split` is refused for an order with a step that reads
anything else than text windows.

### Environments

An environment file defines `GIVES`, the kind of examples it gives,
`KINDS`, the kinds of texts it can read (a step whose `KINDS` names
another is refused when it loads), `SETTINGS`, `start(settings, data)`,
which returns a
`wpt_training.Environment`, and optionally `check(settings)`, which raises
`ValueError` on settings that cannot go together, `context(settings)`,
the window length the step leaves the model reading at, and
`check_corpus(settings, record, dock, kinds)`, which raises `ValueError`
when the corpus holds nothing of those kinds for the step, before any step
runs. `data` gives the step's name, the kinds it reads, `dock` (the
reader of the corpus's files on the dock, `wpt_corpus.files`), the
corpus's record, the tokenizer, the
model's configuration, the strategy, the run's record, the log, the seed
and the step's number in the order. The
environment gives its stages (one for most environments; text windows
have one per window length), the tokens of its examples, each update's
passes (or none, when the update has nothing to learn: it is then
skipped), when to evaluate, what happens after each update and at the
step's end, the state a resumed step needs, and what of the corpus it
learned (`learned`, by kind: `{"plain": tokens}`, `{"conversation":
conversations}` or `{"task": tasks}`), from which the model's `CREDITS`
is written.

- `text-windows` gives `windows` of the corpus's plain texts ("The read-text
  step", below).
- `conversations` gives the corpus's conversations ("The
  answer-as-assistant step", below).
- `agent-tasks` gives the model's own attempts at the corpus's tasks,
  scored ("The finish-tasks step", below).

### Optimizers

An optimizer file defines `SETTINGS` and `start(model, settings, run)`,
which returns a `wpt_training.Optimizer`: its torch optimizer over the
parameters the step trains, and optionally what happens just before each
update (a learning-rate schedule, gradient clipping) and just after it, at
the start of each stage after the first (`stage`), which evaluation is the
best and when to stop, the weights the step keeps in place of those
(`kept`), and the state a resumed step needs. `run` gives the
tokens of the step's examples, the parameters it trains, its number of
updates and the log. The file may also define `check(settings)`, which
raises `ValueError` for settings that cannot go together, so the run is
refused before any step trains. The step keeps the weights its optimizer
gives once the updates are done; without them, the weights of the
evaluation its optimizer judged best in its last stage, or its last
weights when it has no evaluation.

The built-in optimizer is `by-part`: each kind of weight under its own
update rule, the rule the model names for each of its parameters (model.md,
"Training"). It needs a model that names its parameters' roles.

- NorMuon for matrix weights: DeepSeek-V4's 8 then 2 Newton-Schulz steps,
  each output neuron's row normalized by a running mean of its squares,
  updates of RMS 0.18. It runs per head for the attention's query
  projections and output gates and per expert for routed experts; no
  QK-Clip (every attention layer normalizes its queries and keys).
- AdamW for the embedding, the output head, norms, the queries of
  Attention Residuals and attention sinks.
- Adam at `table_lr_factor` times the rate, without weight decay, for
  Engram's tables.

Weight decay is cautious: an entry of a matrix or vector decays only where
its update and its weight have the same sign.

The whole update runs as PyTorch's foreach operations, one call over every
tensor of a group, and the matrices of the same rows and columns go
through the Newton-Schulz steps in one batch. No value comes back from the
GPU to the host during an update. The update is the same on every device
within rounding, and the optimizer's state is the same on every device, so
a run resumes on another.

`schedule` chooses how the learning rate moves. With `steps`, it warms up
to `lr` over `warmup`, a share of the updates of the step's whole
schedule, then falls to `first_factor` of it after `first_drop` of the
step's updates and to `second_factor` after `second_drop`. With
`constant`, every update uses `lr`. The whole schedule is the updates the
step's stages make before `last_update` cuts them, so every part of a
size's schedule warms up as the size's own run does. `warmup` and
`average_every` are shares, so they keep their meaning at any number of
updates and readings; each gives at least 1 update.

`weight_decay` is the value for one reading. A step of N readings runs N
times the updates at the same learning rate and decays by `weight_decay`
/ N, so the learning rate times the weight decay times the updates stays
the same. The NorMuon matrices and the AdamW tensors take that value, and
Engram's tables keep no decay; the decay stays cautious. The run's record
gives the value used. The relation comes from *Frontier Pre-training at
Microsoft AI* (Microsoft AI, 2026), which fitted it on sweeps of
mixtures of experts of a few hundred million active parameters and more,
of an optimizer it does not state, one run per point, holding the
repetition of each source fixed, so not against readings
([knowledge/reading-scarce-text.md](knowledge/reading-scarce-text.md)).

With `average_states` above 0, the step keeps an average of the model's
last states (IMU-1). The states are the model's whole state at the step's
last update and every `average_every` of its updates before it, at most
`average_states` of them; a step with fewer updates takes the states it
has. The average starts from the oldest state and takes in each later one
with weight 1 - `average_beta`, an exponential moving average: with 10
states and 0.8, the newest weighs 0.2 and the oldest 0.8^9. It is held in
FP32 on the model's device from the oldest state on, one copy of the
weights, and saved with the optimizer's state, so a resumed step goes on
with it. With the average, no evaluation is the best. A continued step
whose oldest state comes before its first update has no whole average and
keeps its last weights. The average and early stop cannot go together,
since the states count back from the step's last update: a step with both
is refused.

Early stop and the best evaluation need evaluations, and only an
environment that makes them gives them: among the built-in ones,
`text-windows`. Under `conversations` and `agent-tasks`, a step runs
every update and keeps its last weights, whatever `patience` says.

Early stop is off while `patience` is 0. Then the best evaluation is the
lowest validation loss. With a `patience` above 0, the validation loss is
smoothed over the last `smoothing` evaluations, and the best evaluation
is the last one that improved it by `min_improve`. A stage stops early
once `patience` evaluations in a row have not improved it. `patience`
and `smoothing` count evaluations, not updates. The smaller
the tokens-per-parameter ratio, the smaller the improvement it asks for:
`chinchilla` is the tokens per parameter at which `min_improve` applies in
full.

Settings and defaults: `lr` 0.002, `weight_decay` 0.1, `momentum` 0.95,
`beta1` 0.9, `beta2` 0.95, `eps` 1e-8, `table_lr_factor` 5, `schedule`
`steps`, `warmup` 0.04, `first_drop` 0.8, `first_factor` 0.316,
`second_drop` 0.9, `second_factor` 0.1, `average_states` 10,
`average_every` 0.02, `average_beta` 0.8, `patience` 0, `min_improve` 0.01,
`smoothing` 3, `chinchilla` 20.

### Writing a step

A step file defines `METHOD`, `ENVIRONMENT`, `KINDS` (the kinds of texts
it reads, at least one, each one its environment reads) and `OPTIMIZER`
(`{"name": ..., "settings": {...}}`), and optionally `LOCKED` and
`SETTINGS`, its
defaults for its method's and environment's settings, and
`check(settings)`. It names built-in roles or paths of Python files, so a
new kind of training is a new method, environment or optimizer file and
a step file that puts them together, without changes to the runner.

## The read-text step

The `read-text` step reads the corpus's plain texts: next-token prediction
(`next-token`) on windows of the training shards (`text-windows`), the
windows growing stage by stage, under `by-part` on its multi-step
schedule, without early stop. Its settings are `stages` and
`tokens_per_update` ("Stages", below), `readings` (1, "Readings" below),
`eval_tokens` (2^25), `eval_batches` (20), `last_update` (0) and
`prefix_tokens` ("Prefix", below), with the method's. `last_update`,
above 0, ends the step after that update of its schedule, the stages
after it left out: a part of a longer schedule, which a step that
continues it goes on with ("Continued steps", above). The step
reads its training tokens in passes without replacement, in an order
decided by the seed, the step's number in the order and the pass
("Readings", below): a second `read-text` step reads other windows than
the first. Dropout reads the seed, the step's number and the update.

Validation reads windows of the corpus's held-out part, which no step
trains on: every `eval_tokens` tokens trained (rounded to whole updates)
and at each stage's last update, `eval_batches` batches of the stage's batch size
and window length, drawn at random places of the held-out tokens, read
whole even with `--stream`. They depend only on the held-out tokens, the
window length, the batch size and `eval_batches`: the same at every
evaluation, for every run, seed and step. A corpus without a held-out
part (one of `corpora/`, or an order whose roles leave it out) is
validated on windows of the training tokens drawn the same way, and the
run's record, `provenance.json` (each step's `validation`, `held_out` or
`training`) and the model card say so: its validation loss is measured
on text the step trains on. The validation loss decides `by-part`'s early
stop and the weights of its best evaluation; the kept average, the
drafter and the figures a limit projects do not read it.

The validation and `wpt eval`'s `bits_per_byte`
([evaluation.md](evaluation.md)) read the same held-out texts, through
other windows: the validation random windows of each stage's length,
`bits_per_byte` every text once, in windows of the model's context that
follow one another. A step that keeps the weights of its best evaluation,
or stops early, chose them on that text, so its `bits_per_byte` is a
little optimistic; a step that keeps its average or its last weights, as
the read-text step does by default, chose nothing on it.

The training tokens are read from disk as training needs them, so a
corpus larger than memory trains:
before the step's first update, the shards are checked against their
token hashes and their tokens written once into one file per part, in the
`scratch/` folder of the reader of the corpus's files (`wpt_corpus.files`:
on a gpu worker, its own folder). The wpt manager copies each shard from
the dock into the run's folder for the gpu worker, and copies the shard
after it while the worker reads that one, so the dock's line stays busy;
the file the worker builds is the same. From a remote dock (S3), the
manager also keeps each shard it copies in its machine's file cache,
`wpt/files` under `LOCALAPPDATA` on Windows, under `XDG_CACHE_HOME`
elsewhere, or under `~/.cache` without either: a later run on that
machine takes a shard from there, after checking it against its sha256,
and copies from the dock only a shard the cache lacks or one that fails
the check. The cache holds at most `--shard-cache` bytes (default 20GB);
once a shard is added, the least recently used go until the rest fit,
and `--shard-cache 0` keeps none. The folder can be deleted at any time.
A local dock's shards are on the machine's disk already, and none is
kept. The gpu worker, a rented machine included, gets the shards from
the manager as before. A later run reuses that file without reading it while
its size and modification time are those recorded when it was written;
when either changed, it reuses it only if it still matches the sha256
recorded then, and builds it again otherwise. A change that keeps both
the size and the time, such as a fault of the disk, goes unseen.
`scratch/` can be deleted at any time.

While the device trains on one update, a thread of the process reads the
windows of the next update of the same stage, and on a CUDA device puts
them in page-locked memory, which the GPU copies from without the host
waiting. An update's windows are the same whether they were read ahead or
not; with `--stream`, each update reads its own when it starts.

The update's loss comes back from the device, and its event goes into the
run's record, once the next update's work is queued, so the host does not
wait for the device between two updates. This holds in one process, for a
method whose update loss is the mean of its passes' losses (`next-token`
without several weighed passes) and an environment that does nothing with
that loss (`text-windows`), except at an update that evaluates, writes a
checkpoint, ends its stage or is profiled, and at the first update a
limit counts. The loss and the event are the same; the event's `seconds`
run until its loss came back. A record that refuses such an event breaks
during the next update, which the run then finishes and saves.

### Prefix

`prefix_tokens`, above 0, makes the step's training tokens the first
`prefix_tokens` of the corpus's (of its pretraining part, in a corpus
made of parts), in the shards' order, and nothing after them: the
tokens of one reading. Only the shards that hold them are copied to the
gpu worker (or streamed; the wpt manager copies one more from the dock,
the shard after the last), the windows are drawn from them alone, and the step learned
from the texts of that start. With `--stream`, the walk over the shards
starts again after the prefix. A corpus with fewer tokens than the prefix
is refused before any step runs. A family never writes it: each size's
step reads the size's `data.total_tokens`, its start of the corpus the
family's sizes share (model.md, "Model families"). The setting is part of
the step's fingerprint.

The order's `total_tokens` is the size of the pretraining part the
order asks for and a ceiling on what it reads. A corpus built at that size
(its `max_tokens`) never passes it, and may hold fewer tokens of plain text
than `total_tokens`: the pretraining part holds what the snapshot leaves
it after the held-out part, and a corpus without parts counts its
conversations and tasks in that size.
Training reads what such a corpus holds: each step that reads text windows
reads the smaller of its prefix and the corpus's tokens of plain text, from
the start, and the run's record says how many it reads when that is fewer
than it asks for. `wpt train` refuses a corpus that holds fewer tokens of
plain text than `total_tokens` and was built at another size, and a corpus
that is stale (an admitted erasure reached a text it was built from,
[erasure.md](erasure.md), "What it covers") until it is made again (`wpt
build-resources`).

### Readings

`readings`, a whole number of 1 or more, is how many times the step reads
its training tokens. `total_tokens` and the prefix keep their meaning:
the same tokens are read, N times. The stages' updates come from the
tokens of every reading ("Stages", below), so the stages spread over the
whole step: the windows grow once over all N readings and never shrink
back. The optimizer's settings are shares of the updates, so the
learning-rate schedule keeps its shape. The setting is part of the
step's fingerprint.

Every reading is a pass without replacement over the training tokens.
A window of a stage holds `block_size` + 1 tokens and starts on the last
token of the window before it in the walk, so each window predicts
`block_size` tokens and a pass predicts each of its tokens once. Each
stage's window length divides the longest, the slot length: a step whose
window lengths do not is refused. A pass cuts the tokens into slots from
an offset of less than one slot and takes the slots in an order of its
own. It reads them in groups of 64 slots, and each group's windows of a
stage's length in an order of their own, so an update's windows come
from many places of the text. The offset and the orders depend on the
seed, the step's number in the order, the pass's number and the window
lengths, so two passes read the tokens in another order and cut at other
places, and one seed reads the same windows. A pass leaves out the
tokens before its offset and after its last whole slot: less than two
slots, so `readings: 1` predicts every training token once but for at
most two slots of them. A stage starts where the stage before it ends,
at the start of a slot since the longest window length divides
`tokens_per_update`, and a group of the pass starts there ("Stages",
below). A stage's windows therefore predict no token the pass already
predicted, and leave none of its slots unread. Where a window lies depends on the tokens predicted before it, so a resumed step
and a step that continues another ("Continued steps", above) read what
the uninterrupted step reads.

With `--stream`, a pass reads the token files in their order, each file
cut into its own slots and its own groups, so an update's windows come
from the shards in use. A file shorter than one slot is not read, and a
pass leaves out less than two slots of each file.

A step's windows predict about N times the prefix's tokens, the stages'
rounding aside. A pass predicts a little less than the prefix (the
tokens it leaves out), so the last updates of a reading go on into the next pass. `wpt train`
writes in the run's record, for each step that reads text windows, how
many times its stages read its tokens, such as 1.00, with its readings,
its updates and the tokens it trains on. The line is a warning when the
times stray from the readings by more than 1%. A step ended by
`last_update` reads a part of its schedule: its line says after which
update it ends, and is no warning.

The validation windows are the same whatever the readings. Drawn from
the held-out part, they hold no text the step trains on; drawn from
the training tokens, for a corpus without one, a step of N readings
trains on them N times.

`provenance.json` holds the setting with the step's others, and the model
card says, beside the tokens of plain text, how many times the stages
read them and the readings.

Choosing N, and what changes with it, is in
[knowledge/reading-scarce-text.md](knowledge/reading-scarce-text.md).
`by-part` divides its weight decay by N ("Optimizers", above).

### Streaming: a corpus larger than the disk

`--stream` (or `WPT_STREAM=1`) never copies every shard to disk. The
shards are walked in order at the speed training uses tokens: before each
update, the shard holding the update's first window and the shards after
it, `--stream-shards` in all (8 by default, about 2 GB), are the ones in
use, and the update reads its windows from them. The shard after them is
prepared while training goes on, and a shard that leaves the set loses
its token file and, from an S3 dock, its local copy. After the last shard
comes the first again.

Which shards are in use depends only on the update, so a resumed run and
any number of processes take the same windows, but they are not the
windows a run without `--stream` takes: a streamed run mixes texts within
each shard, in groups of slots, not over the whole corpus ("Readings",
below). Both options only say
how the hardware reads the shards, so they are no part of the step's
fingerprint: a run reuses a step another run kept with other values of
them.

### The batch is the same on any hardware

A step's batch is the number of examples in one update, over every process
together: for text windows, each stage's batch, `tokens_per_update` over
its window length ("Stages", below).
Each process takes `--micro-batch` examples per pass (by default its whole
share of the batch) and adds the passes up until the batch is complete.
Which windows an update uses depends only on the order's `seed`, the
step's number in the order and the update, never on the number of
processes: one GPU with two passes and two
GPUs with one pass each make the same updates. Without `--micro-batch`,
a stage of text windows whose share does not fit the GPU's memory in one pass takes fewer windows
per pass, a number the stage chooses when it starts ("Recomputing layers",
below); the training stays the same within rounding. Every stage's batch
must split evenly: its batch a
multiple of `--micro-batch` times the number of processes (with
`--strategy split`, every process takes every window, so a multiple of
`--micro-batch`).

### Stages

Training targets 1M tokens and reaches it by stages of the `read-text`
step; the window lengths follow DeepSeek-V4 (section 4.2.2: 4K, then 16K,
64K and 1M tokens); V4 states no tokens or updates per stage, so each
order sets them. The step's `stages` setting lists them in order, each
its window length (`block_size`) and its share of the tokens (`share`,
above 0; the shares are divided by their sum). `tokens_per_update` is the
tokens of every update, over every process together, at every stage.

The step computes each stage's updates and batch, and no order writes
them. A stage's updates are its share of the shares' sum, times the
tokens of one reading (`prefix_tokens`), times `readings`, over
`tokens_per_update`, rounded half up and at least 1. Its batch is
`tokens_per_update` over its window length, which must divide it. The
run's record, `provenance.json` and `wpt train family NAME` give each
stage's computed updates and batch.

A step of several stages whose updates fill at least one group of 64
slots per stage ("Readings", below) rounds its stages to whole groups
instead. A group holds the fewest updates whose tokens are a whole number
of groups: for 131,072 tokens per update and a longest window of 32,768
tokens, 16 updates. The step's groups are its computed updates over that
number, rounded half up, shared out by the stages' shares, the largest
remainders first and at least one group each. Every stage then starts
where a group of 64 slots starts, so no stage boundary makes a group
shorter. pocket 64's nine equal
shares make 811.3 computed updates and 816 scheduled: six stages of 96 and
three of 80. The run's record gives each stage's computed and scheduled
updates. A step whose updates do not fill a group per stage, such as a
short test run, keeps its computed updates.

A stage boundary can still fall inside a group counted from the start of
a pass or token file: in a step that keeps its computed updates, and
where a stage runs into the next pass (`readings` above 1) or, with
`--stream`, the next token file, over a last group that holds the slots
left after its whole groups, fewer than 64. A group then starts at the
boundary, and the groups after it in that pass and token file are counted
from it, so every slot of every pass is read once.

The stages are one step: their updates are counted together, update 1
being the first stage's first, and the learning-rate schedule and the
multi-token prediction weight's switch (model.md, "Training") run over
them all. A stage's batch is global, over every process together ("The
batch is the same on any hardware", above), and its evaluations average
`eval_batches` batches of its own size. The options `--checkpoint-every`,
`--stop-after-updates` and `--profile-update` say how the hardware runs,
and count updates as they run. A stage's evaluation windows are
the same at every evaluation, for any seed and any step of an order: two
runs that read the same training tokens through the same stages are
measured on the same windows, so their validation losses compare.

Each stage is evaluated at its last update and every
`eval_tokens` tokens trained, on windows of its length: a longer window predicts
better, so losses are compared within a stage only. When a stage after
the first starts, the optimizer hears of it (`Optimizer.stage`) and the
best evaluation so far is forgotten: `by-part` starts counting again, and
the step keeps the best weights of its last stage when it keeps no
average. An optimizer's early
stop (`by-part`'s `patience`) ends its stage, and the next
stage starts.

Checkpoints and `--resume` cross stage boundaries: the checkpoint holds
the update to continue from, and a resumed step starts within its stage.
Each stage is a span of the run's record (`training.stage`, with its
number, window length, first and last updates, and the update a resumed
run started at), each update's event names its window length, and
`provenance.json` lists, for the step, the stages with their computed
updates, batch and window length and the last update each made
(`stages`).

The sparse layers read their chosen tokens from the first update, at every
stage (model.md, "Attention").

The log shows, at each evaluation, the update's loss over the whole batch,
every micro-batch of every process, then the validation loss.

## Recomputing layers: long windows on a small GPU

Recomputing keeps only the input of each window layer's attention and of
each experts sublayer during a pass and runs the sublayer again during the
backward pass, instead of keeping everything the sublayer computed. The
exact and sparse layers' attention is not run again (model.md, "Memory"):
it keeps what its backward pass reads. The result is the same bit for bit
on the CPU; memory drops and each update takes longer. On an RTX 5090,
with the orders' 11 layers, a vocabulary of 65,536 and 32,768 tokens per
pass, a pass took 21.8 to 25.0 GiB at width 512 keeping every activation
and 10.1 GiB recomputing, and 11.5 to 13.3 GiB against 5.6 GiB at width
256, about the same for windows of 2,048, 8,192 or 32,768 tokens: memory
grows with the tokens of a pass, not with its windows' length.
Recomputing cost 6 to 10 % of the tokens per second.

Each stage of text windows chooses how its passes run when it starts
(or resumes), from a measure of the GPU's memory
(`wpt_training/memory.py`). It takes the first of these that is foreseen
to fit:

1. the whole pass, every activation kept: the process's share of the
   batch, or `--micro-batch` windows;
2. fewer windows per pass, every activation kept: the largest number that
   divides the process's share of the batch and fits, as long as the pass
   still holds at least 16,384 tokens (`FULL_PASS`). The process adds the
   passes up until the batch is complete, as with `--micro-batch` ("The
   batch is the same on any hardware", above);
3. the whole pass, the layers recomputed;
4. fewer windows per pass, the layers recomputed: the largest number that
   divides the process's share of the batch and fits;
5. one window per pass in segments, the layers recomputed: the longest
   segment that fits, a multiple of 128 tokens shorter than the window
   ("Long windows", below).

A pass of 16,384 tokens already keeps the GPU busy, while recomputing runs
the layers twice and, in a compiled run, without the recorded CUDA graphs
("Compiling the passes", below): fewer windows kept whole take less time
than more windows recomputed.

When no pass fits, the stage is refused before it starts: the run stops
with exit code 2 and a message that gives the numbers. `--micro-batch`,
`--segment`, `--recompute` and `--no-recompute` are kept as given: the
stage chooses only what they leave open, so with `--micro-batch` it never
takes fewer windows, with `--segment` it chooses no other segment, with
`--recompute` it takes only the ways that recompute (3 to 5), and with
`--no-recompute` only those that keep every activation, fewer windows per
pass down to one, then segments. A stage may choose another way than the
one before it, and a resumed run chooses again.

The choice is made from a measure, then tried. Four probe passes, forward and backward, over 2,048
tokens and over 1,024, each without recomputing and with it, give for each
way the memory per token and the part that does not grow with the tokens.
A stage whose windows (or `--segment`) are shorter than 2,048 tokens probes
as many windows of its length as make those tokens, since in a pass of a
few hundred tokens the peak is set by what does not grow with them: with
probes of one window of 512 and of 256 tokens, the memory per token
recomputing came out at half of what passes of 16,384 tokens and more
take on an RTX 5080 laptop GPU. Each shape first runs one pass that is not
measured: the first pass at a new
shape may tune a kernel (Triton's autotuner), whose trials take memory
that no later pass takes: counted, they add a few hundred MiB to the
longer probe, many times the real memory per token of a short window. A
pass
(its windows, each whole, a slice or a segment where the windows run in
parts) is extrapolated from them, with 5 % more per token: the memory of a
pass follows its tokens, whether they come as more windows or longer ones.
The optimizer's state is added while
it does not exist yet, at two FP32 numbers per trained weight, and the sum
must fit what the GPU has left, free or held by PyTorch, less a tenth of
its memory. A pass of a segment is foreseen as a pass of the segment's
tokens: what the segments hand on, which grows with the window ("Long
windows", below), is not counted. Not measured: how far the extrapolation
with recomputation stands from the real peak of a long pass. A probe that
runs out of memory leaves its way out. The pass chosen then runs once,
forward and backward: when it runs out of memory, or its peak with the
optimizer's state to come does not fit what is usable (measured a second
time, since its first pass may tune a kernel), the stage chooses again
among the passes foreseen smaller. An out-of-memory error comes from the
cap every gpu worker's job sets on PyTorch's allocator at the GPU's own
memory ([machines.md](machines.md), "The GPU's own memory"): without it,
the NVIDIA driver on Windows spills into the machine's memory and raises
nothing, and what the GPU has left is read under that cap. The probes and
the trial change no weight, gradient, optimizer state,
balancing count or random stream, and run uncompiled. The log gives the
choice and its numbers for each stage, and the event `training.memory`
records them: the foreseen peaks of the whole pass each way and of the
chosen pass, the measures, whether it recomputes, its windows per pass,
its segment, the tokens of its pass and how many passes were tried before
it. With several processes, each
measures its own GPU, and all run the same way: each part of the choice
is the one of the process with the least memory left. A stage of
conversations or tasks, whose
examples have no fixed length, and every stage off a CUDA device, where
nothing measures the memory, run as the options say, every activation
kept when they ask for nothing.

`--recompute` (or `WPT_RECOMPUTE=1`) recomputes in every stage, and
`--no-recompute` (or `WPT_RECOMPUTE=0`) in none; each stage still chooses
its windows per pass and its segments as above.

`--recompute-from N` (or `WPT_RECOMPUTE_FROM`), with `--recompute`, runs
the layers again only in the stages whose windows hold at least `N`
tokens: a shorter stage keeps every activation. A stage of a step that
reads no text windows recomputes as `--recompute` says. The log says which
stages keep every activation. Like the rest of this section, it is a
matter of the hardware and changes nothing in the training: a run may
resume with another choice.

On an integrated Radeon 860M (gfx1152, which ROCm supports only through
`HSA_OVERRIDE_GFX_VERSION`), Muon's 10 Newton-Schulz steps on the
32-expert families crash the process (a segmentation fault in the GPU
stack) in the first update unless `HIP_LAUNCH_BLOCKING=1` makes the CPU
wait for each GPU kernel; 8 steps do not, and the small `test:128`
does not crash.

## Compiling the passes

Training runs each layer, the sums of Attention Residuals between them
and the multi-token prediction block through `torch.compile`, forward and
backward, wherever it can: on a CUDA device (an NVIDIA or AMD GPU) where
Triton imports and a C++ compiler works. Where it cannot, the run trains
uncompiled and its log says why in one line. `--compile` (or
`WPT_COMPILE=1`) makes that a refusal of the run instead, before
training, and `--no-compile` (or `WPT_COMPILE=0`) trains uncompiled
anywhere. `torch.compile` joins
the model's many small operations into few GPU kernels. It trains the same
way within rounding. On a GPU, the sums of Attention Residuals run as
Triton kernels of their own instead of through `torch.compile`, as they
do without the option (docs/model.md, "Attention Residuals"). It covers the passes over whole
text windows, whose shape stays the same for a stage. Evaluations, windows in segments or
slices, conversations and task attempts run uncompiled, since their length
or their place in a window changes from pass to pass and each new one would
compile again. The run's log says whether it compiles. Compiling needs
a C++ compiler where the run happens: a gpu worker installs `g++` when it
starts, and on Windows it is `cl`, from the Visual Studio build tools.
When `cl` is not on the search path, as in a shell that did not run the
build tools' `vcvars64.bat`, the training process finds the latest build
tools with `vswhere` (where the Visual Studio installer puts it), runs
their `vcvars64.bat` and takes the environment it leaves into its own,
and the log names the file (`wpt_utils.build_tools`); nothing outside
the process changes. Without build tools, the run trains uncompiled.

The exact and sparse layers' attention, the routing and the routed experts
stay out of the compiled graphs: each is marked with
`torch.compiler.disable`, and computes what it computes without the option.

On a CUDA GPU the whole pass over a window, forward to the two summed losses
and backward, is then recorded once per window shape as two CUDA graphs,
which every later window of that shape replays (`wpt_model/graphs.py`): the
GPU launches the pass's kernels itself, so the CPU's time per window no
longer grows with their number. Nothing in the pass waits on the host. The
losses, the gradients and the routers' balancing counts are kept apart from
the graphs' memory, which the next replay writes over, so a run trains the
same way with the graphs or without them. The graphs hold one pass's memory
between windows. A pass that recomputes its layers, or that records or
replays routes, runs without them. The graphs' memory comes on top of what the
passes before the recording left in PyTorch's allocator, so a compiled
run needs more memory than an uncompiled one, how much is not measured, and
the choice of recomputing (above) foresees a pass uncompiled: when the GPU
runs out of memory, add `--recompute` or `--no-compile`. The
run's log says which the run does.

The first update takes longer, and so does the first update at a new window
length. `--stop-after-updates` with and without `--no-compile` compares the
speeds, since what it measures leaves the first update out. What
`torch.compile` and Triton made is kept on the dock for the next run on a
machine of the same kind, which reads it instead of compiling again
([machines.md](machines.md), "The compile cache").

The weights keep their names, so a checkpoint resumes compiled or not.

## Long windows: segments and slices

A window too long for one GPU's memory, even with `--recompute`, runs in
parts, which give exactly the loss and gradients of the whole window at
once (model.md, "Long windows"). Unasked, a stage whose single window is
foreseen not to fit chooses its own segments ("Recomputing layers",
above); the options are:

- `--segment N` (or `WPT_SEGMENT`), on one GPU: a window longer than `N`
  tokens runs as consecutive segments of `N` (the last may be shorter). A
  first pass without gradients runs every segment but the last, each
  handing the next what its layers need of the earlier tokens; then the
  segments run again from the last to the first with gradients, each
  starting from what the one before handed on, and its backward pass adds
  the gradient the later segments sent back to what it handed on. Memory
  holds one segment's activations plus what the segments hand on, which
  grows with the window (below); every segment but the last runs twice,
  up to twice the time (15% more than whole with `--recompute`, below). `N` is a multiple of 128. Windows of `N` tokens or fewer run
  whole.
- `--strategy split`, on several processes (GPUs of one or several
  machines, started as for `ddp`): every process takes the same windows,
  and process `r` trains the `r`-th of equal, consecutive slices of each
  (DeepSeek-V4's contextual parallelism); the processes exchange what
  crosses the slices, and their gradients are added up before each update.
  Each stage's window length must split into slices of a multiple of 128
  tokens.
- Both, `--strategy split` with `--segment N`, when a slice is longer
  than `N`: every process trains its slice in segments of `N` tokens. The
  window runs as consecutive parts of `N` tokens per process (`N` times
  the number of processes; the last part may be shorter), each part split
  across the processes as above, so process `r` trains the `r`-th segment
  of every part, and each part hands the next what segments hand on, with
  the same two passes. Memory holds one segment's activations per
  process; the result stays exact. Windows whose slices are `N` tokens or
  fewer are split without segments.

What the segments hand on stays in memory until the window's last
backward pass ends (`parts.py`), so it grows with the window. Per token of
the window, with segments of `N` tokens, it is the sum of:

- the exact layers' keys and values: 2 × `attention_head_dim` FP32
  values per exact layer and pass of the loop, held about four times at
  the peak (as handed on, as the copy the next segment reads, as its
  gradient and as the gradient sent back), plus the BF16 copy of the
  keys and values that the kernels of every exact and sparse layer keep
  for the backward pass, 2 × `attention_head_dim` BF16 values per layer
  and pass;
- what each boundary between segments hands on, divided by `N`: the
  tails' own steps (a tail handed on is a copy of its last steps,
  `carry.Tail.follow`, which holds none of the segment's other values),
  and In-Place TTT's sum of updates, `d_model` × 2 × `shared_width` FP32
  per layer and pass.

For `coherent:512` on a GPU (two exact layers, five sparse layers, four
window layers and the MTP block's window, two In-Place TTT layers, Engram
in one layer, two passes of the loop), that is 23 KiB per token plus
21 MiB per segment: about 44 KiB per token of the window with
`--segment 1024`, 34 KiB with 2048 and 28 KiB with 4096. On the CPU,
where every value is FP32 and the kernels keep the FP32 keys and values
instead of BF16 copies, the same count gives 53 KiB per token with
segments of 1,024 tokens and 37 KiB with 2,048. Not measured on a GPU.

These are options of the hardware, not of the order: a run may resume with
another `--segment`, or none. The training loss is the parts' share of the whole window's (`TextMethod.part_loss`, "Methods", above); the
validation loss in parts is each part's validation loss weighted by its
share of the window's tokens. The tests check, on the CPU, that 448 tokens
in segments of 128 (three boundaries, the last segment shorter), 512 tokens
split over 2 and 4 processes (gloo), and 768 tokens split over 2 processes
in segments of 128 (three parts) give the whole window's losses, gradients,
validation loss and expert balancing, each with the layers' activations
kept and with `--recompute`, for a model with every layer kind (window
layers, exact layers choosing 8 tokens per query, sparse layers, Engram,
the experts, In-Place TTT in chunks of 96 tokens over texts whose documents
end within the window, Attention Residuals, two passes of the loop, the
MTP block). A run of `wpt train` with `--strategy split --processes
2 --segment 128` trains the same model as one process on whole windows.

Not measured with the window, exact and sparse layers: the memory and
time of segments and slices on a GPU, `split` on GPUs (NCCL, rented NVIDIA
machines), and real runs on real data; `split` was only run on the CPU, by the tests.

## In-Place TTT and loops in training

In-Place TTT (model.md, "In-Place TTT") trains with the rest of the model:
its convolution and `W_target` get their gradients through every chunk's
update that a later chunk reads, from the first update. Its chunks of
1,024 tokens are counted from the window's first token, and a window that
packs several documents starts each one, after its end-of-document token,
from the trained matrix. A window no longer than 1,024 tokens completes
one chunk at most and reads no update, so TTT changes nothing in it and
its parts get a zero gradient. Segments and slices hand on the unfinished
chunk and the sum of updates, so a window in parts trains as the whole
window, also where a chunk crosses their boundaries.

A model that loops (model.md, "Loops") runs every pass in each training
pass. Its cost per token is `loops + 1` times one pass's, and so is its
memory of activations, with `--recompute` too; with `loop_layers`, the
passes after the first cost what the looped layers cost. Segments and slices hand
on each pass's values apart. R3 records and replays each pass's routed
experts apart. A loop KV model (model.md, "Loop KV") costs the same
passes, plus its Memories in the passes after the first, and its passes
after the first run their attention in the PyTorch form, slower on a
GPU; it writes one pass per token, which training never runs, so no
route of its writing can be replayed, and the steps that need R3 refuse
it.

The next-token loss reads the last pass, or with `loop_losses` the
weighted sum of the passes it weighs. Each weighed pass besides the last
adds one run of the output head and its loss over every token, about
`6 x vocab_size x d_model` operations per token with its backward pass,
which a size's compute per token counts (model.md, "Model families").
The multi-token prediction loss reads the last pass alone.
The validation loss, the one evaluations compare and keep the best
weights by, is the last pass's. When more than one pass is weighed, each
update's `training.step` event also gives `train_loss_pass_N` for each
weighed pass N (from 1), each evaluation's `training.evaluation` event
gives `val_loss_pass_N`, and the log line of each evaluation gives each
pass's two losses. Methods that compute their own loss from the scores
(the assistant-token methods, GRPO) train the last pass alone.

## Comparing routing in tests

Two passes over the same tokens that compute in another order (whole or
in segments, other CPU instructions, other thread counts) give router
scores that differ by rounding: on x86 CPUs, whole and in segments, up to
6e-8 at the first routed layer and 7.6e-6 at the last, the FP32 rounding
of every earlier layer added up. A choice whose two deciding values lie
within that rounding of each other can then go either way: a token whose
k-th and (k+1)-th biased scores nearly tie can go to other experts, and a
token whose `s_j - alpha` lies on the edge between two of balancing's
4096 bins (model.md, "Experts") can be counted in the next bin. Every
token's (k+1)-th expert has an offset of 0, on an edge, by construction.

So a test that compares routing or balancing counts between two such passes
keeps them exact for every token whose choice is clear, and lets only near
ties differ. A token is near a tie when the two values that decide a choice
are no farther apart than the two passes moved them. The bound on those
moves is the one the test asserts: the scores each pass counted agree
within ROUNDING, 2^-14 (about 6.1e-5, the `routing` fixture in
`conftest.py`). That score bound is what limits the differences to near
ties. The other checks document it and do not enforce it: they test, for
the scores at hand, that the experts differ only where the k-th and
(k+1)-th biased scores lie within two such moves of each other (plus 4
units of FP32 rounding, ARITHMETIC, for the comparison's own arithmetic),
that each pass's counts are exactly the bins of the scores it counted, and
that a count moves only where its `s_j - alpha` lies that close to a bin's
edge, by one bin at most (`assert_routed_alike` in
`packages/wpt-training/tests/test_parts.py`; split windows compare each
process's counts with those of its tokens in the whole window, and the sum
of the processes' counts with the whole window's: the processes' scores,
put back in the window's order, are compared with the whole window's under
the same bounds, so a sum differs from the whole window's counts only where
a token's bin may differ). A test of that comparison builds scores one unit
of rounding apart, with an exact edge and a near tie, so the near-tie path
runs the same on any processor.

Those bounds hold only while both passes make every choice the same way:
the rows each exact layer chooses and the experts each token goes to. A
choice made the other way moves everything after it by far more than
rounding. In the windows of `test_parts.py`, an exact layer's eighth and
ninth rows for one query lie 9.5e-7 apart, and one x86 processor's own
CPU kernels already choose them both ways (`ATEN_CPU_CAPABILITY=default`
against `avx512`). That one row moves every later router score by up to
2.9e-4 and the gradients by 1.2e-4 of the largest. A token sent to other
experts moves the gradients by 2e-2, more than a gradient lost at a
segment's boundary.

So the tests of `test_parts.py` that compare a window in segments or split
across processes with the whole window hold every such choice by a rule
no arithmetic moves (`hold_choices`): each exact layer's rows by the
query's position, each routed layer's experts by the token's id. The
layers' outputs, the router scores, the experts' weights and the balancing
counts stay the model's own, and the bounds above apply to them. Held this
way, a window split across processes whose CPU kernels differ from the
whole window's gives scores within 1.2e-5 of the whole window's and
gradients within 7.8e-6 of the largest. The choices themselves are checked
in `test_kernels.py` (the rows an exact layer weighs most) and
`test_model.py` (the experts the biased scores name).

A test that reads text through the generation cache and compares the result
with the whole text (`test_cache.py`, `test_loops.py`, `test_sampling.py`)
records the cache's routes, reads the text whole recording its own
(`routing.first_difference`), and accepts a position whose routes differ
only when the whole pass's k-th and (k+1)-th biased scores lie within two
ROUNDING plus ARITHMETIC of each other. It then compares scores or tokens
exactly before the first position that differs, and in full when none does.
The exact layers' rows are not covered by that comparison. In the model
that loops of `test_sampling.py`'s test of probabilities past the window,
the scores that decide a query's last chosen row lie 1.9e-6 to 4.8e-6
apart, about what the cache's arithmetic and the whole text's move them,
and under `MKL_CBWR=COMPATIBLE` the two choose other rows. That test holds
the exact layers' rows by the query's position (`hold_rows`, the exact
layers' rule of `hold_choices`), the same in the cache and the whole text,
and keeps the model's own experts under `routing.first_difference`. Two passes that run the same operations on the same shapes, such as
`--recompute`'s (`test_model.py`), give the same scores bit for bit, and
their counts are compared exactly. An exact comparison of balancing counts
in segments fails on GitHub's runners; the same failure shows on an x86
machine with `ATEN_CPU_CAPABILITY=avx512 OMP_NUM_THREADS=2` (or `avx2`),
where one to six tokens' counts in a layer move to the next bin and no
token goes to other experts.

A test that trains in segments and compares the gradients with the whole
window's (`GRADIENT_ROUNDING` in `test_parts.py`) accepts a difference of
1e-4 of the largest gradient, beyond a relative 1e-3. The difference is
FP32 rounding, and its size depends on the path the processor's math
libraries take, which differs between GitHub's runners. On one x86
processor with AVX-512, the test's model gives these differences: whole and
in segments, 4.3e-6 through ATen's AVX-512 kernels, 2.3e-5 through its AVX2
ones (`ATEN_CPU_CAPABILITY=avx2`), 9.8e-6 through its plain ones and 1.2e-5
with `MKL_CBWR=COMPATIBLE`; the whole window alone, between those paths, up
to 4.2e-5. The largest, 2.3e-5, is in the gradient of an Attention
Residuals query, an element near zero summed from much larger terms. A
gradient lost at a segment's boundary (an earlier part's share of a later
part's gradient left out) moves the gradients by 1.2e-2.

A run that sets `ATEN_CPU_CAPABILITY` needs an inductor cache folder of its
own (`TORCHINDUCTOR_CACHE_DIR`). The key of inductor's graph cache leaves out
the CPU kernels it writes for, so a run that forces other kernels reads the
code written for the processor's own, builds it for the forced ones, and its
compiled passes fail: `test_model.py`'s compiled pass then indexes past an
Engram table under `avx2`, and does not build under `default`.

The drafter test (`test_sampling.py`) checks only that training works: the
losses of a few steps are finite, every weight they reach changes, and the
writer verifies the trained drafter's drafts. It does not ask that they be
kept more often than uniform drafts: the test's model has random weights,
so its next-token distribution is nearly uniform (entropy 3.75 of at most
3.91), uniform drafts are already kept at about 0.78 per position, and over
6 seeds a drafter trained for 40 or 200 steps was kept no more often than
uniform drafts on average (+0.0003), and less often after 400. With one
seed the margin went from -0.031 on Intel runners to +0.075 on AMD ones.

## Strategies: how the hardware is used

`--strategy` names a built-in or a Python file:

- `single` (default): one process on the best device of the machine;
- `ddp`: several processes, one per GPU. Each process holds a full copy of
  the model, and their gradients are averaged after each pass (PyTorch's
  `DistributedDataParallel`).
- `split`: several processes, one per GPU, that split each window between
  them ("Long windows", above). Each holds a full copy of the model, and
  their gradients are added up before each update.

Every strategy runs inside the gpu worker ([machines.md](machines.md)),
whose job is the training's processes; `--processes` starts them on the
worker's machine:

```sh
uv run wpt train <order> <corpus id> --strategy ddp --processes 2
```

(`split` starts the same way.) A run on several gpu workers starts
`--processes` processes on each machine, and they train as one run
([machines.md](machines.md), "Several machines"); across places, only
`ddp` runs. PyTorch's processes on Windows talk only through the CPU
library (gloo), so several GPUs gain less than on Linux.

`single` refuses to start among several processes, since each would train
alone and write the same folder. One process per
machine prepares the token files; only the main process logs and writes
the model folder. With one process, the step starts while they are still
copied and built, from the corpus's record, which gives their length:
its memory probes run meanwhile, and its first windows wait for them.

A strategy file defines `start()`, which returns a `wpt_training.Strategy`:
the device, which process this is among how many, how the model is
wrapped, and how processes average a number, share a value and wait for
each other; a strategy that splits windows sets `splits_windows` and adds
the gradients up in `synchronize`. A model too large for one GPU needs a strategy that splits the
model itself (PyTorch's FSDP, or a library such as DeepSpeed): it is
written as such a file, without changes to the training loop. None ships.

## A limit and a measure

`--stop-after-minutes` and `--stop-after-updates` stop the run as a stop
signal does: the update finishes, a checkpoint is saved and comes back,
the command exits with code 130, and `--resume` continues. With both, the
first reached stops it. They count over every step the command trains. The
updates count from its first, and the minutes from the end of its first,
since that update also compiles the kernels and, where the run compiles,
the passes.

Such a run ends by printing what it measured from the end of that first
update, which is the short run that says what a whole one costs: its
updates and seconds, the tokens per second, and how many hours the order's
text windows take at that speed, in all and from where it stopped. The
event `training.measured` records the same numbers in the run's record. Evaluations in that
span are part of the speed. Longer windows run slower per token than the
stage measured, and only steps that list their window lengths have tokens
known in advance: the message names the steps it leaves out, and the
drafter is not in it.

`--profile-update N` (`WPT_PROFILE_UPDATE`, 0: none) runs update N of each
step, numbered in the step from 1, under `torch.profiler` (CPU and CUDA
activities, without stacks or shapes) in the main process, and gives the run's
record the file `profile.txt`; a step that does not reach N, or a resumed
step that starts past it, has none. Evaluation is part of the update when one is due at it. The file holds, in this
order: the update's number, its wall seconds, the sum of its self device time
and its count of device kernel entries; the seconds of its parts, taken with a
device synchronize at each time stamp (the batch, each pass's `learn`, the
optimizer's step with the gradient exchange before it, and everything after);
the machine's facts (CPUs and those the process may use, the cgroup's
`cpu.max`, the versions of PyTorch, CUDA and Triton, the GPU, its clock and
power draw when PyTorch reads them); the allocator's counts (retries, out of
memory errors, segment allocations) and the peaks of allocated and reserved
memory; then the 40 operations with the most self CUDA time and the 40 with the
most self CPU time. A failure of the profiler is a warning, and the training
goes on. The other updates run without any of it.

`uv run scripts/compare_training.py --base REV` compares the training of
the working tree with that of revision REV on synthetic tokens, with no
corpus, depot or dock: the fused kernels' tests, whether every commit
since REV trains the same small model as the one before it (bit for bit on
the CPU, within the spread of two runs of REV on a GPU), and the tokens
per second, first update and peak memory of the orders' shapes at widths
256 and 512 with windows of 2,048, 8,192 and 32,768 tokens, recomputation
and `--compile` on and off. It writes `results.json` and `results.txt`
into a folder of its own; its docstring says what each part measures, and
`--tiny` checks the script itself on any device.

## Checkpoints and resuming

Inside a step, every `--checkpoint-every` updates (default 500, 0 for none
during a step), the gpu worker's main process writes a checkpoint: the step's
fingerprint, the update, the weights, the optimizer's, method's and
environment's state and the best weights so far (from the step's last
update on, the weights its optimizer keeps, such as an average). After the step's last
update it always writes one, unless that update's own was just written,
and that checkpoint, as it is, becomes the step's kept state ("Step
results and reuse", above); the checkpoint's place is then emptied: the
folder is removed, and a dock checkpoint loses its record while its file
stays as the step's state. The same command with `--resume`
continues the step that stopped from its checkpoint, on other hardware
too: the number of processes, `--micro-batch`, `--recompute` and
`--segment` may change; a checkpoint written by another step, or for
other inputs (its fingerprint differs), stops the run with
`SettingsMismatch`. The steps before it are reused. Without `--resume`, a
leftover checkpoint stops the run, so a crashed run is never overwritten
by mistake.

The gpu worker writes every checkpoint on its own disk, where a restart of
its processes finds it. What comes back to the wpt manager is a setting,
`WPT_LINK_CHECKPOINTS`: `step-ends` (the default) sends only each step's
last checkpoint, with the step's end, which becomes its kept state, and
the manager keeps its copy in the run's work folder until the next step's
end, so the model folder's weights come from that copy without fetching
the state back from the dock; `every` sends each one as it is written,
into the place below. With
`step-ends`, a step that fails leaves no checkpoint there, so `--resume`
starts it over. A stop always leaves one: Ctrl+C or SIGTERM lets the
current update finish, the worker writes a checkpoint, whatever
`--checkpoint-every` says, and sends it to that place, under either
setting. A stop that comes after a step's last update keeps that step's
result instead, and the run stops before the next step. The first
start of a job removes the checkpoint folders that earlier runs' jobs
left on the worker, which no later run reads.

Where it lives, on the manager's side:

- without `--run`, in `<model folder>/checkpoint/checkpoint.safetensors`, on the
  wpt manager's machine; a run that fails leaves `checkpoint/` in an
  earlier folder at that place, and a model folder that did not exist
  before the run and holds nothing else goes with the checkpoint;
- with `--run NAME` (or `WPT_RUN`), on the dock: the record
  `models/NAME/checkpoint.json` names the state's file, which lies beside
  it in `models/NAME/`. Any machine using the same `DOCK` continues
  the run with the same command, `--run NAME --resume` and any `--out`: a
  run can move from one machine to another. Each save
  replaces the previous record of that name, and the previous file is then
  deleted; a crash while saving leaves the previous one. The record's change and every
  deletion are recorded with the file's key, and that line is on the
  dock before the deletion: a deletion whose record breaks leaves the
  file on the dock. A save once the record broke still writes the checkpoint's
  record, unrecorded, and leaves the previous file beside the new one. With an
  S3 dock, every save is an upload of about four times the model's size.

### Stopping a run

Ctrl+C, `SIGTERM` (a shutdown, a rented machine being taken back) or, on
Windows, Ctrl+Break, sent to any process of the run, lets every process
finish its update; they then write a checkpoint, which comes back to the
wpt manager, and exit with code 130. `--resume` continues from that update. A second
signal stops the run at once, losing the updates since the last checkpoint,
as `kill -9` or a power cut does.

### Restarting after a crash

When a process crashes, the processes the gpu worker's job started are
stopped and all start again, up to `--max-restarts` times (default 3,
`WPT_MAX_RESTARTS`); a restarted process continues from the worker's own
checkpoint without `--resume`. A one-process run is started this way too,
by a small parent process in the job, unless `--max-restarts 0`, which runs
the training in the job's first process and never restarts. Three exits are never restarted: a refusal (exit code
2: a missing or damaged corpus, a checkpoint written by another step,
settings or options that do not fit, a step that failed, a drafter that
could not be trained), which would refuse again, a record that could not be
written (exit code 3), and a stop asked for (exit code 130). A bug that
crashes every time stops after the last restart, and `wpt train` exits
with the crash's exit code. Restarts stay on one machine: on several gpu
workers, a crash ends the job on every one, and `wpt train` exits with
code 5; `wpt manager` resumes the run from the checkpoint it holds, as for
a lost worker ([machines.md](machines.md), "A lost gpu worker").

A gpu worker lost (it cannot be reached, or its link breaks) stops the run
with exit code 4; `--resume` continues it from the checkpoint the manager
holds, and `wpt manager` does so itself on a replacement for a worker it
rented ([machines.md](machines.md), "A lost gpu worker").

## The drafter

After the last step, the gpu worker's main process trains the model's drafter
([model.md](model.md), "The drafter"): a model and its drafter are one
unit, so a run trains one, against the final weights, the model frozen,
with the order's `drafter` section, unless `--no-drafter` says otherwise
(below). Its prompts are the beginnings of the
documents of the training shards the run's steps read. A run from a start
model whose steps read no text windows draws them instead from the
conversations of the parts its steps read, which its `CREDITS` names; a
run whose steps read neither is refused unless `--no-drafter`. When every step that
reads text windows reads a prefix, the shards that hold the longest prefix,
never a shard past it, so the drafter fetches nothing the model never
trained on (a step that reads every training token, or a run with no such
step, leaves every shard). The model alone writes the answers, each
up to the end of a document and, when a step trained on conversations or
tasks, `<|im_end|>`, the end of a turn: no text people wrote as an answer,
and no conversation of a step, reaches it. A drafter
that cannot be trained (too few prompts, a loss that is not finite, no
draft verified) refuses the run (exit code 2) and writes no model folder;
every step's result is kept, so the same command trains the drafter again
without training. The drafter reads those shards once at the end of
the run, one shard at a time, to draw its prompts; from a remote dock,
each shard's local copy is released once read. The disk then holds at most
one shard only when the shards were not already local: with `--stream`,
which released each one once its tokens were in the token file, or when
every step that reads text windows was reused. Otherwise the shards
training fetched to build its token file are still on disk when the
drafter starts, and each one goes as the drafter reads it. Meanwhile the
wpt manager reads from the dock what the model folder needs and the
drafter never changes, the vocabulary and the corpus's tables that
`CREDITS` comes from, so the folder is written as soon as the drafter
arrives.

Then the run measures the drafter scheduler's pass times once and writes
them into its record as `scheduler-costs.json`, with the setup they were
measured on: the model's config, the drafter's block (the drafts per
round), the rows (1) and the device (its kind and name; on the CPU, the
processor's). `--scheduler-costs FOLDER` replays those an earlier run
recorded in its record folder `FOLDER` instead; times measured on another
setup are refused before training starts. [model.md](model.md), "The
drafter", says exactly what a replay guarantees, and
[observability.md](observability.md) what the file holds.

`--no-drafter` (or `WPT_DRAFTER=0`) ends the run once the last step's
result is kept: the model folder is written without `drafter/`, and
nothing is measured for the scheduler (`--scheduler-costs` is refused with
it). The weights are the same bit for bit, since the folder's weights come
from the last step's kept result, which the drafter never changes
(`test_train.py`). The folder's `provenance.json` says
`"drafter": false` among its `options`, which is what lets it load
without a drafter: `wpt chat` then writes with the model alone, slower,
and says so when it starts; `wpt eval` reads it as any folder, since no
measure uses the drafter; the model card says it has none; and
`load_drafter` refuses it with the command that trains one. That command
is the same `wpt train` without `--no-drafter`: the dock keeps every
step's result, so it reuses them all, trains nothing, and trains only the
drafter, against the same weights. A run stopped before its last step
ends resumes with `--resume` with or without the option, which changes
nothing of the steps (it takes no part in their fingerprints). A run
stopped during the drafter has no checkpoint left, only its kept steps:
the same command, with or without `--no-drafter`, finishes it from them.

## The model folder

The model folder holds:

- `config.json`, the model's numbers;
- the weights (safetensors, optionally split with `--max-shard-size`); each
  file's header carries `license` (AGPL-3.0-or-later), `output_license`
  (CC0-1.0) and `notice`, which points to the folder's `NOTICE` and the
  project, and `tokenizer` (the label of the vocabulary's delivery, such
  as `vocabulary 16,384 · snapshot ... · 10,000,000,000 bytes`, or, for a
  vocabulary adopted from a depot, its tokenizer recipe and version, such
  as `classics version 1`) and `tokenizer_sha256`;
- `vocabulary.json`, the corpus's vocabulary, exactly the bytes those
  headers name: `wpt chat` and `wpt eval` refuse another (see
  [tokenizer.md](tokenizer.md));
- `provenance.json`, what produced the model ("What a model records",
  below), each step, its fingerprint, result, what it reached and how
  much of the corpus it learned (`learned`), the most any step learned, and
  how many texts that credits;
- `CREDITS`, every text the steps learned from, with its credit, license
  and notice, copied from the corpus's tables, and for a model trained from
  a start model, the start's `CREDITS` after them ("Starting from a
  model");
- `LICENSE`, the AGPL text; `NOTICE`, the licenses of the weights and of
  generated text, `CREDITS`, and the output notice; `README.md`, the model card, with the licenses at the top and
  the steps in order;
- `drafter/`, the drafter for speculative decoding trained against these
  weights, with its `config.json`, weights (the same header) and
  `provenance.json`, which names the command and order that trained it,
  the corpus, the sha256 of every weight file it was trained against, its
  settings, its losses, the calibration and the measure: `load_model`
  refuses a folder without it or whose drafter names other weights
  ([model.md](model.md), "The drafter"), except one whose `provenance.json`
  says it was saved without a drafter (`--no-drafter`, "The drafter",
  above);
- `evals/`, results written by `wpt eval` (see [evaluation.md](evaluation.md)),
  shown in the model card.

The main process writes the folder beside its target, as a hidden folder
named `.<folder name>-<random>`, records the sha256 of every file in it,
then renames it into place. A run that stops before (a crash, a refused
record, a failed step) leaves the target as it was. Training into a folder
that already exists still works, but replaces it as a whole: everything in
it goes, not only the earlier weights and the `evals/` results, which
describe other weights, but also its `checkpoint/` and any file put there
by hand. Keep such files elsewhere. The checkpoint's removal is recorded
before it is removed, and the record is on the dock before the folder is
renamed. The earlier folder is first moved aside, then removed once the
new one is in place. When the new one cannot take its place, or the run is
interrupted meanwhile, the earlier folder is moved back; when that fails
too, the run stops with `RestoreFailed`, which names the earlier folder
(`.<folder name>-replaced-<random>`) and the new one, both kept: move one
of them into place by hand. Whenever the rename was tried and the target is
missing afterward, whatever error stopped the run (a first rename refused,
or a record that broke meanwhile), the new model is kept and named on the
error output, with the earlier folder when there is one. Without `--run`,
when the target holds only this run's checkpoint folder and the new folder
cannot take its place, the new model is kept beside it and named on the
error output, as when there was no target, since no other model is there
to go back to: move it into place by hand. When the earlier folder cannot
be removed, or its removal is interrupted, it stays beside the new one, as
`.<folder name>-replaced-<random>`, named in a warning and in the record:
remove it by hand. The run still succeeds, unless it was interrupted.

`NOTICE` and `README.md` are generated from the folder's own records, so they
cannot disagree with it. `CREDITS` lists every text the steps learned
from: a plain text whose tokens start inside what a step learned, and the
conversations and tasks a step read. Run
`wpt eval` on the folder to measure it.

`wpt chat <model folder>` continues text typed by the user, until the model
ends the document; an empty line, or the end of the input when it is piped
in, quits, and a byte order mark that starts the input is dropped. Its start line names the licenses and where the notice
is; `wpt chat <model folder> --about` prints the folder's `NOTICE`. A model
trained on text only continues text. `wpt chat <model folder> --chat`
talks to a model trained on conversations: it keeps the history, writes it
in the chat format ([chat-format.md](chat-format.md)), asks for each answer
at the reasoning level `--effort` names (50 by default) and keeps it on the
message, and shows the model's thinking and tool calls with their tags,
without running the calls. It measures the drafter scheduler's pass times when it loads the
model; `--scheduler-costs FOLDER` reads instead those a run recorded in its
record folder `FOLDER` of the dock, refused when they were measured on
another setup ([model.md](model.md), "The drafter"). A folder saved with
`--no-drafter` writes with the model alone, slower, which the start line
says.

### What a model records

A model trained on a snapshot names, in `provenance.json`, what anyone needs
to make its corpus again and check it: `data`, the order's data section (the
depot's address, the snapshot's name, change and digest, the roles,
shares, sizes and vocabulary); `order_name` and `order`, the order's name
(`FAMILY:SIZE` or `FAMILY:SIZE:RUN`) and the size's whole resolved order;
`family`, `size` and, for another run of the size, `run`; `repository_commit`
with `repository_dirty`, the code (the commit pins the design-system
submodule too); and, for an order with a start, `start`, the start
model's name, the sha256 of its weights and its own `provenance.json`
("Starting from a model"). A model trained on deliveries of the freight names too
`deliveries`, the key, id and preparation (for an adopted vocabulary, what
the depot recorded of it, `adopted`) of its vocabulary's delivery and of
its corpus's, and in `corpus` the corpus delivery's id, its key
(`delivery`), rules, the depot address and snapshot (id, name, owner,
change, digest) it read and `request`, the request that makes it again. A
model trained on a corpus the depot built names in `corpus` its id, build
key, rules, depot address, snapshot and `data`, the data section it was
built with. Either size can be larger than the order's when the corpus
was given by its id (training then read its first part, and the model card
says so). `NOTICE` and the model card say it in one line: "Trained on
snapshot S (change N, digest H) of the depot D, order R, code at commit
X"; the card names the corpus's delivery and the vocabulary's.

The corpus is a cache, never kept for this. The same request to a freight
that reads the depot, or a clone of it, makes the same delivery, its id
compared with the one `provenance.json` names. Whoever holds the depot's
address, the repository and what ships with the weights checks a model so:

```sh
git checkout COMMIT                                   # the repository_commit provenance.json names
uv run depot clone ADDRESS my-copy.sqlite --name NAME --maintainer M --takedown-contact C
DEPOT=my-copy.sqlite uv run wpt build-resources ORDER
```

The clone holds the depot's snapshots, their sets checked against their
digests as they arrive. The freight finds the order's snapshot in the
clone, since the clone follows that address, checks that it reads the
order's change and digest, refusing and naming both otherwise, and makes
the deliveries of the order's request, whose ids and files then compare
with what `provenance.json` names. To check only
which texts a snapshot holds, without a copy of the depot, `GET
/api/snapshots/{id}/sets` on the depot's web app gives its sets with its
digest, which anyone recomputes ([data-selection.md](data-selection.md),
"A snapshot's digest"). Nothing in the web app rebuilds and compares a
model's corpus for anyone.

A folder written before snapshots names, in `corpus`, the corpus's id, its
depot and the name of its dataset, and its order's data names that dataset.
A folder written before the keys `order_name` and `order` names them
`recipe_name` and `recipe`, and a drafter's `trained_by` names its order
`recipe_name` there.
Every reader takes the three shapes, and both names of those keys, through
`wpt_model.provenance` (`corpus_id`, `corpus_label`, `deliveries`,
`order_name`, `order`): `wpt eval` records that corpus as the run's input, and the
`NOTICE` and the model card it writes again say "From corpus C, built from
dataset T of the depot D". Nothing rewrites such a folder's
`provenance.json`.

### Models trained before snapshots

A model trained before snapshots has an order that names a dataset of a
depot of format 12 or older, which `wpt train` refuses: an order names a
snapshot. The depot's web app serves no dataset, no corpus of one and no
tokenizer recipe, so the code at the commit the model records finds
nothing to read there; the depot keeps its legacy tables as the upgrade
left them, read by nothing. The upgrade to format 13
makes a snapshot of each locked library and of each dataset revision a
corpus was built from ([architecture.md](architecture.md), "Format"), so
an order of the snapshot shape can ask the freight for the same texts.

The other way is the depot at format 12: restore a backup made before the
upgrade (`depot restore TO --at MOMENT`) with the wpt of format 12,
checked out from a commit of that format, since the code of format 13
refuses a depot of format 12, and serve or build from it with that code.

## Records written for training

The `answer-as-assistant` and `finish-tasks` steps learn from recorded
human demonstrations and from interactive environments.

### Rules

These records follow the corpus rules. Each example counts, so review
is systematic.

- Text written by people: existing sources under allowed licenses, original
  texts written for the project, and contributions under the DCO.
- No output of another company's language model, and no synthetic data that
  a WPT model did not make. WPT's own models may be used in training, their
  output included ([data-selection.md](data-selection.md), "Models in
  training"), such as a model's own attempt as the reference of a reward
  ("Rewards", below).
- A demonstration's `assistant` message may start as a draft written by a
  WPT model: the person edits it
  or confirms it as it is, and the message's `metadata.draft` records the
  model folder, the sha256 of its weights and of the draft, and whether the
  person changed it ([chat-format.md](chat-format.md), "Model drafts"). An
  unedited confirmed draft is allowed.
- An AI assistant (a coding agent helping a contributor) never reads or
  writes people's texts (CONTRIBUTING.md, "Models and generated text").
- Environments use no fake web pages or apps: they replay recorded content,
  only when the project has the authorization to use it. A task's replies
  to the `ask` tool are content a person wrote and the task records, which
  the environment replays: no person waits for the model's question
  ("Tools", below).
- Scores come from programs or from humans, never from another company's
  model.

### Where records live

Records are items of the depot, like any text: they get the same license,
credit, notice and decisions. Conversations are items of kind
`conversation`, in the chat format ([chat-format.md](chat-format.md)), and
tasks for agentic training are items of kind `task` ("Tasks", below); the
depot checks each against its kind's JSON Schema when it is added. Neither
is ever a plain text that `read-text` reads. A corpus keeps the
conversations it takes from its snapshot as texts, in text files of their
own, which training makes into tokens of the chat format, and its tasks as lines of `tasks.jsonl`, and the steps
read them from there ([data-selection.md](data-selection.md), "Corpora").

- A record holds only what a person made: commands typed, edits, messages
  written. From a session with an AI assistant, only the person's own
  messages may be kept, never the assistant's replies.
- No other person's personal data, and no secrets: terminal output and
  paths are checked before a record is added to a depot.

### Record format

The shape of recorded demonstrations and environment recordings is not
settled yet. The code reads two kinds of records: conversations, turned
into tokens by the chat format before training
([chat-format.md](chat-format.md)), and tasks ("Tasks", below). Whatever
the shape, a record's license, credit and decisions are its item's.

## The answer-as-assistant step

The `answer-as-assistant` step learns to write the assistant's turns of
the corpus's conversations tagged `tag` (the step's setting, by default
`answer-as-assistant`; a conversation's tags are in the corpus's `texts`
table). Each conversation becomes tokens in the
chat format ([chat-format.md](chat-format.md)), and the loss
(`assistant-tokens`) is the next-token loss of the tokens the assistant
wrote only (thinking, text, tool calls and the closing `<|im_end|>`),
averaged over every such token of the update's conversations: the other
turns are context the model reads and does not learn to write. The multi-token prediction block is not
used, so it does not change, and the routers' balancing biases are locked.

Each epoch (`epochs`, 3) goes over every conversation once, in an order
drawn from the order's `seed` and the step's number in the order, `batch` conversations per update (8; the last
update of an epoch may hold fewer). Conversation `j` of an update goes to
process `j` modulo the number of processes, and a process left with fewer
passes than the others makes passes that learn nothing, so that every
process makes as many. The turn before every assistant turn closes with
that turn's reasoning level, the one its message stores or 50; each time a
conversation goes into an update, with the probability `default_levels`
(0.5), drawn from the step's seed, every level of it is 50 instead, so the
model learns to answer both when a
harness names each turn's level and when it names none
([chat-format.md](chat-format.md), "Reasoning levels"). A conversation
stored with no level reads the same either way. A corpus that holds no
conversation with the tag refuses the
run before any step trains. The step fails when a
conversation does not fit the model's context (cutting it would drop the
answers it holds), when one has no assistant message, and when the loss
is not finite. It needs a vocabulary
of tokenizer 0.3.0 or later, which reserves the chat format's ids. Talk
to the result with `uv run wpt chat FOLDER --chat`.

## The answer-as-assistant-dft step

The `answer-as-assistant-dft` step is the answer-as-assistant step with
another loss, `assistant-tokens-dft`: dynamic fine-tuning (Wu et al., "On
the Generalization of SFT: A Reinforcement Learning Perspective with
Reward Rectification"). It reads the same conversations with the same
settings, optimizer and locked parts, and learns the same tokens, those
the assistant wrote. The loss of each such token is `-p * log p`, `p` the
probability the model gives it, and `p` is taken as a number: no gradient
goes through it, so each token's gradient is the next-token loss's scaled
by its probability, and the tokens the model finds unlikely move it less.
The update's loss is the sum over every such token of its conversations,
on every process, divided by their number, as in `assistant-tokens`. It
fails when that loss is not finite.

## The answer-as-assistant-neftune step

The `answer-as-assistant-neftune` step is the answer-as-assistant step
with noisy embeddings, `assistant-tokens-neftune` (Jain et al.,
"NEFTune: Noisy Embeddings Improve Instruction Finetuning"). It reads the
same conversations with the same settings, optimizer and locked parts,
and its loss is the next-token loss of the tokens the assistant wrote, as
in `assistant-tokens`. In each of its training passes, with the model in
training mode, the input embeddings (the `embedding` part's output)
receive uniform noise in [-1, 1] times `alpha / sqrt(L * d)`, `L` the
pass's length, conversations padded to the longest, and `d` the model's
width. `alpha` is the step's setting, 5 by default, 0 or more (0: no
noise). The noise is drawn from PyTorch's generator of the device, which
the runner seeds for each pass, as dropout. Evaluation and generation
never see noise: it exists only inside the step's training passes.

## The answer-as-assistant-anchored step

The `answer-as-assistant-anchored` step is the answer-as-assistant step
trained by Anchored Learning (Wang et al., "Stabilizing LLM Supervised
Fine-Tuning via Explicit Distributional Control", arXiv 2605.04468), method
`assistant-tokens-anchored`. It reads the same conversations with the same
optimizer and locked parts, and learns at the same tokens, those the
assistant wrote. It aims to keep what the model knew before the step
better than the plain loss does.

Its updates fall into `rounds` + 1 parts of equal length, so its `epochs`
(30 by default) must be a multiple of `rounds` + 1 (5 by default): each
part reads the conversations `epochs` / (`rounds` + 1) times, in the
orders the conversations environment draws.

- The first part trains with the loss of `assistant-tokens`. It reads the
  conversations in the order `answer-as-assistant` of the same seed, step
  number and epochs reads them, so it ends on the weights that step gives.
  Those weights become the reference, a frozen copy of the model.
- The weights then go back to those the step started from.
- Before each round, the model as it is then becomes the round's frozen
  copy. At each token the assistant wrote, the anchor mixes the two frozen
  copies' predictions, with weight `alpha` on the reference: with `space`
  `logits`, the softmax of `(1 - alpha)` times the round's copy's scores
  plus `alpha` times the reference's; with `probabilities`, `(1 - alpha)`
  times the round's copy's probabilities plus `alpha` times the
  reference's. The round's loss at that token is KL(anchor ‖ model). The
  anchor takes no gradient. The update's loss is the sum over every such
  token of its conversations, on every process, divided by their number,
  as in `assistant-tokens`.

The step's optimizer and its state run on through every part: the weights
go back to the step's start, the optimizer's state does not. The default
settings are the paper's: 5 rounds of 5 epochs, `alpha` 0.5, `logits`. The
paper does not give the epochs or the learning rate of the first part; the
step takes 5 epochs and `answer-as-assistant`'s rate for it.

Cost. A round's update runs both frozen copies forward, without gradients,
before its training pass: about 5/3 of a plain update's compute, the
forward pass costing about a third of a forward and backward pass. The two
copies stay on the model's device from the first round on, each as large
as the weights (FP32), with no gradient and no optimizer state. The weights the step started from wait in the host's
memory during the first part. With its defaults, the step reads the
conversations 30 times, 25 of them in rounds: about 15 times the compute of
`answer-as-assistant` with its 3 epochs.

Each part's state is part of the method's: the first part's checkpoints
hold the weights the step started from, a round's hold the reference and
the round's frozen copy. A step stopped in any part resumes there and ends
on the weights the whole step would have given. The step fails when its
loss is not finite. Settings: `rounds` (at least 1), `alpha` (between 0
and 1, both left out), `space` (`logits` or `probabilities`).

## The finish-tasks step

The `finish-tasks` step teaches the model to finish tasks as an agent, by
reinforcement learning (group relative policy optimization). The model
works in a small harness, on tasks that people write, with four built-in
tools, `read` (a file), `write` (a file), `edit` (replace a string that
occurs exactly once in a file) and `bash` (run a command), and the tools a
task adds ("Tools", below). Its code is the `wpt-agent` package (tools,
containers, images, the agent loop and the scoring), the `agent-tasks`
environment and `wpt_training/agentic.py` (the attempts and their
rewards), and the `grpo` method (the learning). The wpt manager plays
every attempt, the gpu worker's model writing its tokens, so it needs
Docker where the manager's `docker` command reaches it: its own machine or
the Docker host `DOCKER_HOST` names ([machines.md](machines.md)); every
process on the worker then trains on its share of them. It reads the
corpus's tasks tagged `tag` (the step's setting, by default
`finish-tasks`); a corpus that holds none with that tag refuses the run,
with "no tasks", before any step trains.

### Tasks

A task is the content of a depot item of kind `task`, written by people
(`wpt_agent.tasks`). Its content holds three parts:

```text
task     what the model is asked, the image, the limits, the tools it needs and, if needed,
         larger containers, its own tools, the user's replies and the Git repository it works in
files    the starting files, by their path under files/: {mode, content in base64}, copied into
         the container's /work (those tool_files names go where only the tools' programs read them)
check    any program, the same way (its first line names its interpreter, such as #!/bin/sh)
```

```json
{"instructions": "Fix the failing test in calc.py.", "image": "python",
 "limits": {"max_turns": 20, "max_tokens": 4000, "command_seconds": 30},
 "container": {"memory": 8192}, "needs": [["read", "bash"], ["edit", "write"]],
 "replies": [{"pattern": "(?i)python.*version", "reply": "Python 3.13."}],
 "answered_by": ["read", "bash"], "answered_in": ["NOTES.md"], "area": ["calc.py", "tests/**"],
 "gates": ["read_before_write"]}
```

- `instructions`: the user message that starts every attempt. No task's
  instructions state an answer block: the model's final reply is its
  answer, as text, and the harness asks for its confidence after it
  ([chat-format.md](chat-format.md), "The answer"). The harness adds no
  sentence to the opening.
- `terse` (optional): the same request in one line, for the measure of
  terse against full requests: a task can hold its request in two forms,
  its full `instructions` and this one-line form. The agent loop opens an attempt
  with `instructions`, or with `terse` when its caller asks
  (`wpt_agent.attempts(..., terse=True)`; a task without the field is
  refused there). It holds no line break.
- `image`: the folder in `data/images/` the attempt's container comes from.
- `limits`: `max_turns`, the assistant turns in one attempt; `max_tokens`,
  the tokens the model writes in one attempt, over every turn;
  `command_seconds`, how long one tool call may run.
- `container` (optional): sizes above the defaults (Attempts, below):
  `memory` and `disk` in MiB, `processes`, `cpus`. Each can only raise its
  default; a smaller value leaves the default. Since `/work` and `/tmp` are
  kept in memory, the sizes that result must leave room for the processes:
  2 x `disk` + 1024 MiB (`HEADROOM`) must stay below `memory`. A task that
  raises `disk` must raise `memory` with it; the defaults leave 1024 MiB
  more than that.
- `needs`: the tools the task cannot be done without, each need the list of
  its variants (two different tools that write a file, say); every attempt
  is offered exactly one variant of each need ("Tools", below). `[]` when
  the task needs none.
- `replies` (optional): the user's replies, written in advance, to the
  `ask` tool, each a `pattern` and its `reply`; only a task with replies
  offers `ask`.
- `answered_by` (required with `replies`): the looking tools that can
  answer what the task leaves open, `read`, `bash` or a declared tool
  marked `looks` (the task's or its image's pool's), through which an
  attempt opens the files of `answered_in`.
- `answered_in` (required with `replies`): where the task's answers live,
  as glob patterns of paths under `/work` (as `area` reads them). An
  attempt asks the user only after it opened, through a tool of
  `answered_by`, every file it starts with that they match, and did not
  find the answer there (the check can name its text to `asked_last`); a
  question counts at once when they match none of its files, the answer
  being absent (`asked_last`, "The check library", below).
- `tools` (optional): the task's own tools beyond the built-in ones and
  `ask`, each with its `name`, `description`, `parameters` (the JSON Schema
  of its arguments), `program` (the absolute path, in the image, of the
  program that answers it) and, optionally, `names` (other names an attempt
  may offer it under) and `looks` (`true` for a tool that looks at sources
  as `read` does, such as a search or a fetch; "The check library", below).
- `tool_files` (optional): paths under `files/`, each a file or a folder
  with everything in it, that only the tools' programs read: they go to
  `/tmp/wpt-tools/` instead of `/work`.
- `absent` (optional): absolute folders of the image, outside `/work` and
  `/tmp`, their names made of letters, digits, `.`, `_`, `+` and `-`, that
  the attempts do not see: each is covered by an empty, read-only folder
  kept in memory (Docker's `--tmpfs`), so a task removes what its image
  installs there. The check's container shows the image as it is.
- `repository` (optional): the Git repository the task works in, its
  `address` and the full id of a `commit`. When the task runs, the harness
  fetches that one commit (`wpt_agent.repository.fetch`, a shallow fetch,
  once per process), on the machine that plays the attempts, since the
  containers have no network; `/work` starts as the repository checked out
  at it on the branch `main`, its `.git` folder included, with the task's
  files laid over it.
- `area` (optional): the paths under `/work` an attempt may change, as glob
  patterns (`*`, `**`, `?`, `[...]`), `[]` when the task only answers and may change nothing. An attempt
  that changed, added or removed a path no pattern matches breaks the
  `within_area` part ("Rewards", below). A task without `area` gets no such
  part.
- `gates` (optional): the parts that must be 1 for an attempt to score at
  all, by name: the check's own (such as `asked_last`) or `within_area`. A
  gated part below 1, or missing, makes the attempt worth 0 whatever the
  rest ("Rewards", below). There is no gate for every task beyond the
  missing answer.

Reading a task (`wpt_agent.tasks.from_item`) refuses one whose image is
not a folder of `data/images/` holding a `Dockerfile`, and one whose
fields break a rule across them: sizes that break the rule on `disk` and
`memory` above; a declared tool taking a built-in name or `ask`, or
declared twice; a need naming a tool the task does not offer (`ask`
without replies included); a tool in two needs; a task with replies and no
`answered_by`, or an `answered_by` naming a tool that is not a looking
tool; a reply pattern that is not a regular expression; a `terse` that
holds a line break; a `tool_files` entry that names nothing under
`files/`; an `absent` entry that is `/work` or `/tmp`, lies under them, or
holds `.` or `..`. The depot's schema of the kind checks each field's
shape when the item is added.

### Tools

Every attempt is offered the tools of its task, chosen for that attempt
("Variation", below). A task's tools are:

- the four built-in ones, `read`, `write`, `edit` and `bash`;
- `ask`, when the task has `replies`;
- the tools the task declares;
- and the working tools of the image's pool (`tools.json`, "Images",
  below), whose names the task does not take.

**`ask`**. The model calls it with its question, and the harness answers
from the task's replies, written in advance; the attempt goes on. Each
reply's `pattern` is a Python regular expression searched for anywhere in
the question, and the first reply whose pattern is found is given. A
question that no pattern matches gets "I don't know that", so a precise
question pays and a vague one does not. No person waits for the model's
question: the reply is written ahead and the harness gives it, as content a
person wrote that the task records (Rules, above). `ask` is offered only in
a task that declares replies. It serves asking the user last: a turn
without a tool call still ends the attempt, so a question goes through
`ask`.

**Declared tools**. A task declares each tool it offers beyond the built-in
ones and `ask`: its name, description, parameters, and the program in the
agent image that answers it. The program runs inside the attempt's
container, under its limits and `command_seconds`: it reads the call's
arguments as JSON on its standard input (as ASCII, any other character
escaped) and runs from `/work`; its standard output is the result, and an
exit code other than 0 makes the call fail, with its standard error (or,
when it printed none there, its output) as the result. Like a check, a
program must not load code from its current folder: the model's files are
there. Most of these tools are emulations, such as a web search answered
from local files; an emulation gives the real tool's kind and shape of
answer: a search returns ranked snippets with their sources, a fetch
returns a page's text. So the model learns what kind of answer to expect
from a kind of tool and adapts to whatever harness it is put in. Real MCP
servers are not used in training.

**Hidden files**. An emulated tool's backing files are hidden from the
model's own tools (`read`, `bash`): only the tools' programs read them. The
task names them in `tool_files`; they are unpacked into `/tmp/wpt-tools/`,
owned by root and readable only by group 1001 (folders 750, files 640). A
program runs as user 1000, the model's, in group 1001, so it reads them and
changes `/work` as the model's own tools do; the model's commands run in
group 1000, so they can neither list nor read them, and since the groups
differ the kernel lets them neither look into the program's process
(`ptrace`, `/proc/<pid>/fd`, `/proc/<pid>/mem`) nor gain group 1001 (no
setgid). The files count against what `/tmp` may hold. The check's
container does not get the task's `tool_files`, but it does get the files
an attempt's variant hid (a variant's `tool_files`, "Variation", below):
they are back at their place in its `/work`, as the tools' programs left
them, in place of whatever the model put there.

**Variation**. Every task lists the tools it absolutely needs (`needs`),
and a needed tool may have variants. For each attempt the step draws, from a generator seeded with the order's `seed` and the
step's number in the order, the task,
the round, the group and the attempt, so runs are reproducible
(`wpt_agent.offer`):

- one variant of each need, under its own name; a variant may be tools
  offered together with paths under `files/` that it hides (its
  `tool_files`, `{"tools": [...], "tool_files": [...]}`), which go to
  `/tmp/wpt-tools/` in that attempt only;
- each other tool of the task and of the pool (the variants not drawn
  aside) left out or kept, with even odds; a kept one is offered under
  one of its other names, with even odds, when one is free (the built-in
  tools' and `ask`'s other names are `OTHER_NAMES` in
  `packages/wpt-agent/src/wpt_agent/tools.py`, a declared tool's its
  `names`);
- every offered tool in a shuffled order.

The tools of an image's pool pad the offer with tools the task never needs;
each really works, answered by its own program in the image. The map from
each name the model saw to the real tool goes into the conversation the
check reads ("Scores", below). The aim is asking the user last without
habits tied to particular tools.

### Images

The containers come from Dockerfiles in the repository,
`data/images/<name>/Dockerfile`. Each machine builds them itself; a
committed lock pins what goes in, not the bytes that come out, since
builds differ between machines. A Dockerfile names its base as
`ARG BASE=<image>` before `FROM ${BASE}` and installs `${PACKAGES}`
(`ARG PACKAGES="<names>"`) with apt, so an image is Debian or Ubuntu. The
supported bases are Debian 13 (trixie) or later and Ubuntu 24.04 (noble) or
later, whose apt reads the dated archive (below); an older apt ignores it
and would read today's archive, which no lock pins:

```dockerfile
ARG BASE=debian:trixie-slim
FROM ${BASE}
ARG PACKAGES="bash coreutils python3"
RUN apt-get update && apt-get install -y --no-install-recommends ${PACKAGES} && rm -rf /var/lib/apt/lists/*
```

Only the base's apt is checked against the snapshot (below): the
Dockerfile's own steps are trusted not to add package sources or to
download anything, and nothing checks them. A person reviews them like
any other change.

An image's pool of tools is `data/images/<name>/tools.json` (optional),
written by people like the Dockerfile: `{"tools": [...]}`,
each tool declared as a task declares its own, its program a file the
Dockerfile puts in the image. The orders' check (`ci/data.py`) checks it
against `image-tools.schema.json` and refuses a tool declared twice or taking the
name of a built-in tool or `ask`. A changed pool is a changed image
folder, which needs a new build.

`uv run wpt agent lock-image NAME` pulls the base, pins it by digest,
takes the current moment as the snapshot, checks that apt on the base,
after `apt-get update`, reads its package lists only from the snapshot
hosts (it refuses the base otherwise), builds the image, and writes
next to the Dockerfile `lock.json` (the base by digest, the snapshot and
the version of every installed package) and `licenses.json` (every
installed package, its version and its licenses; [licenses.md](licenses.md),
"Container images of agentic tasks"). Commit both. It refuses to replace
an existing lock unless given `--force`: locking again is the person's
choice. The orders' check checks both files against their schemas
(`image-lock.schema.json`, `image-licenses.schema.json`).

Every build reads its packages from the dated archive of the base's
distribution (snapshot.debian.org or snapshot.ubuntu.com) as it was at the
lock's snapshot, so a lock keeps building for years. The base gets one
layer that sets apt's `APT::Snapshot` before the Dockerfile runs; apt
finds the archive itself. apt fetches it over HTTPS without checking the
server's certificate, since the base images hold no certificates; it
checks the archive's signatures and every package's checksum itself, and
accepts the dated archive's expired Release files.

`uv run wpt agent build-image NAME` builds the image from its lock on this
machine (the base by digest, the snapshot, every package as
`name=version`), and stops when the build installed other packages than the
lock pins. Like `lock-image`, and through the same code, it first checks
that apt, after `apt-get update`, reads its package lists only from
snapshot.debian.org or snapshot.ubuntu.com, and refuses to build otherwise.
A failed `docker build` (in `lock-image` or `build-image`) and a failed
`apt-get update` in that check are tried again by the same rule, 6 times in
all, with a growing pause before each new try: 10 s, 30 s, 1 min, 2 min and
5 min, about 9 minutes of waiting, because snapshot.ubuntu.com was once
down for over 2 hours. The error of a failed build ends with the output of
the step that failed. No step builds an image: the `agent-tasks`
environment stops before any attempt when a task's image is not built for
the folder's current files, and names the command that builds it. A changed Dockerfile
or lock needs a new build.

### The agent image

`data/images/agent/` is the first image of agentic tasks: Debian 13 with
`bash`, `git` and Python 3, and three parts of its own, which its Dockerfile
copies in:

- `wpt_check.py`, the shared check library ("The check library", below), in
  `/usr/lib/python3/dist-packages/`, where every `python3` finds it, `-I`
  and `-P` included;
- the programs that answer tools, in `/usr/local/lib/wpt-tools/`, written
  in Python and started as `python3 -I`, with the helpers they share,
  `wpt_tools.py`, next to the library;
- `tools.json`, its pool of working tools.

The pool (`tools.json`) pads the offer with tools that really work in
`/work`: `list_files` (a folder's entries, as `ls -p`), `find_files` (paths
matching a glob pattern), `search_text` (lines matching a regular
expression, as `grep -rn`) and `calculator` (an arithmetic expression); the
first three are marked `looks`. Since a program runs in the group that
reads the hidden files, these tools open a path only inside `/work`, one
folder at a time and never through a symbolic link, so neither a path
leading out of `/work` nor a link the model made reaches the hidden files.

A change to the library or to a program changes the image's folder, so
every machine builds the image again (`wpt agent build-image agent`); a
change to its packages also locks it again (`lock-image agent --force`).
The library and the programs are tested in the repository
(`packages/wpt-agent/tests/test_agent_image.py`), once for every check
that calls them, and in the built image itself.

### The check library

Rules many checks share live in one library inside the agent images, tested
once in the repository, and each check calls it. A check started as
`python3 -I` imports it:

```python
#!/usr/bin/python3 -I
import wpt_check
conversation = wpt_check.load()  # conversation.json, next to the check
right = ...  # the task's own judgement of the files and the answer
print(wpt_check.report(conversation, right, sources_first=wpt_check.sources_first(conversation)))
```

A check prints the named parts of its score ("Scores", below), and the
step weighs them ("Rewards", below); the library weighs nothing.

The rules read the attempt's trace by real tool names (`metadata.tools`
maps each name the model saw to the real one):

- `report(conversation, correct, **rules)`: what a check prints, the JSON
  object of its parts: `correct`, the task's own judgement through
  `scored`, and each rule given by name, as a number (`True` is 1). A
  task's check may report any part of its own the same way, such as a
  `conventions` part for the conventions its workspace shows (placement,
  naming, framework, existing commands): those are checked only by each
  task's own check, never by a rule of this library.
- `scored(conversation, score)`: the missing-answer rule. The attempt's
  score is 0 when it has no answer, whatever its files hold: no final
  reply, or a reply to the confidence question that is not a number from 0
  to 100 ([chat-format.md](chat-format.md), "The answer").
- `brier(conversation, correct)`: the Brier score of the confidence,
  `(confidence - 1)²` for a right result and `confidence²` for a wrong one;
  1, the worst, without an answer.
- `read_before_write(conversation, new=())`: every file written or edited
  was read first, by `read`, by an earlier `bash` command that names it, or
  written by the attempt itself; `new` lists the files the task expects the
  model to create.
- `sources_first(conversation, changes=("write", "edit", "ask"))`: the
  attempt looked at sources (below) before its first change or question,
  and looked at all when it did neither.
- `asked_last(conversation, found="")`: every `ask` came after the attempt
  opened every file where the answer lives: the files of `/work` it started
  with that the task's `answered_in` matches (`metadata.answered_in`), each
  opened by a call that looks (below) to one of the task's `answered_by`
  (`metadata.answered_by`) and did not fail, whose `path` argument is the
  file or, for `bash`, whose command names it and runs a program that shows
  what a file holds (`opened`, `SHOWING`: the reading programs but `wc`,
  `csplit`, `find`, `ls`, `dir`, `vdir`, `stat`, `du` and `cmp`, which show
  only its name, size or counts). Given `found`, the answer's text, a
  question no longer counts once a call that looks showed it, its words in
  order as `holds` reads them: the answer was found. A question counts at
  once when no such file exists (the answer is absent), and when the
  attempt was offered none of those tools. A look that does not name the
  file, such as `grep -r` over a folder, does not open it.
- `before(conversation, first, then)`: every call to a tool of `then` after
  a call to one of `first`; `calls` gives the trace, each call by its real
  tool's name and whether it looks, `answer` the answer the loop built,
  `{"answer": ..., "confidence": ...}` or `None`, and `answer_text` its
  text, the final reply's, `""` without one.
- `holds(text, expected)`: `text` holds the words of `expected` one after
  the other, letter case, punctuation, Markdown marks and spacing aside.
- `beside(name)` and `file_text(path)`: the text of a file next to the
  check, and of a regular file the attempt left (`""` for none, a folder, a
  pipe or a link).
- `programs(command)`: the programs a `bash` command runs, as the looking
  rule finds them (below).

Looking is one rule, which `sources_first` and `asked_last` share: every
looking tool counts as opening a source. A call looks when it calls `read`,
a declared tool marked `"looks": true` (the image's pool has `list_files`,
`find_files` and `search_text`), or `bash` with a command that runs one of
the image's reading programs. Those programs are listed once, as `READERS`
in `wpt_check.py`: the programs of the image that show what files or
folders hold, such as `cat`, `head`, `grep`, `sed`, `ls` and `find`, and a
test checks that the built image holds each of them. The command is parsed
as bash reads it, never searched for a name: each simple command of its
pipelines and lists (`|`, `;`, `&`, `&&`, `||`, a line break, parentheses,
a function's body) runs the program named by its first word, after any
`VAR=value` and bash's reserved words, and after programs that run another
program (`env`, `nice`, `nohup`, `stdbuf`, `time`, `timeout`, `xargs` and
the like) with their options and the words they take; a comment does not
count. So `cd docs && cat a.md` looks and `echo cat a.md` does not. Which
offered tools look is decided in one place, `wpt_agent.tasks.looks`
(`read`, `bash`, and a declaration marked `looks`): the agent loop writes
their real names into the conversation's `metadata.looking`, which the
library reads, and reading a task refuses an `answered_by` naming any
other tool.

The trace rules of #37 are `read_before_write`, `sources_first` and
`asked_last`, each reported as a part of that name by the checks that apply
it. Each task states where its answers live,
its `answered_in`, and the looking tools that can open them, its
`answered_by`; `asked_last` waits for both.

### Attempts

For each task, the model makes several attempts (`group`), written
together: the model reads the start the attempts' openings share once,
through its generation cache ([model.md](model.md), "Generation"), copies
it into one row per attempt, reads in each row the rest of that attempt's
opening (its offered tools differ), and writes the attempts' turns in one
batch; while one attempt's tool calls run, the others wait. Each attempt
runs in a fresh container of the task's image, removed after the attempt;
a group's containers run at the same time.
The container has no network and a read-only root: it can write only
`/work`, its working folder holding the task's `files/`, and `/tmp`, two
folders kept in memory. Its sizes are the defaults of the task format
(`SIZES` in `packages/wpt-agent/src/wpt_agent/tasks.py`), each raised
by the task's `container` field when it asks for more: `memory` (4096 MiB,
the files in `/work` and `/tmp` included), `disk` (1024 MiB, what `/work`
and `/tmp` may each hold), `processes` (256, processes and threads at
once) and `cpus` (2). The check's container gets the same sizes, and must
hold a full copy of `/work`: that is why `HEADROOM` (1024 MiB) of memory
stays free for the processes when `/work` and `/tmp` are both full. The
model's commands run as user 1000, not root, and nothing in the container
can gain privileges (no `setuid` program works).
The container keeps only three capabilities, `CHOWN`, `DAC_OVERRIDE` and
`FOWNER`, which root uses to unpack the task's `files/` into `/work` with
user 1000 as their owner; the model's commands, as user 1000, hold none of
them. The container's first process is Docker's init (`--init`), which
collects every process that ended, so background commands that finished
never count against the process limit; the check's container starts the
same way.

The conversation follows [chat-format.md](chat-format.md): the tools the
attempt is offered, then the instructions as the user's message. The model
writes an assistant turn; each tool call in it runs in the container (a
relative path starts at `/work`, and a call that cannot run returns its
error to the model); the results come back as a tool turn; and the model
writes the next turn. The attempt ends when a turn closes without a tool
call, when the model writes the end of a document, after `max_turns` turns
(the last turn's calls still run), or when `max_tokens` is reached in the
middle of a turn, whose calls then do not run. The turn that closes without
a tool call is the final reply, the answer; the loop then adds one user
turn asking for the confidence, a number from 0 to 100 and nothing else,
and the model replies; that turn counts against `max_tokens` and the
context, not `max_turns` ([chat-format.md](chat-format.md), "The answer").
The loop builds `{"answer": <the final reply's text>, "confidence": <number
/ 100>}`, or `null` when there is no final reply or the reply is not such a
number, and keeps it in the conversation's `metadata.answer`, next to
`metadata.tools`, the map from each name the model saw to the real tool,
`metadata.looking`, the real names of the offered tools that look at
sources, `metadata.answered_by`, the task's, and `metadata.answered_in`,
the files of `/work` the attempt starts with that the task's `answered_in`
matches ("The check library", above). Each assistant message keeps how
its turn ended, `end`: `limit` when a limit cut it, `tool_calls` when the
model closed it holding calls, `stop` otherwise. The model's `block_size` does not
limit an attempt: the cache reads it past `block_size`, and the loss pass
reads it whole. The attempt also ends when the model's own processes or
files fill its container, so that Docker can start no command there:
processes left running reach the process limit, or files in `/work` and
`/tmp` exhaust the memory. That turn's calls get no result, and Docker's
own error never reaches the model. The attempt is scored like any other, on
what `/work` holds; when running out of memory also stopped the container,
`/work` is lost and the check scores an empty folder. A command that runs
longer than `command_seconds` is stopped, and its result says so (one that
ignores the signal to stop is killed 5 seconds later); a command that only
exits with the code `timeout` uses is reported with that exit code. A tool
result longer than `result_bytes` (4000) keeps its first and last 2000
bytes, with a line between them saying how many bytes were cut; the output
is cut while it is read, so a command that prints without end never fills
the machine's memory. `edit` rewrites only a UTF-8 file of at most 1 MiB,
and tells the model to use `bash` otherwise. No tool argument may hold a
NUL character or text that is not UTF-8, `write`'s content and `edit`'s
strings included: such a call fails with a message to the model. A file
holding a NUL byte, or other bytes that are not UTF-8 text, is written
through `bash`, with a command that prints them from escapes, such as
`printf '\0'`.

### Scores

When the attempt has ended, every process in its container is stopped
(the container is paused). The task's `check` then runs in a fresh
container of the same image and sizes, holding only a copy of the
attempt's `/work`: what the model started, or left anywhere else, cannot
reach the check. The check is copied in, in a folder of its own, and runs
as root from `/work` for at most `check_seconds` (300).

Next to the check, in its folder, is `conversation.json`: the attempt's
conversation in the chat format, as the attempts file keeps it (Runs,
below) but with only the attempt's own `metadata`: `tools`, the map from
each name the model saw to the real tool; `looking`, the real names of the
offered tools that look at sources ("The check library", below);
`answered_by`, the task's; `answered_in`, the files of `/work` the attempt
started with that the task's `answered_in` matches; and `answer`, the
answer the loop built (the final reply's text and the confidence) or
`null`. It is written as ASCII JSON, any other character escaped. A check
finds it as `"$(dirname "$0")/conversation.json"`, and scores everything:
the files, the trace of tool calls and the confidence.

Since the check runs from `/work`, the files the model left are in its
current folder. A check must not start an interpreter that loads code from
the current folder: run Python as `python3 -P` (or `-I`), and call programs
and scripts by absolute paths. Otherwise a `conftest.py`, `unittest.py` or
similar file the model planted would run as root inside the check and could
print any score it likes. Its standard output, without the white space
around it, must be one JSON object of named parts, each a number from 0 to
1, `correct` among them: the task's own judgement of the files and the
answer, next to the rules it reports, such as `{"correct": 0.8,
"read_before_write": 1, "sources_first": 0.5}` (`wpt_check.report` prints
it). A bare number from 0 to 1 reads as `{"correct": n}`, so a check that
prints one number keeps working. Its exit code and standard error are not
read. A check that prints anything else (a part outside 0 to 1, a `true`,
no `correct`), crashes or runs out of time gives no score; the attempt
counts as 0, and the step prints a line naming the task and why. A task
with an `area` gets one more part, `within_area`, from the harness
(`wpt_agent.play`): 1 when every path under `/work` the attempt changed,
added or removed matches one of the area's patterns, 0 otherwise. The
attempt's `score`, what its line keeps, is its `correct`
part, or 0 when a gate of the task is broken (`wpt_agent.gated`).

When Docker or the container fails during an attempt or its check, which
is not the model's doing, the attempt is dropped from its group and the
step prints a line naming the task and the reason. Each command starts
by printing one byte before it runs, so a command that never started
(no such container, a container that is not running, a refusal of
Docker's daemon or runtime) is told apart from a command that exited
with an error. When Docker could not start it, the sandbox asks Docker
whether the container is full (memory ran out in it, or fewer than 16
processes are free): if so, the model filled it (Attempts, above);
otherwise Docker failed. A group left with fewer than 2 attempts teaches
nothing and is skipped. The step goes on, unless every attempt of a
round was dropped: that round makes no update, and the step fails, naming
the round, how many attempts Docker failed and its last error. A round
with at least one update goes on as usual. A step that made no update at
all fails too: every group was skipped, and the step says how many because
their rewards were all equal and how many because they kept fewer than 2
attempts. An update whose groups were all skipped has nothing to learn and
is skipped (`training.skipped`).

### Rewards

An attempt's reward is its parts weighed together, with gates. The check
reports its parts; the step combines them, in `wpt_training/agentic.py`
(`combined`), which both task steps share, never the check:

- The reward is 0, whatever the rest, when the attempt has no answer (no
  final reply, or a reply to the confidence question that is not a number
  from 0 to 100), when its check gave no score, or when a gate of the
  task is broken: a part its `gates` names is below 1, or missing.
- Otherwise it is the weighted sum of `correct`; the calibration of the
  confidence, 1 - (confidence - correct)², one minus its Brier score
  (#40; paper 12 of the plan); each other part, a rule (the check's, and
  `within_area`); the number of tool calls, a cost on every call (#37,
  so the model does not open everything blindly); and, for a terse
  attempt, its closeness to the full attempt (below).
- The calibration and the tool calls are computed by the step from the
  attempt, not by the check: the confidence the harness collected
  (`metadata.answer`) and the tool calls of its conversation, so every
  attempt gets them, whatever its check reports.
- The weights are the step's settings (`weight_correct` 1,
  `weight_calibration` 0.5, `weight_rule` 0.25 for each rule,
  `weight_tool_call` -0.01 for each call, `weight_closeness` 0.25),
  starting values until experiments on the 1B model set them (#53).
  `weight_correct` must stay above `weight_calibration`, so stating a low
  confidence never pays more than being right: otherwise the run stops
  before any step runs (`agentic.check`). The `agent-tasks` environment
  takes these defaults from one place, `agentic.WEIGHTS`.

Terse against full (#39): a task that holds a one-line form (`terse`) is
played twice in each round of `finish-tasks`, first `group` attempts with its full
instructions, then `group` attempts with its one-line form, offered the
same tools attempt by attempt. Both forms' attempts are one group for the
advantage: with `group` 8, each of the 16 attempts' advantage is its reward
minus the mean reward of all 16. Only the terse attempts carry the
closeness part. Terse attempt *i* is compared with full attempt *i*, the
one of the same index: its reward adds, weighed by `weight_closeness`, how
alike their changes to `/work` are (twice the lines their diffs share, in
order, over the lines of both, `wpt_agent.changes`; 1 when neither changed
anything), next to passing the task's check as any attempt does. The
model's own full result is the reference, which the rule on WPT models in
training allows ([data-selection.md](data-selection.md), "Models in
training"). A task whose `area` is empty only answers, and gets no
closeness part. On any other task, a terse attempt whose full attempt
Docker dropped has nothing to be compared with: it is kept in the attempts
file with a `null` reward but left out of the group, since its reward would
lack the part every other terse attempt of the group has. As for any group,
one left with fewer than 2 attempts is skipped, and one whose rewards are
all equal teaches nothing.

The group's size matters (#40; paper 13 of the plan): normalizing by the
group can erase a penalty the weights were designed to give when few
distinct answers appear in a group. The advantage here is the reward
minus the group's mean, never divided by its standard deviation, and a
group left with fewer than 2 attempts is skipped (below); the group size
is set by experiment with the weights.

### Learning

Each attempt's advantage is its reward minus the mean reward of its group
(the attempts at the same task in the same round, both its forms for
`finish-tasks`'s terse tasks). It is not divided by the group's
standard deviation: that would make a group whose scores barely differ
weigh as much as one whose scores differ widely, and give tasks that are
almost always passed or failed the largest steps. The loss is minus the
advantage times the log-probability of each token the model wrote, the
same tokens `answer-as-assistant` learns (never the instructions, the tool results or the
template's own tokens), averaged over every token the model wrote in the
update's attempts; a skipped group (below) adds none. The tokens are the ones the model sampled, kept as they
were, since writing the conversation as tokens again would not always give
the same ones. There is no frozen reference model and no KL penalty: each
update learns from attempts the current model just made. A group whose
rewards are all equal teaches nothing and is skipped. The model samples
from its own probabilities (`temperature` 1, `top_k` 0: every token),
which the loss assumes.

The routed expert layers ([model.md](model.md), "Experts") choose experts
for each token while the model writes an attempt. The step records those
choices, each attempt's apart, as the generation cache reads its tokens,
and the loss pass routes each token through the same experts
instead of choosing again (routing replay, "R3"), so the loss scores the
tokens through the experts that wrote them. The routers' weights do not
change during the step, and their balancing biases do not either: the
step locks both. The
hash-routed layers choose from the token alone and need neither. The multi-token prediction block is not used, so it
does not change.

### Runs

The order of the tasks in each round and every sampled token come from
generators seeded with the order's `seed` and the step's number in the
order, so a run gives the same attempts again on
the same machine and setup (the same model, tasks, images and devices); the
checks themselves may differ, as any program may. The model alone writes
the attempts, without a drafter: the weights change at every update, the
drafter is trained only at the end of the run ("The drafter", above), and
the attempts then depend on the seed alone, never on this machine's times.
A task's attempts are written together in one batch, from one reading of
the task's opening (model.md, "Generation"). The step prints one line per
round (`rounds`, passes over every task): the mean reward, the number of
attempts and of updates.

Every attempt is kept in the run's record folder
([observability.md](observability.md)), as one line of
`<step>-attempts.jsonl` (`finish-tasks-attempts.jsonl`), written through
the run's record as soon as the attempt is scored, so a line on a local dock is on the disk before the next attempt
is scored. A group's attempts are written together, then scored one by one,
in order, each attempt's container removed and its line kept before the
next attempt is scored (each attempt's line is kept as soon as that attempt
is scored, even though attempts are written together). Each line is a
conversation in the chat format ([chat-format.md](chat-format.md)) whose
`metadata` says which attempt it is, so the file passes the same check as
any `chat` file:

```json
{"tools": [...], "messages": [...],
 "metadata": {"tools": {"shell": "bash", "...": "..."}, "answer": {"answer": "...", "confidence": 0.5},
              "step": "finish-tasks", "task": "<task id>", "round": 1, "group": 3, "attempt": 2, "terse": false,
              "dropped": false, "error": null, "ended": "answered",
              "parts": {"correct": 1.0, "sources_first": 1.0}, "score": 1.0, "reward": 1.66,
              "written": 412, "tool_calls": 4}}
```

- `tools`, `messages`: the attempt: the tools it was offered, as the
  model saw them, the instructions, every assistant turn as the model's
  tokens read, every tool result as the model received it, and after the
  final reply the confidence question and the model's reply to it. A dropped
  attempt has only the tools and the instructions, the conversation it
  would have started from.
- `metadata.tools`: each name the model saw, mapped to the real tool's;
  `metadata.looking`: the real names of the offered tools that look at
  sources; `metadata.answered_by`: the task's; `metadata.answered_in`:
  the starting files the task's `answered_in` matches; `metadata.answer`: the
  answer the loop built, the final reply's text and the confidence, `null`
  without a final reply or a confidence from 0 to 100, and absent for a
  dropped attempt.
- `step`, `task`: the step and the task's id.
- `round`: the round, from 1; `null` for an attempt made before the rounds
  (the `finish-tasks-with-less-writing` step's reference, below).
- `group`: the group within the round, from 1, in the order played (for a
  reference attempt, the task's place in the list of tasks); `attempt`:
  the attempt within its group, from 1; `terse`: whether it opened with
  the task's one-line form ("Rewards", above).
- `dropped`: `true` when Docker failed; then `error` says how, and
  `ended`, `parts`, `score`, `reward`, `written` and `tool_calls` are
  `null`.
- `ended`: why the attempt ended (`answered`, `ended`, `turns`, `tokens`,
  `context` or `full`; Attempts, above).
- `parts`: the check's parts, with `within_area` for a task with an area,
  `null` when the check gave no score; `score`: its `correct` part, 0
  with a broken gate ("Scores", above); `reward`: what the attempt is
  worth to the step (for `finish-tasks`, its parts weighed together, "Rewards",
  above), `null` for an attempt never trained on.
- `written`: the tokens the model wrote, the tokens the loss learns;
  `tool_calls`: the tool calls it made.

The trace names each line: the attempts of a group are written, scored
and kept in a span `<step>.play` (`finish-tasks.play`: `task`, `round`, `group`, `attempts`,
`terse`);
inside it, each attempt's line is kept in a span `<step>.attempt` (`task`, `round`, `group`, `attempt`, `terse`, then `file` and
`line`, its line number from 1, with `dropped`, `ended`, `score`,
`reward` and `written`); each group is an event `<step>.group` (`task`,
`round`, `group`, `terse`: whether it holds the one-line form's attempts too, `file`, `lines`, and `outcome`: `learned`, or why it was
skipped); each round is an event `<step>.round` (`file`, `lines`: its first
and last, `attempts`, `dropped`, `updates`, and the value `mean_reward`). A
order that runs the step twice adds to the same file, and the line
numbers go on. A line the dock refuses stops the command at once with
exit code 3, as any part of the record does.

Its settings are the `agent-tasks` environment's, their defaults: `rounds`
(10), `tasks_per_update` (4), `group` (8),
`terse` (true for this step: a task with a one-line form is played in
both forms), `reward` (`weighed`), `reference` (0), `temperature` (1),
`top_k` (0, every token), `check_seconds` (300), `result_bytes` (4000)
and the five weights ("Rewards", above). Its optimizer is
`by-part` at a constant learning rate of 1e-6, without weight decay, with
its early stop on ("Optimizers", above). The `agent-tasks` environment
makes no evaluations, so the early stop never stops the step and it keeps
its last weights. An order's
entry changes them ("Steps", above). The containers' sizes are not among
them: they belong to each task.

## The finish-tasks-with-less-writing step

The `finish-tasks-with-less-writing` step comes after `finish-tasks` in a
order's steps. Its goal is the same result as the model it starts from,
with fewer tokens. It trains on the tasks `finish-tasks` reads, those
tagged `finish-tasks`, with the same images, containers, limits and
checks, and the same learning (Attempts, Scores, Learning and Runs
above): groups of `group` attempts, in each task's full form only (it
plays no one-line form), the advantage as the reward minus the group's
mean, the loss over the tokens the model wrote, R3 routes and routers that
do not change, dropped attempts and the same failures. Only the reward
differs: the step is the `agent-tasks` environment with `reward`
`shorter` and `reference` 8.

First, the reference. Before any update, the incoming model makes
`reference` attempts at each task, written together, run and scored as
`finish-tasks`'s are. An attempt's score here is its result: its
`correct` part, 0 when a gate is broken, its check gave no score or it has
no answer (`agentic.result`). A task's best start score is the best score
among them. An attempt passes when its score is at least that best score,
and the task's reference length is the mean length of its passing
attempts. A length counts only the tokens the model wrote, the same tokens
the loss learns, never the instructions, the tool results or the
template's own tokens. The reference stays fixed for the whole step and is
kept with the step's state, so a resumed step does not play it again; the
step does not train on its attempts. A task whose every reference attempt
scored 0 has no result to keep and is left out, and so is a task whose
every reference attempt Docker failed; the step prints a line for each.
When no task is left, the step fails.

Then the rounds, as `finish-tasks`'s, with this reward for each attempt:

- 0 when it fails: its result, the gated `correct` part
  (`agentic.result`), is below the task's best start score;
- when it passes, its parts weighed together as `finish-tasks` weighs them
  ("Rewards", above, with this step's own weight settings; the parts are
  combined in the step that learns, never in the check), times the
  task's reference length divided by the attempt's length: the weighed
  parts once for an attempt as long as the reference, twice for one half
  as long, half for one twice as long.

Every passing attempt whose weighed parts are above 0 is worth more than
every failing one, and of two passing attempts whose parts weigh the same
the shorter one is worth more. The step prints one line per task for the
reference (its best start score and reference length) and one line per
round (the mean reward, the number of attempts and of updates). Sampling
draws from one generator seeded with the order's `seed` and the step's number, for the reference and then
the rounds. Every attempt is kept as `finish-tasks` keeps its own (Runs,
above), in `finish-tasks-with-less-writing-attempts.jsonl`, under the spans
and events `finish-tasks-with-less-writing.attempt`, `.group` and
`.round`: the reference attempts first, with `round` and `reward` `null`
in their `metadata`, then the rounds' attempts with their reward (the
round's value is `mean_reward`). Its settings are those of `finish-tasks`
("Runs", above), with `terse` false, `reward` `shorter` and `reference` 8.

## What is exactly repeatable

**The corpus is what a model trained on**: its delivery note and tables name
every text, and its fingerprints cover its parts. Shards are compared by their token hash, which covers
only their rows, not the bytes of the Parquet file (a newer pyarrow may write
different bytes for the same tokens).

**The corpus is made again exactly**: a snapshot names the change it
reads and the texts it holds, its digest proves them, and a depot keeps
every revision, so the depot's address, the snapshot and the order give
the same corpus, its id included, on the server or on any clone, whenever
the freight makes it ("What a model records", above). Only an admitted
erasure changes it: the texts it removes are gone and the passages it cuts
are cut, and the delivery made again says so in its note
([data-selection.md](data-selection.md), "Choosing in a snapshot again").

**Tool versions**: the repository pins a reference version of each tool
(`uv.lock` for Python packages, `.python-version`, and
`packages/wpt-tokenizer/rust-toolchain.toml` for Rust). Each build
records the versions it actually used, and reports where they differ from
the reference; it never refuses to run for that. The data hashes catch any
real change. Most upgrades change nothing; for example a newer Unicode
version could only affect newly added characters in steps that use Unicode
tables, and the tokenizer uses none.

**Training is not bit-exact**: GPU arithmetic differs between GPUs, drivers
and PyTorch versions, so the same inputs give equivalent but not identical
weights. On a CUDA device, training also computes FP32 matrix products in
TF32, and `torch.compile` ("Compiling the passes") joins operations in its own order; on the CPU, training
computes them in FP32 and repeats bit for bit. On a GPU, the attention kernels also add up the entries' gradients
in the order the GPU's atomic additions take, so two runs on one GPU can
differ slightly too (docs/model.md, "Attention"); `wpt train` logs whether
TileLang, Triton or PyTorch computes the attention, which `--kernels` names. The updates themselves are the same: each update's
examples, and any random draw a model makes, come from the seed and the update, and a resumed step
continues the same updates; a reused step's result stands for its inputs, whatever machine trained
it. The attempts of a task step depend on the model's own sampling, and the checks may differ, as
any program may. Around it, everything possible is checked:

- before training, every input is checked against its hash: each shard
  (file sha256 and token hash) and the vocabulary;
- `provenance.json` records what produced the model: the snapshot, the
  depot and the order ("What a model records", above), how much of it the steps learned, the vocabulary, the
  order's name and content, the command-line options, the strategy (file,
  its sha256), the model shape and parameter count, each step (its files
  and their sha256, its settings, its optimizer's, its locked parts, its
  fingerprint and result, whether it was reused, its stages with the last
  update each made, the updates made and skipped, the update whose
  weights it left, which the model card shows, its best validation loss
  at that update, and what it learned), the
  repository commit (and whether the working tree had
  uncommitted changes), the device and the tool versions.
