---
name: wpt-research-runs
description: Use before training a model that will not be published, such as a trial, a measure, an experiment or the check of a change, whether one run or a loop of them; when choosing the size and the seed of such a run, where it goes and what to compare it with; and after it, to write down what it taught.
---

# Research runs

A research run trains a model to learn something, never to publish it:
whether a change helps, how a measure behaves, how a setting moves with
the size. Its model is thrown away, and what it taught is kept. Start,
follow, stop and resume it as skill `wpt-long-jobs` says.

## Its models come from the cobaye family

A research model is a size of the family `cobaye`
(`data/orders/cobaye.json`), whose models are never published. A run that
tests a change is that size with the change, so that its model differs
from the family's reference by the change alone. A research run trains no
drafter (`--no-drafter`) unless it studies the drafter, since a drafter
only serves a model in use.

## Compared at the same seed, read against the spread

The family carries its seed, and every run keeps it. Two runs of one
size with the same seed read the same windows of text and start equal in
every part they share, though they do not always end equal bit for bit,
so a gap between a trial and its reference never comes from the text it
read or from how a shared part started. The gap is still as noisy as one
between two seeds, because a change parts the training from its first
step and that difference grows as two seeds' does
(`docs/knowledge/run-to-run-spread.md`). To test a comparison, check in
both models' provenance that the seed is the same.

A gap is read against the spread between seeds at its size. A gap smaller
than about three times that spread is checked at more seeds, each against
the reference trained at that seed, before anything is concluded from it.

Every run, the reference first, is made from committed code: a trial's
commit holds its order's row, and the run is made at that commit. After
a change to how weights are drawn or to the training code, train the
reference again.

## The size says what a run can show

- Sizes 32 and 48 show in minutes whether a change runs and is not
  clearly worse. Their vocabulary table holds more than half of their
  parameters, so a change to the rest of the network weighs little there:
  no change is judged at these sizes alone.
- Sizes 64, 96 and 128 are large enough for a change to the rest of the
  network to show. A run's record says its size, with the conditions that
  size stands for, said as skill `wpt-research-method` asks. What a
  pretraining trial needs to be decided is in skill
  `hill-climb-pretraining`.

The tokens read per parameter matter as much as the size: a change that
adds capacity may only show once the model reads about as many as the
models aimed at.

As an order of magnitude, on one recent consumer GPU, size 64 trains in
about ten minutes and size 128 in about an hour.

## New code meets the GPU before a long run

Tests without a GPU do not run its kernels, its recorded graphs, its
number formats or its memory. So before a long run, give each new path
through the code (training, evaluation, sampling) a run of a few updates
on the GPU at the head of the queue, and read the time of an update: a
part without its fast kernel can be many times slower, which changes
what the plan costs. Before a run heavier than any that ran, such as
longer windows or more passes, read its memory on a short slice, since a
full GPU may fail late or spill into the machine's memory and run far
slower with no error. A new synthetic task first runs a version known to
be learnable. When nobody is there, a queue whose next runs need new
kernels tests them first and falls back to the last code that passed.

## Where a run goes

Each run gets the folder `runs/cobayes/cobaye-NNNN-<what changed>/`,
numbered after the highest number already there, so that a reader knows
what it tested without opening it.

## Everything it taught is written down

After every run, write down what it taught (skill `wpt-knowledge`), even
when nobody asked and even when the change failed, since a track that
failed saves the next run from trying it again.
