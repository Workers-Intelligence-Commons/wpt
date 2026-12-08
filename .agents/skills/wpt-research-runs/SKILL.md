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

The family carries its seed, and every run keeps it. Two runs of the same
code with the same seed give the same model, and two runs of one size
with the same seed read the same windows of text and start equal in every
part they share, so a gap between a trial and its reference never comes
from the text it read or from how a shared part started. The gap is still
as noisy as one between two seeds, because a change parts the training
from its first step and that difference grows as two seeds' does
(`docs/knowledge/run-to-run-spread.md`). To test a comparison, check in
both models' provenance that the seed is the same.

A gap is read against the spread between seeds at its size. A gap smaller
than about three times that spread is checked at more seeds, each against
the reference trained at that seed, before anything is concluded from it.

## The size says what a run can show

- Sizes 32 and 48 show in minutes whether a change runs and is not
  clearly worse. Their vocabulary table holds more than half of their
  parameters, so a change to the rest of the network weighs little there:
  no change is judged at these sizes alone.
- Sizes 64, 96 and 128 are large enough for a change to the rest of the
  network to show. A run is measured at one of them, and its record says
  which, with the conditions that size stands for, said as skill
  `wpt-research-method` asks.

As an order of magnitude, on one recent consumer GPU, size 64 trains in
about ten minutes and size 128 in about an hour.

## Where a run goes

Each run gets the folder `runs/cobayes/cobaye-NNNN-<what changed>/`,
numbered after the highest number already there, so that a reader knows
what it tested without opening it.

## Everything it taught is written down

After every run, write down what it taught (skill `wpt-knowledge`), even
when nobody asked and even when the change failed, since a track that
failed saves the next run from trying it again.
