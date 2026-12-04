---
name: wpt-final-training
description: Use before starting a training run meant to produce a model to publish or to use, while it runs, and after it ends.
---

# Final training runs

A final run produces a model meant to be published or used. A run made to
learn something, such as a trial, a measure or an experiment, is a
research run (skill `wpt-research-runs`). Start, follow, stop and resume
either as skill `wpt-long-jobs` says.

## Before the run

- The order is a size of a family whose models are published, with the
  family's own seed.
- The order's vocabulary and corpus are on the dock (`wpt build-resources`).
- The repository holds no uncommitted change, because the model's
  provenance names the commit it was trained from, and a change outside
  that commit could not be found again.
- The model folder is new, or holds the checkpoint to resume.

## Everything it taught is written down

After the run, write down what it taught (skill `wpt-knowledge`), even
when nobody asked: what it cost, what surprised, what failed and why. A
run whose lessons are not written is paid for again by the next one.
