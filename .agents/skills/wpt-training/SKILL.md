---
name: wpt-training
description: Use before writing or changing training code (a step, a method, an environment, an optimizer, a strategy, the runner), and before adding a new behavior to teach the model or a new way to train it.
---

# Writing training code

## Deterministic first

Every step is as deterministic as it can be. Randomness is never used for
its own sake, only as a last resort. When it is needed, every draw is
seeded by the order's seeds and the update alone, and a role never seeds
randomness itself.

## The best model for every FLOP

Training a model is expensive. Every choice in training code aims at the
best result for each FLOP spent.

## A step is a behavior

A step names what we want the model to do, a concrete effect on how it
behaves: read text, answer as an assistant, finish tasks. It does not name
a technique. When no name says what behavior a step brings, it probably
should not be a step.

## Methods and environments are reusable

A step is put together from separate roles, each its own file:

- a method: how a loss is made from a batch of examples;
- an environment: where the examples come from;
- an optimizer: how the weights move, with its schedule.

They stay separate so that each can be reused across steps and models,
and so that the compute each one costs can be tuned on its own. What
changes from one model to another is their settings, given by the order,
not their code. A setting belongs to the method or to the environment,
never both.

## The runner owns the rest

Updates, passes, gradients, locked parts, windows trained in parts,
evaluation, checkpoints, resuming and stopping belong to the runner. A
role never does them itself.

A part that finds it cannot do its job raises `StepFailed`.

## The hardware never changes what is learned

A strategy knows only the hardware: how many processes, which device, how
a number is averaged. The options of `wpt train` only say how the hardware
runs the order. Neither may change what the model learns. The one
exception is `--seed`, which replaces the order's seed: the run's order,
as its provenance records it, is then the order with that seed.

The same order trains the same way on any number of processes, and a
resumed step goes on exactly where it stopped. Anything a resumed step
needs goes in its state.
