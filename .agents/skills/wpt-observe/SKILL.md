---
name: wpt-observe
description: Use before adding or changing a way to look inside a WPT model (a tap in a layer, an observation set, a probe, a measure read during a run), when a result's cause cannot be read from what is observed, and before reading an observation to explain a result.
---

# Observing the model

The observation package (packages/wpt-observe) is how the work sees
inside a model: what each layer, pass and part does to the state,
where information is held and where it is lost. Its worth grows with
every tool added, since each one serves every later run: training
(wpt train --observe-every), evaluation and the research scripts.

This repository is where models are studied and built, not what people
run them with, so a cost paid in evaluation or analysis is accepted, and
observation is wanted all the more during training.

## A missing tool is added to the package

When a question about the model cannot be answered from what is
observed, the answer is a new tool in this package, not a measure
written into one script, so that the next run meeting the same
question already has it. Only what one task alone can define stays
with that task, for example a probe of the flow task's chain, which
needs the task's chain; it still reads the model through the same
taps.

## How a tool is built

Read the docstrings of wpt_model/taps.py and wpt_observe first; they
hold the contract. In short:
- A layer offers named values through taps, and its contract names
  them. A tap never changes what the model computes and costs nothing
  when nobody listens. Test: the scores with every tap open equal
  those with none, bit for bit.
- A set reduces what the taps heard into a small summary: a pure
  function, no I/O, nothing of where it runs.
- A part run several times, such as a loop's passes, offers one value
  per run, in order, so that a set can tell the runs apart: a summary
  that merges them hides what each run does.

## A tool is checked before it is trusted

Check every new tool on a case where its answer is known before
reading it on a real question, because a faulty tool misleads every
reading after it. For example: a probe finds a signal planted in a
state and not an absent one; the lens of the last layer equals the
model's own loss; the first layer's input has a likeness of 1 with
its embedding. A reading from an unchecked tool is a hypothesis.

## Reading what a tool says

Read a measure where the model is trained to do something: over
tokens it was never trained to predict, a measure reads noise, as a
logit lens over a synthetic task's random tokens does. Say what each
figure is per: which layer, which pass, which kind of token. Measure
and log the cost of a look; a tool too costly for every update runs
less often rather than not at all.

To test the package against the work, take a question the record of
the work left without a why, and name the tool that answers it. If
there is none, that tool is the next one to build.

To tell what a part acts on, split its gain over the reference by class
of token, such as those that need a stored fact and those the context
gives, with the spread between the reference's seeds.
