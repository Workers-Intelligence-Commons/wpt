---
name: hill-climb-pretraining
description: Use when improving WPT's pretraining through trials of the model's architecture or of its training, whether left running in the background or one trial at a time; when deciding what a trial may change, which measure decides what, or whether a pretraining is better than its reference; and when setting up the reference or the record of tracks such work relies on.
---

# Hill-climbing pretraining

This skill applies the research method (skill `wpt-research-method`) to
pretraining. The method gives the goal, how the work runs and how a
measure is chosen and read, so load it first. What follows holds only
what belongs to pretraining: what a better pretraining is, which measure
decides what, and what a trial may change.

## What a better pretraining is

A pretraining is better when its model predicts text it never read better
for what it costs to use and to train. The judge is the `pretraining`
battery of `wpt eval`, read against a reference (`docs/evaluation.md`).

The cost of use weighs far more than the cost of training, because a
model is trained once and used for as long as it lives, and the small
models must run on a person's own hardware. The cost-adjusted score
carries that weighing: it adds to a model's bits per byte what its usage
footprint and its training compute cost, the footprint most
(`docs/evaluation.md`, "The cost-adjusted score").

The whole battery judges, and its scores are never fused into one note,
because a loss on one test would then hide behind gains on the others. A
trial is better than its reference when a score gains beyond its noise
and none loses beyond its own. The field calls the cost-adjusted score
the **primary metric** and the other scores **guardrail metrics**, and a
result with a gain and no loss anywhere a **Pareto improvement**. A trial
that gains on some scores and loses on others is written on the map as
the trade-off it is, and it does not become the reference.

`wpt eval` gives this verdict when it is given the reference, at the end
of its report and in the report's JSON (`docs/evaluation.md`, "The
verdict"), so no figure is copied by hand. A trial cannot win by
growing, since the cost-adjusted score counts its footprint, and a trial
that shrinks the model and loses on a test is a trade-off.

Among gains, a lower ceiling is sought first. The ceiling of a model is
the loss it reaches with endless data, and a gain on it stays however
much the model reads. A gain of speed, the same loss from fewer tokens,
counts too, and most where a model reads few tokens per parameter. The
record of a gain says which of the two it is. Two lengths of training
tell them apart, since a gain on the ceiling holds as the tokens grow
while a gain of speed fades.

The small models are released and used as well as measured on. So a gain
that holds only in the regime of a small model is kept for the models of
that regime, and written on the map with the regime where it holds.

To test a verdict, look in it for three things: the scores the trial
gains on, the scores it loses on, and whether it rests on one seed. A
verdict that rests on one seed only sorts the trial, and the trial is
not judged yet.

## Each measure has its own decision

The measures differ in their noise and in what they reward, so each
takes one decision only.

- The validation loss during training stops early a trial clearly worse
  than its reference at the same number of tokens. It never keeps a
  trial: stopping on bad news costs only a missed trial, while stopping
  on good news would keep the luckiest runs.
- Bits per byte on the held-out part and on the hand-written fixed
  texts, which take minutes, sort the trials: they say whether a trial
  is worth the battery. The held-out texts come from the training
  sources and reward fitting those sources, so they never decide alone.
- The battery decides whether a trial is kept, as the section above
  says, because its fixed texts are what a model meets outside its
  corpus.
- The probes explain where a gain comes from and never decide.

A trial is kept on seeds that no earlier choice used, three at least,
and its gain is read with a threshold made for repeated looks (skill
`wpt-research-method`).

## What a trial may change

A trial changes the model's architecture or its training, for example
its layers, its attention, its objective or its optimizer. The corpus,
the evaluation code, its tests and `data/eval-texts/` stay as they are,
and a trial reads the same tokens as the reference it is compared with,
because changing any of them improves the measure without improving the
model.

A trial that crashes because of its own change is repaired and run
again. A fault found outside the trial, in the evaluation, the training
framework or the data, is a fault of the instrument, which the method
says to stop on and report.

## Trials are research runs

Trials are research runs (skill `wpt-research-runs`). Each one is a
model of the `cobaye` family that differs from the family's reference by
its change alone.

## The reference repeats, and it moves

The reference trained again at its seed gives the same weights, bit for
bit (skill `wpt-research-runs`). This is the method's negative control
in its strictest form. Check it at the start of every session, and
after any change outside the trials, for example a new version of a
library or a driver. The dock keeps each step's result under the order,
the seed and the commit, and gives it back instead of training (its log
says "reused"), so the repeat runs at a commit with the same files and
another hash, and its log shows it trained. When the reference no longer
repeats, something outside the trials changed every comparison, so stop
and report it as a fault of the instrument.

The spread between seeds is measured on the reference
(`docs/knowledge/run-to-run-spread.md`), and measured again when the
reference changes in a way that could change it.

A kept trial becomes the new reference. From time to time, the kept
changes are tested together again, because two gains do not always add
up.

## The record of tracks

The record of the work the method asks for is the record of tracks. A
track is a hypothesis, and the record lists every track, the trials that
answered it, what each predicted before it ran and what came of it.

After each trial, what it taught goes to the knowledge base (skill
`wpt-knowledge`), failures included. Each kept trial also gets a short
report to the person who started the work: what changed, the gain with
its error on each test of the battery, the regime where it holds and
what it costs to use and to train.
