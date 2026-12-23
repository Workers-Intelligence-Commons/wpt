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

A trial is kept on three seeds at least.

## What a trial may change

A trial changes the model's architecture or its training, for example
its layers, its attention, its objective or its optimizer. In
pretraining, the instrument the method keeps fixed is the corpus, the
evaluation code, its tests and `data/eval-texts/`, and a trial reads
the same tokens as the reference it is compared with. A change to the
instrument is the decision of the person who started the work.

A trial that crashes because of its own change is repaired and run
again.

Every list of next trials shown to the person who started the work
holds at least one change of architecture that opens an axis or pushes
a known axis far past the range measured, found as the research method
says. To test a list, name the axis each item opens or how far it
pushes one; if none does, find one before showing the list.

A store or an index read beside the network is not a change of
architecture. Candidate ideas for a part come from the newest work on it
first, and an older idea runs only when the model holds nothing newer
for that part, since newer work may already have removed the cause the
older one answers. A published idea qualifies on evidence measured at
100M parameters or more, since a gain seen only on much smaller models
says nothing of the sizes that ship. An idea whose gain would come from
how the tests are built is not tried, since it raises the score without
bettering the model.

## Trials are research runs, on a ladder of sizes

Trials are research runs (skill `wpt-research-runs`). Each one is a
model of the development family that differs from the family's
reference at its size by its change alone.

The work sets the pretraining of models far larger than it can train
for trials, so a result read at one size is only a reading of that size.
A trial is measured on a ladder of at least three sizes, and its gain is
read as a trend with size. Every rung sits above the size where scaling
laws are seen to hold: about 4M parameters outside the vocabulary's
tables and a width of 256 at least (`docs/knowledge/small-to-large.md`,
`docs/knowledge/settings-that-transfer.md`). A model under that floor
checks that a change runs and never decides, since below it a setting
that is not quite at its best can reverse a result.

Every rung follows the parametrization under which the best settings
stay put as width and depth grow (`settings-that-transfer.md`), so the
rungs compare at their best settings without searching each one. It is
checked before the first ladder and after any change to the layers or
the optimizer: a coordinate check, then the best learning rate at two
widths, which must fall within one step of the grid. The settings that
no parametrization carries, such as the rate's fall with the tokens read,
the weight decay's timescale and the batch, follow the rules written in
the same file.

A gain is written at each rung as a compute multiplier
(`docs/knowledge/predicting-a-larger-model.md`), with its trend. A
change is kept for a size only where its trend holds or grows toward
that size; a gain that shrinks as the model grows is written with the
regime where it holds. A law fitted on the lower rungs is trusted once
it has predicted the highest rung before that rung ran, and no further
than that distance.

To test a trial's plan, name its rungs and, for each, whether it is
above the floor and under the checked parametrization. If any is not,
that rung only checks the code; if fewer than three remain, the trial
cannot be judged.

## The reference repeats, and it moves

The method's negative control in pretraining is the reference trained
again at its seed: it must stay inside the spread between seeds on the
battery. `wpt train --repeat`, the default, gives the same weights bit
for bit at most orders and not at all of them
(`docs/knowledge/run-to-run-spread.md`). The dock keeps each step's
result under the order, the seed and the commit, not under the options
that change only how a run goes or what it records, and gives it back
instead of training (its log says "reused"). So a run that must train
again, such as the repeat or a run that observes or times what an
earlier one did not, runs at a commit with the same files and another
hash, and its log shows it trained.

The spread between seeds is measured on the reference
(`docs/knowledge/run-to-run-spread.md`), and measured again when the
reference changes in a way that could change it. Every run of the
reference is kept and named in `--seeds`, since a spread taken from few
runs often lets a run with no effect pass.

A kept trial becomes the new reference. From time to time, the kept
changes are tested together again, because two gains do not always add
up.

## The record of tracks

The record of the work the method asks for is the record of tracks,
where a track is a hypothesis. It lives on the branch that does the
work and leaves it before the merge, once every lesson is in
`docs/knowledge`.

Each kept trial gets a short report to the person who started the work:
what changed, the gain with its error on each test of the battery, the
regime where it holds and what it costs to use and to train.
