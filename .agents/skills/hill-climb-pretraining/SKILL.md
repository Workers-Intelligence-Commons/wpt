---
name: hill-climb-pretraining
description: Use when improving WPT's pretraining through trials of the model's architecture or its hyperparameters, whether in a loop left running in the background or one trial at a time; when choosing the next trial, judging one, or deciding whether a gain is real; and when setting up the sizes, the reference or the record of tracks such work relies on.
---

# Hill-climbing pretraining

The goal is the best pretraining WPT can have at each size, and as much
knowledge as can be gathered on the way. Every hour of training ends in
at least one of three things: a better training, a rule confirmed, or an
open hypothesis that says which way to go next. No gain is too small to
want, but a gain counts only once it is shown to be real, because a
false gain becomes the reference every later trial is built on.

## A trial changes the model, never the measure

A trial changes only the model's architecture and its hyperparameters,
for example its widths, its depth, its experts, its attention, its
optimizer or its learning-rate schedule. The corpus, the number of
tokens each size reads, the evaluation code, its tests and
`data/eval-texts/` stay as they are, because changing them improves the
measure without improving the model.

When the work finds a logic bug outside its own trial, in the evaluation,
the training framework or the data, it stops and reports it with what it
saw, because a wrong measure misleads every trial after it. A trial that
crashes because of its own change is repaired and run again.

## Every trial is a question written before it runs

Before a trial starts, write in the record of tracks what it changes, the
hypothesis behind it, the result it predicts at each size (which way, and
roughly how much), and the result that would refute it. A prediction
written after the result fits any result, so it teaches nothing, while a
prediction that fails shows where the understanding is wrong. To test an
entry, read only what was written before the trial ran: if it does not
name a result that would refute the hypothesis, it was written too late
or too vaguely.

## Sizes that show the scaling

Trials are research runs (skill `wpt-research-runs`): sizes of the
`cobaye` family, each with the tokens it reads. Each size also has a cap
on its usage footprint, its reference's footprint. A trial whose
footprint passes its size's cap is not run, because it would win by
growing instead of by learning better.

A trial starts at the smallest size and climbs to the next only once it
wins there: sizes 32 and 48 only show that it runs and is not clearly
worse, and sizes 64, 96 and 128 judge it. Many trials run at the small
sizes and only the best climb, so that most of the compute goes to what
already looks good. A trial is kept only when it wins at every judging
size, so that it is not tuned to one size alone. Its record says
whether the gain grows or shrinks from one size to the next.

Running one change at several sizes is also the cheapest way to find
relations: how a gain, a best learning rate or a best width moves with
the size. Write each relation found as a rule with its evidence, or as a
hypothesis until enough sizes support it, because a relation tells the
next trial what a size not yet trained will need.

## Broad trials first, then where the gain comes from

A trial carries several promising tracks at once, because finding a
better pretraining fast matters more than knowing at once which piece
helped. A record of tracks lists every track tried, in which trial, and
what came of it, so that the batches together tell what works and what
does not. Keep it where it outlives the session, never in a temporary
folder, since the next session starts from it.

Once a batch has clearly improved on the reference, it is split into
smaller groups and run again, to find where the largest gains come from
and how the changes act on each other.

A track that changes the architecture is tried with two or three
learning rates before it is judged, because a change can look worse only
because the reference's learning rate no longer suits it.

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
- The cost-adjusted score of the pretraining battery, from the
  hand-written fixed texts (the report's "Cost-adjusted score"), decides
  whether a trial is kept, because those texts are what a model meets
  outside its corpus.
- The probes explain where a gain comes from and never decide.

## A gain counts only beyond its own noise

Every gain is given with its standard error, from the spread between
seeds at its size (`docs/knowledge/run-to-run-spread.md`). A trial is
trained at the seeds of the reference it is compared with, but a gain at
one seed is as noisy as a gap between two seeds, so one seed never
counts as removing noise. The spread is measured at the start, at each
judging size, and again when the reference changes in a way that could
change it, and when a result looks too good.

- A trial runs at more seeds until its mean gain on the held-out part
  and on the hand-written texts stands at least three standard errors
  from zero, either way, or until the seeds its record of tracks allows
  at that size are spent. A large gain or loss shows at one or two
  seeds, a small one needs many, and a gain still hidden when the seeds
  are spent is written as not shown, never as no effect.
- A trial goes to the battery only when both gains stand three standard
  errors above zero at every judging size.
- It is kept only when its mean gain in cost-adjusted score, over at
  least three seeds, is at least twice the standard error of that mean.
- Those seeds are seeds no earlier choice used. Among many trials, the
  one that looks best is partly the luckiest, so its gain measured on
  the runs that chose it is too large; new seeds measure it without that
  luck.

To test a claimed gain, name the spread it was compared with and the
seeds it was measured on. If either is missing, or the seeds include
those that chose it, the gain is not shown yet.

## The setup repeats itself

The reference trained again at its seed gives the same weights, bit for
bit (skill `wpt-research-runs`). Check it at the smallest size at the
start of every session, and after any change outside the trials, for
example a new version of a library or a driver. The dock keeps each
step's result under the order, the seed and the commit, and gives it
back instead of training (its log says "reused"), so the repeat runs at
a commit with the same files and another hash, and its log shows it
trained. When it no longer
repeats, something outside the trials changed every comparison, so stop
and report it as a bug outside the trial.

## The reference moves

A kept trial becomes the new reference. From time to time, the kept
changes are tested together again, because two gains do not always add
up.

## Knowledge is what the work accumulates

Before choosing a trial, read what the knowledge base already says
(skill `wpt-knowledge`) and what published work reports, so that no
trial repeats a question already settled. After each trial, write down
what it taught, failures included, since a track that failed is as
useful to the next trial as one that worked.

Keep many hypotheses open at once, each with what would confirm or
refute it, and choose trials that settle several of them. A trial that
gains nothing but settles a hypothesis is not lost time. To test the
record of a trial, look in it for a better training, a rule confirmed or
refuted, or a hypothesis opened or narrowed: if none is there, the trial
was not read to the end.

## The work stays apart until the user takes it

The work lives on a git branch of its own, one commit per trial, never on
main and never pushed. Each kept trial gets a short report to the user:
what changed, the gain with its error at each size, and what it cost.
Nothing is merged without the user.

Because the branch keeps the work apart, the user is never asked
anything while it runs: every commit on it, its message included, is
approved in advance, and each choice is made by the rules above and
written in the record of tracks. Go as fast as the compute allows: the
GPU is never left idle while a trial could run, and the agent never
waits on the GPU either. While a trial trains, it reads papers, writes
down what the finished trials taught, and builds and tests the code of
the next tracks, so that the queue never runs dry. Nor does it end its turn
to wait for a run: a turn ends only when the user stops the work, so a
wait is spent on that work, and a finished run is read as soon as the
next step of the work comes back to the queue.
