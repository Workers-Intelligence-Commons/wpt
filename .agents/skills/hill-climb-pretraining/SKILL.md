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

## Sizes that show the scaling

Trials are research runs (skill `wpt-research-runs`): sizes of the
`cobaye` family, each with the tokens it reads. Each size also has a cap
on its usage footprint, its reference's footprint. A trial whose
footprint passes its size's cap is not run, because it would win by
growing instead of by learning better.

A trial starts at the smallest size and climbs to the next only once it
wins there: sizes 32 and 48 only show that it runs and is not clearly
worse, and sizes 64, 96 and 128 judge it. It is kept only when it wins
at every size, so that it is not tuned to one size alone. Its record says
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

## A gain is judged against the noise

A trial is compared with the reference trained with the same seed, as
skill `wpt-research-runs` says. The spread between seeds is measured once
at the start, at each judging size, by training the reference with two
or three seeds, and again when the reference changes in a way that could
change it. It tells whether a gain could be one seed's luck.

During training, a trial is compared with the reference on its
validation loss at the same number of tokens. A trial clearly worse than
the reference is stopped early, so that time goes to what works.

The full pretraining battery runs only on a trial already shown to be
better by a wide margin. Measure the trial in bits per byte on its
held-out part and on the hand-written fixed texts, which takes minutes,
and compare each gain with the spread between seeds at that size: run
the battery only when the gain on both is at least three times the
spread.

The battery's cost-adjusted score decides whether a trial is kept: bits
per byte on the hand-written fixed texts, charged for the usage
footprint and the training compute (the report's "Cost-adjusted score").
The probes explain where a gain comes from and never decide.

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
main. Each kept trial gets a short report to the user: what changed, the
gain with its error at each size, and what it cost. Nothing is merged
without the user.
