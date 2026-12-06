---
name: pretraining-research
description: Use when improving WPT's pretraining for models of a few hundred million to a few trillion parameters through trials on small ones, of the model's architecture, its training or its hyperparameters, whether in a loop left running in the background or one trial at a time; when looking for a new idea, choosing the next trial, judging one, or deciding whether a gain is real; and when setting up the sizes, the reference or the record of tracks such work relies on.
---

# Pretraining research

The goal is the best pretraining for the models WPT will train, of a few
hundred million to a few trillion parameters, all far larger than any
size a trial runs at, and the knowledge that lets anyone set such a
model by reasoning instead of training it. The trials run on small
models only because they are fast to train: a small model's own score is
worth nothing, and a trial is worth what it says about a large model.
Every hour of training ends in at least one of three things: a change
that will make a large model better, a rule confirmed, or an open
hypothesis that says which way to go next. A gain counts only once it is
shown to be real, because a false gain becomes the reference every later
trial is built on.

## A trial changes the model, never the measure

A trial changes only the model's architecture, its training and their
hyperparameters, for example its widths, its depth, its experts, its
attention, its objective, its optimizer or its learning-rate schedule. The corpus, the number of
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

## Several sizes, to see how a change scales

No trial trains the large model, so no trial measures it. What a trial
can measure is how an effect moves as the model grows: the gain of a
change at 64, at 96 and at 128, or the best learning rate at each.
Those points make a curve, and the curve, carried on, says what the
large model will get. One size gives one point, and a point says
nothing about where the curve goes: a change that gains 0.05 at one
size may gain 0.10 at a large one, or nothing. So the result of a trial
is how its effect scales, never its figure at one size, and this is why
every judging trial runs at several sizes.

- **Gains.** The record of a trial gives its gain at each judging size,
  with its error, and the trend they draw against the size. A gain that
  holds or grows as the model grows is what the work looks for. A gain
  that shrinks is presumed to reach zero at the large size, however
  large it is at the smallest, and the trial is not kept. The record of
  a kept change says the gain its trend predicts at the large size.
- **Settings.** A hyperparameter is studied the same way: the best
  value at each size gives how the best value moves with the size, the
  width, the tokens or the updates, and that relation is the result,
  never the best value at one size, which says nothing about a size 100
  times wider. Settings that published work already ties to the size by
  a rule, for example a parametrization whose best rate does not move
  with the width, follow that rule instead of being searched for.
- **Why a curve can bend.** A small model differs from a large one in
  ways a change can lean on: its vocabulary table holds most of its
  parameters, it reads few tokens per parameter and makes few updates,
  and its width is under its vocabulary's by a factor large models never
  reach. A gain that comes from one of these traits shrinks as they
  fade, so the curve bends. Before a trial runs, its record says why its
  effect should keep its trend at a large size, from a mechanism or from
  published work at such a size; a change published at a large size
  weighs more than one only ever measured on small models.
- **How far a curve carries.** The judging sizes span only a few times
  in parameters, and a trend carries a short way past the sizes that
  drew it. A kept change is checked from time to time at a size well
  above the judging ones, which says whether its curve held.
- **What a gain lowers.** In L = E + A/N^α + B/D^β, a change either
  lowers the ceiling of a size, E + A/N^α, the loss it reaches with
  endless data, or only makes it learn faster, by lowering B or raising
  β. A large model reads its data term nearly away, so only the first
  carries to it, and the first is what the work aims at. One length of
  training cannot tell them apart, and a small model far from its
  ceiling rewards speed: a change that adds capacity leads early and
  ends level. So trials sort at a length past the model's fastest
  gains, and a change that sorts well runs at two longer lengths: it is
  kept only when its gain under the curve holds as the tokens grow, and
  one that fades is written as a gain of speed.

Write each relation found, a gain's trend or a best setting's, as a rule
with its evidence, or as a hypothesis until enough sizes support it: a
relation is what tells a size not yet trained what it will need.

To test a trial's record, look in it for its effect at each judging
size and the trend they draw, then for the reason that trend should
hold at a large size. If it gives one size only, it has not said how
the change scales; if it gives no reason, or a trait only small models
have, the trial tunes a small model: drop it or ask another question.

## How trials climb the sizes

Trials are research runs (skill `wpt-research-runs`): sizes of the
`cobaye` family, each with the tokens it reads. A result at a small size
often does not hold one size up: at 2.9M parameters a learning rate
gained a third of a size step, at 5.9M under a twentieth. So sizes 32 to
64 only show that a change runs, and a trial is sorted at the largest
size that trains in about an hour, 96 or 128, at one seed.
A large idea shows at one seed: a trial whose first seed gains less than
a tenth of a size step is written down and left, and only a trial past
it gets more seeds and a second size, which draw its trend.

A change that loses is studied where it is cheapest to find what its
effect depends on, for example the share of the parameters a vocabulary
table of fixed size takes, which falls as the model grows: that
dependence tells what a larger size would give without training it.

## Two modes: relations and large ideas

The work runs in two modes at once, relations and large ideas, because
each spends what the other leaves free.

**Relations** are the trends of the section on scaling, for example the
best learning rate against the width. Each costs GPU time and little
code, since it repeats one change at several sizes, so relations fill
the GPU.

**Large ideas** rethink a whole part of the model or of its training,
for example the attention, the objective or the way layers share their
weights. A large gain comes far more often from one of them than from a
setting moved by a few percent, so the agent's time, to think, build and
test, goes to them first.

An idea comes from reasoning about the model, and published work only
feeds that reasoning. The reasoning starts from the model's real
bottleneck: the part where it loses the most, found by measuring the
model rather than by reading papers. For example, split what a size
step gains by kind of token, by position, by layer or by part: what the
larger model learns and the smaller one cannot shows where capacity is
short. It then finds the cause, written as a mechanism of the model, for
example that a token's row learns only from the places that token
appears, so a rare token learns from few examples. The idea is what
removes that cause, and it is often the agent's own. Published work,
newest first, then checks the reasoning, says whether someone measured
it and lends a way to build it; before an older idea, check that the
model does not already hold newer work on the same part, since the older
idea would then test a step back. An idea taken from a paper without
that reasoning tests the paper's question instead of the model's. The
user reads and judges papers well; what the agent adds is the measure of
where the model is short, the cause behind it and an answer to it. To
test an idea, write the chain from the measure to the cause to the
change: if a link of it is only "a paper did this", reason it out or
drop the idea.

An idea acts on the cause the measures found. Once a measure says what
the model does not lack, for example that it is limited by the tokens
it reads rather than by what it can hold, an idea that brings more of
what it does not lack is left, however new its code. To test an idea,
name what it adds to the model: if that is more of what the measures
say is not short, drop it.

The search is broad and shallow: many parts of the model tried once
each, rather than one part tried again and again, because a part that
gave only tweaks rarely gives more at its next version, while an untried
part may hold the large gain. Ideas that answer the same hypothesis, for
example several kinds of memory added beside the layers, are one track,
however different their code. To test the next trial, name the
hypothesis it answers and find in the record of tracks the trials that
answered it: if those gave only tweaks, the next trial goes to another
part of the model.

When the last trials gave only tweaks, the work stops refining and turns
to large ideas, because more of the same would give more tweaks. A tweak
is a change worth less than a tenth of a size step, however well it is
shown. A size step is the gap in loss between two neighbouring sizes of
the family, about what doubling the parameters buys.

A large idea rarely wins at its first trial, because its first version
carries bugs and settings chosen for the model it replaces. So a loss
does not end it when the trial shows what went wrong: a bug, or a
measure of where the idea fails. The next version fixes that, until the
idea wins or until a trial shows why it cannot, and that reason is
written down as knowledge. A version that fixes nothing the trial
showed, such as the idea combined with another, a setting moved or a
seed added, is not a new version: when there is nothing to fix, the
track is closed with its reason, and the work goes to another part. An
architecture change that lands clearly below its prediction is tried
with two or three learning rates before it is judged, since the
reference's learning rate may not suit it. That is the only search of a
value a trial makes: hyperparameters otherwise follow the section on
scaling.

Each idea tried is a track. A record of tracks lists every track, in
which trial, and what came of it, so that the trials together tell what
works and what does not. Keep it where it outlives the session, never in
a temporary folder, since the next session starts from it.

To test the work in progress, name for each large idea being built the
bottleneck it answers, the measure that found it, the cause it removes,
and the share of a size step it would give the large model if it
worked; and for each relation being measured, the setting of a large
model it would fix.
Drop a relation that would fix none, drop an idea that answers no
measured bottleneck, and if no idea would give more than a tenth of a
step, find a bolder one.

## The research has no end, and neither does the work

The work is research, and research has no last step: every result opens
a question, and every limit found has a cause still to find. So from the
moment the user leaves until the user writes again, the agent is always
working. The user is away for hours and nobody is there to start the
work again, so a turn that ends hands back an hour in which nothing was
learned.

Reasoning comes first: why the model is short where it is, what would
remove the cause, and what a change predicts. Measuring, testing and
writing come after it, to check what the reasoning proposed. So nothing
the agent waits on, a training run, a command or any other tool, is a
reason to stop: whatever takes time runs in the background, and the
time it takes goes to reasoning. The GPU is one tool among others for
testing what the research proposes.

Training and research run side by side at all times, and neither ever
waits on the other: the GPU always holds the best trials the research
has proposed so far, and the research goes on without waiting for their
results. When one starts waiting on the other, the agent has stopped
working, and it goes back to work.

An idea worth pursuing goes after a measured limit of the model:
something it is shown to do badly, or a quantity that stops improving
however much it is given. Once a limit is confirmed, the research goes
after why it happens and what removes the cause, because the cause says
what else the limit costs and how it moves as the model grows. For
example, the limit a single softmax over a narrow output puts on what a
model can express is an idea of this kind, and one expert more or fewer
is not.

A question for the user is written in the record of tracks, with what
depends on its answer, and the work goes on with everything that does
not depend on it. Written there, the question loses nothing by waiting,
while asked at the end of a turn it stops the work until someone reads
it.

Before ending a turn, ask: has the user written since the work last
moved? If not, the turn does not end. Before waiting on anything, run it
in the background and name what you reason about meanwhile. When no next
step comes to mind, read the open hypotheses in the record of tracks and
the measures where the model is weakest: a limit whose cause is not
known is the next step.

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
- A trial is judged against the reference's curve: the loss the
  family's references reach for a given usage footprint and training
  compute, fitted on references at two or more sizes and at two lengths
  of training. Its gain is how far its loss falls under the curve at its
  own footprint and compute, so a trial that only grows the model or
  trains it longer gains nothing, and one that costs ten times the
  compute for a small gain falls above the curve. No cap on the
  footprint is needed. `scripts/verdict.py` takes the figures by hand
  and prints the gain, its error and its trend across sizes: run it on
  every gain claimed, since a gain read by eye is the one that fools.
- The probes explain where a gain comes from and never decide.

## A gain counts only beyond its own noise

Every gain is given with its standard error, from the spread between
seeds at its size (`docs/knowledge/run-to-run-spread.md`). A gain at one
seed is as noisy as a gap between two seeds, so it only sorts: it says
whether a trial is worth more seeds, never that it wins.

- A trial past its first seed runs at more seeds until its mean gain
  under the curve stands at least three standard errors from zero,
  either way, at two sizes, or until the seeds its record allows are
  spent. A gain still hidden then is written as not shown, never as no
  effect.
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
written in the record of tracks.

The work is a loop that never loses a minute, because every minute the
GPU or the agent spends waiting delays a trial or an idea. The GPU
always has a trial queued behind the one it trains, and the agent never
waits for a run. While trials train, the agent reads papers, thinks an
idea through, writes down what the finished trials taught, and builds
and tests the next ideas: thinking counts as work, waiting does not. It
reads a finished run when the work in hand reaches a pause. It never
ends its turn to wait for a run, since a turn ends only when the user
stops the work. To test the loop at any moment, look at the GPU's queue
and at the agent's last command. If no trial waits behind the one
training, or the command only waits, the loop is losing time.
