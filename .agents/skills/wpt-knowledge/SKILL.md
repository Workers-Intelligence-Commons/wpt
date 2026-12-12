---
name: wpt-knowledge
description: Use after every trial, training run, evaluation or measured change to the model or its training, to write down what it taught, even when no question asked for it; after reading a paper; and before choosing a model's architecture, an order's values, a training setting or the next trial, to read what is already known.
---

# The knowledge folder

`docs/knowledge` holds what is known about machine learning, transformers
above all, in the form that lets a reader judge an idea or set a model by
reasoning alone, with no training run.

## What counts as knowledge

The reader is anyone who builds or trains a model, with another codebase
and other machines, so a statement here must be of use to them. A
statement belongs here when:

- it survives our code: it stays true if the code changes or drops what it
  is about. It speaks of a principle (an idea of architecture, a training
  method, a tool), not of our implementation of it;
- it spares a trial: someone choosing a model's settings or architecture
  can rely on it instead of running the trial again. It states its
  **regime of validity**, the range of conditions in which it was seen to
  hold, such as the data read per parameter and the kind of model,
  because outside that range it promises nothing;
- it is a relation, a threshold or a law, not a reading of one machine: one
  thing needs more tokens than another for the same loss, one tool is
  often faster than another where both run, below some size a part is of
  no use. A duration, a memory use or a figure from one run on our machine
  stays out.

To test a statement, read it as someone who has never seen this
repository or our machine. If it does not help them decide whether an
idea will work or which value to set without training a model, write the
principle it rests on, or leave it out.

Where there is no knowledge there is no file.

## Many relations, each with its mechanism

Draw from every result as many relations as it supports: how one quantity
moves with another, such as the size, the width, the tokens, the learning
rate or the length of a window, and where the relation stops holding. A
result that gives one figure often gives several relations, and each one
spares its own trial.

Write a relation in the form that carries furthest. A **power law**,
y = a·x^b, says through its exponent b how fast y follows x, so it
predicts the sizes nobody trained. An **order of growth**, such as "grows
with the square of the width", keeps only that speed and drops the
constants, and it is often all a mechanism needs.

Say why a relation holds, as a mechanism written in quantities: what grows
with what and how fast, what a part can represent, what a step adds or
removes. For example, the embedding tables grow with the width and the
body with its square, so the tables' share of the model falls as the model
widens. A mechanism written this way holds on any machine, while one told
through a GPU, a library or a kernel stops at them.

Why an architecture learns some things easily and others hardly is its
**inductive bias**: what it assumes about the data. For example, attention
that sees only nearby tokens assumes that what matters is close, and a
part may need its input prepared in a given way to work at all. State a
part's inductive bias, because it says what the part is good for on any
data and in any code.

When hardware is the cause, name the property it rests on. The usual one
is **arithmetic intensity**, the operations done per byte read from
memory: below the ratio a device can sustain, the work waits on memory,
and above it, on computing. That holds on every device, so a statement
about speed carries to other hardware.

A derived mechanism is **proved**. One only suggested by the figures is a
**hypothesis** until a trial tests a prediction it makes.

To test a statement, look in it for two quantities and how one moves with
the other, or for the mechanism behind such a relation. If it names
neither, it is a reading: write the relation it supports, or leave it out.

## Said in terms that hold at every size

A statement is written so that a model of any size can use it. So it
says where it holds and what it does in terms that do not depend on the
size it was measured at. The field has a word for each of these terms,
and a statement uses those words, because they are also the words that
find published work on the same question.

- Its **regime** is the set of conditions under which it holds. Write it
  as ratios between quantities, which have no unit, as **dimensional
  analysis** does, for example the tokens read per parameter or the width
  over the size of the vocabulary. A reader then places their own model
  in those ratios, whatever its size.
- Its **binding constraint** is the resource a model in that regime runs
  short of first, for example parameters, compute, memory or data. The
  **trade-off** a part makes is the constraint it relaxes and the one it
  spends.
- A part moves one term of the **scaling law**. In a loss written
  E + A·N^(−α) + B·D^(−β), it can lower the floor E, which no size
  passes. It can lower a coefficient, which shifts the curve by a
  constant factor, its **compute multiplier**. Or it can change an
  exponent, which changes the slope and leads to a **scaling crossover**,
  the point where two curves meet and the better choice changes.
- The way it helps is **expressivity**, what the model can represent,
  **optimization**, how easily training finds it, or **sample
  efficiency**, how much data it needs.
- Why it does so is its **mechanistic explanation**, the mechanism
  written in quantities that the section above asks for, with the part's
  **inductive bias**.

A model is set on all its axes at once, so knowledge also says how they
act together. An **interaction effect** is the effect of one quantity
that depends on another, and it is written as one relation over both.
The relations of several axes together draw a **joint scaling law**, one
relation over all of them, which is what lets a reader set a whole model
and not one part of it.

To test a statement, remove every figure of size from it. If it no
longer tells a reader where it holds, write its regime.

## Every trial teaches something

Something can nearly always be concluded from a trial, a run or a change
to the model, even when it changed nothing and even when no question
asked for it. Write it down every time. When no file asks the question it
answers, the trial opens a question of its own.

This is what makes every FLOP spent pay: a lesson that is not written is
compute that will be spent again.

## Ideas and open questions belong here too

A trial often brings an idea: something that might solve the problem, or
make the question narrower so that a different trial can be tried. Write
it in the file of its question, under Open, as a hypothesis with what a
trial would have to show. Once a trial answers it, its answer becomes
knowledge of its own, in that file or in a file of its own.

## Reading it

Before a choice about a model or its training, read the file of that
question and `choices-by-size.md`. A statement is as sure as its mark. A
gap measured once says less than its number: `run-to-run-spread.md` says
how far two runs of one order differ.

## Writing in it

One question, one file. Make a new file only for a question no file asks.
Every file has these parts, in this order:

1. **The question**, in its title and its first sentence.
2. **Answer**: the statements the evidence supports, each with its mark.
   An open question says so here.
3. **Evidence**: what supports the answer and what speaks against it,
   source by source. A published source is named by its title, its year
   and its arXiv id or address. A measure of our own names the order's
   values, how many runs support it, and the machine and commit it came
   from; the statement does not depend on them.
4. **Open**: what is not measured, and what a measure would need to show.

| Mark | Meaning |
| --- | --- |
| **proved** | It follows from definitions or a derivation. |
| **measured here** | Measured with our code, with the number of runs that support it. |
| **published, agreed** | Several independent published sources measure it. |
| **published, one source** | One published source measures it. |
| **hypothesis** | Our reading of the evidence. Nothing measures it directly. |

A figure from a source is marked **unchecked** until it has been compared
with the source's own text.

- After a trial, write its result in the Answer with its mark and its
  number of runs. Remove from Open what it measured, and add what it calls
  for.
- When a measure refutes a hypothesis, replace the hypothesis.
- A wrong turn is knowledge too. When a trial, a reading or a
  comparison turns out wrong, for example a measure that compared the
  wrong things or a premise a later source overturns, write what made
  it wrong as a principle a reader can use elsewhere, in the file of
  its question, with its mark like any other statement.
- When a paper or a line of reasoning changes how a result already
  written here reads, correct that result's file in the same step. Only
  a source that bears on that result's question counts: one on another
  question changes nothing there.
- A doubt is written where it bears, beside the statement or figure it
  questions: what does not fit, and the check that would settle it. A
  statement keeps its mark under a doubt, since the doubt says only that
  something may be wrong. When a check settles it, correct the statement
  or remove the doubt. A doubt left unwritten misleads the next reader,
  who takes the statement as settled.
- A gap between two models counts only beyond the spread between two
  runs of one order. The file names every **confound**, anything else
  that changed along with what is studied, such as a change that also
  changes the number of parameters, and gives the gap only to what the
  confounds leave. An **ablation**, removing one piece from a model that
  has several and measuring what changes, is how a gain is given to that
  piece.
- A relation with size also goes, in one line, in `choices-by-size.md`.
- A document that takes a decision from a question names the file instead
  of repeating its reasons.
- Evidence gives in sentences the figures its statements rest on, never a
  table of every run: the runs' own records keep those, and a table of
  readings buries the relation the reader came for. To test the Evidence
  of a file, take each figure in it and name the statement of the Answer
  it supports; a figure that supports none goes.
