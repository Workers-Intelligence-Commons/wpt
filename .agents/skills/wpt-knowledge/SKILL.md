---
name: wpt-knowledge
description: Use after every trial, training run, evaluation or measured change to the model or its training, to write down what it taught, even when no question asked for it; after reading a paper; and before choosing a model's architecture, an order's values, a training setting or the next trial, to read what is already known.
---

# The knowledge folder

`docs/knowledge` holds what is known about machine learning, transformers
above all, so that a choice about a model rests on what is known instead
of a trial made again by hand.

## What counts as knowledge

A statement belongs here when:

- it survives our code: it stays true if the code changes or drops what it
  is about. It speaks of a principle (an idea of architecture, a training
  method, a tool), not of our implementation of it;
- it spares a trial: someone choosing a model's settings or architecture
  can rely on it instead of running the trial again. It says under which
  conditions it holds: the size, the amount of data, the kind of model;
- it is a relation, a threshold or a law, not a reading of one machine: one
  thing needs more tokens than another for the same loss, one tool is
  often faster than another where both run, below some size a part is of
  no use. A duration, a memory use or a figure from one run on our machine
  stays out.

Where there is no knowledge there is no file.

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
- A gap between two models counts only beyond the spread between two runs
  of one order, and the file says what else differs between them.
- A relation with size also goes, in one line, in `choices-by-size.md`.
- A document that takes a decision from a question names the file instead
  of repeating its reasons.
- Evidence gives in sentences the figures its statements rest on, never a
  table of every run: the runs' own records keep those, and a table of
  readings buries the relation the reader came for. To test the Evidence
  of a file, take each figure in it and name the statement of the Answer
  it supports; a figure that supports none goes.
