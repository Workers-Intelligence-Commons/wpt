---
name: wpt-corpus
description: Use before changing how WPT builds a corpus: its parts, what it records of where its data comes from, and what makes it possible to build again.
---

# Building a corpus

## Parts that stand apart

A corpus is made of parts, such as held-out, pretraining and fine-tuning.
Each part stands on its own and depends on no other, and they live
together in one corpus.

## Provenance is required

Everyone must be able to know what a model was trained on, so every
corpus carries:

- the credits, license and notice of every piece of data it holds;
- the depot and the snapshot it was built from;
- the code that built it, and the commit it came from.

## A corpus can always be built again

The same code on the same snapshot gives the same corpus. Nothing that
decides a corpus may come from elsewhere: not the machine, not the time,
not a random draw that the snapshot and the code do not seed, not a
source outside the snapshot.

How the data is chosen is in the code and in docs/data-selection.md.
