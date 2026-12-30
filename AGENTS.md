# WPT

WPT (Workers' Pre-trained Transformer) is a transformer model built from
scratch, with no existing base model, and that can be trained again from
scratch at any time.

The architecture is free to change, as long as a transformer stays one of
its main blocks. The model is not limited to text: encoders for other
kinds of input can join it.

It is meant to be fully open: anyone can train it, fine-tune it, run it
and change it, and understand how it works. Its parts are modular so that
people can take what they need and do what they want with the model.

WPT is trained at many sizes. The small models are products of their own,
the Pocket series, made to run on a person's own hardware. They are also
where the work measures what a model needs under each set of conditions,
so that a model of any size can be set by reasoning.

## The parts

Four parts make a model. Three of them, the depot, the freight and the
dock, are repositories of their own, wic-depot, wic-freight and wic-dock:

- each is a service with its own code and its own command;
- none of them knows WPT, and none shares code with another or with WPT;
- they talk only over HTTP: each is described by its `openapi.yaml`, and its
  callers use a client generated from a copy of that description.

What each is responsible for:

- **depot**: stores the data (texts, items, their licenses and the
  decisions on them) and does the simple work on it: adding, reviewing,
  tagging, taking snapshots.
- **freight**: runs the code a request sends on a snapshot of a depot, in
  a sandbox, and delivers what that code writes.
- **dock**: keeps what machines made: deliveries, corpora, models, run
  records.

**WPT** is everything that turns data into a model and puts it to use:
the model orders, preparing the vocabulary and the data, the network,
training, generation, evaluation and agentic tasks.

## Working on one part

This file only gives the overall picture. How to work on each part lives
in its own skill, so that working on one part never means reading about
the others: work on evaluations does not need the network's code. The
skills of the depot, the freight and the dock are in their repositories.

Load the skill of every part your work touches, and any other skill whose
description may apply. Mix and match them freely, even where they overlap:
more context is better than less.
