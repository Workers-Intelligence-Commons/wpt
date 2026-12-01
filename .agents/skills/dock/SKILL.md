---
name: dock
description: Use before changing the dock's code or adding a kind of dock, and before writing code that stores or reads something on the dock, such as keeping a result so it is not computed again.
---

# Working on the dock

## An abstraction over places that hold files

The dock is one interface over the different ways of holding files and
blobs: a local folder, an S3-compatible bucket, or any other store. Each
way is a kind of dock. Code above the dock never knows which kind it
talks to, and works the same on all of them.

A kind supplies only the basic file operations: write, read a range,
replace if unchanged, list, delete. Everything else (the layout,
compression, checks) is built on top of them once, the same for every
kind. Adding a kind means supplying those operations and nothing more.

## What the dock is for

The dock keeps what machines made: deliveries prepared from a snapshot,
corpora, models, checkpoints, the result of each training step. It keeps
them stable so that hours of compute are never done twice. The original
data lives in the depot, not here.

## Anyone may fetch what it holds

Everything on the dock is meant to be fetched by anyone, so:

- it holds only what may be public: no credentials, personal paths,
  machine names or other private information;
- every read checks the file against its sha256;
- opening a file never runs code: tensors are stored as safetensors, never
  as pickles.

## The dock knows nothing of what it keeps

The dock stores files under names. It does not know what a delivery, a
corpus or a model is: the part that writes them decides their names and
their content. A rule about what is kept, or for how long, belongs to that
part, not to the dock.

## Using the dock from another part

- Name the dock by its URL and exchange only values and bytes. Never hold a
  dock object or a path into its files.
- A part that needs a local file asks the dock to fetch it into a folder of
  its own.
- Wherever a record points at a file, it names it with its sha256.
- Finished work is found from its inputs: store a result under a hash of
  what decides it, so the same inputs find it again instead of redoing it.
- `cache/` holds only what can be made again.

## Settings

The dock takes its settings only from its own names (`DOCK` and `DOCK_*`),
never from another tool's settings or files, so another tool's credentials
never reach it.
