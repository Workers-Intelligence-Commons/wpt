---
name: freight
description: Use before changing the freight's code, before running a long job on a snapshot of a depot, and when deciding whether something belongs to the freight or to the job's own code.
---

# Working on the freight

## A plain executor of code

The freight runs code tied to a snapshot of a depot, and nothing more. It
exists for long jobs that would block the depot if the depot ran them
itself.

The code it runs talks to it through one standard API, JSON over stdio,
which lets the code ask the depot's snapshot for what it needs, for as
long as it needs. The freight answers and decides nothing: what to read,
what to keep and what to write are the code's choices.

The freight knows nothing of what the code does: no notion of a corpus, a
tag, a kind's meaning or the purpose of a job. A rule that would make it
know one belongs in the code it runs.

## Orchestration is its job

What makes the freight worth having is the orchestration around its jobs,
which makes launching work on the depot easy:

- a queue of jobs;
- a small store the code can ask to keep values in, and read them back
  later, such as what an earlier stage of the same job took;
- a job stopped at any point resumes where it was: the queue starts the
  right job again, and each call gets back the answer it got before.

These stay generic. They serve any code, and none of them knows what the
code is for.

## A job runner, with a job runner's safety

The code it runs is not trusted:

- it always runs in a sandbox, without network and with the system read
  only, within limits on memory and time;
- jobs come only from a local queue that belongs to the user. A network
  route would need authentication first;
- the code reaches only the snapshot it was given, never another state of
  the depot.

The same code on the same snapshot gives the same result: a job's key
covers everything that decides it.
