---
name: freight
description: Use before changing the freight's code, before running a long job on a snapshot of a depot, and when deciding whether something belongs to the freight or to the job's own code.
---

# Working on the freight

## A plain executor of code

The freight runs code tied to a snapshot of a depot, and nothing more. It
exists for long jobs that would block the depot if the depot ran them
itself.

It is a service of its own: it shares nothing with the depot and the dock
but their OpenAPI descriptions, and reads and writes both over HTTP, as if
they were far away. Import no code of theirs, of WPT or of a shared helper
package, tests included. `openapi.yaml` is the freight's contract with its
callers: change it and the service together, never one alone.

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
- a small store the code can ask to keep values in during its job, and
  read them back later;
- a job stopped at any point resumes where it was: the queue starts the
  right job again, and each call gets back the answer it got before;
- a depot or a dock that stops answering is waited for. It never fails a
  job at once and never changes a result.

These stay generic. They serve any code, and none of them knows what the
code is for.

## What the code read is logged

The freight logs every text revision the code read, and which fields of
it, because it sees the reads and does not trust the code to declare
them. Only a read of a text's content (its content, quote matching in it,
the texts it quotes) is credited and reached by an erasure; listing and
other metadata are logged and neither. So everything a delivery holds can
be credited, and an erasure finds every delivery it reached. Reading an input counts as having read
everything that input read. The log holds only indexes into the depot,
never a credit or a license, since the depot gives them again from those
indexes.

## A job runner, with a job runner's safety

The code it runs is not trusted:

- it always runs in a sandbox, without network and with the system read
  only, within limits on memory and time;
- a request is taken only from a caller whose token the freight knows. A
  new route that runs code, or tells of the work of another, needs one;
- the code finds Python's own library, the files its request sends and the
  packages its request names, never what the freight's environment holds.
  Nothing of a package runs outside the sandbox, not even to install it;
- the code reaches only the snapshot it was given, never another state of
  the depot.

The same code on the same snapshot gives the same result: a job's key
covers everything that decides it. A request that uses nothing new keeps the
key it had: test a change to the key against one worked out before it.

## Checking a change

Run the tests in an environment that holds the freight and its declared
dependencies alone. They start the service and call it over HTTP, between
stand-ins that check every request against the copied descriptions. Give a
stand-in what a new test needs of the depot or the dock, never their code.
