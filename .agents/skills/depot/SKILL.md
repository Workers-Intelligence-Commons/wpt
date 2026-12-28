---
name: depot
description: Use before changing the depot's code (its tables, indexes, kinds, queries, services, commands or web app), and before making any change to a depot's content on someone's behalf.
---

# Working on the depot

## Everything has a person responsible and a license

Every piece of content in the depot, text or not, carries:

- its license, whose full text the depot holds;
- the name and email of the person responsible for each change to it;
- its credits: the authors of what was added. They are empty when the
  person responsible made it alone, such as a conversation they wrote by
  hand.

The person responsible is always a human, never a model. When you make a
change for the user, it is their name and email: ask them before using
them, because they become public.

A program never decides on a text: only a person admits or refuses it. Never
write code that decides.

## The depot is large

A depot holds terabytes. Every way of reading it (by tag, score, length,
license or anything else) is built for that size: an index, or a measure
kept beside the rows, chosen as the best trade-off between the space it
takes and the speed it gives.

A table never exists only to serve one other query. A separate table
exists because different queries read it, each asking something different.

## Changing the depot's layout

Any change to a table, a column, an index or the schema of a kind is a new
format:

- raise `FORMAT` and add the upgrade step from the format before, with its
  test;
- the step names the columns it reads and writes itself, never through the
  current layout;
- it touches only the tables its change concerns, and running it again
  changes nothing.

The upgrade keeps a chain of steps only from `OLDEST` (`depot.schema`)
up: a depot of an older format is refused, and the code of the steps below
stays in git history. Drop the oldest steps, with their tests, by raising
`OLDEST`, once no depot of those formats is left to upgrade. A test of a
step builds a depot with the current code and makes it older by hand
(`made_older` in `test_format.py`); the repository holds no binary depot
of an old format.

Every table has a primary key: the backups name each row by it.

## Adding an operation

An operation is a service in `depot`. The command and the web route only read
the input, call the service and show the result: no rule lives in them, so
the two cannot disagree.

Work on the content gets both a command and a route. Administrative
operations, on the whole depot or the machine (pull, upgrade, backup,
restore, recount, the depot's maintainer, cancelling a job), are commands
only.

## What other services ask is a contract

Other services reach a depot only over HTTP, under `/v1/`, at the address
of its web app. `packages/depot/openapi.yaml` describes those routes, and
is the only thing of the depot they hold: they generate their client from
it. A route answers exactly what it describes, so a change starts there.
`tests/test_service.py` asks every route it describes and holds each
answer to it.

These routes only read, and anyone may call them. Worker processes answer
them (`depot_app.v1`), never the web app's own process, which a long read
would make wait.

`depot.api` is what these routes read through. It is the only module of
`depot` that code outside the depot may import. Its contract is
`packages/depot/docs/api.md`, and the module's docstring points to it
without repeating it. A change to the module changes that document in the
same commit.

## The depot stands alone

The depot imports no code of WPT, of the dock or of the freight, tests
included. It asks the dock over HTTP, through a client generated from the
copy of the dock's description it keeps
(`src/depot_app/dock.openapi.yaml`). Never edit that client by hand: run
`scripts/generate_dock_client.py` after changing the copy. The tests play
the dock with `tests/support/stand_in_dock.py`, which checks each request
and each answer against that copy.
