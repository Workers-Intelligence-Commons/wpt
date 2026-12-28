---
name: wpt-code
description: Use before writing or changing code anywhere in the repository, and before every push.
---

# Writing code in WPT

## Shared helpers

`wpt_utils` holds only generic helpers that several of WPT's packages
need: it imports none of them and knows nothing of models or training.
Logic they share about those, such as between the model and training,
stays in the package it belongs to. The depot, the dock and the freight
never import it: each has its own tools.

Use its helpers instead of writing your own:

- a line for people goes through `telemetry.log` in a recorded run, else
  `wpt_utils.lines.say`, never `print`: every line carries its time and
  level;
- an outside program starts through `wpt_utils.programs.program`, which
  says clearly when it is missing;
- parallel work sizes itself with `wpt_utils.parallel.Sizing`, which
  measures memory as it runs: never write a memory figure per item.

## The same bytes on every system

Text files are written in UTF-8 with `\n` line ends, so Windows makes the
same bytes as Linux.

## The repository is public

- Never commit personal paths, machine names, credentials or texts.
- A new third-party package gets its row in `docs/licenses.md`, with its
  version and license, and a changed version gets its row checked again.
- Every commit is signed off (`git commit -s`).

## Before a push

Run `uv run ci/all.py`. Before writing or running a test, load the
`wpt-tests` skill.
