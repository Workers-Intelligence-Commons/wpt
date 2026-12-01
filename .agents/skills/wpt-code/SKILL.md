---
name: wpt-code
description: Use before writing or changing code anywhere in the repository, and before every push.
---

# Writing code in WPT

## Shared helpers

`wic_utils` holds only generic helpers that every part needs, the depot,
the freight and the dock included: it imports none of them and knows
nothing of models or training. Logic shared inside WPT, such as between
the model and training, stays in WPT's own packages.

Use its helpers instead of writing your own:

- a line for people goes through `telemetry.log` in a recorded run, else
  `wic_utils.lines.say`, never `print`: every line carries its time and
  level;
- an outside program starts through `wic_utils.programs.program`, which
  says clearly when it is missing;
- parallel work sizes itself with `wic_utils.parallel.Sizing`, which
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
