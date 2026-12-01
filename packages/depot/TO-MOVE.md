# To move into the depot

What the depot will hold or serve itself, and what points to each piece
now, so that every link is mended when it moves.

- `docs/requirements.md`, the page every declaration accepts. Linked from
  every decision form of `depot web` through `REQUIREMENTS` in
  `apps/depot/src/depot_app/shared.py`, named in
  `apps/depot/src/depot_app/__init__.py`, and linked from
  `docs/licenses.md`.
- The license rules of `docs/licenses.md`: "What the corpus accepts",
  "Rules" and "Who decides". The rest of that file, the licenses of the
  third-party packages, stays in the repository: `wpt-code`, `NOTICE`
  and the `deploy/` files point to it.
- `docs/erasure.md`, how an erasure is asked for and carried out. Linked
  from `.github/ISSUE_TEMPLATE/erasure-request.yml` and `config.yml`,
  `CONTRIBUTING.md`, `README.md`, `docs/` and
  `packages/depot/src/depot/backup.py`.
- The skill `depot-sources` (`.agents/skills/depot-sources`), with
  `.github/ISSUE_TEMPLATE/source-proposal.yml`.
- The part of `CONTRIBUTING.md` on adding texts and sources.
- Two rules of WPT that the association's charter does not hold: only data
  whose license is clear enters, and none is the output of another
  company's model. They are written today in `README.md` and
  `docs/licenses.md`.
- `docs/api/depot.md`, the contract of `depot.api`. `README.md`,
  `docs/architecture.md`, the docstrings of `depot/__init__.py` and
  `depot/api.py`, `freight/job.py`, `freight`'s `pyproject.toml` and a
  test helper of `wpt` (`apps/wpt/tests/support/corpus_build.py`) point
  to it.
