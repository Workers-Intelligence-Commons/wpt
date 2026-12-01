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
- How an erasure is asked for and what it covers, to write in the depot.
  `docs/erasure.md` and the issue template `erasure-request.yml` are
  removed; `config.yml` and `README.md` point to the public depot's
  erasures page.
- The skill `depot-sources` (`.agents/skills/depot-sources`), and a way
  to propose a source, written again in the depot: the issue template
  `source-proposal.yml` is removed.
- How to add data and decide on it, to write again in the depot: the
  sections of `CONTRIBUTING.md` from "Adding a text" to "Changing a text"
  are removed, and they are in the history at commit 809e76f3f4.
- Two rules of WPT that the association's charter does not hold: only data
  whose license is clear enters, and none is the output of another
  company's model. They are written today in `README.md` and
  `docs/licenses.md`.
- `docs/api/depot.md`, the contract of `depot.api`. `README.md`, the docstrings of `depot/__init__.py` and
  `depot/api.py`, `freight/job.py`, `freight`'s `pyproject.toml` and a
  test helper of `wpt` (`apps/wpt/tests/support/corpus_build.py`) point
  to it.
- `docs/depot-web.md`, how the public depot's web app is served: its
  containers, limits and host, with `deploy/depot-web/`. `README.md`,
  `docs/licenses.md` and
  the files of `deploy/depot-web/` point to it.
- What `docs/architecture.md` said of the depot and of the dock (its
  sections "The depot" and "The dock"), to write again in each: the file
  is removed, and it is in the history at commit 2dbab4dc30.
- What `docs/data-selection.md` said of texts, tags and snapshots (its
  sections "Texts", "Tags" and "Snapshots"), to write again in the depot:
  the file is removed, and it is in the history at commit 3619d1edbb.
- The part of `docs/chat-format.md` on how a conversation is recorded
  (from its start to "In a depot"), with the schema of the kind
  `conversation`.
