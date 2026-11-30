---
name: wpt-tests
description: Use before writing, changing, running or judging a test in WPT (any file under packages/*/tests or apps/*/tests, a conftest.py, a fixture), before deciding whether a change needs a test, when a test is slow, flaky or fails, and when reading the result of pytest or ci/tests.py.
---

# Tests in WPT

The general `tests` skill says when a test is worth writing. This one says
how that works here. CONTRIBUTING.md, "Code", and docs/architecture.md,
"Checks", hold the rules; read them before changing how the tests run.

## What a test checks

A test checks WPT's own logic and contracts: what a command, a part's `api`,
a training step or the model promises, through the code that keeps the
promise. It never checks another program: that PyTorch computes a softmax,
that apt honours a pin, that SQLite keeps a transaction, that Docker
removes a container, that a library parses its format. When WPT depends on
such a behaviour, a by-hand check beside the tests, a file pytest does not
collect (no `test_` prefix), checks it, run after a change of that program
or of how WPT uses it: `packages/wpt-agent/tests/check_image_lock.py` is the
model, and docs/architecture.md, "Checks", names it. It sits beside the
tests rather than under `scripts/` when it builds a throwaway repository,
since only the service layers and the tests may write under `data/`.

A test asks whether the code works, never whether it works well: a trained
part beating a simple one is a question for `wpt eval`.

Before adding a test, find the one that already goes through the same code
to the same result. An end-to-end run of `wpt train` that checks what a
unit test of the runner, the step or the model already checks adds minutes
and nothing else; an end-to-end test checks what only the whole path shows
(the command's exit code, the folder, the record, a resume, what crosses
between processes).

## The boundaries and their fakes

The code that talks to the outside is faked at its boundary, and the logic
on our side of it runs for real:

- Docker and apt: `wpt_agent.images` through its `_docker`, `_build`,
  `_installed` and `docker_has`, as `apps/wpt/tests/agent/test_images.py`
  does. A test that must run something in a container takes the `image`
  fixture (a plain `ubuntu:24.04`), never an image it locks and builds.
  Only the tests marked `image_build` build WPT's own images, to check
  what those images hold.
- The dock: a local folder, the `dock` fixture (a URL in the test's
  folder); S3 through the `s3` fixture of `apps/wpt/tests/conftest.py`
  (moto, inside the test process).
- The depot: a new SQLite file in the test's folder (`make_depot`, or the
  depot of `built`); a depot served over HTTP through `serve`.
- The freight: a real queue in the test's folder (`FREIGHT_HOME`), the
  sandbox the machine offers (`freight_sandbox`, `bwrap_confines`).
- Rentals: a fake provider (`Fake` in `apps/wpt/tests/manager/test_rentals.py`)
  and a fake `sky` command; no provider is ever called.
- GPUs: none. Workers and their processes run on the CPU; a test of a
  GPU-only path skips without one.
- The network: nothing outside the machine. Servers listen on 127.0.0.1.

## Sizes

- A model in a test is the smallest that still has every part the claim
  needs: `TINY_MODEL` of `apps/wpt/tests/conftest.py` (d_model 16, one
  layer of each kind), or a `ModelConfig` of the same order in a package's
  tests.
- A training run is one or a few updates of a few windows of 16 tokens
  (`ONE_STEP`, `one_stage(updates)`), and the drafter is `TINY_DRAFTER`.
  More updates only where the claim needs them: a stage boundary, a
  checkpoint between two updates, a resume.
- A run in a test trains no drafter: `built` and `trained` set
  `WPT_DRAFTER=0`, which saves seconds a run. A test whose claim involves
  the drafter (its training, the checkpoint just before it, a resume after
  it fails, `--scheduler-costs`, a folder or record that reads it) is
  marked `@pytest.mark.drafter`, or passes `--drafter` to the one run
  whose drafter it reads. The model `trained` gives has its drafter.
- The validation reads `eval_batches` batches of windows (20 in
  `ONE_STEP`). With long windows (a task's opening needs 1024 tokens), set
  `"eval_batches": 1` unless the claim is about the validation: twenty
  batches of long windows take most of a run on the CPU.
- Each `wpt train` costs seconds whatever its size: the gpu worker's
  process and its imports, the saving, and the drafter when it trains one. A test that needs a
  trained model and changes nothing in it takes `trained`; a test that
  checks a rule of a function `wpt train` calls (how a folder is replaced,
  how a checkpoint is named) calls that function with fakes around it,
  and keeps an end-to-end run only for what crosses the whole command.
- A comparison of two routes (kernels against the formula, two processes
  against one, a resume against a run never stopped, segments against the
  whole window) is a contract: it stays, at the smallest size where both
  routes still differ in what they do.
- A limit in seconds stands far above what the thing takes; a test waits
  for the thing to happen, never for a time.

## Shared fixtures

The root `conftest.py`: `on_the_cpu` (programs a test starts see no GPU:
bit-for-bit comparisons of two trainings, several processes of one
training), `docker_runs` and `image`, `routing` (how two passes may differ
in routing), `dock`, `otlp_backend`; `fresh_docks` runs for every test.

`apps/wpt/tests/conftest.py`: `built` (a depot of 16 stories, its snapshot
`d`, its corpus, the order `d:s` and the helpers `order`, `snapshot`,
`sized`, `records`), `trained` (a model trained by `d:s` on the freight's
deliveries, as a person makes one: trained once per test process and
form, each test getting its own copy of the whole folder, so it may change
what it reads), `s3`, `worker_port`,
`freight_sandbox`. `apps/wpt/tests/support/` holds `corpus_build` (the
reference build the freight's corpora are compared with), `corpus_room`
and `dock_files`.

Packages: `make_depot`, `me` and `serve` (packages/depot,
apps/wpt/tests/freight), `freight` (packages/freight), `dataset`
(packages/wpt-training).

Use them before writing a setup of your own, and keep their interface when
you change one: many files reach them.

## What may be slow, and why

A test may take seconds when the contract it checks lives only in the slow
path: a real `wpt train` (the command, its folder, its record, a resume),
two processes or two gpu workers against one, a real container for the
sandbox's limits, a real build of WPT's own agent image. Everything else
is fast, and a slow test whose slowness serves nothing it checks is a bug:
a model too big, more updates than the claim needs, a sleep, a real
subprocess where a function call would do, the network.

## Running tests while you work

```sh
uv run pytest apps/wpt/tests/train/test_train.py::test_name    # one test, in this process (uses the GPU)
uv run pytest packages/depot -n 8                                # one package, in parallel
HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= uv run pytest -n 8    # everything, GPU hidden
uv run ci/tests.py [--cpu]                                       # what testmon chooses for this change
```

`ci/tests.py` (and `ci/all.py`) runs only the tests whose lines changed,
from pytest-testmon's record in the user's cache folder; a change to a
file Python coverage cannot see (a schema, a Rust file, `pyproject.toml`,
`uv.lock`) runs everything. The tests marked `image_build` run apart: with
`--all`, or when the change touches image code. `--cpu` adds CI's
software conditions (GPU hidden, Triton blocked). A plain `uv run pytest`
runs every test, the image builds included.

## Reading the result

Read pytest's last line, never the dots: `N failed, M passed, K skipped,
E errors in T s`. An error is a test that did not run (a missing module, a
fixture that failed) and counts as a failure; a collection error leaves
whole files out of the counts. A skip is not a pass: `-rs` prints why
each was skipped, and a skip that hides the claim (no Docker, no GPU) is
said in the report. `ci/tests.py` and each part of `ci/all.py` end with `passed  tests in T`
or `FAILED  tests in T`; `ci/all.py` lists every part's line again at the
end and exits with 1 when one failed. `--durations=20` lists the slowest
tests, setup and call apart: a slow setup is a fixture to share.
