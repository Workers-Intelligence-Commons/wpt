---
name: wpt-tests
description: Use before writing, changing, running or judging a test in WPT (any file under packages/*/tests or apps/*/tests, a conftest.py, a fixture), before deciding whether a change needs a test, when a test is slow, flaky or fails, and when reading the result of pytest or ci/tests.py.
---

# Tests in WPT

## What a test checks

A test checks WPT's own logic and contracts: what a command, a part's `api`,
a training step or the model promises. It never checks another program
(PyTorch, SQLite, Docker, apt, a library). When WPT depends on such a
behavior, a by-hand check beside the tests, a file pytest does not collect,
checks it after a change of that program: `check_image_lock.py` in
`packages/wpt-agent/tests` is the model.

A test asks whether the code works, never whether it works well: that is a
question for `wpt eval`.

Before adding a test, find the one that already goes through the same code
to the same result. An end-to-end test checks only what the whole path
shows: the exit code, the folder, the record, a resume, what crosses
between processes.

## Fake the outside, run our side

The code that talks to the outside is faked at its boundary, and the logic
on our side of it runs for real. No test reaches the network, a cloud
provider or a GPU it needs to pass. Fakes and shared setups already exist
in the `conftest.py` files: use them before writing your own, and keep
their interface when you change one.

The depot, the dock and the freight are not faked: a test runs the real
services, each started by its command on a free port, in the test's own
folder (`packages/wpt-services/tests/support/services.py`), and reaches them
over HTTP or by their commands. Never import a module of theirs. The one
download is the wheels the freight's jobs install, fetched once per machine
and kept in the user's cache folder.

A test never writes into the real dock or user settings: it points them at
its own folder.

## Small and fast

- A model is the smallest that still has every part the claim needs. A
  training run is one or a few updates, more only where the claim needs
  them.
- A comparison of two routes (kernels against the formula, two processes
  against one, a resume against a run never stopped) is a contract: it
  stays, at the smallest size where both routes still differ.
- A test may be slow only when what it checks lives only in the slow path.
  Any other slowness is a bug: a model too big, too many updates, a sleep,
  a subprocess where a call would do.
- A test waits for the thing to happen, never for a time, and a limit in
  seconds stands far above what the thing takes.
- The tests see no GPU: their models are too small for one to help, and
  each would pay its start. `WPT_TEST_GPU=1` gives a serial run the
  machine's GPUs, for a test that is skipped without one or to check a
  change on a GPU.
- A test passes alone and under pytest-xdist. One that compares two
  trainings bit for bit, or runs several processes of one training, takes
  `on_the_cpu`.

## Reading the result

Read pytest's last line, never the dots. An error is a test that did not
run, and counts as a failure. A skip is not a pass: a skip that hides the
claim (no Docker, no GPU) is said in the report.
