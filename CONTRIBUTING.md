# Contributing

Thank you for helping. This repository holds the code, the model orders
and the documentation of WPT. The data lives in depots: adding data and
deciding on it happens in a depot, and the public depot,
https://depot.workers-intelligence-commons.org, explains how on its help
page.

## Every commit: sign off (DCO)

Every commit carries a `Signed-off-by` line with your name and email, added
by `git commit -s`. By it you certify the
[Developer Certificate of Origin](https://developercertificate.org/): you
have the right to submit the change under the project's license. CI refuses
commits without it.

## Issues and pull requests

Open an issue from one of the forms in
[.github/ISSUE_TEMPLATE](.github/ISSUE_TEMPLATE): **Bug**, **Enhancement**
and **Model behavior**. Each form asks for the part concerned, and adds
the label of its kind and of that part. The Bug and Enhancement forms
also ask for the commit, the exact command, the order, the corpus id and
the weights' sha256, the run record's folder, and your system, GPU and
PyTorch build. A blank issue stays possible. For a security problem, use
the repository's **Security** tab, **Report a vulnerability**, and never
post personal details in a public issue.

The parts a form offers and the area labels of
[.github/workflows/area-label.yml](.github/workflows/area-label.yml) are
the same words: change them together.

A pull request starts from
[.github/pull_request_template.md](.github/pull_request_template.md): what
the change does, the part it touches, and the checks the template lists.

## Data, models and generated text

An erasure is asked for on the depot that holds the data: on the public
depot, at https://depot.workers-intelligence-commons.org/#/erasures.

No output of another company's model enters the data or the training.
What WPT's own models and AI assistants may do is in
[docs/licenses.md](docs/licenses.md), "No distillation from another
company's model".

## Writing about the project

The repository describes only its current state: the documentation, the
skills (`.agents/skills/`), code comments and docstrings, and order
notes say what is true now and why, never when it was decided or what it
was before. A change may break compatibility with what came before; the
text then describes the new state alone, and the old one stays only in
git's history. No text holds a decision's date, a "(maintainer's
decision)" tag (only "maintainer's decision alone" stays, for a license
choice with no outside ruling) or an account of earlier versions. Rules
are general: they name no source and no example, so they hold for any
number of texts. Dates that belong to the content stay, such as an
author's death date.

## Code

```sh
uv run scripts/setup.py      # once per machine: installs the right PyTorch build
uv run ci/all.py             # the checks your change touches, before you push
uv run ci/all.py --all       # every check, whatever changed
uv run ci/all.py --cpu       # with the software conditions of CI: every GPU hidden, Triton blocked
uv run ci/tests.py           # one part: lock, tests, service_tests, rust, data or commits
```

`ci/all.py` is what CI runs too: the tests, the Rust tests, the orders'
check, and the checks on your commits. Only what your change touches
runs, and the commits check always runs, on what a push would send. A
green run here is no promise of a green CI: `--cpu` matches CI's
software, and only CI shows the timing of its 4 cores.

A test checks that WPT's own code works, never that a method is a good
idea: that is a question for an evaluation (`wpt eval`). The skill
[.agents/skills/wpt-tests/SKILL.md](.agents/skills/wpt-tests/SKILL.md)
says how to write, run and read the tests.
