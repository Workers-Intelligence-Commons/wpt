"""An unfinished run the code from before the services were separated left,
continued by today's.

A checkpoint and a kept step are named by their step's fingerprint, which
covers the code that trained it (wpt.train.fingerprints), so a change of the
code ends every unfinished run. The change that moved WPT's tools and made
the dock and the freight services of their own trains as the code before it
did, and must end none: with --resume, a run that code left is continued
under the fingerprints it gave its steps.

Only a commit that still holds the package that change removed (BEFORE)
counts as that code. Any later change of the code ends a run as it always
did.

    as_left(run, code)   (the code whose fingerprints the run's steps take, those fingerprints)
"""

import dataclasses
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wpt_services import dock as dock_api
from wpt_services.errors import MissingFile
from wpt_training import load_state
from wpt_utils.programs import MissingTool, code_name, program
from wpt_utils.lines import WARNING

BEFORE = "packages/wic-utils/pyproject.toml"  # a file every commit before the separation holds, and none after
BUILT_IN = "packages/wpt-training/src/"  # where a built-in file of a step (Plugin.file) lies in the checkout
READERS = 16  # records read at once


def _git(*command) -> bytes | None:
    """What git prints in this checkout; None when it fails."""
    try:
        return subprocess.run([program("git"), "-C", str(Path(__file__).parent), *command], capture_output=True,
                              check=True).stdout
    except (MissingTool, OSError, subprocess.CalledProcessError):
        return None


def _file(commit: str, path: str) -> bytes | None:
    return _git("show", f"{commit}:{path}")


def _codes(run) -> list[dict]:
    """The codes from before the separation that ran this order, the last first, each once."""
    def start(folder) -> dict | None:
        try:
            return json.loads(dock_api.read_record(run.dock, folder, "start.json"))
        except (MissingFile, ValueError):
            return None

    folders = [one for one in dock_api.record_folders(run.dock) if "-wpt-train-" in one]
    with ThreadPoolExecutor(READERS) as pool:
        starts = [one for one in pool.map(start, reversed(folders)) if one is not None]
    found, known = [], {}
    for one in starts:
        code = one.get("code")
        if (one.get("inputs") or {}).get("order") != run.args.order or not isinstance(code, dict) \
                or not code.get("commit") or code in found:
            continue
        commit = code["commit"]
        if commit not in known:
            known[commit] = _file(commit, BEFORE) is not None
        if known[commit]:
            found.append(code)
    return found


def _steps(steps, commit: str) -> list:
    """The steps, each built-in file under the sha256 it had at that commit."""
    def then(plugin):
        text = None if plugin.given is not None else _file(commit, BUILT_IN + plugin.file)
        return plugin if text is None else dataclasses.replace(plugin, sha256=hashlib.sha256(text).hexdigest())

    return [dataclasses.replace(step, **{name: then(getattr(step, name))
                                         for name in ("plugin", "method", "environment", "optimizer")})
            for step in steps]


def _identity(run) -> str | None:
    """The fingerprint of the step the run's checkpoint is of, None without a checkpoint."""
    state, path = run.checkpoint_state(), run.checkpoint_file()
    if state is not None:
        found = run.fetched(state, ("signature",))
    elif path is not None:
        found = load_state(path, only=("signature",))
    else:
        return None
    return (found.get("signature") or {}).get("identity")


def as_left(run, code: dict) -> tuple[dict, list[str]]:
    """What the steps of a run are named by: today's code, unless the run is resumed, what it left is not today's
    code's, and a code from before the separation left it."""
    marks = run.fingerprints(code)
    if not run.args.resume:
        return code, marks
    identity = _identity(run)
    if identity in marks or (identity is None and run.results.found(marks[0]) is not None):
        return code, marks
    for earlier in _codes(run):
        theirs = run.fingerprints(earlier, _steps(run.steps, earlier["commit"]))
        if identity in theirs or (identity is None and run.results.found(theirs[0]) is not None):
            run.log(f"this run was left by the code {code_name(earlier)}, from before the dock and the freight were "
                    f"services of their own: the code {code_name(code)} continues it under the names its steps had",
                    WARNING)
            return earlier, theirs
    return code, marks
