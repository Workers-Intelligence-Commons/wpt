"""The trained model an order starts from, its `start` (docs/training.md,
"Starting from a model"): found and checked before any step runs.

An order's `start` names a model folder by its name and the sha256 of its
weights file, model.safetensors. The folder is found on the dock, under
models/<name>/ (wpt.models), or in a local folder `wpt train --start`
gives; either way its weights file must have that sha256, and the folder
must hold config.json, provenance.json, CREDITS and its vocabulary
(vocabulary.json, or tokenizer.json in a folder written before it). The
weights are never read here: the gpu worker loads them, from the dock's
key or the local file, checked against the sha256.

    find(section, dock, folder=None)   the Start the order's section names, read from folder or the dock
    check(start, order)                the order's model numbers and vocabulary are the start's
    check_corpus(start, record)        the corpus's vocabulary is the start's

Every refusal is StartRefused, its message saying what differs; nothing
has been trained then.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from wpt_model import ModelConfig
from wpt_model.checkpoint import CONFIG_NAME, INDEX_NAME, OLD_TOKENIZER_NAME, SINGLE_NAME, TOKENIZER_NAME
from wpt_model.notice import CREDITS_NAME
from wic_utils.files import sha256_file

from ..models import model_files
from dock import api as dock_api

PROVENANCE = "provenance.json"
VOCABULARIES = (TOKENIZER_NAME, OLD_TOKENIZER_NAME)  # the vocabulary's file, the first the folder holds


class StartRefused(Exception):
    """The order's start cannot be used: missing, not the weights its
    sha256 names, incomplete, or not of the order's architecture or
    vocabulary."""


@dataclass(frozen=True)
class Start:
    """A start model, found and its weights' sha256 checked."""

    model: str  # its name, the order's start.model
    sha256: str  # its weights file's
    where: str  # where it was found, for messages and the run's record
    config: dict  # its config.json
    provenance: dict  # its provenance.json
    credits: str  # its CREDITS
    vocabulary: str  # the sha256 of its vocabulary file
    weights: dict  # its weights file: {"key", "sha256"} on the dock, or {"path", "sha256"} of a local file

    def about(self) -> dict:
        """What the provenance.json of a model trained from it says of it."""
        return {"model": self.model, "sha256": self.sha256, "provenance": self.provenance}


def find(section: dict, dock: str, folder=None) -> Start:
    """The start the order's section ({"model", "sha256"}) names: the local
    model folder `folder` when given, else the dock's models/<model>/.
    StartRefused when it is not there, its weights file has another sha256
    (or is split into several files), or a file it needs is missing."""
    name, sha256 = section["model"], section["sha256"]
    if folder is not None:
        return _from_folder(name, sha256, Path(folder))
    files = model_files(dock, name)
    if files is None:
        raise StartRefused(f"the order starts from the model {name}, which the dock {dock} does not hold under "
                           f"models/{name}/: put it there, or give its folder with --start FOLDER")
    where = f"the dock's models/{name}/"
    if INDEX_NAME in files:
        raise StartRefused(f"the start model {name} in {where} splits its weights into several files: a start is "
                           f"one weights file, {SINGLE_NAME}")
    weights = files.get(SINGLE_NAME)
    _same_weights(name, where, sha256, weights["sha256"] if weights else None)

    def read(path) -> bytes | None:
        entry = files.get(path)
        return None if entry is None else dock_api.fetch(dock, entry["key"], entry["sha256"])

    vocabulary = next((files[path]["sha256"] for path in VOCABULARIES if path in files), None)
    return _made(name, sha256, where, read, vocabulary, {"key": weights["key"], "sha256": weights["sha256"]})


def _from_folder(name, sha256, folder: Path) -> Start:
    where = str(folder)
    if not folder.is_dir():
        raise StartRefused(f"--start {folder}: no such folder")
    if (folder / INDEX_NAME).exists():
        raise StartRefused(f"the start model in {where} splits its weights into several files: a start is one "
                           f"weights file, {SINGLE_NAME}")
    path = folder / SINGLE_NAME
    _same_weights(name, where, sha256, sha256_file(path) if path.is_file() else None)

    def read(relative) -> bytes | None:
        found = folder / relative
        return found.read_bytes() if found.is_file() else None

    vocabulary = next((sha256_file(folder / one) for one in VOCABULARIES if (folder / one).is_file()), None)
    return _made(name, sha256, where, read, vocabulary, {"path": str(path), "sha256": sha256})


def _same_weights(name, where, wanted, found):
    if found is None:
        raise StartRefused(f"the start model {name} in {where} has no {SINGLE_NAME}")
    if found != wanted:
        raise StartRefused(f"the start model {name} in {where} has the weights {SINGLE_NAME} of sha256 {found}, "
                           f"not the {wanted} the order names in start.sha256")


def _made(name, sha256, where, read, vocabulary, weights) -> Start:
    """The Start, its files read through read(path) (None for a missing one)."""
    found = {path: read(path) for path in (CONFIG_NAME, PROVENANCE, CREDITS_NAME)}
    missing = [path for path, data in found.items() if data is None] + ([] if vocabulary else [TOKENIZER_NAME])
    if missing:
        raise StartRefused(f"the start model {name} in {where} has no {', '.join(missing)}: a start is a whole model "
                           f"folder, whose {CREDITS_NAME} the new model carries forward with the texts it learned "
                           "from")
    return Start(model=name, sha256=sha256, where=where, config=json.loads(found[CONFIG_NAME]),
                 provenance=json.loads(found[PROVENANCE]), credits=found[CREDITS_NAME].decode("utf-8"),
                 vocabulary=vocabulary, weights=weights)


def check(start: Start, order: dict):
    """StartRefused when the order's architecture is not the start's: each
    number of its `model` part, and the vocabulary's size, is config.json's
    (the context, block_size, aside: no weight depends on it), or when its
    vocabulary is not the start's file: a data part names it by its
    sha256, which is the start's vocabulary file's."""
    vocabulary = order["data"]["vocabulary"]
    try:
        theirs = ModelConfig(**start.config).numbers()
    except TypeError as error:
        raise StartRefused(f"the start model {start.model} in {start.where}: its {CONFIG_NAME} is not a model's "
                           f"numbers ({error})") from None
    ours = ModelConfig(vocab_size=vocabulary["size"], block_size=theirs["block_size"], **order["model"]).numbers()
    differ = [f"{key} {theirs.get(key)!r} in the start, {ours.get(key)!r} in the order"
              for key in sorted(set(ours) | set(theirs)) if key != "block_size" and ours.get(key) != theirs.get(key)]
    if differ:
        raise StartRefused(f"the order's architecture is not the one of its start model {start.model} "
                           f"({start.where}, {CONFIG_NAME}): {'; '.join(differ)}; the order's model numbers and "
                           "vocabulary size are the start's")
    named = vocabulary.get("sha256")
    if named != start.vocabulary:
        said = f"names the vocabulary {named}" if named else "learns its vocabulary"
        raise StartRefused(f"the order {said}, and its start model {start.model} ({start.where}) was trained with "
                           f"the vocabulary {start.vocabulary}: an order that starts from a model names that "
                           "model's vocabulary by its sha256")


def check_corpus(start: Start, record: dict):
    """StartRefused when the corpus's tokens are not of the start's vocabulary."""
    found = record["tokenizer"]["vocabulary"]["sha256"]
    if found != start.vocabulary:
        raise StartRefused(f"corpus {record['id']} is made into tokens of the vocabulary {found}, and the start "
                           f"model {start.model} ({start.where}) was trained with {start.vocabulary}")
