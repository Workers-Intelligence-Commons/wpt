"""Save and load a WPT model as a model folder, in the Hugging Face layout:

    config.json                          the model's numbers (ModelConfig)
    model.safetensors                    all weights, when not split
    model-00001-of-00003.safetensors     or one file per shard,
    model.safetensors.index.json         plus an index: tensor name -> shard file
    vocabulary.json                      the vocabulary the model was trained with
    drafter/                             its drafter for speculative decoding (drafter.py)
    LICENSE, NOTICE, README.md           license documents and model card (notice.py)

safetensors stores only tensors, so loading never runs code (unlike torch.load).
Every weight file's header names the tokenizer (`tokenizer`, such as
"classics version 1") and the sha256 of vocabulary.json (`tokenizer_sha256`),
so a model never runs with another vocabulary than its own: load_tokenizer
refuses a vocabulary.json that does not match (TokenizerMismatch). The name
is the vocabulary deliveries' own, and leaves tokenizer.json, the name Hugging
Face tools open as their own format, to an export in that format. A folder
that holds its vocabulary as tokenizer.json (OLD_TOKENIZER_NAME) loads: with no
vocabulary.json, load_tokenizer reads that file, under the same check.

A model and its drafter are one unit, with separate weights: load_model
refuses a folder whose drafter is missing, or whose drafter's provenance
names other weights than the folder's (their sha256, weight_hashes), as
DrafterMismatch: wpt train writes the drafter with the weights it was
trained against. The one folder without a drafter that loads is one that
says it has none: wpt train --no-drafter writes `"drafter": false` among
the options of its provenance.json (saved_without_drafter); the model then
writes alone, without speculative decoding.
"""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from wic_utils.files import sha256_file

from .config import ModelConfig
from .model import WPT
from .store import FILE as STORE_FILE
from .notice import DRAFTER_NAME

CONFIG_NAME = "config.json"
SINGLE_NAME = "model.safetensors"
INDEX_NAME = "model.safetensors.index.json"
TOKENIZER_NAME = "vocabulary.json"
OLD_TOKENIZER_NAME = "tokenizer.json"  # the vocabulary of a folder that holds no TOKENIZER_NAME
METADATA = {"format": "pt"}


class DrafterMismatch(ValueError):
    """The model folder has no drafter, or its drafter was trained against
    other weights than the folder's."""


class TokenizerMismatch(ValueError):
    """vocabulary.json is missing or is not the vocabulary named in the
    weight files' headers (or the headers name none, or disagree)."""


def save_model(model: WPT, directory, tokenizer: bytes, tokenizer_name: str, max_shard_bytes=None, metadata=None):
    """Write the model folder. Replaces any model already saved there.

    tokenizer: the vocabulary file's bytes, written as vocabulary.json and
    named in every weight file's header with tokenizer_name.
    metadata: other text entries added to the header of every weight file
    (for example notice.WEIGHT_METADATA).

    config.json is written last, so a save that fails midway leaves a folder
    that load_model refuses instead of one that loads mismatched weights.

    max_shard_bytes=None writes one file; otherwise tensors are packed in order
    into files of at most that size (a single larger tensor gets its own file).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _remove_model(directory)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    stored = {k: state.pop(k) for k in [k for k in state if k.startswith("store.")]}  # its own file, in storage
    metadata = {**(metadata or {}), "tokenizer": tokenizer_name,
                "tokenizer_sha256": hashlib.sha256(tokenizer).hexdigest(), **METADATA}
    (directory / TOKENIZER_NAME).write_bytes(tokenizer)
    (directory / STORE_FILE).unlink(missing_ok=True)
    if stored:
        (directory / STORE_FILE).parent.mkdir(exist_ok=True)
        save_file(stored, directory / STORE_FILE, metadata=metadata)

    shards = _split(state, max_shard_bytes)
    if len(shards) == 1:
        save_file(shards[0], directory / SINGLE_NAME, metadata=metadata)
    else:
        _save_shards(shards, state, directory, metadata)
    model.config.save(directory / CONFIG_NAME)


def _save_shards(shards, state, directory, metadata):
    weight_map = {}
    for i, shard in enumerate(shards, start=1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, directory / name, metadata=metadata)
        weight_map.update({key: name for key in shard})
    index = {
        "metadata": {"total_size": sum(_nbytes(t) for t in state.values())},
        "weight_map": weight_map,
    }
    (directory / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_model(directory, device="cpu") -> WPT:
    """Rebuild the model from config.json and load its weights, split or
    not; DrafterMismatch when its drafter is missing or was trained against
    other weights (check_drafter). A model trained with rebalance loads
    with its scales folded into its weights (WPT.merge_scales): the same
    function, plain weights."""
    directory = Path(directory)
    check_drafter(directory)
    config = ModelConfig.load(directory / CONFIG_NAME)
    state = {}
    for name in weight_files(directory):
        state.update(load_file(directory / name))
    model = WPT(config)
    model.load_state_dict(state)
    model.merge_scales()
    return model.to(device)


def saved_without_drafter(directory) -> bool:
    """Whether wpt train saved the folder without a drafter (--no-drafter),
    as its provenance.json says."""
    try:
        provenance = json.loads((Path(directory) / "provenance.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    return isinstance(provenance, dict) and (provenance.get("options") or {}).get("drafter") is False


def check_drafter(directory) -> bool:
    """True when the folder holds a drafter (drafter/) whose provenance
    names the folder's weights, by their sha256, as those it was trained
    against; False when it holds none and says so
    (saved_without_drafter); DrafterMismatch otherwise."""
    directory = Path(directory)
    drafter = directory / DRAFTER_NAME
    if not drafter.exists() and saved_without_drafter(directory):
        return False
    try:
        provenance = json.loads((drafter / "provenance.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DrafterMismatch(f"{directory}: no drafter ({DRAFTER_NAME}/); a model folder holds the drafter "
                              "wpt train trained for its weights") from None
    if not (drafter / CONFIG_NAME).exists():
        raise DrafterMismatch(f"{directory}: its drafter ({DRAFTER_NAME}/) was not saved whole")
    trained = (provenance.get("target") or {}).get("weights")
    weights = {name: digest for name, digest in weight_hashes(directory).items() if name != STORE_FILE}
    if trained != weights:  # a store built after training changes nothing the drafter reads
        raise DrafterMismatch(f"{directory}: its drafter was trained against weights {trained}, the folder holds "
                              f"{weights}; train the model again to train its drafter")
    return True


def tokenizer_identity(directory) -> tuple[str, str]:
    """(tokenizer name, sha256 of vocabulary.json) as the weight files' headers name them."""
    directory = Path(directory)
    found = set()
    for name in weight_files(directory):
        with safe_open(directory / name, framework="pt") as weights:
            header = weights.metadata() or {}
        found.add((header.get("tokenizer"), header.get("tokenizer_sha256")))
    if len(found) != 1 or None in next(iter(found)):
        raise TokenizerMismatch(f"{directory}: the weight files name no single tokenizer ({sorted(found, key=str)}); "
                                "this folder was written before tokenizers were named, so train it again")
    return next(iter(found))


def load_tokenizer(directory) -> bytes:
    """The bytes of vocabulary.json (in a folder without it, of OLD_TOKENIZER_NAME), only when they are the
    vocabulary the weights name."""
    directory = Path(directory)
    name, expected = tokenizer_identity(directory)
    file = TOKENIZER_NAME if (directory / TOKENIZER_NAME).exists() else OLD_TOKENIZER_NAME
    try:
        data = (directory / file).read_bytes()
    except FileNotFoundError:
        raise TokenizerMismatch(f"{directory}: no {TOKENIZER_NAME}; the weights need tokenizer {name}") from None
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise TokenizerMismatch(f"{directory}: {file} has sha256 {actual}, but the weights were trained "
                                f"with tokenizer {name}, sha256 {expected}")
    return data


def weight_files(directory) -> list[str]:
    """The names of a model folder's weight files, sorted: model.safetensors,
    or the shards its index names, then its store's file when it has one
    (store.FILE). What "the weights" of a folder are, wherever they are
    hashed or read."""
    directory = Path(directory)
    index_path = directory / INDEX_NAME
    store = [STORE_FILE] if (directory / STORE_FILE).exists() else []
    if index_path.exists():
        return sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values())) + store
    return [SINGLE_NAME] + store


def weight_hashes(directory) -> dict[str, str]:
    """{name: sha256} of each of weight_files(directory), hashed as the dock
    hashes files (wic_utils.files), so that every command names the same weights alike.
    OSError when one cannot be read."""
    directory = Path(directory)
    return {name: sha256_file(directory / name) for name in weight_files(directory)}


def _split(state, max_shard_bytes):
    if max_shard_bytes is None:
        return [state]
    shards, current, size = [], {}, 0
    for key, tensor in state.items():
        n = _nbytes(tensor)
        if current and size + n > max_shard_bytes:
            shards.append(current)
            current, size = {}, 0
        current[key] = tensor
        size += n
    shards.append(current)
    return shards


def _nbytes(tensor: torch.Tensor):
    return tensor.numel() * tensor.element_size()


def _remove_model(directory: Path):
    for path in directory.glob("model*.safetensors"):
        path.unlink()
    (directory / INDEX_NAME).unlink(missing_ok=True)
    (directory / CONFIG_NAME).unlink(missing_ok=True)
    (directory / TOKENIZER_NAME).unlink(missing_ok=True)
    (directory / OLD_TOKENIZER_NAME).unlink(missing_ok=True)
