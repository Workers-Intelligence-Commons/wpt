"""The precision a model is used at: how many bits each of its weights
holds once it is shipped, recorded in its folder's precision.json.

    {"body": 4, "tables": 16}

Two groups. "tables" holds the vocabulary tables, every parameter with a
dimension of vocab_size: the embedding and the output head, or their one
tied table, its rows held in bands with table_bands (wpt_model.bands:
every band's rows, their projections in the body). "body" holds every other parameter. A folder without the file
is used at 16 bits everywhere.

    read(folder)            the folder's precision, checked
    bytes_of(bits)          the bytes of one weight at these bits
    tables(model)           the names of the model's table parameters
    quantized(model, precision)
                            the model's weights rounded to its precision, in place

A weight under 16 bits is stored as an integer of that many bits and one
scale per row: each matrix row (each output of a linear layer, each token
of a table) is rounded to the nearest of 2^(bits−1) − 1 steps on each side
of zero, its scale the row's largest magnitude. Vectors (norms, gates,
biases) stay at 16 bits whatever the group says: they are a small share of
any model.

Only wpt eval rounds the weights to the precision: wpt chat loads them as
stored, and training does not know the precision the model will ship at.
"""

import json
from pathlib import Path

import torch

FILE = "precision.json"
GROUPS = ("body", "tables")
FULL = 16
ALLOWED = (2, 3, 4, 5, 6, 8, FULL)


def read(folder) -> dict:
    """{group: bits} of the folder, FULL for every group without precision.json; ValueError on a file that names
    another group or bits outside ALLOWED."""
    path = Path(folder) / FILE
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(found, dict) or set(found) - set(GROUPS):
        raise ValueError(f"{path}: the groups are {', '.join(GROUPS)}, found {found!r}")
    precision = {group: found.get(group, FULL) for group in GROUPS}
    for group, bits in precision.items():
        if bits not in ALLOWED:
            raise ValueError(f"{path}: {group} at {bits!r} bits; the bits a weight may hold are "
                             f"{', '.join(map(str, ALLOWED))}")
    return precision


def bytes_of(bits: int) -> float:
    return bits / 8


def tables(model) -> set[str]:
    """The names of the parameters of model (a WPT) with a dimension of its vocabulary's size, and with
    table_bands, those of every band's rows."""
    size, rows = model.config.vocab_size, {id(one) for one in model.band_rows()}
    if rows:
        rows.add(id(model.head.parametrizations.weight.original))  # band 0's
    return {name for name, weight in model.named_parameters() if size in weight.shape or id(weight) in rows}


@torch.no_grad()
def quantized(model, precision: dict):
    """model, its matrices rounded in place to the bits of their group in precision (read's form; a group it
    leaves out is at FULL bits), each row to its own scale; the vectors and a group at FULL bits are left as
    they are."""
    precision = {group: precision.get(group, FULL) for group in GROUPS}
    if all(precision[group] == FULL for group in GROUPS):
        return model
    named = tables(model)
    for name, weight in model.named_parameters():
        bits = precision["tables" if name in named else "body"]
        if bits == FULL or weight.dim() < 2:
            continue
        rows = weight.reshape(weight.shape[0], -1).float()
        steps = 2 ** (bits - 1) - 1
        scale = rows.abs().amax(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / steps
        weight.copy_(((rows / scale).round().clamp(-steps, steps) * scale).reshape(weight.shape).to(weight.dtype))
    return model
