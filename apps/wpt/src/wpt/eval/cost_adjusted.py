"""The cost-adjusted score of a model folder: its bits per byte on the
written fixed texts with its size and its training compute counted, so
that two pretrainings compare once a bigger model's advantage of being
bigger is paid for (docs/evaluation.md, "The cost-adjusted score").

    score = bits per byte + FOOTPRINT_WEIGHT x log2(usage footprint) + COMPUTE_WEIGHT x log2(training compute)

Lower is better. Only differences between two models mean something: a
model beats another when its gain in bits per byte pays for its extra
size, FOOTPRINT_WEIGHT per doubling of the usage footprint and
COMPUTE_WEIGHT per doubling of the training compute.

    combined(bits_per_byte, footprint, compute)   the score and its three terms
    usage_footprint(model, stored, precision)
                                 what running the model takes, in bytes, from its numbers (config.json),
                                 its store's bytes and the bits of its weights (precision.json)
    training_compute(provenance) the FLOPs that trained the model, its start models' included
    of_folder(folder)            the score of a model folder, or why it has none
    gap(model, reference, bits_per_byte_gap, error)
                                 the paired difference of two folders' scores, its error the bits per byte gap's

The usage footprint is the geometric mean of the bytes held in memory at
use (every parameter, the vocabulary and Engram tables included:
wpt_orders.counts.parameters) and the bytes one token reads (those of
counts.active_parameters, the routed experts it reaches only, plus the
output head's rows, counts.table_rows, which every generated token reads),
so doubling both doubles it. With table_bands the rows held and read are
the bands' (wpt_model.bands), as a banded head computes its scores; the
model of this code makes the whole table from them at each read. Each parameter counts the bytes of its group's bits at use
(wpt_model.precision: the vocabulary tables, and the body); a folder that
records no precision is used at 16 bits, two bytes a parameter. The
drafter, which only speeds writing, is not counted.

Memory comes in two tiers. Memory is what the device computes from: a
GPU's memory, or on a device of unified memory (a phone, many laptops) the
one memory the processors share; system memory is counted here too, since
on unified memory it is the same memory. Storage is a disk or flash, read
by a few lookups per token rather than streamed through compute: a model
folder's `store/` holds what the model reads that way. A byte of storage
counts STORAGE_RATE of a byte of memory, so a store adds stored x
STORAGE_RATE to the bytes held and nothing to those one token reads: a
store small beside the model costs little, and one far larger than the
model costs as a larger model would.

The training compute is each training step's FLOPs, over the model and
each start model it was trained from (wpt_model.provenance.lineage): the
step's own count when its provenance records one (`flops`), else its text
windows counted at counts.compute_per_token, the count the next-token
method records, over the updates the step ran itself (a step that
continues the one before counts only the updates after it). A step that
records neither leaves the compute unknown, and the folder gets no score.
"""

import json
import math
from pathlib import Path

from wpt_model import precision as use
from wpt_model.provenance import lineage
from wpt_orders import counts

TEST, SCORE = "fixed_written_texts", "bits_per_byte"  # the quality the score starts from

# Provisional weights, a starting point to recalibrate once several models are measured: bits per byte a model
# must gain to pay for doubling its usage footprint, and for doubling its training compute. The Pocket series
# must run on a small GPU or a CPU, so the footprint weighs most.
FOOTPRINT_WEIGHT = 0.10
COMPUTE_WEIGHT = 0.02
# Provisional too: what a byte of storage costs against a byte of memory, about their prices' ratio.
STORAGE_RATE = 0.01
STORE = "store"  # the model folder's folder of what the model reads from storage


def combined(bits_per_byte: float, footprint: float, compute: float) -> dict:
    """{score, bits_per_byte, footprint_term, compute_term}: the score (module docstring) and the three terms
    it sums."""
    footprint_term = FOOTPRINT_WEIGHT * math.log2(footprint)
    compute_term = COMPUTE_WEIGHT * math.log2(compute)
    return {"score": bits_per_byte + footprint_term + compute_term, "bits_per_byte": bits_per_byte,
            "footprint_term": footprint_term, "compute_term": compute_term}


def usage_footprint(model: dict, stored: int = 0, precision: dict | None = None) -> dict:
    """{held, active, stored, footprint} of the model of these numbers (config.json, vocab_size among them) with
    stored bytes in its store and its weights at precision (wpt_model.precision.read's form, 16 bits everywhere
    by default): the bytes held at use, a store's bytes counted at STORAGE_RATE among them, the bytes one token
    reads, the store's bytes, and the geometric mean of held and active."""
    precision = precision or {group: use.FULL for group in use.GROUPS}
    body, table = (use.bytes_of(precision[group]) for group in ("body", "tables"))
    without, every = counts.parameters(model, model["vocab_size"])
    held = without * body + (every - without) * table + stored * STORAGE_RATE
    active = counts.active_parameters(model) * body + counts.table_rows(model, model["vocab_size"]) * table  # the head
    return {"held": held, "active": active, "stored": stored, "footprint": math.sqrt(held * active)}


def stored_bytes(folder) -> int:
    """The bytes of the files in a model folder's store (STORE), 0 without one."""
    store = Path(folder) / STORE
    return sum(one.stat().st_size for one in store.rglob("*") if one.is_file()) if store.is_dir() else 0


def _step_flops(step: dict, model: dict, before: int) -> int | None:
    """The FLOPs of one step of a provenance's `steps`, before: the updates the step before it ran; None when
    its provenance records neither its FLOPs nor text windows to count them from."""
    if step.get("flops") is not None:
        return step["flops"]
    stages, updates = step.get("stages") or [], step.get("updates")
    if not stages or updates is None or any(one.get("block_size") is None or "last_step" not in one
                                            for one in stages):
        return None
    low = before + 1 if step.get("continues") else 1
    found = 0
    for stage in stages:
        if stage["last_step"] is None:  # never reached
            continue
        ran = min(stage["last_step"], updates) - max(stage["first_step"], low) + 1
        if ran > 0:
            tokens = ran * stage["batch_size"] * stage["block_size"]
            found += tokens * counts.compute_per_token(model, model["vocab_size"], stage["block_size"])
    return found


def training_compute(provenance: dict) -> tuple[int | None, str | None]:
    """(the FLOPs that trained the model and each start model before it, None), or (None, why they are not
    known)."""
    total = 0
    for start, one in lineage(provenance):
        name = "the model" if start is None else f"its start model {start['model']}"
        model = one.get("model") or {}
        if "vocab_size" not in model:
            return None, f"the provenance of {name} names no model numbers"
        if start is not None and not one.get("steps"):
            return None, f"{name} records no training step, so what making it cost is not known"
        before = 0
        for number, step in enumerate(one.get("steps") or [], 1):
            flops = _step_flops(step, model, before)
            if flops is None:
                return None, (f"step {number} of {name} records neither its FLOPs nor text windows to count "
                              "them from")
            total += flops
            before = step.get("updates") or 0
    if not total:
        return None, "its provenance records no training step"
    return total, None


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def of_folder(folder) -> dict:
    """The folder's score: combined's figures with `error` (the bits per byte's), `footprint` (usage_footprint)
    and `compute` (FLOPs); or {"score": None, "reason"} when it cannot have one."""
    folder = Path(folder)
    quality = next((one for one in (_read(folder / "evals" / f"{TEST}.json") or {}).get("scores") or []
                    if one["name"] == SCORE), None)
    if quality is None or quality["value"] is None:
        return {"score": None, "reason": f"no {TEST} result with a {SCORE} score"}
    provenance = _read(folder / "provenance.json") or {}
    model = _read(folder / "config.json") or provenance.get("model")
    if not model or "vocab_size" not in model:
        return {"score": None, "reason": "neither config.json nor the provenance gives the model's numbers"}
    compute, why = training_compute(provenance)
    if compute is None:
        return {"score": None, "reason": f"the training compute is not known: {why}"}
    footprint = usage_footprint(model, stored_bytes(folder), use.read(folder))
    return {**combined(quality["value"], footprint["footprint"], compute), "error": quality["error"],
            "footprint": footprint, "compute": compute}


def gap(model: dict, reference: dict, bits_per_byte_gap: float, error: float | None) -> dict:
    """{gap, error, bits_per_byte, footprint_term, compute_term}: model's score less reference's (of_folder's),
    its bits per byte term the paired gap given, its error that gap's: the size and the compute are counted,
    not sampled."""
    footprint_term = FOOTPRINT_WEIGHT * math.log2(model["footprint"]["footprint"] / reference["footprint"]["footprint"])
    compute_term = COMPUTE_WEIGHT * math.log2(model["compute"] / reference["compute"])
    return {"gap": bits_per_byte_gap + footprint_term + compute_term, "error": error,
            "bits_per_byte": bits_per_byte_gap, "footprint_term": footprint_term, "compute_term": compute_term}
