"""What differs between two model folders without a comparison of their
scores controlling it: the end note of a report with a reference
(docs/evaluation.md, "Comparing two models"), read from both folders
alone: provenance.json, config.json, the training's printed lines and the
results under evals/.

    folder_facts(folder)            what the note compares, read from one folder
    corpus_of(folder)               the id of the corpus the folder's model learned from, None when unnamed
    vocabulary_of(folder)           the sha256 of the folder's vocabulary, None when unnamed
    differences(model, reference)   the note: one entry per thing that differs or is not known
    held_key(source)                what names a result's held-out texts, whatever folder holds them

Each entry is {"kind", "text", "invalid"}: kind names what it is about,
text says it with both values, invalid is true when the comparison itself
means nothing (another corpus, held-out text or vocabulary). Another
corpus leaves comparable only the tests that read the same texts whatever
the corpus (their results' across_corpora), and another vocabulary only
the tests whose scores count bytes, not tokens (across_vocabularies), and
the cost-adjusted score (wpt.eval.cost_adjusted); the entry names them. Nothing is
left out because it is expected: two runs of one order with another seed
differ in their seed, and the note says so.
"""

import json
from pathlib import Path

from wpt_orders import counts

from . import cost_adjusted
from .evals.health import log_lines, stage_starts, training_figures

ROSE = 0.1  # nats the last losses' median may lie above its lowest before the note names it
FEWER = 0.99  # a model that read under this share of the tokens its steps asked for is named
IGNORED_OPTIONS = {"out", "run", "resume", "checkpoint_every", "points_every", "observe_every", "max_restarts",
                   "shard_cache", "stream_shards", "compile_cache", "profile_update", "stop_after_minutes",
                   "stop_after_updates", "drafter", "seed"}
# options of wpt train that change where and how often it writes, never what it computes, and seed, which the
# order's seed in the provenance already shows


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def records(folder: Path) -> dict:
    """{test name: its result record} of the folder's evals/."""
    found = {}
    for path in sorted((folder / "evals").glob("*.json")):
        record = _read(path)
        if isinstance(record, dict) and "name" in record:
            found[record["name"]] = record
    return found


def _stages_tokens(step: dict) -> int:
    return sum(stage["steps"] * stage["batch_size"] * stage["block_size"] for stage in step.get("stages") or [])


def corpus_of(folder) -> str | None:
    """The id of the corpus the model of the folder learned from, None when its provenance names none."""
    return ((_read(Path(folder) / "provenance.json") or {}).get("corpus") or {}).get("id")


def vocabulary_of(folder) -> str | None:
    """The sha256 of the vocabulary of the folder's model, None when its provenance names none."""
    provenance = _read(Path(folder) / "provenance.json") or {}
    return ((provenance.get("vocabulary") or {}).get("sha256")
            or ((provenance.get("data") or {}).get("vocabulary") or {}).get("sha256"))


def folder_facts(folder) -> dict:
    """What the note compares, read from the folder: its corpus, vocabulary, held-out text, code,
    hardware, kernels, model, optimizers, seed, budgets, training losses and the scores at floor. Its training
    FLOPs in all are the cost-adjusted score's (wpt.eval.cost_adjusted.training_compute): the updates run, start
    models included; its FLOPs per token, those of the model's own stages."""
    folder = Path(folder)
    provenance = _read(folder / "provenance.json") or {}
    model = provenance.get("model") or _read(folder / "config.json") or {}
    vocab_size = model.get("vocab_size")
    steps = provenance.get("steps") or []
    corpus = provenance.get("corpus") or {}
    order = provenance.get("order") or provenance.get("recipe") or {}
    found = {"name": folder.name, "corpus": corpus_of(folder), "snapshot": (corpus.get("snapshot") or {}).get("digest"),
             "vocabulary": vocabulary_of(folder),
             "commit": provenance.get("repository_commit"), "dirty": provenance.get("repository_dirty"),
             "device": provenance.get("device"), "tools": {key: value for key, value in
                                                           (provenance.get("tools") or {}).items() if key != "code"},
             "kernels": (provenance.get("options") or {}).get("kernels"),
             "options": {key: value for key, value in (provenance.get("options") or {}).items()
                         if key not in IGNORED_OPTIONS},
             "model": model, "seed": order.get("seed"),
             "steps": [{"step": (one.get("step") or {}).get("name"),
                        "files": {part: (one.get(part) or {}).get("file_sha256")
                                  for part in ("step", "method", "environment", "optimizer")},
                        "optimizer": (one.get("optimizer") or {}).get("name"),
                        "optimizer_settings": (one.get("optimizer") or {}).get("settings") or {},
                        "settings": {key: value for key, value in (one.get("settings") or {}).items()},
                        "asked": _stages_tokens(one), "learned": (one.get("learned") or {}).get("plain")}
                       for one in steps],
             "learned": (provenance.get("learned") or {}).get("plain")}
    if vocab_size and model:
        found["parameters"] = counts.parameters(model, vocab_size)[1]
        found["active_parameters"] = counts.active_parameters(model)
        trained = planned = 0
        for one in steps:
            for stage in one.get("stages") or []:
                tokens = stage["steps"] * stage["batch_size"] * stage["block_size"]
                trained += tokens
                planned += tokens * counts.compute_per_token(model, vocab_size, stage["block_size"])
        found["trained"] = trained
        found["compute_per_token"] = planned / trained if trained else None
        found["compute"] = cost_adjusted.training_compute(provenance)[0]  # the score's count, None when unknown
    _, logged = training_figures(log_lines(folder), stage_starts(folder))
    found["training"] = {"updates_printed": logged["updates_printed"], "spikes": len(logged["spikes"]),
                         "rose": logged["rose"]}
    tests = records(folder)
    found["tests"] = {name: {"file_sha256": record.get("file_sha256"),
                             "held_out": record.get("held_out"),
                             "across_corpora": bool(record.get("across_corpora")),
                             "across_vocabularies": bool(record.get("across_vocabularies")),
                             "measured": (record.get("data") or {}).get("measured", True),
                             "reason": (record.get("data") or {}).get("reason"),
                             "device": record.get("device"), "kernels": record.get("kernels"),
                             "at_floor": [one["name"] for one in record.get("scores") or []
                                          if one.get("mark") == "at floor" and not one.get("diagnostic")]}
                      for name, record in tests.items()}
    return found


def _changed(a: dict, b: dict, prefix="") -> list[str]:
    """Each key whose value differs between a and b, as 'key: a → b'."""
    found = []
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key), b.get(key)
        if isinstance(x, dict) and isinstance(y, dict):
            found += _changed(x, y, f"{prefix}{key}.")
        elif x != y:
            found.append(f"{prefix}{key}: {_shown(y)} → {_shown(x)}")
    return found


def _shown(value) -> str:
    return "absent" if value is None else json.dumps(value) if not isinstance(value, str) else value


def _percent(a, b) -> str:
    if a is None or b is None:
        return "unknown"
    if b == 0:
        return f"{a:,} against 0"
    return f"{a:,.0f} against {b:,.0f} ({(a - b) / b:+.1%})"


def _entry(kind, text, invalid=False) -> dict:
    return {"kind": kind, "text": text, "invalid": invalid}


def differences(model, reference, seeds_known: bool = False) -> list[dict]:
    """The end note comparing the folder model with the folder reference (module docstring); seeds_known: whether
    the run-to-run spread of the scores was given."""
    a, b = folder_facts(model), folder_facts(reference)
    note = []
    if a["corpus"] != b["corpus"]:
        across = sorted(name for name, one in a["tests"].items()
                        if one["across_corpora"] and (b["tests"].get(name) or {}).get("across_corpora"))
        kept = (f" but those of {', '.join(across)}, which read the same texts whatever the corpus" if across
                else "")
        note.append(_entry("corpus", f"Another corpus: {_shown(a['corpus'])} against {_shown(b['corpus'])}. The "
                                     f"scores are not comparable{kept}.", invalid=True))
    if a["vocabulary"] != b["vocabulary"]:
        across = sorted(name for name, one in a["tests"].items()
                        if one["across_vocabularies"] and (b["tests"].get(name) or {}).get("across_vocabularies"))
        named = across + (["the cost-adjusted score"] if cost_adjusted.TEST in across else [])
        kept = f" but those of {', '.join(named)}, which count bytes, not tokens" if across else ""
        note.append(_entry("vocabulary", f"Another vocabulary: {_shown(a['vocabulary'])} against "
                                         f"{_shown(b['vocabulary'])}. The scores are not comparable{kept}.",
                           invalid=True))
    held = {name: one["held_out"] for name, one in a["tests"].items()}
    for name, other in b["tests"].items():
        if name not in held:
            continue
        mine, theirs = a["tests"][name], other
        if held_key(mine["held_out"]) != held_key(theirs["held_out"]):
            note.append(_entry("held_out", f"{name}: measured on other held-out texts "
                                           f"({_held(mine['held_out'])} against {_held(theirs['held_out'])}). Its "
                                           "scores are not comparable.", invalid=True))
        if mine["file_sha256"] != theirs["file_sha256"]:
            note.append(_entry("test", f"{name}: the test file differs (sha256 {mine['file_sha256'][:12]} against "
                                       f"{(theirs['file_sha256'] or '')[:12]}). Its scores are not compared."))
    for facts in (a, b):
        reasons = {}
        for name, one in facts["tests"].items():
            if not one["measured"]:
                reasons.setdefault(one["reason"], []).append(name)
        for reason, names in reasons.items():
            note.append(_entry("not_measured", f"{facts['name']}: {', '.join(names)} not measured: {reason}. "
                                               "Nothing is compared on them."))
    if a["commit"] != b["commit"]:
        note.append(_entry("commit", f"Trained at another commit: {_shown(a['commit'])} against "
                                     f"{_shown(b['commit'])}."))
    dirty = [one["name"] for one in (a, b) if one["dirty"]]
    if dirty:
        note.append(_entry("commit", f"{' and '.join(dirty)} trained from a checkout with uncommitted changes: the "
                                     "model's code is not known to be the commit's (the steps' files are compared "
                                     "by their sha256)."))
    for number, (x, y) in enumerate(zip(a["steps"], b["steps"]), 1):
        files = [part for part in x["files"] if x["files"][part] != y["files"][part]]
        if files:
            note.append(_entry("code", f"Step {number}: other files of {', '.join(files)}."))
        if x["optimizer"] != y["optimizer"]:
            note.append(_entry("optimizer", f"Step {number}: optimizer {x['optimizer']} against {y['optimizer']}."))
        changed = _changed(x["optimizer_settings"], y["optimizer_settings"]) + _changed(x["settings"], y["settings"])
        if changed:
            note.append(_entry("settings", f"Step {number}: " + "; ".join(changed) + "."))
    if len(a["steps"]) != len(b["steps"]):
        note.append(_entry("steps", f"{len(a['steps'])} training steps against {len(b['steps'])}."))
    if a["device"] != b["device"]:
        note.append(_entry("hardware", f"Trained on {_shown(a['device'])} against {_shown(b['device'])}."))
    tools = _changed(a["tools"], b["tools"])
    if tools:
        note.append(_entry("hardware", "Training software: " + "; ".join(tools) + "."))
    if a["kernels"] != b["kernels"]:
        note.append(_entry("kernels", f"Training kernels {_shown(a['kernels'])} against {_shown(b['kernels'])}."))
    options = _changed(a["options"], b["options"])
    if options:
        note.append(_entry("options", "wpt train options: " + "; ".join(options) + "."))
    devices = {(one["device"], _shown(one["kernels"])) for one in list(a["tests"].values()) + list(b["tests"].values())}
    if len(devices) > 1:
        note.append(_entry("hardware", "Measured on " + ", ".join(f"{device} (kernels {kernels})"
                                                                  for device, kernels in sorted(devices)) + "."))
    architecture = _changed(a["model"], b["model"])
    if architecture:
        note.append(_entry("architecture", "Architecture: " + "; ".join(architecture) + "."))
    for key, what in (("parameters", "parameters"), ("active_parameters", "parameters used by one token"),
                      ("learned", "plain tokens read"), ("compute_per_token", "training FLOPs per token"),
                      ("compute", "training FLOPs in all")):
        if a.get(key) != b.get(key):
            note.append(_entry("budget", f"{capital(what)}: {_percent(a.get(key), b.get(key))}."))
    changed_model = bool(architecture) or any(x["optimizer"] != y["optimizer"] for x, y in zip(a["steps"], b["steps"]))
    for number, (x, y) in enumerate(zip(a["steps"], b["steps"]), 1):
        lr = x["optimizer_settings"].get("lr"), y["optimizer_settings"].get("lr")
        if changed_model and lr[0] == lr[1] and lr[0] is not None:
            note.append(_entry("learning_rate", f"Step {number}: the learning rate is {lr[0]} in both while the "
                                                "architecture or the optimizer changed: it was not tuned again."))
    if a["seed"] != b["seed"]:
        note.append(_entry("seed", f"Seed {_shown(a['seed'])} against {_shown(b['seed'])}."))
    if not seeds_known:
        note.append(_entry("seed", "One run of each: the run-to-run spread is not measured; the published "
                                   "figures of docs/knowledge/run-to-run-spread.md stand in where one fits, and "
                                   "elsewhere a gap is not known to be larger than what another seed gives."))
    for one in (a, b):
        for number, step in enumerate(one["steps"], 1):
            if step["asked"] and step["learned"] is not None and step["learned"] < FEWER * step["asked"]:
                note.append(_entry("tokens", f"{one['name']}, step {number}: read {step['learned']:,} plain tokens "
                                             f"of the {step['asked']:,} its stages ask for "
                                             f"({step['learned'] / step['asked']:.1%})."))
        if one["training"]["spikes"]:
            note.append(_entry("training", f"{one['name']}: {one['training']['spikes']} loss spikes in its printed "
                                           "training losses (the health test lists them)."))
        if one["training"]["rose"] and one["training"]["rose"] > ROSE:
            note.append(_entry("training", f"{one['name']}: the median of its last printed training losses is "
                                           f"{one['training']['rose']:.2f} nats above the lowest of its last stage: "
                                           "it may have diverged."))
        if not one["training"]["updates_printed"]:
            note.append(_entry("training", f"{one['name']}: no printed training losses in the folder: spikes and "
                                           "divergence are not known."))
        floors = sorted({name for test in one["tests"].values() for name in test["at_floor"]})
        if floors:
            note.append(_entry("floor", f"{one['name']}: {len(floors)} scores at floor (within 2 errors of chance), "
                                        f"which tell nothing of it: {', '.join(floors[:12])}"
                                        + (", ..." if len(floors) > 12 else "") + "."))
    return note


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _held(source) -> str:
    if not source:
        return "none"
    return source.get("delivery") or source.get("texts_sha256", "")[:12] or source.get("kind", "?")


def held_key(source):
    """What names held-out texts, whatever folder holds them and however they were chosen: the corpus delivery
    whose held-out part they are."""
    if not source:
        return None
    if "delivery" in source:
        return {"delivery": source["delivery"]}
    return {key: value for key, value in source.items() if key != "folder_name"}
