"""Internal health: what the model's parts do while it reads text, and how
its training went, a diagnostic shown beside the tests and never a
criterion of a decision (every score here is marked diagnostic).

From the model, reading the first READ tokens of up to WINDOWS held-out
texts, or, when the model's corpus has no held-out part, the openings of
documents written by hand of both splits (wpt.eval.probes.openings), each
after the start of a document and all cut to the shortest's length
(wpt_worker.health):

- each routed layer: the load of each expert (the share of the choices it
  gets), the share of dead experts (a load under DEAD of an even share),
  the coefficient of variation of the loads, and the router's entropy
  over its experts as a share of the most it can be (1: it spreads every
  token evenly); a hashed layer routes by token id and has no router;
- each layer's attention: the mean entropy of each head's attention as a
  share of the most it can be over the tokens it sees (near 0: the head
  looks at one token, collapsed), the share of collapsed heads (under
  COLLAPSED) and the mean weight of the sink;
- each Engram: the size of what it adds beside the hidden state it is
  added to (the ratio of their norms).

From the training's printed lines kept in the folder (train.log, run.log,
events.jsonl, each when present): the training loss of each update it
printed, the spikes (a loss more than SPIKE nats above the median of the
LAST losses before it in its stage: a stage's windows are of another
length, so its first losses are not read against the stage before, which
provenance.json's stages give), rose (the median of the LAST last losses
less the lowest median of LAST losses in a row of the last stage: above
0, the loss climbed back), the resumptions, and the gradient norms when
the lines print them.
"""

import json
import re
import statistics

from wpt_tokenizer import Tokenizer
from wpt.eval import NotMeasured, Result
from wpt.eval.held_out import texts
from wpt.eval.probes.openings import openings
from wpt.eval.scores import Score

WINDOWS = 64
READ = 1024
DEAD = 0.1
COLLAPSED = 0.05
SPIKE = 0.5
LAST = 10
UPDATE = re.compile(r"update\s+(\d+)\s*\|\s*train loss\s+([0-9.]+)(?:\s*\|\s*val loss\s+([0-9.]+))?")
NORM = re.compile(r"grad(?:ient)?[ _]norm\s*[:=]?\s*([0-9.]+(?:e[-+]?\d+)?)", re.IGNORECASE)
RESUMED = re.compile(r"resumed from update (\d+)")
LOGS = ("train.log", "run.log", "events.jsonl")


def model_figures(found: dict) -> list:
    scores = []
    for one in found["experts"]:
        layer, load, total = one["layer"], one["load"], sum(one["load"]) or 1
        shares = [x / total for x in load]
        even = 1 / len(shares)
        mean = statistics.fmean(shares)
        spread = statistics.pstdev(shares) / mean if mean else None
        name = f"health.experts.{layer:02d}"
        scores += [Score(f"{name}.dead_share", sum(x < DEAD * even for x in shares) / len(shares), diagnostic=True,
                         about=f"layer {layer}{' (hashed)' if one['hashed'] else ''}: experts under {DEAD:.0%} of an "
                               "even share", extra={"load": shares}),
                   Score(f"{name}.load_variation", spread, diagnostic=True,
                         about=f"layer {layer}: standard deviation of the experts' loads over their mean")]
        if one["router_entropy"] is not None:
            scores.append(Score(f"{name}.router_entropy", one["router_entropy"] / one["router_entropy_max"],
                                diagnostic=True, about=f"layer {layer}: router entropy, share of its most"))
    for one in found["attention"]:
        layer, heads = one["layer"], one["heads"]
        if not heads:
            continue
        name = f"health.attention.{layer:02d}"
        scores += [Score(f"{name}.entropy", statistics.fmean(h["normalized"] for h in heads), diagnostic=True,
                         about=f"layer {layer} ({one['kind']}): mean attention entropy, share of its most",
                         extra={"heads": [h["normalized"] for h in heads], "skipped": one["skipped"]}),
                   Score(f"{name}.collapsed_heads", sum(h["normalized"] < COLLAPSED for h in heads) / len(heads),
                         diagnostic=True, about=f"layer {layer}: heads whose entropy is under {COLLAPSED:.0%} of its "
                                                "most"),
                   Score(f"{name}.sink", statistics.fmean(h["sink"] for h in heads), diagnostic=True,
                         about=f"layer {layer}: mean weight of the sink")]
    for one in found["engram"]:
        scores.append(Score(f"health.engram.{one['layer']:02d}.ratio", one["ratio"], diagnostic=True,
                            about=f"layer {one['layer']}: norm of what Engram adds over the hidden state's"))
    return scores


def log_lines(folder) -> list[str]:
    lines = []
    for name in LOGS:
        path = folder / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if name.endswith(".jsonl"):
                try:
                    line = str(json.loads(line).get("text", ""))
                except (ValueError, AttributeError):
                    continue
            lines.append(line)
    return lines


def stage_starts(folder) -> list[int]:
    """The first update of each stage of the folder's training steps, from provenance.json; none when it has no
    stages."""
    path = folder / "provenance.json"
    if not path.exists():
        return []
    provenance = json.loads(path.read_text(encoding="utf-8"))
    return sorted(stage["first_step"] for step in provenance.get("steps") or [] for stage in step.get("stages") or []
                  if "first_step" in stage)


def training_figures(lines: list[str], starts=()) -> tuple[list, dict]:
    losses, norms, resumed = {}, [], []
    for line in lines:
        match = UPDATE.search(line)
        if match:
            losses[int(match.group(1))] = float(match.group(2))  # an update printed again after a resume: the last
        norm = NORM.search(line)
        if norm:
            norms.append(float(norm.group(1)))
        again = RESUMED.search(line)
        if again:
            resumed.append(int(again.group(1)))
    updates = sorted(losses)
    series = [losses[update] for update in updates]
    starts = sorted(starts)

    def stage(update):
        return sum(start <= update for start in starts)
    spikes = []
    for index, update in enumerate(updates):
        before = [losses[one] for one in updates[:index] if stage(one) == stage(update)][-LAST:]
        if len(before) == LAST and losses[update] - statistics.median(before) > SPIKE:
            spikes.append({"update": update, "loss": losses[update], "median_before": statistics.median(before)})
    last = [losses[one] for one in updates if stage(one) == stage(updates[-1])] if updates else []
    medians = [statistics.median(last[index:index + LAST]) for index in range(len(last) - LAST + 1)]
    rose = medians[-1] - min(medians) if medians else None
    data = {"updates_printed": len(series), "spikes": spikes, "rose": rose, "resumed_from": resumed,
            "gradient_norms": len(norms), "losses": dict(sorted(losses.items()))}
    if not series:
        return [], data
    scores = [Score("health.training.loss_spikes", float(len(spikes)), diagnostic=True,
                    about=f"printed training losses more than {SPIKE} nats over the median of the {LAST} before, "
                          "in one stage")]
    if rose is not None:
        scores.append(Score("health.training.rose", rose, diagnostic=True, unit="nats",
                            about=f"median of the last {LAST} losses of the last stage less its lowest such median"))
    scores.append(Score("health.training.resumptions", float(len(resumed)), diagnostic=True,
                        about="times the training was resumed from a checkpoint"))
    if norms:
        scores += [Score("health.training.gradient_norm_max", max(norms), diagnostic=True,
                         about="the largest gradient norm printed"),
                   Score("health.training.gradient_norm_last", norms[-1], diagnostic=True,
                         about="the last gradient norm printed")]
    return scores, data


def read_windows(context) -> tuple[list, str]:
    """(the windows the model reads, what they are)."""
    try:
        found = texts(context)
    except NotMeasured:
        written = openings("dev", WINDOWS // 2) + openings("test", WINDOWS // 2)
        return ([[Tokenizer.END] + context.tokenizer.encode(one.text.encode("utf-8"))[:READ - 1] for one in written],
                "openings written by hand (no held-out part in this corpus)")
    return [[Tokenizer.END] + text.tokens[:READ - 1].tolist() for text in found.texts][:WINDOWS], "held-out texts"


def run(context) -> Result:
    windows, source = read_windows(context)
    shortest = min(len(window) for window in windows)
    windows = [window[:shortest] for window in windows]  # the model reads them as one batch, of one length
    inner = context.model.health(windows)
    scores = model_figures(inner)
    training, logged = training_figures(log_lines(context.folder), stage_starts(context.folder))
    scores += training
    data = {"windows": len(windows), "read": READ, "source": source, "model": inner, "training": logged}
    lines = [f"A diagnostic, never a criterion: the model's parts while it reads {len(windows)} windows of "
             f"{source}, at most {READ} tokens each, and its training's printed lines "
             f"({logged['updates_printed']} updates).", "",
             "| | value |", "| --- | --- |"]
    lines += [f"| {one.name} | {one.value:.4f} |" for one in scores if one.value is not None]
    if logged["spikes"]:
        lines += ["", "Loss spikes: " + ", ".join(f"update {one['update']} ({one['loss']:.3f} against "
                                                  f"{one['median_before']:.3f})" for one in logged["spikes"][:20])]
    return Result(data, "\n".join(lines), tuple(scores))
