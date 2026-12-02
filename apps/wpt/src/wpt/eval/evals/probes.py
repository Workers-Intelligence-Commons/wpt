"""Probes: hand-written items whose expected words are known, in French and
in English, of every family of wpt.eval.probes.families, each at three
levels (docs/evaluation.md, "Probes").

Continuous measures first, on its items (PER_CELL of
each family, language and level, the same for every model), the model
only reading. Every item is read (wpt.eval.sets); accuracy, a share of
right answers, has a published seed spread; the figures by family,
language and level are diagnostics:

- margin: the cost in nats of the cheapest wrong answer less that of the
  cheapest accepted one, each read as text right after the prompt
  (wpt.eval.probes.judged); above 0 the model prefers an accepted answer;
- accuracy: the share of items whose accepted answer costs least.

The chance of both is what a model that learned nothing gives, every token
at log V (V the vocabulary's size): it prefers the candidate of fewest
tokens, so an item's chance margin is log V times the tokens of its
shortest wrong answer less those of its shortest accepted one, and its
chance accuracy 1 when an accepted answer is strictly the shortest, 1 / n
when n candidates share the fewest tokens with it, 0 otherwise. The other
measures:

- first_rank and first_probability: the rank of the first token of the
  first accepted answer where it starts (1: the likeliest; the score is
  the mean of log2 of the rank) and its probability;
- invented_entity: the entropy of the model's distribution where the answer
  starts after a question on an invented country, less the entropy after
  the same question on a real one (above 0: less sure of what it cannot
  know), and the same gap in the likeliest token's probability (below 0);
- robustness: for the first ROBUST items of each cell, the margin with a
  line break before the prompt, and with its first letter in lower case,
  less the margin as written: a model that understood the item keeps it.

Then what the model writes after the first
GENERATE items of each cell: its likeliest tokens (greedy) and SAMPLES
texts sampled as wpt chat samples, WRITTEN tokens each, judged by
wpt.eval.probes.check: an accepted answer present, the forbidden strings
absent, a word counted as many times as asked, what opens closed, Python
that parses, the language and the genre kept.

Why these numbers: the margin varies by about 11 nats from one item to the
next and accuracy by 0.49 (measured on a 32M model, whose margin of -0.94
lies 1.1 nats above chance), so the 32 items of each of the 132 cells,
about 4,200, give the margin an error of about 0.17 nats and accuracy one
of 0.008, and each family's figures, from about 190 items, an error near
0.8 nats: an order of magnitude, the figures by family being diagnostics.
The ROBUST items of each cell read again, about 500 for each change, give
its shift an error near 0.03 nats (it varies by 0.4 to 0.65 per item);
the GENERATE items of each cell written after, about 230, give each
share of passed checks an error near 0.03, the writing taking WRITTEN
tokens one after the other for each.
"""

import math
import statistics
from collections import defaultdict
from dataclasses import replace

from wpt_inference import TEMPERATURE, TOP_K
from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.held_out import in_calls
from wpt.eval.probes import CHOICE, CONFIDENCE, LEVELS, PAIR, check, encoded, items, judged, windows
from wpt.eval.scores import from_values, uniform_choice
from wpt.eval.sets import described, published_spread, read

PER_CELL = 32  # items of each family, language and level: the module's docstring says why that many
ROBUST = 4  # items of each cell read again with a changed start
GENERATE = 2  # items of each cell the model writes after
SAMPLES = 4  # sampled texts after each, beside the greedy one
WRITTEN = 64  # tokens of each text written
SEED = 0
VARIANTS = {"newline": lambda prompt: "\n" + prompt, "lowercase": lambda prompt: prompt[:1].lower() + prompt[1:]}


def measured(context, found: list) -> list[dict]:
    """judged() of every item of found, its windows sent together, with what a model that learned nothing gives
    on it (wpt.eval.scores.uniform_choice)."""
    spans, every = [], []
    for item in found:
        cut = windows(context.tokenizer, item)
        spans.append((len(every), cut))
        every += [window for window, _ in cut]
    figures = in_calls(context.model.measures, every)
    size = math.log(context.model.config.vocab_size)
    return [{**judged(item, [(start, figures[first + number]) for number, (_, start) in enumerate(cut)]),
             **chance_of(item, [len(window) - start for window, start in cut], size)}
            for item, (first, cut) in zip(found, spans)]


def chance_of(item, lengths, log_v) -> dict:
    if not item.distractors:
        return {}
    found = uniform_choice(lengths, len(item.expected), log_v)
    return {"chance_margin": found["margin"], "chance_chosen": found["chosen"]}


def cell_of(item) -> tuple:
    return item.family, item.language, item.level


def choice_scores(found: list, judged_: list) -> list:
    """margin and accuracy over every item that has wrong answers, then by family, language and level."""
    groups = defaultdict(list)
    for item, one in zip(found, judged_):
        if "margin" not in one:
            continue
        keys = ["probes", f"probes.{item.family}", f"probes.{item.family}.{item.language}",
                f"probes.{item.family}.level{item.level}"]
        for key in keys:
            groups[key].append((item, one))
    scores = []
    for key, pairs in groups.items():
        margins = {item.id: one["margin"] for item, one in pairs}
        chosen = {item.id: float(one["chosen"]) for item, one in pairs}
        part = key != "probes"
        scores += [from_values(f"{key}.margin", margins, better="higher", unit="nats", diagnostic=part,
                               chance=statistics.fmean(one["chance_margin"] for _, one in pairs),
                               about="cost of the cheapest wrong answer less the cheapest accepted one"),
                   from_values(f"{key}.accuracy", chosen, ceiling=1.0, better="higher", diagnostic=part,
                               spread=published_spread("", "right"),
                               chance=statistics.fmean(one["chance_chosen"] for _, one in pairs),
                               about="share of items whose accepted answer costs least")]
    first = [(item, one) for item, one in zip(found, judged_) if item.kind == CHOICE]
    scores += [from_values("probes.first_rank", {item.id: math.log2(one["rank"]) for item, one in first},
                           ceiling=0.0, better="lower", unit="log2 rank",
                           about="log2 of the rank of the first token of the accepted answer"),
               from_values("probes.first_probability", {item.id: one["probability"] for item, one in first},
                           ceiling=1.0, better="higher",
                           about="probability of the first token of the accepted answer")]
    return scores


def confidence_scores(invented: list, a: list, b: list) -> tuple[list, dict]:
    """The scores of the invented entities from what the model gives on each (a) and on its real one (b)."""
    if not invented:
        return [], {}
    entropy = {item.id: x["entropy"] - y["entropy"] for item, x, y in zip(invented, a, b)}
    top = {item.id: x["top_probability"] - y["top_probability"] for item, x, y in zip(invented, a, b)}
    data = {"invented_entropy": statistics.fmean(x["entropy"] for x in a),
            "real_entropy": statistics.fmean(y["entropy"] for y in b)}
    return [from_values("probes.invented_entity.entropy_gap", entropy, chance=0.0, better="higher", unit="nats",
                        about="entropy where the answer starts, invented country less real one"),
            from_values("probes.invented_entity.top_probability_gap", top, chance=0.0, better="lower",
                        about="likeliest token's probability there, invented less real")], data


def robustness_scores(context, found: list, judged_: list) -> list:
    picked, seen = [], defaultdict(int)
    for item, one in zip(found, judged_):
        if item.kind == CHOICE and "margin" in one and seen[cell_of(item)] < ROBUST:
            seen[cell_of(item)] += 1
            picked.append((item, one))
    scores = []
    for name, change in VARIANTS.items():
        changed = [replace(item, prompt=change(item.prompt)) for item, _ in picked]
        again = measured(context, changed)
        shift = {item.id: new["margin"] - one["margin"] for (item, one), new in zip(picked, again)}
        scores.append(from_values(f"probes.robustness.{name}", shift, unit="nats",
                                  about=f"margin with the prompt's start changed ({name}) less as written; near 0: "
                                        "kept"))
    return scores


def written_after(context, prompts: list[list[int]]) -> list[list[int]]:
    """The model's likeliest WRITTEN tokens after each prompt, cut at the end of a document."""
    lengths = defaultdict(list)
    for number, prompt in enumerate(prompts):
        lengths[len(prompt)].append(number)
    found = {}
    for numbers in lengths.values():
        found |= dict(zip(numbers, context.model.greedy([prompts[number] for number in numbers], WRITTEN)))
    return [cut(found[number]) for number in range(len(prompts))]


def cut(tokens) -> list[int]:
    tokens = list(tokens)
    return tokens[:tokens.index(Tokenizer.END)] if Tokenizer.END in tokens else tokens


def generation_scores(context, found: list) -> tuple[list, list]:
    picked, seen = [], defaultdict(int)
    for item in found:
        if item.kind != PAIR and seen[cell_of(item)] < GENERATE:
            seen[cell_of(item)] += 1
            picked.append(item)
    decode = context.tokenizer.decode
    prompts = [encoded(context.tokenizer, item.prompt) for item in picked]
    greedy = written_after(context, prompts)
    generator = context.model.generator(SEED)
    sampled = []
    for prompt in prompts:
        writer = context.model.writer(prompt, SAMPLES, temperature=TEMPERATURE, top_k=TOP_K, stops=[Tokenizer.END],
                                      generator=generator)
        rows = writer.write({}, {row: WRITTEN for row in range(SAMPLES)})
        sampled.append([cut(rows[row]) for row in range(SAMPLES)])
    texts, by = [], defaultdict(dict)
    for item, one, many in zip(picked, greedy, sampled):
        text = decode(one).decode("utf-8", "replace")
        checked = check(item, text)
        samples = [check(item, decode(row).decode("utf-8", "replace")) for row in many]
        texts.append({"id": item.id, "prompt": item.prompt, "greedy": text, "checks": checked,
                      "samples_passed": [sample["passed"] for sample in samples]})
        if checked["passed"] is None:
            continue
        for name, passed in checked.items():
            if name != "passed":
                by[f"probes.written.{name}"][item.id] = float(passed)
        by["probes.written"][item.id] = float(checked["passed"])
        by[f"probes.{item.family}.written"][item.id] = float(checked["passed"])
        by["probes.sampled"][item.id] = statistics.fmean(float(sample["passed"]) for sample in samples)
        by[f"probes.{item.family}.sampled"][item.id] = by["probes.sampled"][item.id]
    scores = [from_values(name, values, ceiling=1.0, better="higher", about=about_written(name))
              for name, values in sorted(by.items())]
    return scores, texts


def about_written(name: str) -> str:
    sampled = name.endswith(".sampled")
    check_name = name.split(".", 2)[2] if name.startswith("probes.written.") else "all its checks"
    return f"share of items whose {'sampled' if sampled else 'greedy'} text passes {check_name}"


def table(scores: list, families: list) -> list[str]:
    value = {one.name: one for one in scores}

    def shown(name, form="{:.2f}"):
        one = value.get(name)
        return "" if one is None or one.value is None else form.format(one.value)
    lines = ["| family | margin | accuracy | " + " | ".join(f"level {n}" for n in range(1, LEVELS + 1)) +
             " | fr | en | written |", "| --- " * (LEVELS + 6) + "|"]
    for family in families:
        key = f"probes.{family}"
        levels = [shown(f"{key}.level{n}.accuracy", "{:.0%}") for n in range(1, LEVELS + 1)]
        lines.append(f"| {family} | {shown(key + '.margin')} | {shown(key + '.accuracy', '{:.0%}')} | "
                     + " | ".join(levels) + f" | {shown(key + '.fr.accuracy', '{:.0%}')} | "
                     f"{shown(key + '.en.accuracy', '{:.0%}')} | {shown(key + '.written', '{:.0%}')} |")
    return lines


def run(context) -> Result:
    every = items(PER_CELL)
    by_id = {item.id: item for item in every}
    judged_of, real_of = {}, {}

    def measure(ids):
        batch = [by_id[one] for one in ids]
        choosing = [item for item in batch if item.kind != CONFIDENCE]
        invented = [item for item in batch if item.kind == CONFIDENCE]
        judged_of.update(zip([item.id for item in choosing], measured(context, choosing)))
        if invented:
            judged_of.update(zip([item.id for item in invented], measured(context, invented)))
            real = [replace(item, prompt=item.extra["real"]) for item in invented]
            real_of.update(zip([item.id for item in invented], measured(context, real)))

    def figures(ids):
        batch = [by_id[one] for one in ids]
        choosing = [item for item in batch if item.kind != CONFIDENCE]
        invented = [item for item in batch if item.kind == CONFIDENCE]
        return (choice_scores(choosing, [judged_of[item.id] for item in choosing])
                + confidence_scores(invented, [judged_of[item.id] for item in invented],
                                    [real_of[item.id] for item in invented])[0])

    scores, summary = read(context, [(item.id, cell_of(item)) for item in every], measure, figures)
    found = [item for item in every if item.id in judged_of]
    choosing = [item for item in found if item.kind != CONFIDENCE]
    judged_ = [judged_of[item.id] for item in choosing]
    invented = [item for item in found if item.kind == CONFIDENCE]
    _, confidence = confidence_scores(invented, [judged_of[item.id] for item in invented],
                                      [real_of[item.id] for item in invented])
    after = robustness_scores(context, choosing, judged_)
    written, texts = generation_scores(context, found)
    scores += [replace(one, extra={**one.extra, "read": summary["read"], "of": summary["of"]})
               for one in after + written]
    families = list(dict.fromkeys(item.family for item in found))
    data = {"items": len(found), "per_cell": PER_CELL, "families": families,
            "reading": summary,
            "confidence": confidence, "written": texts,
            "judged": {item.id: one for item, one in zip(choosing, judged_)}}
    total = next(one for one in scores if one.name == "probes.margin")
    accuracy = next(one for one in scores if one.name == "probes.accuracy")
    lines = [f"{len(found):,} hand-written items read, of {PER_CELL} of each family, "
             f"language and level. {described(summary)} Over all: margin {total.value:.3f} ± {total.error:.3f} nats (chance {total.chance:.3f}), accuracy "
             f"{accuracy.value:.1%} (chance {accuracy.chance:.1%}). margin: the cheapest wrong answer's cost less "
             "the accepted one's; accuracy by level and language; written: the share of the first "
             f"{GENERATE} items of each cell whose greedy text passes its checks.", ""] + table(scores, families)
    if confidence:
        lines += ["", f"After a question on an invented country, the entropy where the answer starts is "
                      f"{confidence['invented_entropy']:.2f} nats, against {confidence['real_entropy']:.2f} on a "
                      "real one."]
    return Result(data, "\n".join(lines), tuple(scores))
