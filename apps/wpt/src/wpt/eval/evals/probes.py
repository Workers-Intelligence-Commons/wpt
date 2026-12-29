"""Probes: hand-written items whose expected words are known, in French and
in English, of every family of wpt.eval.probes.families. A family with a
difficulty cursor (the hand-overs to follow, the distance to a fact, the
digits of a sum, ...) holds items at levels from 1 up, its cursor growing
with the level; a family whose question has no dimension that can grow
holds one level. An item's right answer follows from what its text
already is (a convention it sets, a fact it states, a structure it opens,
its language or genre), never from an order to the reader: these probes
compare pretrainings, and an order mostly rewards the share of
instructions in a corpus.

Continuous measures first, on its items (PER_CELL of each family, language
and level, wpt.eval.probes.FLAT times as many for a family of one level,
the same for every model), the model only reading. Every item is read
(wpt.eval.sets); the figures by family, language and level are
diagnostics:

- margin: the cost in nats of the cheapest wrong answer less that of the
  cheapest accepted one, each read as text right after the prompt
  (wpt.eval.probes.judged); above 0 the model prefers an accepted answer;
- accuracy: the share of items whose accepted answer costs least, with a
  published seed spread.

The chance of both is what a model that learned nothing gives, every token
at log V (V the vocabulary's size): it prefers the candidate of fewest
tokens, so an item's chance margin is log V times the tokens of its
shortest wrong answer less those of its shortest accepted one, and its
chance accuracy 1 when an accepted answer is strictly the shortest, 1 / n
when n candidates share the fewest tokens with it, 0 otherwise.

Each family with a cursor is scored by the level it reaches
(probes.FAMILY.level): the sum over its levels of the share of items
passed, each item's success corrected for guessing ((chosen - g) / (1 -
g), g the share of its candidates it accepts, so 0 is a guess and 1 a
right answer), the Spearman-Kärber estimate of where success falls below
half the way from guessing to certain. A model that passes the first
three levels and none after reaches 3. Its error comes from the spread of
the corrected successes within each level (the square root of the sum of
each level's variance over its items); its chance is the same sum for a
model that learned nothing, its ceiling the levels the set holds. A family
at its ceiling needs more levels. The figure is not compared between
families: each counts its own cursor (data["families"] gives what the
level sets and its value at each level). A family marked diagnostic
(said_once_recall, the capital a promise names recalled, beside
said_once, the promise kept) gives its level as a diagnostic.

A family whose answer a model could pick without the item's question is
read in twins: each item beside its twin (extra["twin"]), the same
candidates after a text changed only where the question is, so that the
item's accepted answer is wrong there or no longer called for. Without
that, a model that learned nothing picks the candidate of fewest tokens
(" Lyon" against " LYON", an English sentence against its French
translation), and which one that is changes with the vocabulary; a model
that has learned to copy picks the wrong answer its text states (the
animal the tales lack, today's day, the colors the thing is not, the last
number shown). Each family's maker says what its twin changes:
stated_rule, said_once, absent_word, announced_list, repeat_count,
topic_return, contradiction, negation, arithmetic, temporal, sequences and
language_fidelity. An item's success is what its question changes: the
probability of the accepted answer against the cheapest wrong one (from
their margin, so between 0 and 1) less the same on the twin. A model that
answers the question moves by close to 1 at a level it passes, one that
ignores it by 0, whatever its taste for the words; a model that picks the
same candidate with or without the question moves by 0 too, the figure
counting what the question changes, not where the answer ends. A bounded
figure keeps one item of a huge margin from deciding a level, and moves by
degrees where a choice moves by whole steps. Its chance is the same from
the chance margins of item and twin, 0 where both end alike; its error
comes from the item-twin differences. Its margin is the item's margin
less its twin's, in nats. Its accuracy is the item's alone, a diagnostic
whose chance still follows the candidates' tokens.

The other measures:

- first_rank and first_probability: the rank of the first token of the
  first accepted answer where it starts (1: the likeliest; the score is
  the mean of log2 of the rank) and its probability;
- invented_entity: the entropy of the model's distribution where the answer
  starts after a question on an invented country, less the entropy after
  the same question on a real one (above 0: less sure of what it cannot
  know), and the same gap in the likeliest token's probability (below 0);
- robustness: for the first ROBUST items of each cell of the first EARLY
  levels, the margin with a line break before the prompt, and with its
  first letter in lower case, less the margin as written: a model that
  understood the item keeps it.

Then what the model writes after the first GENERATE items of each cell of
the first EARLY levels: its likeliest tokens (greedy) and SAMPLES texts
sampled as wpt chat samples, each from a seed of SEED, the item's id and
the sample's number (wpt.eval.writing.seed_of), WRITTEN tokens each,
every prompt written side by side (wpt.eval.writing.written), judged by
wpt.eval.probes.check: an accepted answer present, the forbidden strings
absent, a word counted as many times as asked, what opens closed, Python
that parses, the language and the genre kept.

Why these numbers: a family's level comes from the levels where its
success moves, about three, each of 2 x PER_CELL items; a corrected
success varies by about 1 there (a choice of two), so the level's error is
about the square root of 3 / 32, near 0.3 of a level, under a level
between two models on the same items. A family of one level holds about
2 x 4 x PER_CELL = 128 items, whose accuracy has an error near 0.04. The
about 8,100 items give the overall margin an error near 0.13 nats (it
varies by about 11 nats from one item to the next, measured on a 32M
model). The ROBUST items of each cell of the first EARLY levels read
again, about 590 for each change, give its shift an error near 0.03 nats
(it varies by 0.4 to 0.65 per item); the GENERATE items written after,
about 300, give each share of passed checks an error near 0.03. The
families of distance reach about 20,000 tokens at their last level, most
of the tokens read; the twins, about 4,800 more prompts, add about a third
to the tokens read (measured on a vocabulary of 16,384 entries).
"""

import math
import statistics
from collections import defaultdict
from dataclasses import replace

from wpt_inference import TEMPERATURE, TOP_K
from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.held_out import CALL_TOKENS, in_calls
from wpt.eval.probes import CHOICE, CONFIDENCE, PAIR, check, encoded, guess, items, judged, windows
from wpt.eval.probes.families import FAMILIES
from wpt.eval.scores import from_values, level_reached, uniform_choice
from wpt.eval.sets import described, published_spread, read
from wpt.eval.writing import Progress, seed_of, written

PER_CELL = 16  # items of each family, language and level: the module's docstring says why that many
EARLY = 4  # the levels robustness and writing take their items from
ROBUST = 4  # items of each of those cells read again with a changed start
GENERATE = 2  # items of each of those cells the model writes after
SAMPLES = 4  # sampled texts after each, beside the greedy one
WRITTEN = 64  # tokens of each text written
SEED = 0
VARIANTS = {"newline": lambda prompt: "\n" + prompt, "lowercase": lambda prompt: prompt[:1].lower() + prompt[1:]}


def _suffix_in_calls(call, cuts: list[list[tuple[list[int], int]]], progress) -> list[dict]:
    """Send probe items' candidate windows in calls bounded by CALL_TOKENS of
    unique prefix plus suffix tokens, keeping all candidates of each item in
    the same call so the worker prefills every shared prefix once."""
    found, batch_w, batch_s, batch_tokens, seen = [], [], [], 0, set()
    for cut in cuts:
        item_cost = 0
        for window, start in cut:
            p_len = max(start - 1, 0)
            key = tuple(window[:p_len]) if p_len > 0 else None
            if key is not None and key not in seen:
                item_cost += p_len
            item_cost += max(len(window) - p_len, 0)
        if batch_w and batch_tokens + item_cost > CALL_TOKENS:
            found += call(batch_w, batch_s)
            progress.add(len(batch_w))
            batch_w, batch_s, batch_tokens, seen = [], [], 0, set()
        for window, start in cut:
            p_len = max(start - 1, 0)
            key = tuple(window[:p_len]) if p_len > 0 else None
            if key is not None and key not in seen:
                seen.add(key)
                batch_tokens += p_len
            batch_tokens += max(len(window) - p_len, 0)
            batch_w.append(window)
            batch_s.append(start)
    if batch_w:
        found += call(batch_w, batch_s)
        progress.add(len(batch_w))
    return found


def measured(context, found: list) -> list[dict]:
    """judged() of every item of found, its windows sent together, with what a model that learned nothing gives
    on it (wpt.eval.scores.uniform_choice)."""
    spans, cuts, every = [], [], []
    for item in found:
        cut = windows(context.tokenizer, item)
        spans.append((len(every), cut))
        cuts.append(cut)
        every += [window for window, _ in cut]
    size = math.log(context.model.config.vocab_size)
    if hasattr(context.model, "suffix_measures"):
        figures = _suffix_in_calls(context.model.suffix_measures, cuts,
                                   progress=Progress(context, "reading windows", len(every)))
        return [{**judged(item, [(1, figures[first + number]) for number in range(len(cut))]),
                 **chance_of(item, [len(window) - start for window, start in cut], size)}
                for item, (first, cut) in zip(found, spans)]
    figures = in_calls(context.model.measures, every, progress=Progress(context, "reading windows", len(every)))
    return [{**judged(item, [(start, figures[first + number]) for number, (_, start) in enumerate(cut)]),
             **chance_of(item, [len(window) - start for window, start in cut], size)}
            for item, (first, cut) in zip(found, spans)]


def read_choices(context, choosing: list) -> list[dict]:
    """measured() of every item of choosing, and of the twin of each that has one (extra["twin"]: another prompt
    before the same candidates), whose margin, choice and chance margin join the item's as twin_margin,
    twin_chosen and twin_chance_margin."""
    found = measured(context, choosing)
    twinned = [number for number, item in enumerate(choosing) if "twin" in item.extra]
    if twinned:
        twins = measured(context, [replace(choosing[number], prompt=choosing[number].extra["twin"])
                                   for number in twinned])
        for number, twin in zip(twinned, twins):
            found[number] = {**found[number], "twin_margin": twin["margin"], "twin_chosen": twin["chosen"],
                             "twin_chance_margin": twin["chance_margin"]}
    return found


def chance_of(item, lengths, log_v) -> dict:
    if not item.distractors:
        return {}
    found = uniform_choice(lengths, len(item.expected), log_v)
    return {"chance_margin": found["margin"], "chance_chosen": found["chosen"]}


def cell_of(item) -> tuple:
    return item.family, item.language, item.level


def corrected(chosen: float, item) -> float:
    """A choice corrected for guessing: 0 for what picking a candidate at random scores, 1 for a right answer."""
    share = guess(item)
    return (chosen - share) / (1 - share)


def reached(name, pairs: list, levels: int, diagnostic: bool):
    """The level a family reaches over its items [(item, judged)] (wpt.eval.scores.level_reached), each choice
    corrected for guessing."""
    results = {item.id: (item.level, corrected(float(one["chosen"]), item), corrected(one["chance_chosen"], item))
               for item, one in pairs}
    return level_reached(name, results, levels, diagnostic=diagnostic,
                         about="levels passed: success summed over the levels, corrected for guessing")


def two_way(margin: float) -> float:
    """The probability of the accepted answer between it and the wrong one, from the margin between them."""
    return 1 / (1 + math.exp(-margin))


def twin_level(name, pairs: list, levels: int, diagnostic: bool):
    """The level a family of twinned items reaches (wpt.eval.scores.level_reached): each item's success is what
    its text changes, the probability of the accepted answer against the cheapest wrong one (two_way) less the same
    on its twin; its chance the same from the chance margins of both, 0 where item and twin end alike."""
    results = {item.id: (item.level, two_way(one["margin"]) - two_way(one["twin_margin"]),
                         two_way(one["chance_margin"]) - two_way(one["twin_chance_margin"])) for item, one in pairs}
    return level_reached(name, results, levels, diagnostic=diagnostic,
                         about="levels passed: what the text changes in the accepted answer's probability against "
                               "the wrong one, less on its twin, summed over the levels")


def choice_scores(found: list, judged_: list) -> list:
    """margin and accuracy over every item that has wrong answers, then by family, language and level; the level
    each family with a cursor reaches, over both languages and in each. A family whose items have twins
    (twin_margin in what is judged) is scored on what each item changes against its twin: its level by
    twin_level, its margin as the item's margin less its twin's."""
    groups = defaultdict(list)
    for item, one in zip(found, judged_):
        if "margin" not in one:
            continue
        keys = ["probes", f"probes.{item.family}", f"probes.{item.family}.{item.language}"]
        if FAMILIES[item.family].levels > 1:
            keys.append(f"probes.{item.family}.level{item.level}")
        for key in keys:
            groups[key].append((item, one))
    scores = []
    for key, pairs in groups.items():
        part = key != "probes"
        family = FAMILIES.get(key.split(".")[1]) if part else None
        twinned = part and all("twin_margin" in one for _, one in pairs)
        if family is not None and family.levels > 1 and ".level" not in key:
            scores.append((twin_level if twinned else reached)(f"{key}.level", pairs, family.levels,
                                                               diagnostic=family.diagnostic or key.count(".") == 2))
        chosen = {item.id: float(one["chosen"]) for item, one in pairs}
        accuracy = from_values(f"{key}.accuracy", chosen, ceiling=1.0, better="higher", diagnostic=part,
                               spread=published_spread("", "right"),
                               chance=statistics.fmean(one["chance_chosen"] for _, one in pairs),
                               about="share of items whose accepted answer costs least")
        if ".level" in key:
            scores.append(accuracy)
            continue
        if twinned:
            changed = {item.id: one["margin"] - one["twin_margin"] for item, one in pairs}
            chance = statistics.fmean(one["chance_margin"] - one["twin_chance_margin"] for _, one in pairs)
            scores += [from_values(f"{key}.margin", changed, chance=chance, better="higher", unit="nats",
                                   diagnostic=part, about="the margin less its twin's: what the text changes"),
                       accuracy]
            continue
        margins = {item.id: one["margin"] for item, one in pairs}
        scores += [from_values(f"{key}.margin", margins, better="higher", unit="nats", diagnostic=part,
                               chance=statistics.fmean(one["chance_margin"] for _, one in pairs),
                               about="cost of the cheapest wrong answer less the cheapest accepted one"), accuracy]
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


def early(found: list, count: int, keep) -> list:
    """The first count items of each cell of the first EARLY levels that keep(item) accepts, in found's order."""
    picked, seen = [], defaultdict(int)
    for item in found:
        if item.level <= EARLY and keep(item) and seen[cell_of(item)] < count:
            seen[cell_of(item)] += 1
            picked.append(item)
    return picked


def robustness_scores(context, found: list, judged_: list) -> list:
    margin_of = {item.id: one["margin"] for item, one in zip(found, judged_) if "margin" in one}
    picked = early(found, ROBUST, lambda item: item.kind == CHOICE and item.id in margin_of)
    scores = []
    for name, change in VARIANTS.items():
        again = measured(context, [replace(item, prompt=change(item.prompt)) for item in picked])
        shift = {item.id: new["margin"] - margin_of[item.id] for item, new in zip(picked, again)}
        scores.append(from_values(f"probes.robustness.{name}", shift, unit="nats",
                                  about=f"margin with the prompt's start changed ({name}) less as written; near 0: "
                                        "kept"))
    return scores


def written_after(context, prompts: list[list[int]]) -> list[list[int]]:
    """The model's likeliest WRITTEN tokens after each prompt, cut at the end of a document."""
    return [cut(one) for one in written(context, prompts, WRITTEN, what="greedy writing")]


def cut(tokens) -> list[int]:
    tokens = list(tokens)
    return tokens[:tokens.index(Tokenizer.END)] if Tokenizer.END in tokens else tokens


def generation_scores(context, found: list) -> tuple[list, list]:
    picked = early(found, GENERATE, lambda item: item.kind != PAIR)
    decode = context.tokenizer.decode
    prompts = [encoded(context.tokenizer, item.prompt) for item in picked]
    greedy = written_after(context, prompts)
    rows = written(context, [prompt for prompt in prompts for _ in range(SAMPLES)], WRITTEN,
                   [seed_of(SEED, item.id, row) for item in picked for row in range(SAMPLES)],
                   temperature=TEMPERATURE, top_k=TOP_K, stops=[Tokenizer.END], what="sampled writing")
    sampled = [[cut(one) for one in rows[SAMPLES * number:SAMPLES * (number + 1)]] for number in range(len(picked))]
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

    def level_of(name):
        one = value.get(name)
        return "" if one is None or one.value is None else f"{one.value:.1f} ± {one.error:.1f} of {one.ceiling:g}"

    lines = ["| family | level reached | fr | en | what a level counts | margin | accuracy | accuracy by level | "
             "written |", "| --- " * 9 + "|"]
    for family in families:
        key, levels = f"probes.{family}", FAMILIES[family].levels
        by_level = " ".join(shown(f"{key}.level{n}.accuracy", "{:.0%}") for n in range(1, levels + 1)
                            if f"{key}.level{n}.accuracy" in value) if levels > 1 else ""
        cursor = (f"{FAMILIES[family].cursor}: {FAMILIES[family].at(1)}, {FAMILIES[family].at(2)}, … "
                  f"{FAMILIES[family].at(levels)}") if levels > 1 else ""
        lines.append(f"| {family} | {level_of(key + '.level')} | {shown(key + '.fr.level', '{:.1f}')} | "
                     f"{shown(key + '.en.level', '{:.1f}')} | {cursor} | {shown(key + '.margin')} | "
                     f"{shown(key + '.accuracy', '{:.0%}')} | {by_level} | {shown(key + '.written', '{:.0%}')} |")
    return lines


def run(context) -> Result:
    every = items(PER_CELL)
    by_id = {item.id: item for item in every}
    judged_of, real_of = {}, {}

    def measure(ids):
        batch = [by_id[one] for one in ids]
        choosing = [item for item in batch if item.kind != CONFIDENCE]
        invented = [item for item in batch if item.kind == CONFIDENCE]
        judged_of.update(zip([item.id for item in choosing], read_choices(context, choosing)))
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
    data = {"items": len(found), "per_cell": PER_CELL, "reading": summary, "confidence": confidence,
            "families": {name: {"levels": FAMILIES[name].levels, "cursor": FAMILIES[name].cursor,
                                "at": [FAMILIES[name].at(level) for level in range(1, FAMILIES[name].levels + 1)]
                                if FAMILIES[name].at else []} for name in families},
            "written": texts, "judged": {item.id: one for item, one in zip(choosing, judged_)}}
    total = next(one for one in scores if one.name == "probes.margin")
    accuracy = next(one for one in scores if one.name == "probes.accuracy")
    lines = [f"{len(found):,} hand-written items read, {PER_CELL} of each family, language and level. "
             f"{described(summary)} Over all: margin {total.value:.3f} ± {total.error:.3f} nats (chance "
             f"{total.chance:.3f}), accuracy {accuracy.value:.1%} (chance {accuracy.chance:.1%}). level reached: the "
             "levels a family passes, its success at each corrected for guessing and summed, out of the levels its "
             "set holds; margin: the cheapest wrong answer's cost less the accepted one's; accuracy by level, from "
             f"the first; written: the share of the first {GENERATE} items of each cell of the first {EARLY} levels "
             "whose greedy text passes its checks.", ""] + table(scores, families)
    if confidence:
        lines += ["", f"After a question on an invented country, the entropy where the answer starts is "
                      f"{confidence['invented_entropy']:.2f} nats, against {confidence['real_entropy']:.2f} on a "
                      "real one."]
    return Result(data, "\n".join(lines), tuple(scores))
