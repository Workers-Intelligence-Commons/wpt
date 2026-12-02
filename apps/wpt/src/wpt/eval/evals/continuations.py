"""Continuations: what the model writes after the opening of a document,
written by hand or the start of a held-out text, beside what the text's
author wrote there (docs/evaluation.md, "Continuations").

The prompts are OPENINGS openings written by hand
(wpt.eval.probes.openings), with no true continuation, then the first
PROMPT tokens of PROMPTS held-out texts (wpt.eval.held_out) long enough
for PROMPT + SHORTEST tokens in any vocabulary (held_out.long_enough),
taken in turn from each share and language so every kind of text has its
place, each after the start of a document (Tokenizer.END): the same texts
for every model. After each, the model writes CONTINUATION tokens
greedily (its likeliest tokens) and SAMPLES texts sampled as wpt chat
samples (wpt_inference.TEMPERATURE and TOP_K, each from a seed of SEED,
the prompt's id and the sample's number: wpt.eval.writing.seed_of), each
up to the end of a document, every prompt written side by side
(wpt.eval.writing.written). Every
prompt is read (wpt.eval.sets); self_loss and the dependences, means of
losses, have the validation loss's seed spread, the other figures none
known.

Why 32 openings and 64 held-out texts: the figures are shares and means
per prompt whose prompts differ by at most 0.5 (a share of 0 or 1 per
prompt; measured on a 32M model: language 0.49, genre 0.41, repeated
0.20, self_loss 0.56 nats), so 64 prompts give a share an error of at
most 0.06 and repeated one of 0.025, and 32 openings 0.09 and 0.03: the
order of magnitude of each. The figures, all deterministic counts, are named continuations.openings.*
after the openings and continuations.* after the held-out texts, where the
same figures worked out on the text's true continuation are the human
reference of each score:

- repeated: the share of runs of 4 tokens that appeared earlier in the
  continuation; looping: the share of continuations where a run of 8
  tokens comes back (wpt.eval.text.first_repeat);
- distinct: the share of distinct runs of 4 tokens across the samples of
  one prompt (low: they all write the same thing);
- language and genre: the share of continuations in the prompt's language
  and of the prompt's genre (wpt.eval.text.language and genre: code,
  formulas, dialogue, lists or prose); python: of the prompts that are
  code, the share whose prompt and continuation parse;
- ended: the share of continuations that end the document within
  CONTINUATION tokens, and end_at: where they end, in tokens, among them;
- self_loss: what the continuation costs the model, in nats per token
  (far below the true text's: a loop the model finds easy);
- names_kept: the share of the names (capitalised words) of the
  continuation that the prompt holds; new_years: the years per 1,000
  tokens of the continuation that the prompt does not hold, both against
  the true continuation (more new years than the author wrote: invented
  dates);
- dependence, early and late: what the continuation's tokens 1 to HALF and
  HALF + 1 to CONTINUATION cost after another text's prompt less after
  their own, in nats per token: how much the continuation follows from its
  prompt, and whether it still does further on (late near 0: the text
  drifted away from its start).
"""

import statistics
from collections import defaultdict
from dataclasses import dataclass

from wpt_inference import TEMPERATURE, TOP_K
from wpt_tokenizer import Tokenizer
from wpt.eval import NotMeasured, Result
from wpt.eval.held_out import in_calls, long_enough, texts
from wpt.eval.probes.openings import openings
from wpt.eval.scores import from_values
from wpt.eval.sets import described, published_spread, read
from wpt.eval.writing import seed_of, written
from wpt.eval.text import distinct, first_repeat, genre, language, names, python_parses, repeated, years

PROMPTS = 64  # held-out texts: the module's docstring says why that many
OPENINGS = 32  # openings written by hand: the same
PROMPT = 256
CONTINUATION = 256
HALF = CONTINUATION // 2
SHORTEST = 16  # tokens a text holds past its prompt, at least
SAMPLES = 4
SEED = 0


def prompts_of(found) -> list:
    """Up to PROMPTS texts long enough, taken in turn from each (share, language)."""
    groups = defaultdict(list)
    for text in found.texts:
        if long_enough(text, PROMPT + SHORTEST + 1):
            groups[(text.share, text.language)].append(text)
    taken, turn = [], 0
    while len(taken) < PROMPTS and any(turn < len(group) for group in groups.values()):
        taken += [group[turn] for _, group in sorted(groups.items()) if turn < len(group)]
        turn += 1
    return taken[:PROMPTS]


def cut(tokens) -> list[int]:
    tokens = list(tokens)
    return tokens[:tokens.index(Tokenizer.END) + 1] if Tokenizer.END in tokens else tokens


def figures(tokens: list[int], decode, prompt_text: str, prompt_language: str, prompt_genre: str) -> dict:
    ended = bool(tokens) and tokens[-1] == Tokenizer.END
    body = tokens[:-1] if ended else tokens
    text = decode(body).decode("utf-8", "replace")
    found = {"repeated": repeated(body, 4), "looping": float(first_repeat(body, 8) is not None),
             "language": float(language(text) == prompt_language), "genre": float(genre(text) == prompt_genre),
             "ended": float(ended)}
    written = names(text)
    if written:
        known = set(names(prompt_text))
        found["names_kept"] = sum(name in known for name in written) / len(written)
    if ended:
        found["end_at"] = float(len(body))
    if body:
        found["new_years"] = 1000 * len(set(years(text)) - set(years(prompt_text))) / len(body)
    if prompt_genre == "code":
        found["python"] = float(python_parses(prompt_text + text))
    return found


def costs(context, prompts: list[list[int]], continuations: list[list[int]]) -> list[list[float]]:
    """The cost of each continuation's tokens after its prompt."""
    windows = [prompt + continuation for prompt, continuation in zip(prompts, continuations)]
    losses = in_calls(context.model.losses, windows)
    return [[float(x) for x in loss[len(prompt) - 1:len(prompt) - 1 + len(continuation)]]
            for loss, prompt, continuation in zip(losses, prompts, continuations)]


def dependence(context, prompts, swapped, continuations) -> list[dict]:
    """For each continuation, early and late: its cost after the swapped prompt less after its own."""
    own, other = costs(context, prompts, continuations), costs(context, swapped, continuations)
    found = []
    for a, b in zip(own, other):
        one = {"self_loss": statistics.fmean(a) if a else None}
        for name, span in (("early", slice(0, HALF)), ("late", slice(HALF, CONTINUATION))):
            if a[span]:
                one[f"dependence_{name}"] = statistics.fmean(b[span]) - statistics.fmean(a[span])
        found.append(one)
    return found


ABOUT = {"repeated": "share of runs of 4 tokens seen earlier in the continuation",
         "looping": "share of continuations where a run of 8 tokens comes back",
         "language": "share of continuations in the prompt's language",
         "genre": "share of continuations of the prompt's genre",
         "python": "of code prompts, share whose prompt and continuation parse",
         "ended": "share of continuations that end the document",
         "end_at": "where the continuations that end the document end, in tokens",
         "names_kept": "share of the continuation's names that the prompt holds",
         "new_years": "years per 1,000 tokens that the prompt does not hold",
         "self_loss": "what the continuation costs the model, nats per token",
         "dependence_early": "cost of tokens 1-128 after another prompt less after their own",
         "dependence_late": "cost of tokens 129-256 after another prompt less after their own",
         "distinct": "share of distinct runs of 4 tokens across one prompt's samples"}
UNITS = {"end_at": "tokens", "self_loss": "nats", "dependence_early": "nats", "dependence_late": "nats",
         "new_years": "per 1,000 tokens"}
LOSSES = ("self_loss", "dependence_early", "dependence_late")  # means of losses: the validation loss's spread


@dataclass
class Prompted:
    """A prompt the model continues: an id, the share and language it is counted in, its tokens, and the true
    continuation's when there is one (None for an opening written here)."""
    id: str
    share: str
    language: str
    prompt: list
    truth: list | None


def measure(context, found: list, numbers: list) -> dict:
    """{number: {"rows": {kind: figures}, "sampled": [bodies]}} of the prompts numbers of found: what the model
    writes after each (greedy, and SAMPLES samples, each from a seed of SEED, the prompt's id and the sample's
    number, so a prompt's samples do not depend on the others read), each kind's figures, and the dependence of each
    continuation on its prompt (its cost after the next prompt of found less after its own)."""
    decode = context.tokenizer.decode
    prompts = {number: [Tokenizer.END] + found[number].prompt for number in numbers}
    asked = [prompts[number] for number in numbers]
    greedy = {number: cut(one) for number, one in zip(numbers, written(context, asked, CONTINUATION,
                                                                        what="greedy writing"))}
    rows = written(context, [prompt for prompt in asked for _ in range(SAMPLES)], CONTINUATION,
                   [seed_of(SEED, found[number].id, row) for number in numbers for row in range(SAMPLES)],
                   temperature=TEMPERATURE, top_k=TOP_K, stops=[Tokenizer.END], what="sampled writing")
    sampled = {number: [cut(one) for one in rows[SAMPLES * at:SAMPLES * (at + 1)]] for at, number in enumerate(numbers)}
    kinds = {"greedy": greedy} | {f"sample{row}": {n: many[row] for n, many in sampled.items()}
                                  for row in range(SAMPLES)}
    if found[0].truth is not None:
        kinds = {"true": {number: found[number].truth for number in numbers}} | kinds
    others = [[Tokenizer.END] + found[(number + 1) % len(found)].prompt for number in numbers]
    result = {number: {"rows": {}, "sampled": [per_body(one) for one in sampled[number]],
                       "greedy": decode(per_body(greedy[number])).decode("utf-8", "replace")} for number in numbers}
    for kind, continuations in kinds.items():
        body = [per_body(continuations[number]) for number in numbers]
        extras = dependence(context, [prompts[number] for number in numbers], others, body)
        for number, extra in zip(numbers, extras):
            prompt_text = decode(prompts[number][1:]).decode("utf-8", "replace")
            row = figures(continuations[number], decode, prompt_text, found[number].language, genre(prompt_text))
            row.update({key: value for key, value in extra.items() if value is not None})
            result[number]["rows"][kind] = row
    return result


def scores_of(prefix: str, found: list, measured: dict, numbers: list) -> list:
    """The scores of the prompts numbers, named prefix.kind.figure. self_loss and the dependences are means of
    losses, decisive with the validation loss's seed spread; the other figures have no known seed spread."""
    per = {kind: [measured[number]["rows"][kind] for number in numbers]
           for kind in measured[numbers[0]]["rows"]} if numbers else {}
    read = [found[number] for number in numbers]
    scores = []
    for name in ABOUT:
        if name == "distinct":
            continue
        human = {one.id: row[name] for one, row in zip(read, per.get("true", [])) if name in row}
        human_value = statistics.fmean(human.values()) if human else None
        greedy_values = {one.id: row[name] for one, row in zip(read, per["greedy"]) if name in row}
        sampled_values = {}
        for index, one in enumerate(read):
            values = [per[f"sample{row}"][index][name] for row in range(SAMPLES) if name in per[f"sample{row}"][index]]
            if values:
                sampled_values[one.id] = statistics.fmean(values)
        better = "higher" if name in ("language", "genre", "python") else None
        spread = published_spread("nats", "loss") if name in LOSSES else None
        for kind, values in (("sampled", sampled_values), ("greedy", greedy_values)):
            if len(values) > 1:
                scores.append(from_values(f"{prefix}.{kind}.{name}", values, human=human_value, better=better,
                                          unit=UNITS.get(name, ""), spread=spread, about=ABOUT[name]))
    spread_ = {one.id: distinct(measured[number]["sampled"], 4) for one, number in zip(read, numbers)}
    spread_ = {key: value for key, value in spread_.items() if value is not None}
    if len(spread_) > 1:
        scores.append(from_values(f"{prefix}.sampled.distinct", spread_, better="higher", about=ABOUT["distinct"]))
    by_language = defaultdict(dict)
    for index, one in enumerate(read):
        by_language[one.language][one.id] = statistics.fmean(
            per[f"sample{row}"][index]["repeated"] for row in range(SAMPLES))
    for name, values in sorted(by_language.items()):
        if len(values) > 1:
            truth = [row["repeated"] for one, row in zip(read, per.get("true", [])) if one.language == name]
            scores.append(from_values(f"{prefix}.sampled.repeated.{name}", values,
                                      human=statistics.fmean(truth) if truth else None, diagnostic=True,
                                      about=f"{ABOUT['repeated']}, texts in {name}"))
    return scores


def continued(context, prefix: str, found: list) -> tuple[list, list, list, dict]:
    """(scores, figures of each prompt read, the greedy text of the first prompts read, the set's summary)
    after every prompt of found, in the order drawn from a seed (wpt.eval.sets)."""
    number_of = {one.id: number for number, one in enumerate(found)}
    measured = {}

    def batch(ids):
        if ids:
            measured.update(measure(context, found, [number_of[one] for one in ids]))

    scores, summary = read(context, [(one.id, (one.share, one.language)) for one in found], batch,
                           lambda ids: scores_of(prefix, found, measured, [number_of[one] for one in ids]),
                           key=f"{context.name}.{prefix}")
    numbers = list(measured)  # in the order read
    rows = [{"id": found[n].id, "share": found[n].share, "language": found[n].language, **measured[n]["rows"]}
            for n in numbers]
    shown = [{"id": found[n].id, "share": found[n].share, "greedy": measured[n]["greedy"]} for n in numbers[:4]]
    return scores, rows, shown, summary


def table(prefix: str, scores: list) -> list[str]:
    value = {one.name: one for one in scores}
    lines = ["| | greedy | sampled | true text |", "| --- | --- | --- | --- |"]
    for name in ABOUT:
        greedy_one, sampled_one = value.get(f"{prefix}.greedy.{name}"), value.get(f"{prefix}.sampled.{name}")
        reference = sampled_one or greedy_one
        if reference is None:
            continue
        human = "" if reference.human is None else f"{reference.human:.3f}"
        lines.append(f"| {name} | {'' if greedy_one is None else f'{greedy_one.value:.3f}'} | "
                     f"{'' if sampled_one is None else f'{sampled_one.value:.3f}'} | {human} |")
    return lines


def run(context) -> Result:
    encode = context.tokenizer.encode
    written = [Prompted(one.id, one.genre, one.language, encode(one.text.encode("utf-8")), None)
               for one in openings(OPENINGS)]
    scores, rows, shown, summary = continued(context, "continuations.openings", written)
    data = {"continuation": CONTINUATION, "samples": SAMPLES, "seed": SEED,
            "temperature": TEMPERATURE, "top_k": TOP_K, "openings": rows, "openings_shown": shown,
            "reading": summary}
    lines = [f"After {len(written)} openings written by hand (wpt.eval.probes.openings), the "
             f"model writes {CONTINUATION} tokens greedily and {SAMPLES} sampled texts (temperature {TEMPERATURE}, "
             f"the {TOP_K} likeliest tokens, seeds of {SEED}, the prompt's id and the sample's number); no true continuation. "
             + described(summary), ""] + table(
                 "continuations.openings", scores)
    try:
        held = prompts_of(texts(context))
        reason = None if held else f"no held-out text holds {PROMPT + SHORTEST} tokens"
    except NotMeasured as error:  # with --own-held-out, a model whose corpora hold none: the openings alone
        held, reason = [], str(error)
    if reason is not None:
        data["held_out"] = {"measured": False, "reason": reason}
        lines += ["", f"Not measured after held-out texts: {reason}."]
        return Result(data, "\n".join(lines), tuple(scores))
    found = [Prompted(text.id, text.share, text.language, text.tokens[:PROMPT].tolist(),
                      text.tokens[PROMPT:PROMPT + CONTINUATION].tolist()) for text in held]
    more, rows, shown, held_summary = continued(context, "continuations", found)
    # the held-out texts are named by id: their prompts are not kept
    data |= {"held_out": {"measured": True, "reading": held_summary}, "prompts": len(found), "prompt_tokens": PROMPT, "texts": rows,
             "shown": shown}
    lines += ["", f"After the first {PROMPT} tokens of {len(found)} held-out texts, the "
                  "same; the author's true continuation is the human reference. " + described(held_summary), ""] + table("continuations", more)
    return Result(data, "\n".join(lines), tuple(scores + more))


def per_body(tokens: list[int]) -> list[int]:
    return tokens[:-1] if tokens and tokens[-1] == Tokenizer.END else tokens
