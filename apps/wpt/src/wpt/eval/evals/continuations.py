"""Continuations: what the model writes after the opening of a document,
written by hand or the start of a held-out text, beside what the text's
author wrote there (docs/evaluation.md, "Continuations").

The prompts are OPENINGS openings of the run's split written by hand
(wpt.eval.probes.openings), with no true continuation, then, when the
model's corpus has a held-out part, the first PROMPT tokens of up to
PROMPTS held-out texts of the run's split that hold more than PROMPT +
SHORTEST tokens, taken in turn from each share and language so every
kind of text has its place, each after the start of a document
(Tokenizer.END). After each, the
model writes CONTINUATION tokens greedily (its likeliest tokens) and
SAMPLES texts sampled as wpt chat samples (wpt_inference.TEMPERATURE and
TOP_K, a generator seeded with SEED), each up to the end of a document.
The figures, all deterministic counts, are named continuations.openings.*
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
from wpt.eval.held_out import CHUNK_BYTES, in_calls, split_of, texts
from wpt.eval.probes.openings import openings
from wpt.eval.scores import from_values
from wpt.eval.text import distinct, first_repeat, genre, language, names, python_parses, repeated, years

BY_SPLIT = True
PROMPTS = 192
OPENINGS = 96
PROMPT = 256
CONTINUATION = 256
HALF = CONTINUATION // 2
SHORTEST = 16  # tokens a text holds past its prompt, at least
SAMPLES = 4
SEED = 0


def prompts_of(found, split: str) -> list:
    """Up to PROMPTS texts of the split long enough, taken in turn from each (share, language)."""
    groups = defaultdict(list)
    for text in found.texts:
        if split_of(text.start // CHUNK_BYTES) == split and len(text.tokens) > PROMPT + SHORTEST:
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


def dependence(context, prompts, continuations) -> list[dict]:
    """For each continuation, early and late: its cost after the next prompt less after its own."""
    swapped = prompts[1:] + prompts[:1]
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


@dataclass
class Prompted:
    """A prompt the model continues: an id, the share and language it is counted in, its tokens, and the true
    continuation's when there is one (None for an opening written here)."""
    id: str
    share: str
    language: str
    prompt: list
    truth: list | None


def continued(context, prefix: str, found: list) -> tuple[list, list, list]:
    """(scores, figures of each prompt, the greedy text of the first prompts) of the figures of the module's
    docstring after each prompt of found, named prefix.kind.figure."""
    decode = context.tokenizer.decode
    prompts = [[Tokenizer.END] + one.prompt for one in found]
    greedy = [None] * len(prompts)
    for length in sorted({len(one) for one in prompts}):  # the model writes after prompts of one length at a time
        numbers = [number for number, one in enumerate(prompts) if len(one) == length]
        for number, written in zip(numbers, context.model.greedy([prompts[number] for number in numbers],
                                                                  CONTINUATION)):
            greedy[number] = cut(written)
    generator = context.model.generator(SEED)
    sampled = []
    for prompt in prompts:
        writer = context.model.writer(prompt, SAMPLES, temperature=TEMPERATURE, top_k=TOP_K, stops=[Tokenizer.END],
                                      generator=generator)
        rows = writer.write({}, {row: CONTINUATION for row in range(SAMPLES)})
        sampled.append([cut(rows[row]) for row in range(SAMPLES)])
    kinds = {"greedy": greedy} | {f"sample{row}": [many[row] for many in sampled] for row in range(SAMPLES)}
    if found and found[0].truth is not None:
        kinds = {"true": [one.truth for one in found]} | kinds
    per = {}  # kind -> list of figure dicts, one per prompt
    for kind, continuations in kinds.items():
        rows = []
        for one, prompt, continuation in zip(found, prompts, continuations):
            prompt_text = decode(prompt[1:]).decode("utf-8", "replace")
            rows.append(figures(continuation, decode, prompt_text, one.language, genre(prompt_text)))
        body = [per_body(one) for one in continuations]
        for row, extra in zip(rows, dependence(context, prompts, body)):
            row.update({key: value for key, value in extra.items() if value is not None})
        per[kind] = rows
    scores = []
    for name in ABOUT:
        if name == "distinct":
            continue
        human = {one.id: row[name] for one, row in zip(found, per.get("true", [])) if name in row}
        human_value = statistics.fmean(human.values()) if human else None
        greedy_values = {one.id: row[name] for one, row in zip(found, per["greedy"]) if name in row}
        sampled_values = {}
        for number, one in enumerate(found):
            values = [per[f"sample{row}"][number][name] for row in range(SAMPLES)
                      if name in per[f"sample{row}"][number]]
            if values:
                sampled_values[one.id] = statistics.fmean(values)
        better = "higher" if name in ("language", "genre", "python") else None
        for kind, values in (("sampled", sampled_values), ("greedy", greedy_values)):
            if len(values) > 1:
                scores.append(from_values(f"{prefix}.{kind}.{name}", values, human=human_value, better=better,
                                          unit=UNITS.get(name, ""), about=ABOUT[name]))
    spread = {one.id: distinct([per_body(text) for text in many], 4) for one, many in zip(found, sampled)}
    spread = {key: value for key, value in spread.items() if value is not None}
    if len(spread) > 1:
        scores.append(from_values(f"{prefix}.sampled.distinct", spread, better="higher", about=ABOUT["distinct"]))
    by_language = defaultdict(dict)
    for number, one in enumerate(found):
        by_language[one.language][one.id] = statistics.fmean(
            per[f"sample{row}"][number]["repeated"] for row in range(SAMPLES))
    for name, values in sorted(by_language.items()):
        if len(values) > 1:
            truth = [row["repeated"] for one, row in zip(found, per.get("true", [])) if one.language == name]
            scores.append(from_values(f"{prefix}.sampled.repeated.{name}", values,
                                      human=statistics.fmean(truth) if truth else None,
                                      about=f"{ABOUT['repeated']}, texts in {name}"))
    rows = [{"id": one.id, "share": one.share, "language": one.language, **{kind: per[kind][number] for kind in per}}
            for number, one in enumerate(found)]
    shown = [{"id": one.id, "share": one.share, "greedy": decode(per_body(greedy[number])).decode("utf-8", "replace")}
             for number, one in enumerate(found[:4])]
    return scores, rows, shown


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
               for one in openings(context.split, OPENINGS)]
    scores, rows, shown = continued(context, "continuations.openings", written)
    data = {"split": context.split, "continuation": CONTINUATION, "samples": SAMPLES, "seed": SEED,
            "temperature": TEMPERATURE, "top_k": TOP_K, "openings": rows, "openings_shown": shown}
    lines = [f"After {len(written)} openings written by hand ({context.split} split, wpt.eval.probes.openings), the "
             f"model writes {CONTINUATION} tokens greedily and {SAMPLES} sampled texts (temperature {TEMPERATURE}, "
             f"the {TOP_K} likeliest tokens, seed {SEED}); no true continuation.", ""] + table(
                 "continuations.openings", scores)
    try:
        held = prompts_of(texts(context), context.split)
        reason = None if held else f"no held-out text of the {context.split} split holds {PROMPT + SHORTEST} tokens"
    except NotMeasured as error:
        held, reason = [], str(error)
    if reason is not None:
        data["held_out"] = {"measured": False, "reason": reason}
        lines += ["", f"Not measured after held-out texts: {reason}."]
        return Result(data, "\n".join(lines), tuple(scores))
    found = [Prompted(text.id, text.share, text.language, text.tokens[:PROMPT].tolist(),
                      text.tokens[PROMPT:PROMPT + CONTINUATION].tolist()) for text in held]
    more, rows, shown = continued(context, "continuations", found)
    # the held-out texts are named by id: their prompts are not kept
    data |= {"held_out": {"measured": True}, "prompts": len(found), "prompt_tokens": PROMPT, "texts": rows,
             "shown": shown}
    lines += ["", f"After the first {PROMPT} tokens of {len(found)} held-out texts of the {context.split} split, the "
                  "same; the author's true continuation is the human reference.", ""] + table("continuations", more)
    return Result(data, "\n".join(lines), tuple(scores + more))


def per_body(tokens: list[int]) -> list[int]:
    return tokens[:-1] if tokens and tokens[-1] == Tokenizer.END else tokens
