"""General knowledge: does the model know what everyone knows?

Each question of general_knowledge.json is a sentence to complete with one
answer that leaves no doubt ("The capital of Italy is" Rome), asked in
French and in English, with three wrong answers of the same kind. A
document starts before the sentence (Tokenizer.END), as wpt chat starts
one. Measures, for each language and each topic:

- margin: what the cheapest wrong answer costs the model after the
  sentence (the sum over its tokens, in nats) less what the right one
  costs;
- choice: the answer is the one of the four that costs the model the
  fewest nats after the sentence;
- the chance of both: what a model that learned nothing gives, which
  prefers the answer of fewest tokens (wpt.eval.scores.uniform_choice);
- written: the model's likeliest WRITTEN tokens
  after the sentence start with the answer, case and the spaces before it
  aside;
- the answer's first token, right after the sentence: the median of its
  rank among the model's scores (1: the likeliest), the share of answers
  where it is the likeliest (top 1) and among the TOP likeliest (top 10),
  and its mean probability. These move before the model writes the
  answer, so a small model that does not know it yet still shows how
  close it comes.

The answer follows the sentence after a space, except after an apostrophe
("l'" automne). Every score's items are the questions, by language and
number; the figures by language and topic are diagnostics. Every question
of general_knowledge.json is read (wpt.eval.sets), 168 on both languages:
choice and written, shares of right answers, have the published seed
spread. All of them, since they are few and each is a short reading: a
share varies by at most 0.5 from one question to the next, so its error
stays under 0.04.
"""

import json
import math
import statistics
from pathlib import Path

from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.scores import from_values, uniform_choice
from wpt.eval.sets import described, published_spread, read

QUESTIONS = Path(__file__).with_suffix(".json")
LANGUAGES = ("fr", "en")
WRITTEN = 8  # tokens the model writes after the sentence
TOP = 10  # an answer whose first token is among the TOP likeliest counts in top 10


def joined(prompt: str, answer: str) -> str:
    """The answer as it follows the prompt: after a space, or right after an apostrophe."""
    return answer if prompt.endswith(("'", "’")) else " " + answer


def asked(context, questions: list[dict]) -> list[dict]:
    """Each question's answer: whether the right one costs the fewest nats
    of the four, whether the model writes it, and the rank and probability
    of its first token. The model is asked once for every cost, once for
    the ranks, and, when the run writes, once for the writing of the
    sentences of each length (greedy reads rows of one length)."""
    tokenizer = context.tokenizer
    prompts = [[Tokenizer.END] + tokenizer.encode(one["prompt"].encode()) for one in questions]
    windows = [ids + tokenizer.encode(joined(one["prompt"], answer).encode())
               for ids, one in zip(prompts, questions) for answer in [one["answer"]] + one["wrong"]]
    found = context.model.losses(windows)
    ranks = context.model.ranks(windows[::4])  # the right answer's windows
    lengths = {}
    for number, ids in enumerate(prompts):
        lengths.setdefault(len(ids), []).append(number)
    written = {}
    for numbers in lengths.values():
        written |= dict(zip(numbers, context.model.greedy([prompts[number] for number in numbers], WRITTEN)))
    answers = []
    for number, (ids, one) in enumerate(zip(prompts, questions)):
        costs = [float(found[4 * number + choice][len(ids) - 1:].sum()) for choice in range(4)]
        chance = uniform_choice([len(windows[4 * number + choice]) - len(ids) for choice in range(4)], 1,
                                math.log(context.model.config.vocab_size))
        text = tokenizer.decode(written[number]).decode("utf-8", errors="replace") if written else None
        # the loss and the rank at index len(ids) - 1 are those of the answer's first token
        answers.append({"prompt": one["prompt"], "answer": one["answer"], "chosen": costs.index(min(costs)) == 0,
                        "margin": min(costs[1:]) - costs[0], "chance": chance,
                        "written": None if text is None else text.strip().lower().startswith(one["answer"].lower()),
                        "text": text, "rank": int(ranks[number][len(ids) - 1]),
                        "probability": math.exp(-float(found[4 * number][len(ids) - 1]))})
    return answers


def share(found: list[dict], key: str) -> float | None:
    values = [one[key] for one in found if one[key] is not None]
    return sum(values) / len(values) if values else None


def scores_of(answers: dict, topics: list) -> list:
    """margin, choice, first token's rank (log2) and probability, and written when the run wrote, over the
    questions answered ({language/number: answer}), by language and by topic."""
    every = [(key, key.split("/")[0], one) for key, one in answers.items()]
    groups = {"general_knowledge": every}
    groups |= {f"general_knowledge.{language}": [x for x in every if x[1] == language] for language in LANGUAGES}
    groups |= {f"general_knowledge.{topic}": [x for x in every if x[2]["topic"] == topic] for topic in topics}
    found = []
    right = published_spread("", "right")
    for name, rows in groups.items():
        if not rows:
            continue
        part = name != "general_knowledge"
        found += [from_values(f"{name}.margin", {key: one["margin"] for key, _, one in rows},
                              chance=statistics.fmean(one["chance"]["margin"] for _, _, one in rows),
                              better="higher", unit="nats", diagnostic=part,
                              about="cheapest wrong answer's cost less the right one's"),
                  from_values(f"{name}.choice", {key: float(one["chosen"]) for key, _, one in rows},
                              chance=statistics.fmean(one["chance"]["chosen"] for _, _, one in rows),
                              ceiling=1.0, better="higher", diagnostic=part, spread=right,
                              about="share where the right answer is the likeliest of 4")]
        if name == "general_knowledge":
            found += [from_values(f"{name}.first_rank", {key: math.log2(one["rank"]) for key, _, one in rows},
                                  ceiling=0.0, better="lower", unit="log2 rank",
                                  about="log2 of the rank of the answer's first token"),
                      from_values(f"{name}.first_probability", {key: one["probability"] for key, _, one in rows},
                                  ceiling=1.0, better="higher", about="probability of the answer's first token")]
        written = {key: float(one["written"]) for key, _, one in rows if one["written"] is not None}
        if len(written) > 1:
            found.append(from_values(f"{name}.written", written, ceiling=1.0, better="higher", diagnostic=part,
                                     spread=right, about="share where the likeliest tokens start with the answer"))
    return found


def first_tokens(found: list[dict]) -> dict:
    """Of the answers' first tokens: the median rank, the shares in top 1
    and in top TOP, and the mean probability."""
    ranks = [one["rank"] for one in found]
    if not ranks:
        return {"rank": None, "top_1": 0.0, f"top_{TOP}": 0.0, "probability": 0.0}
    return {"rank": statistics.median(ranks), "top_1": sum(rank == 1 for rank in ranks) / len(ranks),
            f"top_{TOP}": sum(rank <= TOP for rank in ranks) / len(ranks),
            "probability": statistics.fmean(one["probability"] for one in found)}


def run(context) -> Result:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    topics = list(dict.fromkeys(one["topic"] for one in questions))
    keyed = {}

    def measure(ids):
        for language in LANGUAGES:
            numbers = [int(one.split("/")[1]) for one in ids if one.startswith(f"{language}/")]
            if numbers:
                found = asked(context, [questions[number][language] for number in numbers])
                keyed.update({f"{language}/{number}": dict(answer, topic=questions[number]["topic"])
                              for number, answer in zip(numbers, found)})

    units = [(f"{language}/{number}", (language, one["topic"])) for language in LANGUAGES
             for number, one in enumerate(questions)]
    scores, summary = read(context, units, measure,
                           lambda ids: scores_of({one: keyed[one] for one in ids}, topics))
    answers = {language: [keyed[key] for key, _ in units if key in keyed and key.startswith(f"{language}/")]
               for language in LANGUAGES}
    data = {"questions": len(questions), "chance": 0.25, "languages": {}, "reading": summary}
    lines = [f"{len(questions)} questions, each in French and in English. {described(summary)} choice: the right answer is the "
             "likeliest of four (chance 25%); written: the model writes it.", "",
             "| | " + " | ".join(f"{language} choice | {language} written" for language in LANGUAGES) + " |",
             "| --- |" + " --- | --- |" * len(LANGUAGES)]
    ranked = ["", f"The right answer's first token, right after the sentence: its median rank (1: the likeliest), "
                  f"how often it is the likeliest (top 1) or among the {TOP} likeliest (top {TOP}), and its mean "
                  "probability.", "",
              "| | " + " | ".join(f"{language} rank | {language} top 1 | {language} top {TOP} | {language} probability"
                                  for language in LANGUAGES) + " |",
              "| --- |" + " --- | --- | --- | --- |" * len(LANGUAGES)]
    for topic in [None] + topics:
        row, ranks = [], []
        for language in LANGUAGES:
            found = [one for one in answers[language] if topic is None or one["topic"] == topic]
            if not found:
                row += ["", ""]
                ranks += ["", "", "", ""]
                continue
            figures = {"choice": share(found, "chosen"), "written": share(found, "written"),
                       "margin": statistics.fmean(one["margin"] for one in found), **first_tokens(found)}
            data["languages"].setdefault(language, {})[topic or "all"] = figures
            row += [f"{figures['choice']:.0%}",
                    "" if figures["written"] is None else f"{figures['written']:.0%}"]
            ranks += [f"{figures['rank']:g}", f"{figures['top_1']:.0%}", f"{figures[f'top_{TOP}']:.0%}",
                      f"{figures['probability']:.3f}"]
        lines.append(f"| {topic or '**all**'} | " + " | ".join(row) + " |")
        ranked.append(f"| {topic or '**all**'} | " + " | ".join(ranks) + " |")
    data["answers"] = answers
    lines += ranked
    return Result(data, "\n".join(lines), tuple(scores))
