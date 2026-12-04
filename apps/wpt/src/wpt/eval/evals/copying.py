"""Copying: does the model reuse what its context says, and how much of it?

Every prompt is made here from a seed, so no prompt is in the corpus, and
the answer is in the prompt alone. A document starts before each one
(Tokenizer.END), as wpt chat starts one. The words are tokens of the
model's vocabulary that are one whole word (a space, then 3 to 10 lowercase
letters), drawn at random. Two measures, each with a difficulty cursor
that grows with its level without bound:

- sequence: a sequence of 2 ** (level + 1) distinct words in a random
  order, written three times; its levels are those whose sequence the
  vocabulary's words can fill, up to SEQUENCE_LEVELS (8,192 words, about
  24,600 tokens read). gain: the mean cost in nats of a word of the
  sequence the first time it is read less the third time; with no
  copying it is 0. tokens: the share of the third copy's words that are
  the model's likeliest token where they stand. level: the level reached
  when a sequence passes as its whole third copy is the model's likeliest
  tokens, so that the model would write it back (a model needs a few words
  of the second copy to find its place in the first).
- stated: counted(level) values of one kind (a word, or a number of 4
  digits) stated in a row, each under its own key ("The code of box 3 is
  7391."), then one of them asked for again ("I repeat, the code of box 3
  is"), in English and in French, up to KEPT_LEVELS (192 values). The
  tokenizer may join the period after the value to its last letters or
  digits (" 73" "91."), so the value is judged as text, never by its
  tokens. choice: the asked value followed by a period costs the model
  fewer nats than 3 others followed by a period, the other values the text
  states, or values it never states when it states fewer than 4 (chance
  is 1 in 4); margin: the cheapest other value's cost less the asked
  one's, in nats; written: the text of the model's likeliest tokens after
  the prompt, leading spaces aside, is the value, then the end of the text
  or a character that is neither a letter nor a digit; level: the level
  reached on choice, corrected for guessing; first_rank and
  first_probability: the median rank (1: the likeliest) and the mean
  probability of the first token of the value followed by a period, at
  the place where the answer starts.

A level reached (wpt.eval.scores.level_reached) is the sum over the
levels of the share of prompts passed: a model that passes the first
three levels and none after reaches 3.

Every score's items are the prompts, by measure and number. The prompts
are drawn once from SEED and every one is read (wpt.eval.sets); gain, a
difference of losses, has the validation loss's seed spread, tokens,
choice and written, shares of right answers, the published one. The words
are drawn from the whole-word tokens of the model's vocabulary, so two
models of one vocabulary read the same prompts.

Why PROMPTS of each level, kind and language: a level reached comes from
the levels where success moves, about three; a sequence passes or fails
(a spread of 0.5 at most), so SEQUENCES = 2 x PROMPTS sequences a level
give the sequence's level an error near the square root of 3 x 0.25 / 16,
0.2 of a level; a stated value corrected for guessing varies by about 0.67
there, and the 4 x PROMPTS values of a level give its level an error near
the square root of 3 x 0.44 / 32, 0.2 as well. The gain varied by 1.1 nats from one prompt to the next
against a value of 8.1 on a 32M model, so the about 190 sequences give it
an error under 0.1 nats, and each share one under 0.04.
"""

import math
import random
import statistics

from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.held_out import in_calls
from wpt.eval.scores import from_values, level_reached
from wpt.eval import writing
from wpt.eval.sets import described, published_spread, read

SEED = 0
PROMPTS = 8  # stated values of each level, kind and language: the module's docstring says why
SEQUENCES = 2 * PROMPTS  # sequences of each level
SEQUENCE_LEVELS = 12  # the longest sequence: 2 ** 13 words
KEPT_LEVELS = 15  # the most values stated: counted(15)
MORE = 4  # tokens written past the longest stated value: what follows it decides whether it ended
FEWEST_WORDS = 16  # whole-word tokens the vocabulary must hold for a measure to mean something
CHOICES = 4  # values each stated prompt is judged on: the asked one, then 3 others
SENTENCES = {  # (how a value is stated under its key, how it is asked again)
    "en": [("The code of box {key} is{value}.", "I repeat, the code of box {key} is"),
           ("Item {key} is called{value}.", "As I said, item {key} is called"),
           ("The answer to question {key} is{value}.", "Once more, the answer to question {key} is"),
           ("The word of line {key} is{value}.", "Again, the word of line {key} is")],
    "fr": [("Le code de la boîte {key} est{value}.", "Je répète, le code de la boîte {key} est"),
           ("L'objet {key} s'appelle{value}.", "Comme je l'ai dit, l'objet {key} s'appelle"),
           ("La réponse à la question {key} est{value}.", "Encore une fois, la réponse à la question {key} est"),
           ("Le mot de la ligne {key} est{value}.", "Je redis, le mot de la ligne {key} est")],
}


def counted(level):
    """The values stated at a level: 1, 2, 3, 4, 6, 8, 12, 16, 24, ..."""
    if level <= 2:
        return level
    return 2 ** (level // 2) if level % 2 == 0 else 3 * 2 ** ((level - 3) // 2)


def length(level):
    """The words of a sequence at a level: 4, 8, 16, ..."""
    return 2 ** (level + 1)


def whole_words(tokenizer) -> list[int]:
    """The tokens that are one whole word: a space, then 3 to 10 lowercase letters."""
    found = []
    for token in range(tokenizer.vocab_size):
        if token == Tokenizer.END:
            continue
        text = tokenizer.decode([token])
        if text[:1] == b" " and 3 <= len(text) - 1 <= 10 and text[1:].isalpha() and text[1:].islower() \
                and text.isascii():
            found.append(token)
    return found


def sequences(context, drawn: list[list[int]]) -> list[dict]:
    """For each sequence drawn, read three times after END: the mean cost of its words the first and the third
    time, and the share of the third copy's words that are the model's likeliest token."""
    measured = in_calls(context.model.measures, [[Tokenizer.END] + one * 3 for one in drawn])
    found = []
    for figures, one in zip(measured, drawn):
        # the figures at index i are those of the window's token i + 1: the first copy's are 0 to n - 1
        n = len(one)
        loss, rank = figures["loss"], figures["rank"]
        found.append({"first": float(loss[:n].mean()), "third": float(loss[2 * n:].mean()),
                      "right": float((rank[2 * n:] == 1).mean())})
    return found


def writes(text: str, value: str) -> bool:
    """Whether text, leading spaces aside, is value (leading spaces aside)
    ended there: by the end of the text or by a character that is neither a
    letter nor a digit."""
    text, value = text.lstrip(" "), value.lstrip(" ")
    return text.startswith(value) and not text[len(value):len(value) + 1].isalnum()


def stated(context, asked: list[tuple[str, list[bytes]]]) -> list[dict]:
    """For each (prompt, values): the asked value then the others it is judged against, each as it follows the
    prompt. Every sentence ends a value with a period, which the tokenizer may join to the value's last letters
    or digits, so each value is scored followed by that period, cut as the prompt cuts the stated ones. Each
    prompt's margin, whether the model writes the value, and the rank and probability of the value's first
    token."""
    tokenizer, model = context.tokenizer, context.model
    prompts, windows, longest = [], [], 0
    for text, values in asked:
        prompt = [Tokenizer.END] + tokenizer.encode(text.encode())
        prompts.append(prompt)
        ended = [tokenizer.encode(value + b".") for value in values]
        longest = max(longest, *map(len, ended))
        windows += [prompt + one for one in ended]
    measured = in_calls(model.measures, windows)
    written = writing.written(context, prompts, longest + MORE)
    found, start = [], 0
    for prompt, (_, values), text in zip(prompts, asked, written):
        mine = measured[start:start + len(values)]
        start += len(values)
        cost = [float(one["loss"][len(prompt) - 1:].sum()) for one in mine]
        found.append({"margin": min(cost[1:]) - cost[0],
                      "right": writes(tokenizer.decode(text).decode("utf-8", "replace"), values[0].decode()),
                      "rank": int(mine[0]["rank"][len(prompt) - 1]),
                      "probability": math.exp(-float(mine[0]["loss"][len(prompt) - 1]))})
    return found


def stated_prompt(draw, sentence: tuple, values: list[bytes], kept: int) -> tuple[str, list[bytes]]:
    """The prompt that states the first `kept` values under keys 1 to kept and asks one of them again, and the
    values it is judged on: the asked one, then CHOICES - 1 others, stated ones first."""
    said, asked = sentence
    shown = values[:kept]
    chosen = draw.randrange(kept)
    others = [one for number, one in enumerate(shown) if number != chosen]
    others = draw.sample(others, min(CHOICES - 1, len(others))) + values[kept:]
    text = " ".join(said.format(key=number, value=value.decode()) for number, value in enumerate(shown, start=1))
    return f"{text} {asked.format(key=chosen + 1)}", [shown[chosen]] + others[:CHOICES - 1]


def drawn_items(words: list[int], tokenizer) -> dict:
    """Every prompt of the test, drawn from SEED in a fixed order: {id: ("sequence", level, words) or ("stated",
    level, prompt, values)}, the ids sequence/level/n and language/kind/level/n. A level whose sequence or values
    the vocabulary's words cannot fill is left out."""
    draw = random.Random(SEED)
    found = {}
    for level in range(1, SEQUENCE_LEVELS + 1):
        if length(level) <= len(words):
            found |= {f"sequence/{level}/{n}": ("sequence", level, draw.sample(words, length(level)))
                      for n in range(SEQUENCES)}
    for language, sentences in SENTENCES.items():
        for level in range(1, KEPT_LEVELS + 1):
            kept = counted(level)
            drawn = max(kept, 1) + CHOICES - 1
            kinds = {"number": [[f" {one}".encode() for one in draw.sample(range(1000, 10000), drawn)]
                                for _ in range(PROMPTS)]}
            if drawn <= len(words):
                kinds["word"] = [[tokenizer.decode([token]) for token in draw.sample(words, drawn)]
                                 for _ in range(PROMPTS)]
            for kind, values in kinds.items():
                found |= {f"{language}/{kind}/{level}/{n}": ("stated", level, *stated_prompt(
                    draw, sentences[n % len(sentences)], one, kept)) for n, one in enumerate(values)}
    return found


def scores_of(results: dict, levels: dict) -> list:
    """The scores of the prompts measured ({id: figures}); levels: {"sequence": its levels, "stated": its}."""
    right = published_spread("", "right")
    sequence = {key: one for key, one in results.items() if key.startswith("sequence/")}
    said = {key: one for key, one in results.items() if not key.startswith("sequence/")}
    scores = []
    if sequence:
        scores += [from_values("copying.sequence.gain", {key: one["first"] - one["third"]
                                                         for key, one in sequence.items()},
                               chance=0.0, better="higher", unit="nats", spread=published_spread("nats", "loss"),
                               about="a word's cost the first time it is read less the third time"),
                   from_values("copying.sequence.tokens", {key: one["right"] for key, one in sequence.items()},
                               ceiling=1.0, better="higher", spread=right,
                               about="share of the third copy's words that are the likeliest token"),
                   level_reached("copying.sequence.level",
                                 {key: (one["level"], float(one["right"] == 1), 0.0) for key, one in sequence.items()},
                                 levels["sequence"], about="levels of sequence length the model copies whole")]
    if said:
        guess = 1 / CHOICES
        scores += [from_values("copying.stated.margin", {key: one["margin"] for key, one in said.items()}, chance=0.0,
                               better="higher", unit="nats", about="cheapest other value's cost less the asked one's"),
                   from_values("copying.stated.choice", {key: float(one["margin"] > 0) for key, one in said.items()},
                               chance=guess, ceiling=1.0, better="higher", spread=right,
                               about=f"share where the asked value is the likeliest of {CHOICES}"),
                   from_values("copying.stated.written", {key: float(one["right"]) for key, one in said.items()},
                               ceiling=1.0, better="higher", spread=right,
                               about="share where the likeliest tokens write the asked value"),
                   level_reached("copying.stated.level",
                                 {key: (one["level"], (float(one["margin"] > 0) - guess) / (1 - guess), 0.0)
                                  for key, one in said.items()}, levels["stated"],
                                 about="levels of values stated the model keeps, corrected for guessing")]
    return scores


def run(context) -> Result:
    words = whole_words(context.tokenizer)
    data = {"seed": SEED, "words": len(words), "chance": 1 / CHOICES}
    if len(words) < FEWEST_WORDS:
        return Result(data, f"The vocabulary holds {len(words)} tokens that are one whole word, fewer than the "
                            f"{FEWEST_WORDS} the test needs: nothing measured.")
    asked = drawn_items(words, context.tokenizer)
    levels = {"sequence": max((one[1] for one in asked.values() if one[0] == "sequence"), default=0),
              "stated": KEPT_LEVELS}
    results = {}

    def measure(ids):
        drawn = [key for key in ids if asked[key][0] == "sequence"]
        if drawn:
            results.update(zip(drawn, ({**one, "level": asked[key][1]} for key, one in
                                       zip(drawn, sequences(context, [asked[key][2] for key in drawn])))))
        said = [key for key in ids if asked[key][0] == "stated"]
        if said:
            results.update(zip(said, ({**one, "level": asked[key][1]} for key, one in
                                      zip(said, stated(context, [asked[key][2:] for key in said])))))

    units = [(key, key.rsplit("/", 1)[0]) for key in asked]
    scores, summary = read(context, units, measure,
                           lambda ids: scores_of({key: results[key] for key in ids}, levels))
    data["reading"] = summary
    value = {one.name: one for one in scores}
    sequence = [one for key, one in results.items() if key.startswith("sequence/")]
    lines = []
    if sequence:
        by_level = {level: [one for one in sequence if one["level"] == level]
                    for level in range(1, levels["sequence"] + 1)}
        reached = value["copying.sequence.level"]
        data["sequence"] = {"prompts": len(sequence), "levels": levels["sequence"],
                            "tokens": statistics.fmean(one["right"] for one in sequence),
                            "whole": {length(level): statistics.fmean(one["right"] == 1 for one in found)
                                      for level, found in by_level.items() if found},
                            "first_nats": statistics.fmean(one["first"] for one in sequence),
                            "repeated_nats": statistics.fmean(one["third"] for one in sequence),
                            "level": reached.value}
        lines += [f"{len(sequence)} sequences of 4 to {length(levels['sequence']):,} words drawn from {len(words):,}, "
                  f"written three times. Level reached: {reached.value:.1f} ± {reached.error:.1f} of {levels['sequence']} "
                  "(a sequence passes when its whole third copy is the model's likeliest tokens). Share of sequences copied whole, by length: "
                  + ", ".join(f"{words_:,}: {share:.0%}" for words_, share in data["sequence"]["whole"].items())
                  + f". A word of a sequence costs {data['sequence']['first_nats']:.2f} nats the first time it is "
                  f"read and {data['sequence']['repeated_nats']:.2f} the third time.", ""]
    lines += [f"Values stated in a row, from 1 to {counted(KEPT_LEVELS)}, then one asked for again. "
              f"{described(summary)} "
              f"choice: the asked value, followed by the sentence's period, is the likeliest of {CHOICES} (chance "
              f"{1 / CHOICES:.0%}); written: the text the model writes is the value, ended there; level: the levels "
              "of values stated the model keeps, corrected for guessing, of "
              f"{KEPT_LEVELS}; first token: the median rank (1: the likeliest) and the mean probability of the "
              "value's first token, as the prompt cuts it, where the answer starts.", "",
              "| | prompts | level | choice | margin | written | first token's rank | first token's probability |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    data["stated"] = {}
    for language in SENTENCES:
        for kind in ("word", "number"):
            found = {key: one for key, one in results.items() if key.startswith(f"{language}/{kind}/")}
            if not found:
                continue
            guess = 1 / CHOICES
            mine = level_reached("", {key: (one["level"], (float(one["margin"] > 0) - guess) / (1 - guess), 0.0)
                                      for key, one in found.items()}, KEPT_LEVELS)
            one = {"prompts": len(found), "level": mine.value,
                   "choice": statistics.fmean(x["margin"] > 0 for x in found.values()),
                   "margin": statistics.fmean(x["margin"] for x in found.values()),
                   "written": statistics.fmean(x["right"] for x in found.values()),
                   "first_rank": statistics.median(x["rank"] for x in found.values()),
                   "first_probability": statistics.fmean(x["probability"] for x in found.values())}
            data["stated"].setdefault(language, {})[kind] = one
            lines.append(f"| {language}, {kind} | {one['prompts']} | {one['level']:.1f} | {one['choice']:.0%} | "
                         f"{one['margin']:.2f} | {one['written']:.0%} | {one['first_rank']:g} | "
                         f"{one['first_probability']:.3f} |")
    return Result(data, "\n".join(lines), tuple(scores))
