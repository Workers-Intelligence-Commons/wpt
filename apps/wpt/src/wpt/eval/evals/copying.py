"""Copying: does the model reuse what its context says?

Every prompt is made here from a seed, so no prompt is in the corpus, and
the answer is in the prompt alone. A document starts before each one
(Tokenizer.END), as wpt chat starts one. The words are tokens of the
model's vocabulary that are one whole word (a space, then 3 to 10 lowercase
letters), drawn at random. Two measures:

- sequence: SEQUENCE words in a random order, written three times. gain:
  the mean cost in nats of a word of the sequence the first time it is
  read less the third time; with no copying it is 0. The model also
  writes the second half after the sequence twice and its
  first half: tokens, the share of the written tokens that are the
  sequence's; whole, the share of prompts where all of them are.
- stated: a sentence states a value, a word or a number of 4 digits, and
  the next sentence asks for it ("The code is 7391. I repeat, the code
  is"), in English and in French. The tokenizer may join the period after
  the value to its last letters or digits (" 73" "91."), so the value is
  judged as text, never by its tokens. choice: the stated value followed
  by a period costs the model fewer nats than 3 other values of the same
  kind followed by a period (chance is 1 in 4); margin: the cheapest
  other value's cost less the stated one's, in nats; written: the
  text of the model's likeliest tokens after the
  prompt, leading spaces aside, is the value, then the end of the text or
  a character that is neither a letter nor a digit; first_rank and
  first_probability: the median rank (1: the likeliest) and the mean
  probability of the first token of the value followed by a period, at the
  place where the answer starts.

Every score's items are the prompts, by measure and number. The prompts
are drawn once from SEED and every one is read (wpt.eval.sets); gain, a
difference of losses, has the validation loss's seed spread, tokens,
choice and written, shares of right answers, the published one. The words
are drawn from the whole-word tokens of the model's vocabulary, so two
models of one vocabulary read the same prompts.

Why PROMPTS of each: measured on a 32M model, the gain varies by 1.1 nats
from one prompt to the next against a value of 8.1, and each share by at
most 0.2, so 64 prompts give the gain an error of 0.14 nats and each share
one of at most 0.025, and the 256 stated values together less than that.
"""

import math
import random
import statistics

from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.scores import from_values
from wpt.eval.sets import described, published_spread, read

SEED = 0
PROMPTS = 64  # of each measure, and of each kind of stated value: the module's docstring says why
SEQUENCE = 8  # words of a sequence
MORE = 4  # tokens written past the longest stated value: what follows it decides whether it ended
FEWEST_WORDS = 16  # whole-word tokens the vocabulary must hold for a measure to mean something
SENTENCES = {
    "en": ["The code is{}. I repeat, the code is", "My name is{}. As I said, my name is",
           "The answer is{}. Once more, the answer is", "The word of the day is{}. Again, the word of the day is"],
    "fr": ["Le code est{}. Je répète, le code est", "Mon nom est{}. Comme je l'ai dit, mon nom est",
           "La réponse est{}. Encore une fois, la réponse est", "Le mot du jour est{}. Je redis, le mot du jour est"],
}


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


def written_after(model, prompts: list[list[int]], steps: int) -> list[list[int]]:
    """The tokens the model writes after each prompt; greedy reads rows of
    one length, so the prompts of each length are asked together."""
    lengths = {}
    for number, ids in enumerate(prompts):
        lengths.setdefault(len(ids), []).append(number)
    found = {}
    for numbers in lengths.values():
        found |= dict(zip(numbers, model.greedy([prompts[number] for number in numbers], steps)))
    return [found[number] for number in range(len(prompts))]


def sequences(context, drawn: list[list[int]]) -> list[dict]:
    """For each sequence drawn: the mean cost of its words the first and the third time, and the share of its
    second half the model writes back after it twice and its first half."""
    half = SEQUENCE // 2
    costs = context.model.losses([[Tokenizer.END] + one * 3 for one in drawn])
    written = context.model.greedy([[Tokenizer.END] + one * 2 + one[:half] for one in drawn], SEQUENCE - half)
    # the loss at index i is the cost of the window's token i + 1: the first copy's are 0 to SEQUENCE - 1
    return [{"first": float(cost[:SEQUENCE].mean()), "third": float(cost[2 * SEQUENCE:].mean()),
             "right": sum(a == b for a, b in zip(tokens, one[half:])) / (SEQUENCE - half)}
            for cost, tokens, one in zip(costs, written, drawn)]


def writes(text: str, value: str) -> bool:
    """Whether text, leading spaces aside, is value (leading spaces aside)
    ended there: by the end of the text or by a character that is neither a
    letter nor a digit."""
    text, value = text.lstrip(" "), value.lstrip(" ")
    return text.startswith(value) and not text[len(value):len(value) + 1].isalnum()


def stated(context, asked: list[tuple[str, list[bytes]]]) -> list[dict]:
    """For each (sentence, values): the stated value then 3 others of its
    kind, each as it follows the sentence (a space first). Every sentence ends the
    value with a period, which the tokenizer may join to the value's last
    letters or digits, so each value is scored followed by that period, cut
    as the prompt cuts the stated one. Each prompt's margin, whether the model writes the value, and the rank and
    probability of the value's first token."""
    tokenizer, model = context.tokenizer, context.model
    prompts, windows, longest = [], [], 0
    for sentence, four in asked:
        prompt = [Tokenizer.END] + tokenizer.encode(sentence.format(four[0].decode()).encode())
        prompts.append(prompt)
        ended = [tokenizer.encode(value + b".") for value in four]
        longest = max(longest, *map(len, ended))
        windows += [prompt + one for one in ended]
    costs = model.losses(windows)
    ranks = model.ranks(windows[::4])
    written = written_after(model, prompts, longest + MORE)
    found = []
    for number, (prompt, (_, four)) in enumerate(zip(prompts, asked)):
        cost = [float(costs[4 * number + choice][len(prompt) - 1:].sum()) for choice in range(4)]
        found.append({"margin": min(cost[1:]) - cost[0],
                      "right": writes(tokenizer.decode(written[number]).decode("utf-8", "replace"),
                                      four[0].decode()),
                      "rank": int(ranks[number][len(prompt) - 1]),
                      "probability": math.exp(-float(costs[4 * number][len(prompt) - 1]))})
    return found


def drawn_items(words: list[int], tokenizer) -> dict:
    """Every prompt of the test, drawn from SEED in a fixed order: {id: ("sequence", words) or ("stated", sentence,
    values)}, the ids sequence/n and language/kind/n."""
    draw = random.Random(SEED)
    found = {f"sequence/{n}": ("sequence", draw.sample(words, SEQUENCE)) for n in range(PROMPTS)}
    for language, sentences in SENTENCES.items():
        kinds = {"word": [[tokenizer.decode([token]) for token in draw.sample(words, 4)] for _ in range(PROMPTS)],
                 "number": [[f" {number}".encode() for number in draw.sample(range(1000, 10000), 4)]
                            for _ in range(PROMPTS)]}
        for kind, values in kinds.items():
            found |= {f"{language}/{kind}/{n}": ("stated", sentences[n % len(sentences)], four)
                      for n, four in enumerate(values)}
    return found


def scores_of(results: dict) -> list:
    """The scores of the prompts measured ({id: figures})."""
    right = published_spread("", "right")
    sequence = {key[len("sequence/"):]: one for key, one in results.items() if key.startswith("sequence/")}
    said = {key: one for key, one in results.items() if not key.startswith("sequence/")}
    scores = []
    if sequence:
        scores += [from_values("copying.sequence.gain", {n: one["first"] - one["third"] for n, one in sequence.items()},
                               chance=0.0, better="higher", unit="nats", spread=published_spread("nats", "loss"),
                               about="a word's cost the first time it is read less the third time"),
                   from_values("copying.sequence.tokens", {n: one["right"] for n, one in sequence.items()},
                               ceiling=1.0, better="higher", spread=right,
                               about="share of the second half written back")]
    if said:
        scores += [from_values("copying.stated.margin", {key: one["margin"] for key, one in said.items()}, chance=0.0,
                               better="higher", unit="nats", about="cheapest other value's cost less the stated one's"),
                   from_values("copying.stated.choice", {key: float(one["margin"] > 0) for key, one in said.items()},
                               chance=0.25, ceiling=1.0, better="higher", spread=right,
                               about="share where the stated value is the likeliest of 4"),
                   from_values("copying.stated.written", {key: float(one["right"]) for key, one in said.items()},
                               ceiling=1.0, better="higher", spread=right,
                               about="share where the likeliest tokens write the stated value")]
    return scores


def run(context) -> Result:
    words = whole_words(context.tokenizer)
    data = {"seed": SEED, "words": len(words), "chance": 0.25}
    if len(words) < FEWEST_WORDS:
        return Result(data, f"The vocabulary holds {len(words)} tokens that are one whole word, fewer than the "
                            f"{FEWEST_WORDS} the test needs: nothing measured.")
    asked = drawn_items(words, context.tokenizer)
    results = {}

    def measure(ids):
        drawn = [key for key in ids if asked[key][0] == "sequence"]
        if drawn:
            results.update(zip(drawn, sequences(context, [asked[key][1] for key in drawn])))
        said = [key for key in ids if asked[key][0] == "stated"]
        if said:
            results.update(zip(said, stated(context, [asked[key][1:] for key in said])))

    units = [(key, key.rsplit("/", 1)[0]) for key in asked]
    scores, summary = read(context, units, measure, lambda ids: scores_of({key: results[key] for key in ids}))
    data["reading"] = summary
    sequence = [one for key, one in results.items() if key.startswith("sequence/")]
    lines = []
    if sequence:
        whole = sum(one["right"] == 1 for one in sequence) / len(sequence)
        tokens = statistics.fmean(one["right"] for one in sequence)
        data["sequence"] = {"prompts": len(sequence), "tokens": tokens, "whole": whole,
                            "first_nats": statistics.fmean(one["first"] for one in sequence),
                            "repeated_nats": statistics.fmean(one["third"] for one in sequence)}
        lines += [f"{len(sequence)} sequences of {SEQUENCE} words drawn from {len(words):,}, written three times. "
                  f"After it twice, then its first half, the model writes {tokens:.0%} of the second half's tokens, "
                  f"and the whole of it for {whole:.0%} of the sequences. A word of a sequence costs "
                  f"{data['sequence']['first_nats']:.2f} nats the first time it is read and "
                  f"{data['sequence']['repeated_nats']:.2f} the third time.", ""]
    lines += [f"A value stated in a sentence and asked for in the next. {described(summary)} choice: the "
              "stated value, followed by the sentence's period, is the likeliest of four (chance 25%); written: the "
              "text the model writes is the value, ended there; first token: the median rank (1: the likeliest) and "
              "the mean probability of the value's first token, as the prompt cuts it, where the answer starts.", "",
              "| | prompts | choice | margin | written | first token's rank | first token's probability |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    data["stated"] = {}
    for language in SENTENCES:
        for kind in ("word", "number"):
            found = [one for key, one in results.items() if key.startswith(f"{language}/{kind}/")]
            if not found:
                continue
            one = {"prompts": len(found), "choice": statistics.fmean(x["margin"] > 0 for x in found),
                   "margin": statistics.fmean(x["margin"] for x in found),
                   "written": statistics.fmean(x["right"] for x in found),
                   "first_rank": statistics.median(x["rank"] for x in found),
                   "first_probability": statistics.fmean(x["probability"] for x in found)}
            data["stated"].setdefault(language, {})[kind] = one
            lines.append(f"| {language}, {kind} | {one['prompts']} | {one['choice']:.0%} | {one['margin']:.2f} | "
                         f"{one['written']:.0%} | {one['first_rank']:g} | {one['first_probability']:.3f} |")
    return Result(data, "\n".join(lines), tuple(scores))
