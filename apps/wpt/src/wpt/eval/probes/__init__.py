"""Hand-written probes: items whose expected words are known, made from
templates and word lists filled from a seed. No item is a text of the depot: every sentence is a template
of wpt.eval.probes.families filled with words of wpt.eval.probes.words.

    Item                      one probe: a prompt, the answers accepted, wrong answers of the same kind,
                              and what the model's writing must hold or not
    Family                    a family's maker, how many levels the set holds, and the cursor its level sets
    items(per_cell)           every item: per_cell items for each family, language and level
    guess(item)               the share of its candidates an item accepts
    windows(tokenizer, item)  the token windows that judge an item, each candidate read as text after it
    judged(item, figures)     an item's margin, choice, first token's rank and probability, from them
    check(item, text)         whether what the model wrote after an item passes its checks

A family with a difficulty cursor has levels from 1 up, its cursor
growing with the level without bound (the hand-overs to follow, the
distance to a fact, the digits of a sum), so a small model passes the
first levels and a stronger one goes further, on one scale. A family
whose question has no dimension that can grow has one level, and FLAT
times as many items in it. An item is made by its family's maker from a
random.Random seeded with its family, language, level and the number of
the draw, so the same items come out on every run. Items of one family,
language and level that come out with the same prompt and accepted
answers are made once (another draw instead, up to TRIES draws per item
asked). FIXED items of a family, language and level come first, whatever
the draw.

The kinds of item:

- choice: the prompt, then each answer accepted and each wrong answer
  read as text right after it (the prompt and the candidate encoded
  together, the candidate's cost the loss of every token after the tokens
  they share with the prompt alone): the margin is the cost of the
  cheapest wrong answer less that of the cheapest accepted one, in nats;
- pair: a minimal pair, each candidate a whole sentence after the start of
  a document, the right one first: the margin is the cost of the wrong
  sentence less the right one's;
- confidence: a prompt whose answer no one can know (an invented entity)
  beside the same prompt on a real one: the entropy of the model's
  distribution where the answer starts, and the probability of its
  likeliest token there.

A wrong answer fits the prompt's grammar as well as an accepted one, so
that only the item's question rules it out.
"""

import hashlib
import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from wpt_tokenizer import Tokenizer

from ..text import language, python_parses, unclosed

TRIES = 50
FLAT = 4  # a family of one level holds this many times per_cell items in it
CHOICE, PAIR, CONFIDENCE = "choice", "pair", "confidence"


@dataclass(frozen=True)
class Item:
    family: str
    language: str
    level: int
    prompt: str
    expected: tuple  # the answers accepted, as text right after the prompt (pair: the right sentence)
    distractors: tuple = ()  # wrong answers of the same kind (pair: the wrong sentence)
    kind: str = CHOICE
    forbidden: tuple = ()  # strings the model's writing after the prompt must not hold
    count: tuple | None = None  # (a word, how many times the writing must hold it as a whole word)
    checks: tuple = ()  # more checks of the writing: "closes", "python", "language:fr", "language:en", "genre:..."
    present: bool = True  # whether the writing must hold an accepted answer (a whole word, exact case)
    id: str = ""
    extra: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Family:
    """make(language, level, draw) makes one item; levels: how many levels from 1 the fixed set holds; cursor: what
    the level sets, in words, and at(level) its value at a level (a family of one level has neither); diagnostic:
    every figure of the family is a diagnostic, beside another family that holds its score."""
    make: Callable
    levels: int = 1
    cursor: str = ""
    at: Callable | None = None
    diagnostic: bool = False


def guess(item: Item) -> float:
    """The share of its candidates an item accepts: what picking one at random scores."""
    return len(item.expected) / (len(item.expected) + len(item.distractors))


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def items(per_cell: int, families=None) -> list[Item]:
    """per_cell items of each family, language and level in a fixed order (FLAT times as many for a family of one
    level), each with its id (family/language/level/number)."""
    from .families import FAMILIES, FIXED
    found = []
    for name, family in (families or FAMILIES).items():
        count = per_cell * (FLAT if family.levels == 1 else 1)
        for language_ in ("fr", "en"):
            for level in range(1, family.levels + 1):
                seen, number, tries = set(), 0, 0
                fixed = list(FIXED.get((name, language_, level), []))
                while number < count and tries < count * TRIES:
                    if fixed:
                        item = fixed.pop(0)
                    else:
                        draw = random.Random(_seed(name, language_, level, tries))
                        tries += 1
                        item = family.make(language_, level, draw)
                    if item is None:
                        continue
                    key = (item.prompt, item.expected)
                    if key in seen:
                        continue
                    seen.add(key)
                    found.append(Item(**{**item.__dict__, "family": name, "language": language_, "level": level,
                                         "id": f"{name}/{language_}/{level}/{number}"}))
                    number += 1
    return found


def encoded(tokenizer, text: str) -> list[int]:
    return [Tokenizer.END] + tokenizer.encode(text.encode("utf-8"))


def shared(a: list[int], b: list[int]) -> int:
    """How many tokens a and b share from their start."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def windows(tokenizer, item: Item) -> list[tuple[list[int], int]]:
    """(window, where its candidate's tokens start) of each candidate of the item, accepted ones first: a choice
    or a confidence item's candidate encoded with the prompt, starting after the tokens it shares with the prompt
    alone; a pair's sentence after END."""
    if item.kind == PAIR:
        return [(encoded(tokenizer, sentence), 1) for sentence in item.expected + item.distractors]
    prompt = encoded(tokenizer, item.prompt)
    found = []
    for candidate in item.expected + item.distractors:
        window = encoded(tokenizer, item.prompt + candidate)
        found.append((window, max(min(shared(prompt, window), len(window) - 1), 1)))
    return found


def judged(item: Item, figures: list[tuple[int, dict]]) -> dict:
    """The item's margin (nats), whether its accepted answer is the cheapest (chosen), and the rank, probability,
    entropy and likeliest token's probability where the first accepted answer starts; figures: for each window
    of windows(item), (where its candidate starts, measures of that window)."""
    costs = [float(measured["loss"][start - 1:].sum()) for start, measured in figures]
    right, wrong = costs[:len(item.expected)], costs[len(item.expected):]
    start, first = figures[0]
    found = {"rank": int(first["rank"][start - 1]), "probability": math.exp(-float(first["loss"][start - 1])),
             "entropy": float(first["entropy"][start - 1]), "top_probability": float(first["top_probability"][start - 1])}
    if wrong:
        found["margin"] = min(wrong) - min(right)
        found["chosen"] = min(right) < min(wrong)
    return found


def _word_count(text: str, word: str) -> int:
    return len(re.findall(rf"(?<!\w){re.escape(word)}(?!\w)", text))


def check(item: Item, text: str) -> dict:
    """Each check of what the model wrote after the item, and whether all pass: present (an accepted answer
    as a whole word, exact case), forbidden (none of them), count (the word exactly that many times), and the
    item's own checks: closes (the prompt and the writing leave no bracket, quote, environment or fence open),
    python (the prompt and the writing parse), language:X (the writing is in X), genre:X."""
    from ..text import genre
    found = {}
    if item.present and item.kind == CHOICE:
        found["present"] = any(_word_count(text, answer.strip()) > 0 for answer in item.expected if answer.strip())
    if item.forbidden:  # read after the prompt's last character, so a string may start at the line's start
        found["forbidden"] = not any(word in item.prompt[-1:] + text for word in item.forbidden)
    if item.count:
        word, times = item.count
        found["count"] = _word_count(text, word) == times
    for one in item.checks:
        if one == "closes":
            found["closes"] = unclosed(item.prompt + text) == 0
        elif one == "python":
            found["python"] = python_parses(item.prompt + text)
        elif one.startswith("language:"):
            found[one] = language(text) == one.split(":", 1)[1]
        elif one.startswith("genre:"):
            found[one] = genre(item.prompt.split("\n", 1)[-1] + text) == one.split(":", 1)[1]
    found["passed"] = all(found.values()) if found else None
    return found
