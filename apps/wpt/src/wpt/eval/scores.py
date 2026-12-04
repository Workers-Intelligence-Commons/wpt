"""The scores a test returns, and the arithmetic every score shares: its
mark against chance and ceiling, the paired gap between two models on the
same items, and the Benjamini-Hochberg correction over many gaps
(docs/evaluation.md, "Scores").

    Score(name, value, error, items, ...)   one figure of a test, with what reading it needs
    ratio(items)                            a score's value and error from its items, sum(a) / sum(b)
    mean(values)                            a mean's value and error, as items of weight one
    mark(score)                             "informative", "at floor", "at ceiling" or "no error"
    paired(a, b)                            the gap a - b on the items both hold, and its error
    benjamini_hochberg(p_values, rate)      which of the p-values stay significant
    z_test(gap, error)                      the two-sided p-value of a gap
    uniform_choice(lengths, accepted, log_v)   a choice's margin and choice by a model that learned nothing
    level_reached(name, results, levels)    the level a set of items of graded difficulty reaches

A score's items are its parts for pairing: {item id: [numerator,
denominator]}, the value being sum(numerators) / sum(denominators) over
them. A mean has a denominator of 1 per item; bits per byte has the bits
and the bytes of each chunk of the held-out text. The ids are what two
models share: a chunk of bytes of the held-out text, a prompt, a probe.
"""

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

MARGIN = 2.0  # errors from chance or ceiling within which a score is marked at floor or at ceiling
INFORMATIVE, AT_FLOOR, AT_CEILING, NO_ERROR = "informative", "at floor", "at ceiling", "no error"


@dataclass(frozen=True)
class Score:
    """One figure of a test.

    name: unique in its test, dotted from general to particular; value and
    error (its standard error, None when unknown); items, the parts it is
    made of, for pairing ({id: [numerator, denominator]}, None when it has
    none); chance (what a model that learned nothing gives) and ceiling
    (the best possible), None when there is none; human, the same
    statistic on the true text where there is one; better, "higher",
    "lower" or None (closer to human, or neither); unit; diagnostic, a
    figure shown to explain the others and never a criterion of a
    decision; about, one line on what it measures; spread, its seed
    spread as docs/knowledge/run-to-run-spread.md gives it
    (wpt.eval.sets.published_spread), None when it gives none."""
    name: str
    value: float | None
    error: float | None = None
    items: dict | None = None
    chance: float | None = None
    ceiling: float | None = None
    human: float | None = None
    better: str | None = None
    unit: str = ""
    diagnostic: bool = False
    about: str = ""
    spread: float | None = None
    extra: dict = field(default_factory=dict)

    def record(self) -> dict:
        """What a result file keeps of it: every field, the mark included."""
        return {"name": self.name, "value": self.value, "error": self.error, "chance": self.chance,
                "ceiling": self.ceiling, "human": self.human, "better": self.better, "unit": self.unit,
                "diagnostic": self.diagnostic, "about": self.about, "mark": mark(self), "spread": self.spread,
                **self.extra,
                "items": self.items}


def ratio(items: dict) -> tuple[float | None, float | None]:
    """(sum(a) / sum(b), its standard error) over items {id: [a, b]}: the
    standard error of a ratio of two sums, from the spread of the items
    (sqrt(sum((a_i - r b_i)^2) / (n (n - 1))) over the mean b); None
    where it cannot be worked out (no denominator, fewer than two
    items)."""
    pairs = list(items.values())
    total_a, total_b = sum(a for a, _ in pairs), sum(b for _, b in pairs)
    if not pairs or total_b == 0:
        return None, None
    value = total_a / total_b
    n = len(pairs)
    if n < 2:
        return value, None
    residual = sum((a - value * b) ** 2 for a, b in pairs)
    return value, math.sqrt(residual / (n * (n - 1))) / (total_b / n)


def mean(values: dict) -> tuple[dict, float | None, float | None]:
    """(items, value, error) of a mean of {id: value}: each item of weight one."""
    items = {key: [float(value), 1.0] for key, value in values.items()}
    value, error = ratio(items)
    return items, value, error


def from_items(name, items: dict, **fields) -> Score:
    """A score whose value and error come from its items (ratio)."""
    value, error = ratio(items)
    return Score(name, value, error, items, **fields)


def from_values(name, values: dict, **fields) -> Score:
    """A score that is the mean of one value per item ({id: value})."""
    items, value, error = mean(values)
    return Score(name, value, error, items, **fields)


def mark(score) -> str:
    """Whether the score tells something of this model: at floor when it
    lies within MARGIN errors of chance, at ceiling within MARGIN errors of
    its ceiling, informative otherwise; no error when its error is unknown
    and it has a chance or a ceiling to be read against. A score with
    neither is informative."""
    value, error = _get(score, "value"), _get(score, "error")
    chance, ceiling = _get(score, "chance"), _get(score, "ceiling")
    if value is None:
        return NO_ERROR
    if chance is None and ceiling is None:
        return INFORMATIVE
    if error is None:
        return NO_ERROR
    if chance is not None and abs(value - chance) <= MARGIN * error:
        return AT_FLOOR
    if ceiling is not None and abs(value - ceiling) <= MARGIN * error:
        return AT_CEILING
    return INFORMATIVE


def _get(score, key):
    return score.get(key) if isinstance(score, dict) else getattr(score, key)


def paired(a: dict, b: dict) -> dict | None:
    """The gap between two scores' values on the items both hold ({id:
    [numerator, denominator]}): {gap, error, items}; each ratio's
    influence on its items (a_i - r b_i over the mean b) is paired item by
    item, so what the items share cancels. None with fewer than two items
    in common."""
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return None
    sides = []
    for items in (a, b):
        total_a = sum(items[key][0] for key in common)
        total_b = sum(items[key][1] for key in common)
        if total_b == 0:
            return None
        value, unit = total_a / total_b, total_b / len(common)
        sides.append((value, [(items[key][0] - value * items[key][1]) / unit for key in common]))
    (value_a, influence_a), (value_b, influence_b) = sides
    n = len(common)
    differences = [x - y for x, y in zip(influence_a, influence_b)]
    error = math.sqrt(sum(d * d for d in differences) / (n * (n - 1)))
    return {"gap": value_a - value_b, "error": error, "items": n, "value": value_a, "reference": value_b}


def z_test(gap: float, error: float | None) -> float | None:
    """The two-sided p-value of a gap of that standard error, from the normal law: 0 for a gap with no error, 1
    for none at all; None when the error is unknown."""
    if error is None:
        return None
    if error <= 0:
        return 0.0 if gap else 1.0
    return math.erfc(abs(gap) / error / math.sqrt(2))


def benjamini_hochberg(p_values: list, rate: float = 0.05) -> list[bool]:
    """For each p-value (None: not tested), whether it stays significant at
    a false discovery rate of `rate`: the largest k with p_(k) <= k rate /
    m, over the m p-values given, and every one at or below it."""
    tested = sorted((p, index) for index, p in enumerate(p_values) if p is not None)
    m, cut = len(tested), -1
    for k, (p, _) in enumerate(tested, start=1):
        if p <= k * rate / m:
            cut = k
    kept = {index for _, index in tested[:cut]} if cut > 0 else set()
    return [index in kept for index in range(len(p_values))]


def uniform_choice(lengths: list[int], accepted: int, log_v: float) -> dict:
    """What a model that learned nothing, every token at log_v nats, gives on a choice between candidates of
    these lengths in tokens, the first `accepted` of them accepted: {margin, chosen}. It prefers the fewest
    tokens: its margin is log_v times the tokens of the shortest wrong candidate less those of the shortest
    accepted one, and its choice 1 when an accepted candidate is strictly the shortest, 1 / n when n candidates
    share the fewest tokens with it, 0 otherwise. The chance of a margin or of a share of right choices is the
    mean of these over the items."""
    right, wrong = lengths[:accepted], lengths[accepted:]
    shortest = min(lengths)
    tied = sum(length == shortest for length in lengths)
    chosen = 0.0 if min(right) > shortest else (1.0 if min(wrong) > shortest else 1 / tied)
    return {"margin": log_v * (min(wrong) - min(right)), "chosen": chosen}


def level_reached(name, results: dict, levels: int, **fields) -> Score:
    """The level a set of items of graded difficulty reaches: results {item id: (level, success, chance)}, success
    1 for a right answer and 0 for what guessing scores (a choice among candidates corrected for guessing), chance
    the same for a model that learned nothing. The value is the sum over the levels of the mean success at each,
    the Spearman-Kärber estimate of where success falls below half: a model that passes the first three levels
    and none after reaches 3. Its error is the square root of the sum of each level's variance of the mean; its
    chance is the same sum of the chances, its ceiling `levels`. Its items, {id: [success / items of its level,
    1 / items]}, sum to its value, so that two models are paired on them."""
    by_level = defaultdict(list)
    for key, (level, success, chance) in results.items():
        by_level[level].append((key, success, chance))
    value = variance = chance_sum = 0.0
    items = {}
    for found in by_level.values():
        successes = [success for _, success, _ in found]
        value += statistics.fmean(successes)
        chance_sum += statistics.fmean(chance for _, _, chance in found)
        if len(found) > 1:
            variance += statistics.variance(successes) / len(found)
        items |= {key: [success / len(found), 1 / len(results)] for key, success, _ in found}
    return Score(name, value, math.sqrt(variance), items, chance=chance_sum, ceiling=float(levels), better="higher",
                 unit="levels", **fields)
