"""How much of each plain tag set a part takes so that every tag comes near
its target at once (docs/data-selection.md, "Balancing by tag"). Nothing
here knows what a tag means, reads a depot or talks to the freight: the
input is the bytes of each tag set (the tags its texts carry, as a
snapshot's summary gives them, less what earlier parts took), the bytes the
part takes and the exponent alpha. wpt_corpus.parts.shares calls it for
each share, and for all the plain texts without shares.

The tags' structure comes from the bytes alone:

- A tag lies inside another when at least INSIDE of its bytes also carry
  the other and the other is the larger (by bytes, then by name, so two tags
  of the same texts are not each inside the other). Its parent is the
  smallest tag it lies inside, so the tags form a tree; a tag inside no
  other hangs from the root, which holds every byte. The texts that carry no
  tag form one more child of the root, UNTAGGED.
- The children of one parent are siblings, whether their texts overlap or
  not. A text counts for each of its tags.

Each child's target is a part of its parent's: p ** alpha * sum(p) / sum(p
** alpha), p being each sibling's bytes over the parent's. Siblings that cut
their parent into disjoint pieces so split it in proportion to their bytes
raised to alpha; siblings that overlap keep, together, the share of the
parent they cover together. The root's target is the bytes the part takes.
alpha 1 gives every tag its natural share, alpha 0 gives siblings equal
shares.

The fractions are found by multiplicative updates: each round, every tag
set's fraction is multiplied by the mean, over its tags, of each tag's
target over what the fractions give it now; the fractions are then scaled
so the part takes its bytes, each at most 1, a text never taken twice, the
fractions held at 1 leaving their excess to the others. The rounds stop once
the bytes the fractions move in a round are at most SETTLED of the part's
bytes, or after ROUNDS. Targets that no fractions can meet together
(overlapping tags asking for more than their common texts give) end in a
compromise, not an error.

The rounds use sums, products and quotients only, every sum a running sum
in a fixed order, never a library's reduction whose order may change with
the machine or the threads, so the same input gives the same fractions
whatever the number of threads. The targets take a power, whose last bit
may differ between platforms' mathematical libraries: they are rounded to
DIGITS significant digits first, so such a bit almost never reaches them.

    balance(sets, total, alpha)   {tag set: the fraction of its bytes the part takes}
    tree(sets)                    {tag: its parent, None for the root}
    targets(sets, total, alpha)   {tag: the bytes it aims at}
"""

from collections.abc import Mapping

import numpy as np

ALPHA = 0.7  # the exponent of a request that names none
INSIDE = 0.99  # the share of a tag's bytes another must carry for the tag to lie inside it
ROUNDS = 10_000  # rounds of updates at most
SETTLED = 1e-6  # the rounds stop once the bytes the fractions move in a round are at most this share of the part's
DIGITS = 12  # significant digits the targets keep
UNTAGGED = ""  # the child of the root that holds the texts that carry no tag; never a tag's name, which is never empty


def _tags_of(tagset: tuple[str, ...]) -> tuple[str, ...]:
    """The tags a tag set counts for: its own, each once, or UNTAGGED when it has none."""
    return tuple(dict.fromkeys(tagset)) or (UNTAGGED,)


def _bytes(sets: Mapping[tuple[str, ...], int]) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """({tag: the bytes of the texts that carry it}, {tag: {other tag: the bytes of the texts that carry both}})."""
    held, shared = {}, {}
    for tagset, size in sets.items():
        tags = _tags_of(tagset)
        for tag in tags:
            held[tag] = held.get(tag, 0) + size
            into = shared.setdefault(tag, {})
            for other in tags:
                if other != tag:
                    into[other] = into.get(other, 0) + size
    return held, shared


def tree(sets: Mapping[tuple[str, ...], int]) -> dict[str, str | None]:
    """{tag: its parent, None for a child of the root} of the tags of sets
    ({tag set: its bytes}), UNTAGGED among them when a tag set has no tag."""
    held, shared = _bytes(sets)

    def rank(tag: str) -> tuple:
        return held[tag], tag

    parent = {}
    for tag in sorted(held):
        around = [other for other, both in shared[tag].items()
                  if other != UNTAGGED and tag != UNTAGGED and both >= INSIDE * held[tag] and rank(other) > rank(tag)]
        parent[tag] = min(around, key=rank) if around else None
    return parent


def targets(sets: Mapping[tuple[str, ...], int], total: float, alpha: float = ALPHA) -> dict[str, float]:
    """{tag: the bytes it aims at} when a part of total bytes is taken from
    sets ({tag set: its bytes}), each tag's share of its parent's target
    following its bytes raised to alpha, as the module says."""
    held, _ = _bytes(sets)
    parent = tree(sets)
    children = {}
    for tag in sorted(parent, key=lambda one: (held[one], one), reverse=True):
        children.setdefault(parent[tag], []).append(tag)
    whole = sum(sets.values())
    aimed = {None: float(total)}
    for node in sorted(children, key=lambda one: (float("inf"), "") if one is None else (held[one], one),
                       reverse=True):  # a parent is larger than its children: each is reached before them
        size = whole if node is None else held[node]
        if not size:
            continue
        shares = [held[child] / size for child in children[node]]
        raised = [float(f"{share ** alpha:.{DIGITS}g}") for share in shares]
        scale = sum(shares) / sum(raised)
        for child, one in zip(children[node], raised, strict=True):
            aimed[child] = aimed[node] * one * scale
    del aimed[None]
    return aimed


def _scaled(weights: np.ndarray, sizes: np.ndarray, total: float) -> np.ndarray:
    """The fractions proportional to weights, each at most 1, whose sizes add up to total: the largest are held
    at 1 and the others share what is left in proportion to their weights."""
    order = np.argsort(-weights, kind="stable")
    ordered, held = weights[order], sizes[order]
    before = np.concatenate([[0.0], np.cumsum(held)[:-1]])  # the sizes of the larger ones, held at 1
    after = np.cumsum((ordered * held)[::-1])[::-1]  # the weighted sizes of this one and the smaller ones
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (total - before) / after
    fits = np.flatnonzero(scale * ordered <= 1.0)
    first = int(fits[0]) if len(fits) else len(ordered)
    found = np.ones(len(weights))
    if first < len(ordered):
        found[order[first:]] = np.minimum(1.0, scale[first] * ordered[first:])
    return found


def balance(sets: Mapping[tuple[str, ...], int], total: float, alpha: float = ALPHA) -> dict[tuple[str, ...], float]:
    """{tag set: the fraction of its bytes a part of total bytes takes}, for
    sets ({tag set, a tuple of tags: the bytes of its texts}), as the module
    says: each fraction from 0 to 1, the fractions' bytes adding up to
    total, or to every byte when total is larger. A tag set of no bytes
    takes all of them."""
    keys = sorted(sets)
    found = dict.fromkeys(keys, 1.0)
    keys = [key for key in keys if sets[key] > 0]
    whole = sum(sets[key] for key in keys)
    if total >= whole:
        return found
    if total <= 0:
        return {**found, **dict.fromkeys(keys, 0.0)}
    sized = {key: sets[key] for key in keys}
    aimed = targets(sized, total, alpha)
    names = sorted(aimed)
    number = {tag: at for at, tag in enumerate(names)}
    pair_set, pair_tag = [], []
    for at, key in enumerate(keys):
        for tag in _tags_of(key):
            pair_set.append(at)
            pair_tag.append(number[tag])
    pair_set, pair_tag = np.array(pair_set, np.int64), np.array(pair_tag, np.int64)
    count = np.bincount(pair_set, minlength=len(keys)).astype(np.float64)
    sizes = np.array([sized[key] for key in keys], np.float64)
    target = np.array([aimed[tag] for tag in names], np.float64)
    fraction = _scaled(np.ones(len(keys)), sizes, total)
    for _ in range(ROUNDS):
        given = np.bincount(pair_tag, weights=(fraction * sizes)[pair_set], minlength=len(names))
        ratio = target / given
        step = np.bincount(pair_set, weights=ratio[pair_tag], minlength=len(keys)) / count
        moved = _scaled(fraction * step, sizes, total)
        settled = float(np.cumsum(np.abs(moved - fraction) * sizes)[-1]) <= SETTLED * total
        fraction = moved
        if settled:
            break
    return {**found, **{key: float(value) for key, value in zip(keys, fraction, strict=True)}}
