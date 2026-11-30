"""The balancing by tag of wpt_corpus.parts.balance (docs/data-selection.md,
"Balancing by tag"): the tree it derives from the bytes of each tag set
alone, alpha 1 giving the natural proportions and 0.5 their square root on
disjoint tags, every fraction between 0 and 1 adding up to the part's
bytes, and the same fractions for the same input in any order."""

import random

import pytest

from wpt_corpus.parts.balance import UNTAGGED, balance, targets, tree

# a dominant language (en) holding nested tags (mystery inside novel inside en, news inside en), a tag that
# overlaps two languages (long, mostly en but also de), languages disjoint from each other, and untagged texts
DEPOT = {("en", "novel"): 5000, ("en", "mystery", "novel"): 1000, ("en", "news"): 2000, ("en",): 1000,
         ("en", "long"): 400, ("en", "long", "novel"): 600, ("de",): 600, ("de", "long"): 300, ("fr",): 100,
         (): 50}


def given(sets, fractions) -> dict:
    """{tag: the bytes the fractions give it}, a text counting for each of its tags."""
    found = {}
    for tagset, fraction in fractions.items():
        for tag in tagset or (UNTAGGED,):
            found[tag] = found.get(tag, 0) + fraction * sets[tagset]
    return found


def test_the_tree_comes_from_inclusion_alone_overlapping_and_disjoint_tags_staying_siblings():
    assert tree(DEPOT) == {"en": None, "de": None, "fr": None, "long": None, UNTAGGED: None,
                           "novel": "en", "news": "en", "mystery": "novel"}


def test_a_tag_lies_inside_another_only_when_nearly_all_of_its_bytes_carry_it():
    # 99 of 100 bytes of b carry a: b lies inside a; 98 of 100 bytes of c carry a: c does not
    sets = {("a",): 1000, ("a", "b"): 99, ("b",): 1, ("a", "c"): 98, ("c",): 2}
    assert tree(sets) == {"a": None, "b": "a", "c": None}
    # two tags of the same texts: the one of the larger name hangs from the other, never each inside the other
    assert tree({("x", "y"): 10}) == {"x": "y", "y": None}


@pytest.mark.parametrize("alpha, expected", [(1.0, [90, 9, 1]), (0.5, [0.9 ** 0.5, 0.3, 0.1]),
                                             (0.0, [1, 1, 1])])
def test_alpha_one_keeps_the_natural_proportions_and_a_half_their_square_root_on_disjoint_tags(alpha, expected):
    sets = {("a",): 9000, ("b",): 900, ("c",): 100}
    fractions = balance(sets, 100, alpha)
    took = [fractions[key] * sets[key] for key in sorted(sets)]
    assert took == pytest.approx([100 * one / sum(expected) for one in expected], rel=1e-5)


def test_each_tag_comes_near_its_target_in_a_tree_of_nested_tags():
    nested = {tagset: size for tagset, size in DEPOT.items() if "long" not in tagset}
    aimed = targets(nested, 2000, 0.7)
    fractions = balance(nested, 2000, 0.7)
    assert sum(fractions[key] * nested[key] for key in nested) == pytest.approx(2000)
    # the root's children share the part by their bytes raised to alpha
    natural = given(nested, dict.fromkeys(nested, 1.0))
    root = {tag: natural[tag] for tag in ("en", "de", "fr", UNTAGGED)}
    scale = 2000 / sum(one ** 0.7 for one in root.values())
    assert {tag: aimed[tag] for tag in root} == pytest.approx({tag: one ** 0.7 * scale for tag, one in root.items()})
    # the dominant language takes less than its natural share, and the small ones more
    whole = sum(root.values())
    assert aimed["en"] < 2000 * natural["en"] / whole and aimed["fr"] > 2000 * natural["fr"] / whole
    assert given(nested, fractions) == pytest.approx(aimed, rel=0.01)


def test_tags_that_overlap_their_siblings_come_near_their_targets_up_to_one_factor_for_every_tag():
    # long overlaps en and de, so the targets of the root's children add up to more than the part: the fit
    # brings every tag to about the same multiple of its target
    aimed = targets(DEPOT, 2000, 0.7)
    took = given(DEPOT, balance(DEPOT, 2000, 0.7))
    factors = [took[tag] / aimed[tag] for tag in aimed]
    assert max(factors) / min(factors) < 1.01


def test_no_fraction_passes_one_and_a_tag_too_small_for_its_target_gives_all_it_has():
    # at alpha 0 the four tags of the root aim at a quarter each: z holds less, so it gives all it has
    sets = {("w",): 10_000, ("x",): 5_000, ("y",): 2_000, ("z",): 100}
    fractions = balance(sets, 4000, 0.0)
    assert all(0 <= one <= 1 for one in fractions.values())
    assert fractions[("z",)] == 1
    assert sum(fractions[key] * sets[key] for key in sets) == pytest.approx(4000)
    # a part as large as every byte takes every text, and a part of nothing takes none
    assert set(balance(sets, 20_000, 0.7).values()) == {1.0}
    assert set(balance(sets, 0, 0.7).values()) == {0.0}


def test_the_same_tag_sets_in_any_order_give_the_same_fractions():
    shuffled = list(DEPOT.items())
    random.Random(3).shuffle(shuffled)
    assert balance(dict(shuffled), 2000, 0.7) == balance(DEPOT, 2000, 0.7)
