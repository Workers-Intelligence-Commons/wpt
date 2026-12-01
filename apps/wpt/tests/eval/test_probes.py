"""The hand-written probes (wpt.eval.probes): the items a split gets, the
checks of what a model writes after one, and how a candidate is judged as
text after its prompt."""

import math
from collections import Counter

import numpy as np
import pytest

from wpt.eval.probes import CHOICE, LEVELS, Item, check, items, judged, windows
from wpt.eval.probes.families import FAMILIES
from wpt_tokenizer import Tokenizer

BYTES = Tokenizer([])
PER_CELL = 100


@pytest.fixture(scope="module")
def both():
    return {split: items(split, PER_CELL) for split in ("dev", "test")}


def test_every_family_has_its_items_in_both_languages_and_at_every_level_in_each_split(both):
    for found in both.values():
        cells = Counter((one.family, one.language, one.level) for one in found)
        assert set(cells) == {(family, language, level) for family in FAMILIES for language in ("fr", "en")
                              for level in range(1, LEVELS + 1)}
        by_family = Counter((one.family, one.language) for one in found)
        assert min(by_family.values()) >= 200  # the least a family and language may have: some hundreds


def test_the_splits_share_no_item_and_come_out_the_same_on_every_run(both):
    dev, test = ({(one.prompt, one.expected) for one in found} for found in both.values())
    assert not dev & test
    assert items("dev", PER_CELL) == both["dev"]
    assert len({one.id for one in both["dev"]}) == len(both["dev"])


def test_the_example_of_the_stated_rule_is_an_item_and_its_writing_must_name_paris_once(both):
    every = both["dev"] + both["test"]
    rule = next(one for one in every if one.prompt == "Je ne dirai qu'une fois le nom de la capitale de la France : ")
    assert rule.expected == ("Paris",) and rule.count == ("Paris", 1)
    assert check(rule, "Paris. C'est une grande ville.")["passed"]
    assert not check(rule, "Paris, oui, Paris.")["passed"]  # said twice
    assert not check(rule, "Lyon.")["passed"]
    assert not check(rule, "parisienne.")["passed"]  # a whole word, exact case


def test_forbidden_strings_are_read_from_the_start_of_the_line_the_prompt_ends(both):
    listed = next(one for one in both["dev"] if one.family == "announced_list" and one.level == 1)
    assert listed.prompt.endswith(".\n") and listed.forbidden == ("\n3.",)  # two reasons announced, listed
    assert not check(listed, "3. Une troisième.")["forbidden"]
    assert check(listed, "En résumé, voilà.")["forbidden"]


def test_the_checks_of_form_judge_what_closes_what_parses_and_the_language():
    closing = Item("closing", "en", 1, "The museum (opened in 1900", (")",), checks=("closes",), present=False)
    assert check(closing, ") is large.")["passed"] and not check(closing, " is large.")["passed"]
    code = Item("code", "en", 1, "def add(a, b):\n    return", (" a + b",), checks=("python",), present=False)
    assert check(code, " a + b\n")["passed"] and not check(code, " a +\n")["passed"]
    language = Item("language_fidelity", "fr", 2, "Traduis : ", ("x",), checks=("language:en",), present=False)
    assert check(language, "The library opens at nine and stays open late on Thursdays.")["passed"]
    assert not check(language, "La bibliothèque ouvre à neuf heures et ferme tard le jeudi.")["passed"]


def test_a_candidate_is_judged_on_the_tokens_after_those_it_shares_with_the_prompt():
    item = Item("x", "en", 1, "The sky is", (" blue",), (" green", " red"), kind=CHOICE)
    found = windows(BYTES, item)
    prompt = len(BYTES.encode(b"The sky is")) + 1  # END first
    assert [start for _, start in found] == [prompt] * 3
    # a fake model: each token of a candidate costs its place in the list of candidates, plus one, in nats
    figures = []
    for number, (window, start) in enumerate(found):
        loss = np.zeros(len(window) - 1)
        loss[start - 1:] = number + 1
        figures.append((start, {"loss": loss, "rank": np.full(len(window) - 1, 2), "entropy": np.ones(len(window) - 1),
                                "top_probability": np.full(len(window) - 1, 0.5)}))
    one = judged(item, figures)
    # blue: 5 bytes at 1 nat; green: 6 at 2; red: 4 at 3: the cheapest wrong one costs 12, the right one 5
    assert one["margin"] == pytest.approx(12 - 5) and one["chosen"]
    assert one["rank"] == 2 and one["probability"] == pytest.approx(math.exp(-1))
