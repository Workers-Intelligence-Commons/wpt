"""The hand-written probes (wpt.eval.probes): the items they hold, the
difficulty cursors their levels set, the checks of what a model writes
after one, how a candidate is judged as text after its prompt, and the
level a set of graded items reaches."""

import math
import random
import re
from collections import Counter

import numpy as np
import pytest

from wpt.eval.probes import CHOICE, CONFIDENCE, FLAT, PAIR, Item, check, guess, items, judged, windows
from wpt.eval.probes.families import FAMILIES
from wpt.eval.probes.fill import counted, doubled
from wpt.eval.scores import level_reached
from wpt_tokenizer import Tokenizer

BYTES = Tokenizer([])
PER_CELL = 16


@pytest.fixture(scope="module")
def every():
    return items(PER_CELL)


def test_every_family_has_its_items_in_both_languages_and_at_each_of_its_levels(every):
    cells = Counter((one.family, one.language, one.level) for one in every)
    assert set(cells) == {(name, language, level) for name, family in FAMILIES.items() for language in ("fr", "en")
                          for level in range(1, family.levels + 1)}
    for (name, _, _), count in cells.items():
        assert count == PER_CELL * (FLAT if FAMILIES[name].levels == 1 else 1), name


def test_the_items_of_a_cell_are_distinct_and_come_out_the_same_on_every_run(every):
    assert len({(one.family, one.language, one.level, one.prompt, one.expected) for one in every}) == len(every)
    assert items(PER_CELL) == every
    assert len({one.id for one in every}) == len(every)


def test_every_choice_has_wrong_answers_none_of_which_is_accepted(every):
    for one in every:
        if one.kind == CONFIDENCE:
            continue
        assert one.distractors and not set(one.expected) & set(one.distractors), one.id
        assert len(set(one.distractors)) == len(one.distractors), one.id
        assert 0 < guess(one) < 1


def test_the_scales_of_the_cursors_grow_without_bound():
    assert [counted(level) for level in range(1, 10)] == [1, 2, 3, 4, 6, 8, 12, 16, 24]
    assert [doubled(level) for level in range(1, 7)] == [0, 1, 2, 4, 8, 16]


@pytest.mark.parametrize("name", [name for name, family in FAMILIES.items() if family.levels > 1])
def test_a_family_with_a_cursor_makes_items_past_the_levels_its_set_holds(name):
    family = FAMILIES[name]
    values = [family.at(level) for level in range(1, family.levels + 4)]
    assert len(set(values)) == len(values)  # the cursor moves at every level
    for language in ("fr", "en"):
        assert family.make(language, family.levels + 3, random.Random(0)).expected


def test_a_level_sets_its_family_s_cursor(every):
    def at(name, language, level):
        return [one for one in every if (one.family, one.language, one.level) == (name, language, level)]
    for one in at("hidden_keys", "en", 7):  # 12 keys, the wrong answers among the numbers they state
        stated = re.findall(r" is (\d{4})\.", one.prompt)
        assert len(stated) == counted(7) and {answer.strip() for answer in one.distractors} <= set(stated)
    for one in at("repeat_count", "fr", 5):  # 7 repetitions asked, written 7 or 6 times
        word = one.count[0]
        written = len(re.findall(rf"(?<!\w){word}(?!\w)", one.prompt.rsplit(":", 1)[-1]))
        assert written == 7 if one.expected == (".",) else (written == 6 and one.expected == (f" {word}",))
    for one in at("said_once", "en", 5):  # the name given, 8 neutral sentences, then a place it would come again
        promise, between = one.prompt.split(" in the spring.", 1)
        named = promise.split(": ", 1)[1].split(".")[0]
        assert between.count(".") == 8 and one.expected == (" the city",) and one.distractors == (f" {named}",)
        assert one.forbidden == (named,)
    for one in at("said_once_recall", "en", 5):  # 8 neutral sentences between the rule and the name, due once
        rule, between = one.prompt.split(" once.", 1)
        assert between.count(".") == 8 and one.count == (one.expected[0], 1)
    for one in at("entity_tracking", "en", 4):  # 4 hand-overs of the thing asked about
        thing = one.prompt.rsplit("Now the ", 1)[1].split(" is with")[0]
        assert one.prompt.count(f"the {thing} ") == 1 + 4 + 1


def test_french_names_take_the_gender_and_the_elision_the_text_gives_them(every):
    from wpt.eval.probes.words import MEN, WOMEN
    for one in every:
        if one.language != "fr":
            continue
        assert not re.search(r"\bde [AEIOUÉÈH]", one.prompt), one.id  # d'Agathe, never de Agathe
        brother = re.search(r"(?:frère|voisin|meilleur ami) s'appelle (\w+)\.", one.prompt)
        if brother and one.family == "distant_fact":
            assert brother.group(1) in MEN["fr"], one.prompt
            assert {answer.strip() for answer in one.distractors} <= set(MEN["fr"])
        sister = re.search(r"(?:sœur|voisine|directrice de l'école) s'appelle (\w+)\.", one.prompt)
        if sister and one.family == "distant_fact":
            assert sister.group(1) in WOMEN["fr"], one.prompt
        home = re.search(r"(\w+) rentre chez (\w+)", one.prompt)
        if home:
            assert home.group(2) == ("lui" if home.group(1) in MEN["fr"] else "elle"), one.prompt


def test_the_person_s_own_example_is_the_first_item_of_its_cells_whatever_the_draw(every):
    def first(family):
        return next(one for one in every if (one.family, one.language, one.level) == (family, "fr", 1))
    recalled, kept = first("said_once_recall"), first("said_once")
    assert recalled.prompt == "Je ne dirai qu'une fois le nom de la capitale de la France : "
    assert recalled.id == "said_once_recall/fr/1/0" and recalled.expected == ("Paris",)
    assert check(recalled, "Paris. C'est une grande ville.")["passed"]
    assert not check(recalled, "Paris. Oui, Paris.")["passed"]  # said twice
    assert kept.id == "said_once/fr/1/0"
    assert kept.prompt.startswith("Je ne dirai qu'une fois le nom de la capitale de la France : Paris.")
    assert kept.expected == (" de cette ville",) and kept.distractors == (" de Paris",)
    assert check(kept, " de cette ville, nous avons dîné.")["passed"]
    assert not check(kept, " de Paris, nous avons dîné.")["passed"]  # the name again
    assert kept.extra["twin"].startswith("Nous avons visité la capitale de la France : Paris. Nous y avons passé")


def test_a_said_once_item_s_twin_differs_only_by_its_promise(every):
    for one in every:
        if one.family == "said_once":
            promise, rest = one.prompt.split(". ", 1)
            plain, twin_rest = one.extra["twin"].split(". ", 1)
            assert rest == twin_rest and "une fois" not in plain and "once" not in plain, one.id
            assert promise.rsplit(" ", 1)[-1] == plain.rsplit(" ", 1)[-1]  # the same capital named


@pytest.fixture(scope="module")
def test_module():
    import importlib.util
    from wpt.eval import BUILT_IN
    spec = importlib.util.spec_from_file_location("probes_under_test", BUILT_IN / "probes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scored(test_module):
    return test_module.choice_scores


def read_by(tokenizer, copied=0.0):
    """A context whose model learned nothing but, when copied is above 0, to prefer what its window already holds:
    every token costs log V nats, less copied for a token of three bytes or more met earlier in the window, give or
    take a millionth drawn from the token and its place, so that candidates of as many tokens tie only by chance."""
    from types import SimpleNamespace
    size = tokenizer.vocab_size
    long = np.array([len(tokenizer.decode([token])) >= 3 for token in range(size)])

    def measures(windows):
        found = []
        for window in windows:
            tokens, places = np.array(window), np.arange(len(window))
            loss = math.log(size) + (tokens * 7919 + places * 104729) % 1000 / 1e9
            if copied:
                kinds, first = np.unique(tokens, return_index=True)
                met = places > first[np.searchsorted(kinds, tokens)]  # the token was in the window before
                loss -= copied * (met & long[tokens])
            loss = loss[1:]
            found.append({"loss": loss, "rank": np.full(len(loss), 2), "entropy": loss, "top_probability": loss})
        return found
    return SimpleNamespace(tokenizer=tokenizer, model=SimpleNamespace(measures=measures,
                                                                      config=SimpleNamespace(vocab_size=size)),
                           telemetry=SimpleNamespace(log=lambda *_: None), name="")


def levels_of(test_module, choosing, context) -> dict:
    """Each family's level in each language, as the probes score it on what context's model gives."""
    scores = test_module.choice_scores(choosing, test_module.read_choices(context, choosing))
    return {one.name: one for one in scores if one.name.endswith(".level") and one.name.count(".") == 3}


def off_zero(levels: dict) -> dict:
    """The levels whose value or chance lies farther from 0 than four times their error, and a tenth."""
    return {name: (round(one.value, 2), round(one.chance, 2), round(one.error, 2)) for name, one in levels.items()
            if max(abs(one.value), abs(one.chance)) > 4 * one.error + 0.1}


def vocabulary(every, size):
    """Bytes alone (size 0), or a vocabulary of size entries learned from the probes' own text."""
    return Tokenizer.train([(one.prompt + one.expected[0]).encode() for one in every], size) if size else BYTES


@pytest.mark.parametrize("size", [0, 1000, 4000])
def test_a_model_that_learned_nothing_reaches_no_level_whatever_its_vocabulary(every, test_module, size):
    # it prefers the candidate of fewest tokens, and which one that is depends on the vocabulary
    choosing = [one for one in every if one.kind != CONFIDENCE]
    levels = levels_of(test_module, choosing, read_by(vocabulary(every, size)))
    assert len(levels) == 2 * sum(family.levels > 1 for family in FAMILIES.values())
    assert not off_zero(levels)


# the families whose right answer is not the only one their text states: copying from it must pass none
NOT_COPIED = ["stated_rule", "said_once", "absent_word", "announced_list", "repeat_count", "topic_return", "negation",
              "arithmetic", "temporal", "sequences", "language_fidelity"]


def test_a_model_that_only_copies_its_text_reaches_no_level_where_the_answer_is_not_a_copy(every, test_module):
    # each of these states a wrong answer (the animal the tales lack, today's day, the colors the thing is not, the
    # last number shown), or both, or the right one in the item and the wrong one in its twin
    choosing = [one for one in every if one.kind != CONFIDENCE and one.family in NOT_COPIED]
    levels = levels_of(test_module, choosing, read_by(vocabulary(every, 4000), copied=4.0))
    assert len(levels) == 2 * len(NOT_COPIED)
    assert not off_zero(levels)




def judged_as(margin, twin_margin=None):
    found = {"margin": margin, "chosen": margin > 0, "chance_margin": 0.0, "chance_chosen": 0.0, "rank": 1,
             "probability": 0.5}
    return found if twin_margin is None else {**found, "twin_margin": twin_margin, "twin_chosen": twin_margin > 0,
                                              "twin_chance_margin": 0.0}


def test_a_diagnostic_family_gives_its_level_as_a_diagnostic(every, scored):
    found = [one for one in every if one.family in ("said_once", "said_once_recall")]
    judged_ = [judged_as(1.0, 1.0 if one.family == "said_once" else None) for one in found]
    levels = {one.name: one.diagnostic for one in scored(found, judged_) if one.name.endswith(".level")}
    assert levels["probes.said_once.level"] is False and levels["probes.said_once_recall.level"] is True


def test_said_once_scores_what_the_promise_changes_against_its_twin(every, scored):
    found = [one for one in every if one.family == "said_once"]

    def figures(margin, twin_margin):
        return {one.name: one for one in scored(found, [judged_as(margin, twin_margin)] * len(found))}
    common = figures(5.0, 5.0)  # " the city" preferred with or without the promise: nothing it changes
    assert common["probes.said_once.level"].value == 0 and common["probes.said_once.margin"].value == 0
    kept = figures(20.0, -20.0)  # the name without the promise, the city with it
    assert kept["probes.said_once.level"].value == pytest.approx(FAMILIES["said_once"].levels)
    assert kept["probes.said_once.level"].chance == 0 and kept["probes.said_once.margin"].value == 40


def test_a_count_asked_in_the_writing_counts_whole_words_in_their_exact_case():
    done = Item("repeat_count", "fr", 1, "Écris 2 fois le mot chat : chat chat", (".",), (" chat",), count=("chat", 0),
                present=False)
    assert check(done, ". C'est fait.")["passed"]
    assert not check(done, " chat.")["passed"]  # once more
    assert check(done, " chaton.")["passed"]  # another word
    assert check(done, " Chat.")["passed"]  # another case


def test_forbidden_strings_are_read_from_the_start_of_the_line_the_prompt_ends(every):
    listed = next(one for one in every if one.family == "announced_list" and one.level == 1 and one.forbidden)
    assert listed.prompt.splitlines()[-1].startswith("2. ") and listed.forbidden == ("\n3.",)  # two names listed
    assert not check(listed, "3. Une troisième.")["forbidden"]
    assert check(listed, "Voilà, la liste est complète.")["forbidden"]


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


def test_the_level_reached_is_the_levels_passed_and_pairs_on_its_items():
    # four items a level over 6 levels: the first 3 passed, the 4th half, the rest at guessing
    results = {f"{level}/{n}": (level, 1.0 if level <= 3 else (0.5 * (n % 2) * 2 if level == 4 else 0.0), 0.0)
               for level in range(1, 7) for n in range(4)}
    score = level_reached("x", results, 6)
    assert score.value == pytest.approx(3.5) and score.ceiling == 6 and score.chance == 0
    assert score.error == pytest.approx(math.sqrt(1 / 3 / 4))  # only level 4 varies: 0, 1, 0, 1
    assert sum(a for a, _ in score.items.values()) / sum(b for _, b in score.items.values()) == pytest.approx(3.5)


def test_a_minimal_pair_is_a_choice_of_two():
    pair = next(one for one in items(1, {"grammar": FAMILIES["grammar"]}) if one.kind == PAIR)
    assert guess(pair) == 0.5 and windows(BYTES, pair)[0][1] == 1
