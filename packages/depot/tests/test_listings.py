"""Every part of a filter the pages offer is read from a listing the counts size (filters.LISTED), or is tested on
the texts another part lists (filters.SCANNED), and a page in the order of ids over several listings gives every
text the filter matches, in order, whatever its reading bound."""
import dataclasses
import json

import pytest

from depot import NewText, ids
from depot import depot as depot_module
from depot.filters import LISTED, SCANNED, Filter, Score

CONVERSATION = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hello?"}]},
                             {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]}]}


@pytest.fixture
def filled(make_depot, me):
    """A depot of 40 plain texts, every other one tagged a, the others b, titled "note N", and 5 conversations
    tagged a and under the license MIT; a third of the plain texts and 2 conversations admitted, a score q of 0 to 4 on each plain text, and
    the decision of the admission."""
    depot = make_depot()
    depot.add_license("MIT", "MIT License", "The MIT text.")
    texts = depot.add([NewText(text=f"text {n}", licenses=("CC0-1.0",), tags=("a",) if n % 2 else ("b",),
                               title=f"note {n}") for n in range(40)], me)
    talks = depot.add([NewText(kind="conversation", content=json.dumps(CONVERSATION), licenses=("MIT",),
                               tags=("a",)) for _ in range(5)], me)
    decision, _, _ = depot.decide("admitted", texts[::3] + talks[:2], me)
    depot.edit_scores([{"id": one, "scores": [{"name": "q", "value": n % 5, "content_version": 1}]}
                       for n, one in enumerate(texts)], me)
    return depot, decision


def matched(depot, found: Filter) -> list[str]:
    """The ids the filter's condition matches, in the numeric order of ids."""
    return sorted((one["id"] for one in depot.sql(f"SELECT id FROM texts WHERE {depot.condition(found)}")),
                  key=ids.order_key)


def test_every_field_of_a_filter_is_either_listed_or_a_scan():
    # a new part of a filter has to say how a page finds its texts before anything can offer it
    fields = [one.name for one in dataclasses.fields(Filter)]
    assert sorted(LISTED + SCANNED) == sorted(fields) and not set(LISTED) & set(SCANNED)


def test_each_listed_part_alone_is_read_from_its_own_listing_which_holds_at_least_its_texts(filled):
    depot, decision = filled
    every = len(depot.sql("SELECT id FROM texts"))
    alone = {"ids": Filter(ids=("depot-3", "depot-7")), "tags": Filter(tags=("b",)),
             "licenses": Filter(licenses=("MIT",)), "statuses": Filter(statuses=("admitted",)),
             "decision": Filter(decision=decision), "search": Filter(search="note 1"),
             "kinds": Filter(kinds=("conversation",)), "scores": Filter(scores=(Score("q", 3, 4),))}
    assert sorted(alone) == sorted(LISTED)

    for part, found in alone.items():
        listing = depot._plan(found).listing
        held = len(matched(depot, found))
        assert held <= listing.texts < every, part


@pytest.mark.parametrize("budget", [depot_module.LEAP_STEPS, 2])
@pytest.mark.parametrize("found", [
    Filter(kinds=("conversation",)), Filter(kinds=("conversation",), statuses=("admitted",)),
    Filter(tags=("a",), statuses=("admitted",)), Filter(tags=("a",), kinds=("conversation",)),
    Filter(scores=(Score("q", 3, 4),)), Filter(scores=(Score("q"),), tags=("b",), statuses=("admitted",)),
    Filter(scores=(Score("q", 3, 4),), tags=("a",), statuses=("under review",)), Filter(kinds=("plain",), tags=("a",)),
], ids=repr)
def test_pages_in_the_order_of_ids_give_every_match_in_order_forward_and_backward(filled, monkeypatch, found, budget):
    # with a budget of 2 seeks, most pages stop at their reading bound and the next one reads on from there
    monkeypatch.setattr(depot_module, "LEAP_STEPS", budget)
    depot, _ = filled
    want = matched(depot, found)

    def paged(descending: bool) -> list[str]:
        out, after = [], None
        for _ in range(200):
            page = depot.search(found, after=after, limit=3, descending=descending)
            out += [one["id"] for one in page["rows"]]
            if page["next"] is None:
                return out
            assert page["next"] != after, "a page that reads nothing new"
            after = page["next"]
        raise AssertionError("the pages never end")

    assert paged(False) == want
    assert paged(True) == want[::-1]


def test_a_score_filter_takes_the_texts_whose_value_lies_within_its_bounds(filled):
    depot, _ = filled
    rows = depot.search(Filter(scores=(Score("q", 1.5, 3),)), limit=100)["rows"]
    values = {one["id"]: one["scores"][0]["value"] for one in rows}
    assert sorted(set(values.values())) == [2.0, 3.0] and len(values) == 16
    assert depot.search(Filter(scores=(Score("other"),)))["rows"] == []
