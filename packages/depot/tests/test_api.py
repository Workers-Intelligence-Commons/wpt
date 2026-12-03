import json

import pytest

from depot import NewText, api, pieces
from depot.errors import NotFound
from depot.schema import LONG


def admitted(depot, me, *texts):
    """The ids of texts added and admitted, and a snapshot of them."""
    added = depot.add(list(texts), me)
    depot.decide("admitted", "true", me)
    return added, depot.create_snapshot()


def carried(value) -> bool:
    """Whether JSON carries the value as it is."""
    return json.loads(json.dumps(value)) == value


def test_every_answer_is_a_value_json_carries_and_the_listing_names_every_text_and_piece(make_depot, me):
    depot = make_depot()
    long_text = "a line of a long text\n" * (LONG // 20)
    (short, long), made = admitted(depot, me, NewText(text="the dog", licenses=("CC0-1.0",), tags=("en",)),
                                   NewText(text=long_text, licenses=("CC0-1.0",), title="Long"))
    address = depot.address

    row = api.snapshot(address, made["id"])
    listed = list(api.listing(address, made["id"]))
    size = api.listing_size(address, made["id"])

    assert row == api.snapshot(address, name=made["name"]) and row["digest"] == made["digest"]
    assert size == {"entries": len(listed), "long_texts": 1, "pieces": pieces.count(len(long_text)),
                    "piece_characters": pieces.LENGTH}
    assert sorted((one["id"], one["piece"], one["name"]) for one in listed) == sorted(
        [(short, None, short)] + [(long, n, pieces.name(long, n)) for n in range(size["pieces"])])
    # a key is a decimal string, which a JSON reader of doubles does not round
    assert all(isinstance(one["key"], str) and str(int(one["key"])) == one["key"] for one in listed)
    assert all(carried(value) for value in (row, listed, size, api.about(address),
                                            api.credits(address, [[short, 1]]), api.erasures(address)))
    # a walk goes on right after any place
    at = listed[2]
    assert list(api.listing(address, made["id"], [at["key"], at["owner"], at["number"], at["piece"]])) == listed[3:]
    assert api.texts(address, made["id"], [short, "depot-999"]) == {
        short: {"revision": 1, "kind": "plain", "tags": ["en"], "bytes": 7}}


def test_content_comes_as_bytes_whole_by_piece_or_by_span(make_depot, me):
    depot = make_depot()
    long_text = "a line of a long text\n" * (LONG // 20)
    (long,), _ = admitted(depot, me, NewText(text=long_text, licenses=("CC0-1.0",)))
    address = depot.address

    assert b"".join(api.content(address, long, 1)) == long_text.encode()
    assert b"".join(b"".join(api.content(address, long, 1, n)) for n in range(pieces.count(len(long_text)))) == \
        long_text.encode()
    assert b"".join(api.content(address, long, 1, span=[2, 6])) == b"line"
    asked = [[long, 1, n] for n in reversed(range(pieces.count(len(long_text))))]
    assert list(api.contents(address, asked)) == [b"".join(api.content(address, *one)) for one in asked]
    with pytest.raises(NotFound):
        list(api.content(address, long, 2))


def test_a_part_read_before_an_erasure_cut_it_is_never_read_again(make_depot, me):
    # the process keeps the parts a span or a piece read: the same revision read after an erasure cut it in place
    # gives what the erasure left, never the bytes kept
    depot = make_depot()
    long_text = "".join(f"line {number} of a long text\n" for number in range(LONG // 20))
    (long,), _ = admitted(depot, me, NewText(text=long_text, licenses=("CC0-1.0",)))
    address = depot.address
    start = long_text.index("line 1000 ")
    before = [b"".join(api.content(address, long, 1, span=[start - 10, start + 40])),
              b"".join(api.content(address, long, 1, 0))]
    assert before[0] == long_text[start - 10:start + 40].encode()

    erased = depot.ask_erasure("a line", [(long, start, start + 10)], me)
    depot.decide_erasure(erased, "admitted", me)

    cut = long_text[:start] + long_text[start + 10:]
    assert b"".join(api.content(address, long, 1, span=[start - 10, start + 40])) == cut[start - 10:start + 40].encode()
    assert b"".join(api.content(address, long, 1, 0)) == pieces.read(depot.parted(long), 0).encode()
    assert b"line 1000 " in before[1] and b"line 1000 " not in b"".join(api.content(address, long, 1, 0))


def test_an_erasure_carried_out_names_the_texts_it_reached_and_the_snapshot_still_holds_them(make_depot, me):
    depot = make_depot()
    (fox, dog), made = admitted(depot, me, NewText(text="the quick fox", licenses=("CC0-1.0",)),
                                NewText(text="the lazy dog", licenses=("CC0-1.0",)))
    erased = depot.ask_erasure("a word", [(fox, 4, 9)], me)
    depot.decide_erasure(erased, "admitted", me)

    found = api.erasures(depot.address)
    [carried_out] = depot.rows("SELECT change FROM erasures WHERE id = ?", (erased,))
    assert found["erasures"] == [{"id": erased, "change": carried_out["change"], "texts": [fox]}]
    assert api.holds(depot.address, made["id"], [dog, fox, "depot-999"]) == [dog, fox]
    # asked from the mark it gave, nothing new; a later erasure, alone
    assert api.erasures(depot.address, found["mark"]) == found | {"erasures": []}
    later = depot.ask_erasure("a word", [(dog, 4, 8)], me)
    depot.decide_erasure(later, "admitted", me)
    after = api.erasures(depot.address, found["mark"])
    assert after["mark"] > found["mark"] and [one["id"] for one in after["erasures"]] == [later]
    assert [one["id"] for one in api.erasures(depot.address)["erasures"]] == sorted([erased, later])


def test_a_snapshot_named_by_nothing_is_the_one_the_depot_made_last(make_depot, me):
    depot = make_depot()
    with pytest.raises(NotFound):
        api.snapshot(depot.address)
    _, first = admitted(depot, me, NewText(text="the dog", licenses=("CC0-1.0",)))
    assert api.snapshot(depot.address)["id"] == first["id"]
    _, second = admitted(depot, me, NewText(text="the cat", licenses=("CC0-1.0",)))

    assert api.snapshot(depot.address) == api.snapshot(depot.address, second["id"])
    assert second["id"] != first["id"]
