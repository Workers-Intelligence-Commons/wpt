import json
import re
from pathlib import Path

import apsw
import pytest

from depot.filters import Filter, Score
from depot import About, Depot, NewText, clone, upgrade
from depot.errors import HalfUpgraded, OtherFormat, Refused
from depot.filters import KEY_INDEXES
from depot.database import FULL_COPY_NEXT
from depot.schema import FORMAT, KEYS, OLDEST

CONVERSATION = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hello?"}]},
                             {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]}]}


def table_rows(path) -> dict[str, list[tuple]]:
    """Every row of every table of the file in the order of its key, the time of the upgrade's own change and of the
    snapshots aside."""
    con = apsw.Connection(f"file:{Path(path).as_posix()}?mode=ro", flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI)
    try:
        held = {name for (name,) in con.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")}
        found = {table: con.execute(f"SELECT * FROM {table} ORDER BY {', '.join(keys)}").fetchall()
                 for table, keys in KEYS.items() if table in held}
    finally:
        con.close()
    found["changes"] = [(number, kind, None if kind == "upgrade" else made_at)
                        for number, kind, made_at in found["changes"]]
    found["snapshots"] = [(*row[:4], None, *row[5:]) for row in found["snapshots"]]  # its time: when it was made
    return found


def kept(rows: dict[str, list[tuple]]) -> dict[str, list[tuple]]:
    """The rows (table_rows) an upgrade keeps as they were: every table's but the about revisions, the changes and the
    counts of the values of scores the step to format 14 makes."""
    return {table: [row for row in found if not (table == "counts" and row[0] == "score value")]
            for table, found in rows.items() if table not in ("about_revisions", "changes")}


def test_a_new_depot_and_a_clone_are_of_the_code_s_format(make_depot, me, serve, tmp_path):
    upstream = make_depot("upstream")
    follower = clone(serve(upstream), str(tmp_path / "follower.sqlite"), About("follower", "Grace", "grace@example.org"))

    assert upstream.format() == FORMAT and follower.format() == FORMAT


def test_the_key_indexes_queries_name_hold_their_table_s_key_in_a_new_depot_and_a_clone(make_depot, serve, tmp_path):
    # a query that names an index SQLite named fails with no such index, or reads another order, once a layout
    # rebuilds the table with another key
    upstream = make_depot("upstream")
    follower = clone(serve(upstream), str(tmp_path / "follower.sqlite"), About("follower", "Grace", "grace@example.org"))

    for depot in (upstream, follower):
        for index, table in KEY_INDEXES.items():
            columns = [one[2] for one in depot.db.reader().execute(f"PRAGMA index_info({index})")]
            assert columns == list(KEYS[table]), (depot.address, index)


def test_a_depot_of_a_newer_format_is_refused_everywhere_and_never_brought_down(make_depot):
    depot = make_depot()
    with depot.db.write("test") as (con, _):
        con.execute("UPDATE about_revisions SET format = ?", (FORMAT + 1,))
    depot.db.close()

    for way_in in (Depot.view, Depot.open, Depot.upgrade):
        with pytest.raises(OtherFormat) as refused:
            way_in(depot.address)
        assert str(refused.value) == (f"{depot.address} is a depot of format {FORMAT + 1}, newer than the format "
                                      f"{FORMAT} this wic-depot reads: update wic-depot to read it; a depot is never brought "
                                      "down to an older format")


def test_a_depot_of_a_format_older_than_the_oldest_upgraded_is_refused_everywhere_and_never_touched(make_depot):
    # the steps below format 13 are gone from the code: no way in opens such a depot, the check and the upgrade
    # say so before they write anything, and the message says what to do instead of `depot upgrade`
    depot = make_depot()
    with depot.db.write("test") as (con, _):
        con.execute("UPDATE about_revisions SET format = ?", (OLDEST - 1,))
    depot.db.close()
    before = Path(depot.address).read_bytes()

    for way_in in (Depot.view, Depot.open, Depot.upgrade, upgrade.check):
        with pytest.raises(OtherFormat) as refused:
            way_in(depot.address)
        assert str(refused.value).startswith(f"{depot.address} is a depot of format {OLDEST - 1}, older than the "
                                             f"format {OLDEST}, the oldest this wic-depot upgrades")
        assert "`depot upgrade`" not in str(refused.value)
    assert Path(depot.address).read_bytes() == before


def schema_of(path) -> list[tuple]:
    """Every table and index of the file, with the statement that makes it, its spacing made one space."""
    con = apsw.Connection(f"file:{Path(path).as_posix()}?mode=ro", flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI)
    try:
        return [(kind, name, sql and re.sub(r"\s+", " ", sql)) for kind, name, sql in
                con.execute("SELECT type, name, sql FROM sqlite_master ORDER BY name").fetchall()]
    finally:
        con.close()



OLD_CONVERSATION = json.dumps({"type": "object", "description": "a conversation kind of a format before harnesses"})


def made_older(depot, format_: int):
    """The depot as a depot of format_ (13 to 15) holds what it holds: no table text_scores nor index texts_kind, for
    14 and older a conversation kind whose schema takes no field of a harness (OLD_CONVERSATION), and for 13 also no
    index texts_length and no counts of the values of scores. Its rows before (table_rows), the rows of text_scores
    the writes made among them, which the upgrade makes again."""
    scores = table_rows(depot.address)["text_scores"]
    with depot.db.bulk() as con:
        con.execute("DROP INDEX texts_kind")
        con.execute("DROP TABLE text_scores")
        if format_ == 13:
            con.execute("DROP INDEX texts_length")
            con.execute("DELETE FROM counts WHERE facet = 'score value'")
    before = table_rows(depot.address)
    with depot.db.bulk() as con:
        if format_ <= 14:
            con.execute("UPDATE kinds SET schema = ? WHERE id = 'conversation'", (OLD_CONVERSATION,))
        con.execute("UPDATE about_revisions SET format = ?", (format_,))
    depot.db.close()
    (depot.db.waiting / FULL_COPY_NEXT).unlink(missing_ok=True)
    return {**before, "text_scores": scores}


def test_an_upgrade_to_format_14_builds_the_length_index_and_builds_it_again_after_a_stop(make_depot, me, monkeypatch):
    # the strip of the biggest texts reads the index texts_length, and the review's choices of a score read the
    # counts of its values: an upgraded depot must hold both as a new one does, and a stop during its build, which
    # reads every current text, must leave a depot only the upgrade opens; the check says what the step costs before
    # it runs
    new = make_depot("new")
    depot = make_depot()
    texts = depot.add([NewText(text="x" * n, licenses=("CC0-1.0",)) for n in (3, 1, 2)], me)
    depot.decide("admitted", texts[:2], me)
    depot.edit_scores([{"id": one, "scores": [{"name": "quality", "value": value, "content_version": 1}]}
                       for one, value in zip(texts, (7, 9, 7))], me)
    depot.edit_scores([{"id": texts[1], "scores": [{"name": "quality", "value": 10, "content_version": 1}]}], me)
    values = depot.score_values("quality")
    before = made_older(depot, 13)
    held = table_rows(depot.address)
    with pytest.raises(OtherFormat):
        Depot.open(depot.address)
    checked = upgrade.check(depot.address)
    assert checked.passed and checked.cost["seconds"]["13 to 14"] >= 0 and checked.cost["added"] > 0
    assert any("texts_length" in line for line in checked.lines) and table_rows(depot.address) == held
    with monkeypatch.context() as patch:
        patch.setattr(upgrade, "LENGTH_14", "CREATE INDEX texts_length ON no_table (x)")
        with pytest.raises(apsw.SQLError):
            upgrade.upgrade(depot.address, log=lambda line: None)
    for way_in in (Depot.view, Depot.open):
        with pytest.raises((HalfUpgraded, OtherFormat), match="depot upgrade"):
            way_in(depot.address)
    said = []

    upgraded, start = upgrade.upgrade(depot.address, log=said.append)

    assert start == 13 and upgraded.format() == FORMAT
    assert schema_of(depot.address) == schema_of(new.address)
    after = table_rows(depot.address)
    assert [one[-1] for one in after["about_revisions"]] == [13, 14, 15, 16]
    assert kept(after) == kept(before)
    assert "scores" in said[0] and any("at format 14" in line for line in said)
    assert (upgraded.db.waiting / FULL_COPY_NEXT).exists()  # the index is a change of layout no change file records
    assert upgraded.score_values("quality") == values == {
        "name": "quality", "texts": 3, "low": 7.0, "high": 10.0,
        "common": [{"value": 7.0, "texts": 2}, {"value": 10.0, "texts": 1}]}
    assert [one["id"] for one in upgraded.search("true", order="length", descending=True)["rows"]] == [texts[0], texts[2], texts[1]]


def test_an_upgrade_to_format_15_gives_the_conversation_kind_the_schema_that_takes_what_a_harness_records(
        make_depot, me, monkeypatch):
    # a depot checks each conversation against the schema its own table holds, so a depot of format 14 refuses what
    # a harness records until the step writes the schema a new depot starts with; the step writes one row in one
    # change, so a stop leaves the depot at format 14 as it was, with no change file of it, and the check says what
    # it costs first, a full copy at the next backup not among it (test_backup.py shows the backups carry the step);
    # the step to format 16 after it changes the layout, so the check counts its full copy
    new = make_depot("new")
    depot = make_depot()
    depot.add([NewText(kind="conversation", content=json.dumps(CONVERSATION), licenses=("CC0-1.0",))], me)
    before = made_older(depot, 14)
    held = table_rows(depot.address)
    with pytest.raises(OtherFormat):
        Depot.open(depot.address)
    checked = upgrade.check(depot.address)
    assert checked.passed and checked.cost["seconds"]["14 to 15"] == 0.0 and table_rows(depot.address) == held
    assert set(checked.cost["seconds"]) == {"14 to 15", "15 to 16"} and checked.cost["backup"] > 0
    waiting = sorted(path.name for path in depot.db.waiting.iterdir())

    def stopped(con, number, reached):
        raise OSError("the machine stopped")

    with monkeypatch.context() as patch:
        patch.setattr(upgrade, "_about_at", stopped)
        with pytest.raises(OSError):
            upgrade.upgrade(depot.address, log=lambda line: None)
    assert table_rows(depot.address) == held and sorted(path.name for path in depot.db.waiting.iterdir()) == waiting

    upgraded, start = upgrade.upgrade(depot.address, log=lambda line: None)

    assert start == 14 and upgraded.format() == FORMAT == 16
    assert schema_of(depot.address) == schema_of(new.address)
    after = table_rows(depot.address)
    assert after["kinds"] == table_rows(new.address)["kinds"]
    assert [one[-1] for one in after["about_revisions"]] == [14, 15, 16]
    assert kept(after) == kept(before)
    recorded = {"harness": {"name": "pi", "version": "1.6.0"}, "messages": [
        *CONVERSATION["messages"][:1],
        {"role": "assistant", "end": "tool_calls", "content": [{"type": "tool_call", "id": "c1", "raw": "{"}]}]}
    assert upgraded.add([NewText(kind="conversation", content=json.dumps(recorded), licenses=("CC0-1.0",))], me)


def test_an_upgrade_to_format_16_lists_the_scores_and_indexes_the_kinds_and_goes_on_after_a_stop(
        make_depot, me, monkeypatch):
    # a page filtered by a kind or a score reads the index texts_kind or the listing text_scores: an upgraded depot
    # must hold them as the writes of a new one make them, and a stop while it builds them, which reads every current
    # text, must leave a depot only the upgrade opens; the check says what the step costs before it runs
    new = make_depot("new")
    depot = make_depot()
    texts = depot.add([NewText(text=f"text {n}", licenses=("CC0-1.0",)) for n in range(3)], me)
    talk, = depot.add([NewText(kind="conversation", content=json.dumps(CONVERSATION), licenses=("CC0-1.0",))], me)
    depot.edit_scores([{"id": one, "scores": [{"name": "quality", "value": value, "content_version": 1}]}
                       for one, value in zip(texts, (7, 9, 7))], me)
    depot.edit_scores([{"id": texts[1], "scores": [{"name": "quality", "value": 3, "content_version": 1}]}], me)
    before = made_older(depot, 15)
    assert len(before["text_scores"]) == 3
    held = table_rows(depot.address)
    checked = upgrade.check(depot.address)
    assert checked.passed and set(checked.cost["seconds"]) == {"15 to 16"} and checked.cost["added"] > 0
    assert checked.cost["backup"] > 0 and table_rows(depot.address) == held
    with monkeypatch.context() as patch:
        patch.setattr(upgrade, "KIND_16", "CREATE INDEX texts_kind ON no_table (x)")
        with pytest.raises(apsw.SQLError):
            upgrade.upgrade(depot.address, log=lambda line: None)
    for way_in in (Depot.view, Depot.open):
        with pytest.raises((HalfUpgraded, OtherFormat), match="depot upgrade"):
            way_in(depot.address)

    upgraded, start = upgrade.upgrade(depot.address, log=lambda line: None)

    assert start == 15 and upgraded.format() == FORMAT
    assert schema_of(depot.address) == schema_of(new.address)
    after = table_rows(depot.address)
    assert [one[-1] for one in after["about_revisions"]] == [15, 16]
    assert kept(after) == kept(before)
    assert (upgraded.db.waiting / FULL_COPY_NEXT).exists()  # a change of layout no change file records
    assert [one["id"] for one in upgraded.search(Filter(kinds=("conversation",)))["rows"]] == [talk]
    assert [one["id"] for one in upgraded.search(Filter(scores=(Score("quality", 5),)))["rows"]] == [texts[0], texts[2]]


def test_an_upgrade_is_refused_while_another_connection_has_the_depot_open_and_writes_nothing(make_depot, me,
                                                                                              monkeypatch):
    monkeypatch.setattr(upgrade, "ALONE_WAIT_MS", 1)
    depot = make_depot()
    depot.add([NewText(text="one", licenses=("CC0-1.0",))], me)
    made_older(depot, 15)
    held = table_rows(depot.address)
    other = apsw.Connection(depot.address)
    other.execute("SELECT count(*) FROM kinds").fetchall()

    with pytest.raises(Refused, match="another process has the depot open"):
        upgrade.upgrade(depot.address, log=lambda line: None)
    assert table_rows(depot.address) == held
    other.close()
    assert upgrade.upgrade(depot.address, log=lambda line: None)[1] == 15
