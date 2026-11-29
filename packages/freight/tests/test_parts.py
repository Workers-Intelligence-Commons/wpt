"""A delivery of several parts, each run from the code its request sends:
a later part learns which texts earlier parts took, and leaves them out
only when its code says so; a job cut short in a later part goes on to the
same delivery; the key covers each part's code and settings; the freight
refuses an item its selection was not handed; the code runs confined; and
the queue refuses a home another user may write."""

import json
import os

import pytest

from freight import api, deliveries
from freight import jobs as jobs_module
from freight.exchange import ProgramFailed
from freight.job import Job


class Stop(Exception):
    """A job cut short."""


def rows(dock, note) -> list[dict]:
    return deliveries.read_items(dock, note).to_pylist()


def three(freight, keep_earlier=False) -> dict:
    """A request of three parts: first, 600 bytes of text; then 900 more; then every text left, or every text
    with keep_earlier."""
    return freight.request([freight.part("first", {"budget": 600, "by_bytes": True}, {"per_file": 2}),
                            freight.part("then", {"budget": 900, "by_bytes": True}, {"per_file": 2}),
                            freight.part("rest", {"keep_earlier": keep_earlier}, {"per_file": 2})])


def test_a_later_part_leaves_out_what_earlier_parts_took_only_when_its_code_says_so(freight):
    note = Job(three(freight), freight.depot.address, freight.dock, freight.tmp_path / "a").run()
    found = rows(freight.dock, note)
    by_part = {name: [row["id"] for row in found if row["part"] == name] for name in ("first", "then", "rest")}
    assert all(by_part.values()) and sorted(sum(by_part.values(), [])) == sorted(freight.texts)
    # what the freight told the last part of the earlier ones: every text they took, by kind and tag set
    earlier = note["parts"][2]["selection"]["result"]["earlier"]
    took = [row for row in found if row["part"] != "rest"]
    assert earlier["kinds"] == {"plain": {"texts": len(took), "bytes": sum(row["bytes"] for row in took)}}
    assert {joined: one["texts"] for joined, one in earlier["plain_tagsets"].items()} == {
        tag: sum(1 for row in took if row["tags"] == [tag]) for tag in ("en", "de")
        if any(row["tags"] == [tag] for row in took)}
    # a part whose code keeps them takes them again: two parts may hold the same texts
    kept = Job(three(freight, keep_earlier=True), freight.depot.address, freight.dock, freight.tmp_path / "b").run()
    assert sorted(row["id"] for row in rows(freight.dock, kept) if row["part"] == "rest") == sorted(freight.texts)


@pytest.mark.parametrize("cut", [1, 3, 5])
def test_a_job_of_several_parts_cut_short_goes_on_to_the_same_delivery(freight, cut):
    request = three(freight)
    whole_dock = (freight.tmp_path / "whole").as_uri()
    whole = Job(request, freight.depot.address, whole_dock, freight.tmp_path / "whole-work").run()
    saved = []

    def save(state):
        saved.append(state)
        if len(saved) == cut:
            raise Stop()
    work = freight.tmp_path / "work"
    with pytest.raises(Stop):
        Job(request, freight.depot.address, freight.dock, work, save=save).run()
    note = Job(request, freight.depot.address, freight.dock, work, checkpoint=saved[-1]).run()
    assert (note["key"], note["id"]) == (whole["key"], whole["id"])
    assert rows(freight.dock, note) == rows(whole_dock, whole)


def test_the_key_covers_each_parts_code_and_settings_and_nothing_else(freight):
    request = three(freight)
    key = api.key(request)
    assert api.key({**request, "depot": "elsewhere", "snapshot": {**request["snapshot"], "name": "x"}}) == key
    changed = json.loads(json.dumps(request))
    changed["parts"][1]["selection"]["settings"]["budget"] = 901
    assert api.key(changed) != key
    changed = json.loads(json.dumps(request))
    changed["parts"][2]["preparation"]["code"]["files"]["fake.py"] += "\n# another line\n"
    assert api.key(changed) != key
    with pytest.raises(api.Refused):
        api.key({**request, "parts": [request["parts"][0], request["parts"][0]]})
    with pytest.raises(api.Refused):
        api.key({**request, "parts": [{**request["parts"][0], "selection": {"code": {"files": {"../x.py": ""},
                                                                                       "entry": "x:main"}}}]})


def test_an_item_the_selection_was_not_handed_fails_the_job(freight):
    request = freight.request([freight.part("odd", {"choose": [{"id": "nothing-1", "piece": None}]})])
    with pytest.raises(ProgramFailed, match="nothing-1"):
        Job(request, freight.depot.address, freight.dock, freight.tmp_path / "work").run()


PEEK = r'''
import json, os, socket, sys


def main():
    start = json.loads(sys.stdin.readline())
    seen = []
    try:
        socket.create_connection(("192.0.2.1", 80), timeout=1)
        seen.append("network")
    except OSError:
        pass
    for path in start["settings"]["paths"]:
        if os.path.exists(path):
            seen.append(path)
    try:
        open(os.path.join(start["settings"]["paths"][-1], "written"), "w")
        seen.append("wrote")
    except OSError:
        pass
    sys.stdout.write(json.dumps({"type": "done", "result": {"seen": seen}}) + "\n")
'''


def test_the_code_of_a_request_reaches_no_network_and_no_file_it_was_not_handed(freight):
    if not freight.bwrap:
        pytest.skip("bwrap does not confine a program on this machine")
    # the folders it is handed lie under tmp_path, so the folder itself appears, empty of what the machine holds:
    # a file there stays out of sight, and what it writes there never reaches the machine
    (freight.tmp_path / "secret").write_text("x")
    part = freight.part("peek", {"paths": [freight.depot.address, str(freight.tmp_path / "secret"),
                                           os.path.expanduser("~/.ssh"), str(freight.tmp_path)]})
    part["selection"]["code"] = {"files": {"peek.py": PEEK}, "entry": "peek:main"}
    note = Job(freight.request([part]), freight.depot.address, freight.dock, freight.tmp_path / "work").run()
    seen = note["parts"][0]["selection"]["result"]["seen"]
    assert "network" not in seen and not set(seen) & {freight.depot.address, str(freight.tmp_path / "secret"),
                                                       os.path.expanduser("~/.ssh")}
    assert not (freight.tmp_path / "written").exists()


def test_the_queue_refuses_a_home_another_user_may_write(freight):
    home = freight.tmp_path / "home"
    jobs_module.Queue(str(home)).listed(1)
    assert home.stat().st_mode & 0o077 == 0
    home.chmod(0o777)
    with pytest.raises(api.Unsafe):
        jobs_module.Queue(str(home)).listed(1)
