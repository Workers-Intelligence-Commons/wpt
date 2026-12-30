"""wpt purity on a snapshot named by its name: slices whose
paragraphs the groups job gathers, a copy found across two slices and
removed from all but one text, the same command run again
finding every delivery on the dock; and the command waiting for a freight
killed in the middle of the groups job, which resumes to
the same delivery once it starts again. Every text is made up."""

import json
import threading
import time

import pytest

import services
from depots import NewText
from wpt.purity import main as purity
from wpt_corpus import jobs
from wpt_corpus.purity_groups_job import MEMBERS, PAIRS, REMOVE
from wpt_corpus.purity_job import LOCATIONS
from wpt_services import dock as dock_api
from wpt_services import freight as api

WORDS = ("amber basil cedar dune ember fjord grove heron iris juniper kelp lichen moss nettle oak pine quartz reed "
         "sage thyme umber vale willow yarrow zinnia alder birch clover daisy elm fern gorse hazel ivy").split()
PARAGRAPH = " ".join(WORDS[(7 * at) % len(WORDS)] + str(at % 5) for at in range(48)) + "."
COPY = PARAGRAPH.replace("amber0", "amber9")  # one word changed: a near copy
TEXTS = [f"A short title\n\n{PARAGRAPH}\n", f"{COPY}\n\nAnother short line.\n", f"{PARAGRAPH.upper()}\n"]


def _file(dock: str, note: dict, path: str) -> bytes:
    (one,) = [one for one in note["files"] if one["path"] == path]
    return dock_api.fetch(dock, one["key"], one["sha256"])


@pytest.fixture
def copied(built, freight):
    """The name of a snapshot, the depot's latest, that holds the fixture's stories and TEXTS, and the dock."""
    built.snapshot("copied", [NewText(text=one) for one in TEXTS])
    return built.names["copied"], built.dock


def test_wpt_purity_removes_copies_across_slices_and_finds_its_deliveries_again(copied, capsys):
    name, dock = copied
    before = len(api.deliveries_on(dock=dock))
    assert purity([name, "--slices", "3"]) == 0
    table = capsys.readouterr().out
    assert "# Purity" in table and "# Near-duplicate paragraphs" in table
    notes = api.deliveries_on(dock=dock)
    (groups,) = [one for one in notes if "groups" in one["result"]]
    slices = [one for one in notes if "slice" in one["result"]]
    assert sorted(one["result"]["slice"] for one in slices) == [[0, 1 / 3], [1 / 3, 2 / 3], [2 / 3, 1]]
    members = [json.loads(line) for line in _file(dock, groups, MEMBERS).decode().splitlines()]
    pairs = [json.loads(line) for line in _file(dock, groups, PAIRS).decode().splitlines()]
    # the stories of the fixture repeat runs of their own; TEXTS' copies are the members of PARAGRAPH's length
    ours = [one for one in members if one["end"] - one["start"] in (len(PARAGRAPH), len(COPY))]
    texts = {one["id"]: one for one in ours}
    assert len(ours) == 3 and len(texts) == 3 and len({one["group"] for one in ours}) == 1
    (group,) = {one["group"] for one in ours}
    assert sorted(one["exact"] for one in pairs if one["group"] == group) == [False, True]
    holding = [one for one in slices
               if {json.loads(line)["id"] for line in _file(dock, one, LOCATIONS).decode().splitlines()} & set(texts)]
    assert len(holding) >= 2  # the copies lie in different slices
    removed = [json.loads(line) for line in _file(dock, groups, REMOVE).decode().splitlines()]
    copies = {one["id"] for one in removed for start, end, reason in one["remove"]
              if reason == "duplicate" and one["id"] in texts and end - start in (len(PARAGRAPH), len(COPY))}
    assert len(copies) == 2  # one text keeps the paragraph
    # the same command again finds every delivery on the dock and makes none
    assert purity([name, "--slices", "3"]) == 0
    again = capsys.readouterr().out
    assert again[again.index("# Purity"):] == table[table.index("# Purity"):]
    assert len(api.deliveries_on(dock=dock)) == len(notes) == before + 4


def test_a_command_waits_for_a_freight_killed_during_the_groups_job_which_resumes_to_the_same_delivery(
        copied, serve_freight, tmp_path, monkeypatch, capsys):
    name, dock = copied
    assert purity([name]) == 0
    other = services.dock(tmp_path / "other")
    second = serve_freight(tmp_path / "second", other)
    monkeypatch.setenv("DOCK", other)
    ended = []
    command = threading.Thread(target=lambda: ended.append(purity([name])))
    command.start()
    while not any(one["state"] == "running" and one["request"]["code"]["entry"] == jobs.PURITY_GROUPS
                  for one in api.jobs(second)):
        assert command.is_alive()
        time.sleep(0.02)
    services.stop(second, kill=True)
    services.start_again(second)
    command.join(120)
    assert ended == [0]
    whole, resumed = ([(one["key"], one["id"], one["reads"]["sha256"]) for one in api.deliveries_on(dock=on)
                       if "groups" in one["result"]] for on in (dock, other))
    assert len(whole) == 1 and resumed == whole


def test_shares_of_the_slices_made_apart_leave_the_groups_to_the_command_without_a_share(copied, capsys):
    name, dock = copied
    before = len(api.deliveries_on(dock=dock))
    assert purity([name, "--slices", "3", "--share", "2/2"]) == 0
    assert "1 slices made" in capsys.readouterr().out
    made = [one for one in api.deliveries_on(dock=dock)][before:]
    assert [one["result"]["slice"] for one in made] == [[1 / 3, 2 / 3]] and not any("groups" in one["result"]
                                                                                  for one in made)
    assert purity([name, "--slices", "3", "--share", "1/2"]) == 0
    assert "2 slices made" in capsys.readouterr().out
    assert purity([name, "--slices", "3"]) == 0
    assert "# Purity" in capsys.readouterr().out
    assert len(api.deliveries_on(dock=dock)) == before + 4  # three slices and the groups, each made once
    assert purity([name, "--share", "3/2"]) == 1
