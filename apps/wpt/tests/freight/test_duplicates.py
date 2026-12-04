"""wpt duplicates run by the real freight (its queue, its sandbox, its
readers, its store and the jobs of wpt_corpus.duplicates_job and
duplicate_groups_job) on a
snapshot named by its name: slices whose paragraphs the groups job
gathers, a copy found across two slices, the same command run again
finding every delivery on the dock; and a groups job cut short resuming to
the same delivery. Every text is made up. The stand-in of the freight
builds the fixture's corpora (conftest.py); these runs go to the real
one."""

import json

import pytest

from depot import NewText
from dock import api as dock_api
from freight import api
from freight import job as freight_job
from freight import sandbox as sandboxes
from freight.job import Job
from wpt.duplicates import main as duplicates
from wpt_corpus import jobs
from wpt_corpus.code import code
from wpt_corpus.duplicate_groups_job import MEMBERS, PAIRS
from wpt_corpus.duplicates_job import LOCATIONS

REAL = {name: getattr(api, name) for name in ("request", "wait", "jobs", "key", "delivery", "deliveries_on")}
WORDS = ("amber basil cedar dune ember fjord grove heron iris juniper kelp lichen moss nettle oak pine quartz reed "
         "sage thyme umber vale willow yarrow zinnia alder birch clover daisy elm fern gorse hazel ivy").split()
PARAGRAPH = " ".join(WORDS[(7 * at) % len(WORDS)] + str(at % 5) for at in range(48)) + "."
COPY = PARAGRAPH.replace("amber0", "amber9")  # one word changed: a near copy
TEXTS = [f"A short title\n\n{PARAGRAPH}\n", f"{COPY}\n\nAnother short line.\n", f"{PARAGRAPH.upper()}\n"]


def _file(dock: str, note: dict, path: str) -> bytes:
    (one,) = [one for one in note["files"] if one["path"] == path]
    return dock_api.fetch(dock, one["key"], one["sha256"])


@pytest.fixture
def copied(built, tmp_path, monkeypatch):
    """The name of a snapshot, the depot's latest, that holds the fixture's stories and TEXTS, and the dock; the
    freight's home and sandbox set."""
    try:
        sandboxes.check(sandboxes.chosen(sandboxes.BWRAP))
        monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.BWRAP)
    except sandboxes.SandboxUnavailable:
        monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.NONE)
    monkeypatch.setenv("FREIGHT_HOME", str(tmp_path / "freight"))
    built.snapshot("copied", [NewText(text=one) for one in TEXTS])
    for name, call in REAL.items():  # the stand-in built the corpus; the real freight runs these jobs
        monkeypatch.setattr(api, name, call)
    return built.names["copied"], built.dock


def test_wpt_duplicates_groups_copies_across_slices_and_finds_its_deliveries_again(copied, capsys):
    name, dock = copied
    before = len(api.deliveries_on(dock=dock))
    assert duplicates([name, "--slices", "3"]) == 0
    table = capsys.readouterr().out
    assert "# Near-duplicate paragraphs" in table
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
    # the same command again finds every delivery on the dock and makes none
    assert duplicates([name, "--slices", "3"]) == 0
    again = capsys.readouterr().out
    assert again[again.index("# Near"):] == table[table.index("# Near"):]
    assert len(api.deliveries_on(dock=dock)) == len(notes) == before + 4


class Stop(Exception):
    """A job cut short."""


def test_a_groups_job_cut_short_resumes_to_the_same_delivery(copied, built, tmp_path, monkeypatch):
    """Cut at the middle of its messages, among the store's puts and gets and the check's reads, on two readers."""
    name, _ = copied
    row = built.depot.snapshot(name)
    sliced = {"depot": built.depot.name(), "snapshot": {"name": name, "change": row["at_change"],
                                                        "digest": row["digest"]},
              "code": code(jobs.DUPLICATES), "settings": {"slice": [0, 1]}, "inputs": {}}

    def groups_request(dock: str, work: str) -> dict:
        made = Job(sliced, built.depot.address, dock, tmp_path / work, readers=1).run()
        return {**sliced, "code": code(jobs.DUPLICATE_GROUPS), "settings": {}, "inputs": {"slice-00000": made["key"]}}

    whole_dock, cut_dock = (tmp_path / "whole").as_uri(), (tmp_path / "cut").as_uri()
    request = groups_request(whole_dock, "ws")
    assert groups_request(cut_dock, "cs") == request
    step, steps = freight_job.Journal.step, []

    def counted(journal, *given):
        steps.append(journal.at)
        step(journal, *given)
    monkeypatch.setattr(freight_job.Journal, "step", counted)
    whole = Job(request, built.depot.address, whole_dock, tmp_path / "w", readers=1).run()
    cut = len(steps) // 2

    def cut_short(journal, *given):
        if journal.at == cut:
            raise Stop()
        step(journal, *given)
    monkeypatch.setattr(freight_job.Journal, "step", cut_short)
    with pytest.raises(Stop):
        Job(request, built.depot.address, cut_dock, tmp_path / "c", readers=2).run()
    monkeypatch.setattr(freight_job.Journal, "step", step)
    note = Job(request, built.depot.address, cut_dock, tmp_path / "c", resume=True, readers=1).run()
    assert (note["key"], note["id"], note["reads"]["sha256"]) == (whole["key"], whole["id"], whole["reads"]["sha256"])
