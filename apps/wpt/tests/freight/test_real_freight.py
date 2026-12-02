"""The corpus job run by the real freight (freight.job), not by the
stand-in the other tests of apps/wpt use: its held-out, pretraining and
fine-tuning parts delivered on a small depot, and the same delivery made
again by a job cut short at any point and resumed."""

import json

import pytest

from depot import About, Declaration, Depot, NewText
from dock import api as dock_api
from freight import job as jobs_of_freight
from freight import sandbox as sandboxes
from freight.job import Job
from wpt_corpus import jobs
from wpt_corpus.code import code

ME = Declaration("Ada Writer", "ada@example.org", True)
SETTINGS = {"parts": [{"name": "held_out", "kinds": ["plain"], "shares": [{"tag": "de", "share": 1.0}], "bytes": 300},
                      {"name": "pretrain", "kinds": ["plain"], "shares": [], "bytes": None},
                      {"name": "finetune", "kinds": ["conversation"], "shares": [], "bytes": None}],
            "shard_bytes": 400}


class Stop(Exception):
    """A job cut short."""


def conversation(n: int) -> str:
    return json.dumps({"messages": [{"role": "user", "content": [{"type": "text", "text": f"hello {n}"}]},
                                    {"role": "assistant", "content": [{"type": "text", "text": "the fox ran"}]}]})


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    """(the depot's address, the corpus request on its one snapshot): 12 plain texts in English and German and 3
    conversations."""
    try:
        sandboxes.check(sandboxes.chosen(sandboxes.BWRAP))
        monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.BWRAP)
    except sandboxes.SandboxUnavailable:
        monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.NONE)
    depot = Depot.new(str(tmp_path / "depot"), About("fox", "Ada Writer", "ada@example.org"))
    depot.add_license("MIT", "MIT License", "Permission is hereby granted.\n")
    added = depot.add([NewText(text=f"text {n}: the quick brown fox. " * (3 + n), licenses=("MIT",),
                               tags=("de",) if n % 3 == 0 else ("en",)) for n in range(12)]
                      + [NewText(kind="conversation", content=conversation(n), licenses=("MIT",), tags=("en",))
                         for n in range(3)], ME)
    depot.decide("admitted", f"id IN ({', '.join(repr(one) for one in added)})", ME)
    made = depot.create_snapshot()
    request = {"depot": depot.name(), "snapshot": {"name": made["name"], "change": made["at_change"],
                                                   "digest": made["digest"]},
               "code": code(jobs.CORPUS), "settings": SETTINGS, "inputs": {}}
    return depot.address, request


def test_the_real_freight_delivers_a_corpus_and_a_job_cut_short_resumes_to_the_same_one(snapshot, tmp_path,
                                                                                         monkeypatch):
    address, request = snapshot
    dock = (tmp_path / "whole").as_uri()
    whole = Job(request, address, dock, tmp_path / "w").run()
    parts = whole["result"]["parts"]
    assert [one["name"] for one in parts] == ["held_out", "pretrain", "finetune"]
    assert parts[0]["items"]["texts"] >= 1 and parts[1]["items"]["texts"] >= 1 and parts[2]["items"]["texts"] == 3
    assert sum(one["items"]["texts"] for one in parts[:2]) == 12  # no text in two parts
    assert len(parts[1]["files"]["plain"]) > 1  # the shards close at shard_bytes
    assert all(dock_api.has(dock, one["key"]) for one in whole["files"])
    messages = (tmp_path / "w" / "journal").stat().st_size // 64
    step = jobs_of_freight.Journal.step
    for cut in (2, messages // 2, messages - 1):
        def cut_short(journal, *given, cut=cut):
            if journal.at == cut:
                raise Stop()
            step(journal, *given)
        monkeypatch.setattr(jobs_of_freight.Journal, "step", cut_short)
        work, cut_dock = tmp_path / f"cut-{cut}", (tmp_path / f"dock-{cut}").as_uri()
        with pytest.raises(Stop):
            Job(request, address, cut_dock, work).run()
        monkeypatch.setattr(jobs_of_freight.Journal, "step", step)
        again = Job(request, address, cut_dock, work, resume=True).run()
        assert (again["key"], again["id"], again["result"]) == (whole["key"], whole["id"], whole["result"]), cut
