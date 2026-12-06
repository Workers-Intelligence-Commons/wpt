"""The freight's api: a request through the queue to its delivery; what
the delivery key covers; an erasure deletes the files of the deliveries
that read the content of a text it reached, and only those, and the freight refuses them as
inputs and as requests; and the queue refuses a home another user may
write."""

import pytest

from depot import NewText
from depot import api as depot_api
from dock import api as dock_api
from freight import api, jobs
from freight.job import Job


def test_a_request_runs_through_the_queue_and_a_second_one_is_answered_at_once(freight):
    request = freight.request(read=2)
    queued = api.request(request, **freight.where)
    assert queued["state"] == "queued" and queued["key"] == api.key(request)
    assert set(queued) == {"id", "key", "request", "state", "answer", "problem", "created", "started", "ended",
                           "restarts"}
    with pytest.raises(api.Busy):
        api.request(request, **freight.where)
    done = api.wait(queued["id"], home=freight.home, seconds=120)
    assert done["state"] == "done", done["problem"]
    assert done["answer"] == api.delivery(done["key"], dock=freight.dock)
    assert not (freight.tmp_path / "home" / "work" / done["key"]).exists()  # the work folder goes once it ended
    again = api.request(request, **freight.where)
    assert (again["state"], again["answer"]) == ("done", done["answer"])
    assert [note["key"] for note in api.deliveries_on(dock=freight.dock)] == [done["key"]]


def test_the_key_covers_the_code_settings_snapshot_and_inputs_and_never_the_origin(freight):
    request = freight.request()
    origin = {"repository_commit": "a" * 40, "repository_dirty": True}
    assert api.key({**request, "origin": origin}) == api.key(request)
    assert "origin" not in api.canonical({**request, "origin": origin})
    assert api.key({**request, "depot": "elsewhere", "snapshot": {**request["snapshot"], "name": "x"}}) == \
        api.key(request)
    others = [{**request, "settings": {"read": 1}}, {**request, "inputs": {"a": "k"}},
              {**request, "code": {**request["code"], "entry": "walk:other"}},
              {**request, "snapshot": {**request["snapshot"], "change": 0}}]
    assert len({api.key(request), *map(api.key, others)}) == 5
    for wrong in ({**request, "origin": "abc"}, {**request, "parts": []}, {**request, "settings": []},
                  {**request, "inputs": {"a": 1}}, {**request, "snapshot": {"name": "x"}}):
        with pytest.raises(api.Refused):
            api.key(wrong)
    note = Job({**request, "origin": origin}, freight.depot.address, freight.dock, freight.tmp_path / "w").run()
    assert note["origin"] == origin


def test_a_snapshot_named_by_its_name_alone_or_not_at_all_is_resolved_and_the_job_keeps_it(freight):
    request = freight.request(read=1)
    by_name = {**request, "snapshot": {"name": request["snapshot"]["name"]}}
    with pytest.raises(api.Refused, match="resolved"):
        api.key(by_name)
    resolved = api.resolve(by_name, depot=freight.depot.address)
    assert resolved["snapshot"] == {**request["snapshot"], "owner": freight.depot.name()}
    assert api.key(resolved) == api.key(request)
    assert api.resolve({**request, "snapshot": None}, depot=freight.depot.address) == resolved
    for wrong in ({"owner": "fox"}, {"name": "x", "change": 1}, {"name": "x", "digest": "d"}, {"change": 1}):
        with pytest.raises(api.Refused):
            api.canonical({**request, "snapshot": wrong})
    queued = api.request(by_name, **freight.where)
    assert queued["key"] == api.key(request) and queued["request"]["snapshot"] == resolved["snapshot"]
    # a snapshot made while the job waits is not the one it reads: the queue keeps the request resolved
    added = freight.depot.add([NewText(text="a later story", licenses=("MIT",))], freight.me)
    freight.depot.decide("admitted", f"id = {added[0]!r}", freight.me)
    later = freight.depot.create_snapshot()
    done = api.wait(queued["id"], home=freight.home, seconds=120)
    assert done["state"] == "done", done["problem"]
    assert {name: done["answer"]["snapshot"][name] for name in ("name", "change", "digest")} == \
        {name: request["snapshot"][name] for name in ("name", "change", "digest")}
    latest = api.request({**request, "snapshot": None}, **freight.where)
    assert latest["request"]["snapshot"]["digest"] == later["digest"] != request["snapshot"]["digest"]
    assert latest["key"] != queued["key"]
    with pytest.raises(api.Refused, match="the request says"):
        api.resolve({**request, "snapshot": {**request["snapshot"], "change": 0}}, depot=freight.depot.address)


def test_an_erasure_deletes_the_files_of_the_deliveries_that_read_its_text_s_content(freight):
    reads_it = Job(freight.request(read=1), freight.depot.address, freight.dock, freight.tmp_path / "a").run()
    log = list(api.reads(reads_it["key"], dock=freight.dock))
    (read,) = [one["id"] for one in log if one["credited"]]
    listed = [one["id"] for one in log if not one["credited"]]
    assert len(listed) == 5 and api.check(**freight.where)["erasures"] == []
    # a text only listed, or whose credits were asked, is in the log, but its erasure reaches nothing
    skipped = freight.depot.ask_erasure("a word", [(listed[0], 0, 5)], freight.me)
    freight.depot.decide_erasure(skipped, "admitted", freight.me)
    checked = api.check(**freight.where)
    assert (checked["erasures"], checked["reached"]) == ([skipped], [])
    assert api.delivery(reads_it["key"], dock=freight.dock)["erasures"] == []
    erased = freight.depot.ask_erasure("a word", [(read, 0, 5)], freight.me)
    freight.depot.decide_erasure(erased, "admitted", freight.me)
    assert api.check(**freight.where)["reached"] == [reads_it["key"]]
    note = api.delivery(reads_it["key"], dock=freight.dock)
    assert [one["id"] for one in note["erasures"]] == [erased] and note["erasures"][0]["found_at"]
    assert not any(dock_api.has(freight.dock, one["key"]) for one in note["files"])
    assert dock_api.has(freight.dock, note["reads"]["key"]) and dock_api.has(freight.dock, note["code"]["key"])
    with pytest.raises(api.Refused, match="an erasure reached"):
        api.request(freight.request(read=1), **freight.where)
    with pytest.raises(api.Refused, match="which an erasure reached"):
        api.request(freight.request(inputs={"earlier": reads_it["key"]}), **freight.where)
    assert api.check(**freight.where)["reached"] == []


def test_a_check_without_a_new_erasure_reads_no_delivery_note(freight):
    made = Job(freight.request(read=1), freight.depot.address, freight.dock, freight.tmp_path / "a").run()
    (note,) = (freight.tmp_path / "dock" / "deliveries" / made["key"]).glob("delivery.json*")
    note.write_bytes(b"not a note")  # any read of the dock's notes now fails
    # so the notes of a large dock, each one a request to it, are read only when an erasure may reach them
    assert api.check(**freight.where)["erasures"] == []


def test_an_erasure_that_reaches_nothing_read_leaves_a_delivery_as_it_is(freight):
    code = "import json, sys\n\n\ndef main():\n    sys.stdin.readline()\n" \
           "    print(json.dumps({'type': 'done'}), flush=True)\n"
    blind = Job(freight.request(walk=code), freight.depot.address, freight.dock, freight.tmp_path / "a").run()
    erased = freight.depot.ask_erasure("a word", [(freight.texts[0], 0, 5)], freight.me)
    freight.depot.decide_erasure(erased, "admitted", freight.me)
    assert api.check(**freight.where)["reached"] == []
    assert api.delivery(blind["key"], dock=freight.dock)["erasures"] == []


def test_an_erasure_carried_out_while_a_job_ran_reaches_its_delivery_once_written(freight):
    mark = depot_api.erasures(freight.depot.address)["mark"]
    erased = freight.depot.ask_erasure("a word", [(freight.texts[0], 0, 5)], freight.me)
    freight.depot.decide_erasure(erased, "admitted", freight.me)
    note = Job(freight.request(), freight.depot.address, freight.dock, freight.tmp_path / "a",  # reads every text
               since=mark).run()
    assert [one["id"] for one in note["erasures"]] == [erased]
    assert not any(dock_api.has(freight.dock, one["key"]) for one in note["files"])


def test_an_erasure_a_resumed_job_missed_reaches_it_from_the_mark_of_its_first_run(freight, monkeypatch):
    mark = depot_api.erasures(freight.depot.address)["mark"]
    erased = freight.depot.ask_erasure("a word", [(freight.texts[0], 0, 5)], freight.me)
    freight.depot.decide_erasure(erased, "admitted", freight.me)  # while the job runs, since it started at mark
    request, work = freight.request(), freight.tmp_path / "a"  # it reads the content of every text

    def stopped(*_):
        raise KeyboardInterrupt  # the job stopped once its note is written, before its check
    monkeypatch.setattr(Job, "_erased_while_made", stopped)
    with pytest.raises(KeyboardInterrupt):
        Job(request, freight.depot.address, freight.dock, work, since=mark).run()
    monkeypatch.undo()
    later = depot_api.erasures(freight.depot.address)["mark"]  # another process's check moved the mark past it
    note = Job(request, freight.depot.address, freight.dock, work, since=later, resume=True).run()
    assert [one["id"] for one in note["erasures"]] == [erased]
    assert not any(dock_api.has(freight.dock, one["key"]) for one in note["files"])


def test_a_job_that_ends_without_a_delivery_leaves_no_file_on_the_dock(freight):
    queued = api.request(freight.request(fail="boom"), **freight.where)
    failed = api.wait(queued["id"], home=freight.home, seconds=120)
    assert failed["state"] == "failed" and "boom" in failed["problem"]
    assert dock_api.find(freight.dock, "deliveries/") == []
    assert not (freight.tmp_path / "home" / "work" / failed["key"]).exists()
    with pytest.raises(api.NoJob):
        api.job("nothing", home=freight.home)
    with pytest.raises(api.QueueError, match="ended already"):
        api.cancel(failed["id"], home=freight.home)


def test_the_queue_refuses_a_home_another_user_may_write(freight):
    home = freight.tmp_path / "home"
    jobs.Queue(str(home)).listed(1)
    assert home.stat().st_mode & 0o077 == 0
    home.chmod(0o777)
    with pytest.raises(api.Unsafe):
        jobs.Queue(str(home)).listed(1)
