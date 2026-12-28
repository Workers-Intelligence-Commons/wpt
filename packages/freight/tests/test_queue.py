"""A request through the queue to its delivery; a snapshot named by its
name alone or not at all; an erasure deletes the files of the deliveries
that read the content of a text it reached, and only those, and the freight
refuses them as inputs and as requests; what a job that ends without a
delivery leaves; cancelling; and the home the queue lives in."""

import signal
import sqlite3
import threading
from datetime import datetime

import pytest

from freight import jobs
from running import LONGEST, Refusal


def check(freight) -> dict:
    return freight.ask("POST", "/v1/erasure-checks")


def test_a_request_runs_through_the_queue_and_a_second_one_is_answered_at_once(freight):
    request = freight.request(read=2)
    held = freight.depot.hold("readContents")
    queued = freight.ask("POST", "/v1/jobs", request)
    assert queued["state"] == "queued" and queued["answer"] is queued["started"] is queued["ended"] is None
    assert held.reached.wait(LONGEST)
    with pytest.raises(Refusal) as busy:
        freight.ask("POST", "/v1/jobs", request)
    assert (busy.value.code, busy.value.said["job"]) == ("busy", queued["id"])
    other = freight.ask("POST", "/v1/jobs", freight.request(read=1))
    assert [(one["id"], one["state"]) for one in freight.ask("GET", "/v1/jobs")] == [
        (queued["id"], "running"), (other["id"], "queued")]
    held.release.set()
    done = freight.ended(queued["id"])
    assert done["state"] == "done", done["problem"]
    assert done["answer"] == freight.ask("GET", f"/v1/deliveries/{done['key']}")
    assert not (freight.home / "work" / done["key"]).exists()  # the work folder goes once it ended
    again = freight.ask("POST", "/v1/jobs", request)
    assert (again["state"], again["answer"]) == ("done", done["answer"])
    assert freight.ended(other["id"])["state"] == "done"
    notes = freight.pages("/v1/deliveries", "deliveries")
    assert [one["key"] for one in notes] == [other["key"], done["key"]]  # the last made first
    assert [one["id"] for one in freight.ask("GET", "/v1/jobs", limit=2)] == [again["id"], other["id"]]
    assert freight.ask("GET", "/v1/jobs", limit=0) == []


def test_a_snapshot_named_by_its_name_alone_or_not_at_all_is_resolved_and_the_job_keeps_it(freight):
    request = freight.request(read=1)
    resolved = freight.ask("POST", "/v1/resolve", request)
    assert resolved["snapshot"] == request["snapshot"]
    by_name = {**request, "snapshot": {"name": request["snapshot"]["name"]}}
    absent = {name: value for name, value in request.items() if name != "snapshot"}
    for one in (by_name, absent, {**request, "snapshot": None}):
        assert freight.ask("POST", "/v1/resolve", one) == resolved
    assert freight.ask("GET", "/v1/jobs") == []  # resolving queues nothing
    held = freight.depot.hold("listErasures")
    freight.depot.asked.clear()
    first = threading.Thread(target=lambda: freight.deliver(freight.request(read=2)))  # keeps the queue busy
    first.start()
    assert held.reached.wait(LONGEST)
    held.release.set()
    queued = freight.ask("POST", "/v1/jobs", by_name)
    assert queued["key"] == resolved["key"] and queued["request"]["snapshot"] == resolved["snapshot"]
    # a snapshot made while the job waits is not the one it reads: the queue keeps the request resolved
    freight.depot.add("a later story")
    later = freight.depot.snapshot()
    done = freight.ended(queued["id"])
    first.join(LONGEST)
    assert done["state"] == "done", done["problem"]
    assert {name: done["answer"]["snapshot"][name] for name in resolved["snapshot"]} == resolved["snapshot"]
    latest = freight.ask("POST", "/v1/jobs", absent)
    assert latest["request"]["snapshot"]["digest"] == later["digest"] and latest["key"] != queued["key"]
    for wrong, said in (({**request["snapshot"], "change": 0}, "the request says"), ({"name": "none"}, "no snapshot")):
        for path in ("/v1/resolve", "/v1/jobs"):
            with pytest.raises(Refusal, match=said) as refused:
                freight.ask("POST", path, {**request, "snapshot": wrong})
            assert refused.value.code == "refused"


def test_an_erasure_deletes_the_files_of_the_deliveries_that_read_its_text_s_content(freight):
    made = freight.deliver(freight.request(read=1))
    log = freight.pages(f"/v1/deliveries/{made['key']}/reads", "reads")
    (read,) = [one["id"] for one in log if one["credited"]]
    listed = [one["id"] for one in log if not one["credited"]]
    assert len(listed) == 5 and check(freight) == {"mark": 0, "erasures": [], "reached": []}
    # a text only listed, or whose credits were asked, is in the log, but its erasure reaches nothing
    skipped = freight.depot.erase(listed[0])
    assert check(freight) == {"mark": 1, "erasures": [skipped], "reached": []}
    assert freight.dock.note(made["key"])["erasures"] == []
    erased = freight.depot.erase(read)
    assert check(freight) == {"mark": 2, "erasures": [erased], "reached": [made["key"]]}
    note = freight.ask("GET", f"/v1/deliveries/{made['key']}")
    assert [one["id"] for one in note["erasures"]] == [erased]
    assert datetime.fromisoformat(note["erasures"][0]["found_at"]).tzinfo
    assert not any(one["key"] in freight.dock.files for one in note["files"])
    assert note["reads"]["key"] in freight.dock.files and note["code"]["key"] in freight.dock.files
    for request, said in ((freight.request(read=1), "an erasure reached the delivery"),
                          (freight.request(inputs={"earlier": made["key"]}), "which an erasure reached")):
        with pytest.raises(Refusal, match=said) as refused:
            freight.ask("POST", "/v1/jobs", request)
        assert refused.value.code == "refused"
    assert check(freight) == {"mark": 2, "erasures": [], "reached": []}


def test_a_request_applies_the_erasures_nobody_checked_before_it_is_answered(freight):
    made = freight.deliver(freight.request())
    freight.depot.erase(freight.texts[0])
    with pytest.raises(Refusal, match="an erasure reached the delivery"):
        freight.ask("POST", "/v1/jobs", freight.request())
    assert freight.dock.note(made["key"])["erasures"]


def test_a_check_without_a_new_erasure_reads_no_delivery_note(freight):
    freight.deliver(freight.request(read=1))
    freight.dock.asked.clear()
    # so the notes of a large dock, each one a request to it, are read only when an erasure may reach them
    assert check(freight)["erasures"] == [] and freight.dock.asked == []


def test_an_erasure_that_reaches_nothing_read_leaves_a_delivery_as_it_is(freight):
    code = "import json, sys\n\n\ndef main():\n    sys.stdin.readline()\n" \
           "    print(json.dumps({'type': 'done'}), flush=True)\n"
    blind = freight.deliver(freight.request(walk=code))
    freight.depot.erase(freight.texts[0])
    assert check(freight)["reached"] == [] and freight.dock.note(blind["key"])["erasures"] == []


def test_an_erasure_carried_out_while_a_job_ran_reaches_its_delivery_once_written(freight):
    held = freight.depot.hold("findCredits")  # asked once the content of every text was read
    job = freight.ask("POST", "/v1/jobs", freight.request())["id"]
    assert held.reached.wait(LONGEST)
    erased = freight.depot.erase(freight.texts[0])
    held.release.set()
    note = freight.ended(job)["answer"]
    assert [one["id"] for one in note["erasures"]] == [erased]
    assert not any(one["key"] in freight.dock.files for one in note["files"])


def test_an_erasure_a_resumed_job_missed_reaches_it_from_the_mark_of_its_first_run(freight):
    credits = freight.depot.hold("findCredits")
    job = freight.ask("POST", "/v1/jobs", freight.request())["id"]
    assert credits.reached.wait(LONGEST)
    erased = freight.depot.erase(freight.texts[0])
    after_the_note = freight.depot.hold("listErasures")  # the job stops once its note is written, before its check
    credits.release.set()
    assert after_the_note.reached.wait(LONGEST)
    freight.stop(signal.SIGKILL)
    after_the_note.release.set()
    con = sqlite3.connect(freight.home / "queue.sqlite", isolation_level=None)  # the mark moved past the erasure
    con.execute("INSERT OR REPLACE INTO marks (depot, mark) VALUES (?, 1)", (freight.depot.url,))
    con.close()
    freight.start()
    done = freight.ended(job)
    assert [one["id"] for one in done["answer"]["erasures"]] == [erased]
    assert not any(one["key"] in freight.dock.files for one in done["answer"]["files"])


def test_a_job_that_ends_without_a_delivery_leaves_no_file_on_the_dock(freight):
    failed = freight.run(freight.request(fail="boom"))
    assert failed["state"] == "failed" and "boom" in failed["problem"]
    freight.run(freight.request(read=1))  # what a job left is gone before the next one runs
    assert not [one for one in freight.dock.files if one.startswith(f"deliveries/{failed['key']}/")]
    assert not (freight.home / "work" / failed["key"]).exists()
    with pytest.raises(Refusal, match="ended already") as ended:
        freight.ask("POST", f"/v1/jobs/{failed['id']}/cancel")
    assert ended.value.code == "ended"
    for method, path in (("GET", "/v1/jobs/nothing"), ("POST", "/v1/jobs/nothing/cancel")):
        with pytest.raises(Refusal) as unknown:
            freight.ask(method, path)
        assert unknown.value.code == "not_found"


def test_a_job_cancelled_never_runs_or_is_stopped_and_leaves_nothing(freight):
    held = freight.depot.hold("findCredits")  # asked once texts.txt is on the dock
    running = freight.ask("POST", "/v1/jobs", freight.request())
    waiting = freight.ask("POST", "/v1/jobs", freight.request(read=1))
    assert held.reached.wait(LONGEST)
    for one in (waiting, running):
        cancelled = freight.ask("POST", f"/v1/jobs/{one['id']}/cancel")
        assert (cancelled["state"], cancelled["id"]) == ("cancelled", one["id"]) and cancelled["ended"]
    # the depot still holds its answer: only a job that was stopped lets the next one run
    note = freight.deliver(freight.request(read=2))
    held.release.set()
    assert {one.split("/")[1] for one in freight.dock.files} == {note["key"]}
    assert freight.ask("GET", f"/v1/jobs/{waiting['id']}")["started"] is None


def test_a_job_that_writes_its_delivery_note_is_no_longer_cancelled(freight):
    held = freight.dock.hold("putRecord")
    job = freight.ask("POST", "/v1/jobs", freight.request())["id"]
    assert held.reached.wait(LONGEST)
    with pytest.raises(Refusal) as late:
        freight.ask("POST", f"/v1/jobs/{job}/cancel")
    held.release.set()
    assert late.value.code == "ended" and freight.ended(job)["state"] == "done"


def test_a_caller_that_waits_gets_the_job_once_it_ends(freight):
    held = freight.depot.hold("findCredits")
    job = freight.ask("POST", "/v1/jobs", freight.request())["id"]
    assert held.reached.wait(LONGEST)
    assert freight.ask("GET", f"/v1/jobs/{job}", wait=1)["state"] == "running"
    held.release.set()
    assert freight.ask("GET", f"/v1/jobs/{job}", wait=60)["state"] == "done"


def test_the_home_is_its_users_alone_and_the_service_refuses_one_another_may_write(freight):
    assert freight.home.stat().st_mode & 0o077 == 0
    freight.stop()
    freight.home.chmod(0o777)
    refused = freight.command("serve", "--port", "0")
    said, _ = refused.communicate(timeout=LONGEST)
    assert refused.returncode == 1 and "Unsafe" in said and "listening" not in said


def test_one_service_runs_the_queue_of_a_home_and_another_waits_for_its_turn(freight):
    first, freight.process = freight.process, None
    freight.lines.clear()
    freight.start()  # a second service on the same home
    try:
        held = freight.depot.hold("findCredits")
        job = freight.ask("POST", "/v1/jobs", freight.request())["id"]
        assert held.reached.wait(LONGEST)
        assert "waits for its turn" in freight.said
        first.kill()
        first.wait(LONGEST)
        held.release.set()
        assert freight.ended(job)["restarts"] == 1  # the second took the job up
    finally:
        first.kill()
        first.wait(LONGEST)
        first.stdout.close()


def test_a_queue_of_before_the_service_keeps_its_jobs_and_its_marks(tmp_path):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    con = sqlite3.connect(home / "queue.sqlite", isolation_level=None)
    con.executescript("""
CREATE TABLE jobs (id TEXT PRIMARY KEY, number INTEGER NOT NULL, key TEXT NOT NULL, request TEXT NOT NULL,
    depot TEXT NOT NULL, dock TEXT NOT NULL, state TEXT NOT NULL, answer TEXT, problem TEXT, created REAL NOT NULL,
    started REAL, ended REAL, restarts INTEGER NOT NULL DEFAULT 0);
CREATE TABLE marks (depot TEXT PRIMARY KEY, mark INTEGER NOT NULL);
INSERT INTO marks VALUES ('/a/depot.sqlite', 7);
INSERT INTO jobs VALUES ('j', 1, 'k', '{"depot": "fox", "snapshot": {"name": "s", "change": 1, "digest": "d"},
    "code": {"files": {"a.py": "x"}, "entry": "a:b"}}', '/a', 'file:///b', 'queued', NULL, NULL, 1.0, NULL, NULL, 2);
PRAGMA user_version = 2;""")
    con.close()
    queue = jobs.Queue(home)
    assert queue.mark("/a/depot.sqlite") == 7
    (job,) = queue.listed()
    assert (job["id"], job["state"], job["restarts"]) == ("j", "queued", 2) and queue.leftovers() == []
