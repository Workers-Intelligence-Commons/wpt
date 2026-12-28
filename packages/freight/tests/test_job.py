"""A job run with the tests' programs (programs.py): what it delivers and
the note and read log beside it; a job cut short resumes to the same
delivery without putting its files again; a run that asks otherwise fails;
the code reaches only its snapshot; an input's read log joins once a file
of it is read; and the messages a job refuses."""

import json
import os
import signal
import threading

import pytest

from programs import AHEAD, WALK
from running import LONGEST, Refusal

# WALK, but for the size of its pages, which it draws at random: a program that does not make the same calls again
RANDOM = WALK.replace('settings.get("page", 5)', '1000 + int.from_bytes(os.urandom(2))').replace(
    "import json, sys", "import json, os, sys")


def failed(freight, request) -> str:
    """Why the job of the request failed, once it left nothing on the dock."""
    found = freight.run(request)
    assert found["state"] == "failed" and found["answer"] is None
    return found["problem"]


def forget(freight, note):
    """Take the delivery off the dock, so the same request makes it again."""
    for key in [one for one in freight.dock.files if one.startswith(f"deliveries/{note['key']}/")]:
        del freight.dock.files[key]


def test_a_job_delivers_what_the_code_writes_with_its_note_and_its_read_log(freight):
    request = freight.request(read=4, credit=2, page=5)
    origin = {"repository_commit": "a" * 40, "repository_dirty": True}
    note = freight.deliver({**request, "origin": origin})
    assert note == freight.ask("GET", f"/v1/deliveries/{note['key']}", token=None) == freight.dock.note(note["key"])
    assert note["depot"] == freight.depot.url and note["erasures"] == [] and note["origin"] == origin
    assert note["request"]["code"]["entry"] == "walk:main" and "files" not in note["request"]["code"]
    assert [one["path"] for one in note["files"]] == ["summary.json", "texts.txt"]
    texts = freight.file(note, "texts.txt").decode()
    assert texts.count("\n") == 4 and texts.startswith("story ")
    result = note["result"]
    assert (result["count"], result["blob"], result["missing"], result["licenses"]) == (4, "0001", None,
                                                                                        [["MIT"], ["MIT"]])
    assert result["threads"] >= 1 and "kinds" in result["summary"]
    assert json.loads(freight.dock.files[note["code"]["key"]]) == request["code"]
    flags = freight.flags(note)
    assert sorted(flags) == sorted(freight.texts) and note["reads"]["revisions"] == 6
    assert sorted(len(one) for one in flags.values()) == [1, 1, 2, 2, 3, 3]  # listed; and content; and credits
    assert all(one[0] == "listed" for one in flags.values())
    reads = freight.pages(f"/v1/deliveries/{note['key']}/reads", "reads", limit=4)
    assert [one["id"] for one in reads] == list(flags)  # the same log, whatever the pages
    credited = [one["id"] for one in reads if one["credited"]]
    assert sorted(credited) == sorted(i for i, one in flags.items() if "content" in one)
    assert note["reads"]["credited"] == len(credited) == 4


# each read of the exchange, with its arguments but for the text's id, and what the program gets
CALLS = r'''
import json, sys

stdin, stdout = sys.stdin.buffer, sys.stdout.buffer


def main():
    stdin.readline()
    found = []
    text = {"text": "fox-1", "revision": 1}
    for call, args in [("listing_size", {}), ("sampled", {"points": 2}), ("texts", {"texts": ["fox-2", "fox-99"]}),
                       ("holds", {"texts": ["fox-3", "fox-99"]}), ("content", text),
                       ("content", {**text, "span": [0, 5]}),
                       ("contents", {"asked": []}), ("quoted", text), ("licenses", {"named": ["MIT", "none"]}),
                       ("matched", {**text, "selectors": [{"exact": "story", "prefix": None}, {"exact": "nowhere"}]}),
                       ("notices", {"named": ["none"]})]:
        stdout.write(json.dumps({"type": "depot", "call": call, "args": args}).encode() + b"\n")
        stdout.flush()
        answer = json.loads(stdin.readline())
        found.append([call, answer["answer"], stdin.read(answer["bytes"]).decode() if "bytes" in answer else None])
    print(json.dumps({"type": "done", "result": {"found": found}}), flush=True)
'''


def test_the_code_reads_its_snapshot_by_every_call_and_each_is_logged_with_its_flag(freight):
    note = freight.deliver(freight.request(walk=CALLS))
    found = note["result"]["found"]
    whole = freight.depot.texts["fox-1"]
    assert [one[0] for one in found] == ["listing_size", "sampled", "texts", "holds", "content", "content", "contents",
                                         "quoted", "licenses", "matched", "notices"]
    answers = [one[1:] for one in found]
    assert answers[0][0]["entries"] == 6 and len(answers[1][0]) == 2 and list(answers[2][0]) == ["fox-2"]
    assert answers[3:8] == [[["fox-3"], None], [None, whole], [None, whole[:5]], [[], ""], [[], None]]
    assert [one["id"] for one in answers[8][0]] == ["MIT"] and answers[9:] == [[[None, None], None], [[], None]]
    flags = freight.flags(note)
    assert {"content", "places", "quotes"} <= set(flags["fox-1"]) and "listed" in flags["fox-2"]
    assert "held" in flags["fox-3"] and note["reads"]["credited"] == 1


@pytest.mark.parametrize("cut", ["readContents", "putFile", "findCredits", "putRecord"])
def test_a_job_cut_short_resumes_to_the_same_delivery_without_putting_its_files_again(freight, cut):
    request = freight.request(read=4)
    whole = freight.deliver(request)
    flags = freight.flags(whole)
    forget(freight, whole)
    held = freight.hold(cut)
    job = freight.ask("POST", "/v1/jobs", request)["id"]
    assert held.reached.wait(LONGEST), freight.said
    freight.stop(signal.SIGKILL)
    held.release.set()
    stored = {one for one in freight.dock.files if "/files/" in one}
    before = len(freight.dock.asked)
    freight.start()
    done = freight.ended(job)
    assert (done["state"], done["restarts"]) == ("done", 1), done["problem"]
    note = done["answer"]
    assert (note["key"], note["id"], note["result"]) == (whole["key"], whole["id"], whole["result"])
    assert freight.flags(note) == flags
    put = {asked["key"] for operation, asked in freight.dock.asked[before:] if operation == "putFile"}
    if cut != "putFile":  # held before the answer: the freight never knew whether that file was stored
        assert not put & stored


def test_a_service_stopped_as_its_administrator_does_resumes_its_job_when_it_starts_again(freight):
    held = freight.depot.hold("findCredits")
    job = freight.ask("POST", "/v1/jobs", freight.request())["id"]
    assert held.reached.wait(LONGEST)
    assert freight.stop() == 0
    held.release.set()
    freight.start()
    assert freight.ended(job)["state"] == "done"


def test_a_job_the_service_was_stopped_under_too_often_fails(freight):
    job = freight.ask("POST", "/v1/jobs", freight.request())["id"]
    for _ in range(4):
        held = freight.depot.hold("listErasures")  # what each run of the job asks first
        assert held.reached.wait(LONGEST), freight.said
        freight.stop(signal.SIGKILL)
        held.release.set()
        freight.start()
    done = freight.ended(job)
    assert done["state"] == "failed" and "stopped 4 times" in done["problem"]


def test_a_resumed_run_that_asks_otherwise_than_the_stopped_one_fails(freight):
    held = freight.depot.hold("findCredits")
    request = freight.request(walk=RANDOM)
    job = freight.ask("POST", "/v1/jobs", request)["id"]
    assert held.reached.wait(LONGEST)
    freight.stop(signal.SIGKILL)
    held.release.set()
    freight.start()
    done = freight.ended(job)
    assert done["state"] == "failed" and "differs from the one the job's former run sent" in done["problem"]
    # a new job of the same request resumes nothing
    assert freight.deliver(request)["result"]["texts"] == 6


def test_the_code_reaches_only_the_revisions_its_snapshot_reads(freight):
    (later,) = freight.depot.add("a text made after the snapshot")
    first = freight.texts[0]
    for args, said in (({"text": later, "revision": 1}, "no text of the snapshot"),
                       ({"text": first, "revision": 2}, "at revision 1")):
        request = freight.request(raw=[{"type": "depot", "call": "content", "args": args}])
        assert said in failed(freight, request)
    assert "does not answer" in failed(freight, freight.request(raw=[{"type": "depot", "call": "erasures",
                                                                      "args": {}}]))


def test_an_inputs_read_log_joins_the_deliverys_once_a_file_of_it_is_read(freight):
    first = freight.deliver(freight.request(read=1, credit=0))
    read = freight.deliver(freight.request(inputs={"earlier": first["key"]}, read=0, credit=0))
    unread = freight.deliver(freight.request(inputs={"earlier": first["key"]}, read=0, credit=0, read_inputs=False))
    assert read["result"]["inputs"] == {"earlier/summary.json": [12, "\"t"], "earlier/texts.txt": [
        first["files"][1]["bytes"], "to"]}
    flags = freight.flags(read)
    assert [one for one in flags.values() if "content" in one] == [["listed", "content"]]  # the input's own read
    assert "content" not in sum(freight.flags(unread).values(), [])
    assert read["inputs"] == {"earlier": first["key"]} and read["key"] != unread["key"]


def test_a_delivery_without_a_read_log_is_never_an_input_and_its_note_is_still_given(freight):
    note = freight.deliver(freight.request())
    old = "0" * 64
    kept = {name: note[name] for name in ("id", "depot", "snapshot", "files", "check")}
    freight.dock.files[f"deliveries/{old}/delivery.json"] = json.dumps(
        {**kept, "key": old, "made_at": "2000", "request": {"depot": note["depot"]}}).encode()
    for key, said in ((old, "no read log"), ("1" * 64, "does not hold")):
        with pytest.raises(Refusal, match=said) as refused:
            freight.ask("POST", "/v1/jobs", freight.request(inputs={"old": key}))
        assert refused.value.code == "refused"
    with pytest.raises(Refusal, match="no read log") as refused:
        freight.ask("GET", f"/v1/deliveries/{old}/reads")
    assert refused.value.code == "refused"
    assert [one["key"] for one in freight.pages("/v1/deliveries", "deliveries", limit=1)] == [note["key"], old]


@pytest.mark.parametrize("raw, said", [
    ([{"type": "write", "path": "texts.txt"}], "written twice"),
    ([{"type": "write", "path": "../out"}], "path is relative"),
    ([{"type": "append", "path": "x"}], "not open"),
    ([{"type": "open", "path": "left-open"}], "files still open: left-open"),
    ([{"type": "input", "name": "none", "path": "x"}], "no input"),
    ([{"type": "ask"}], "does not answer"),
])
def test_a_message_the_freight_refuses_fails_the_job(freight, raw, said):
    found = freight.run(freight.request(raw=raw))
    assert found["state"] == "failed" and said in found["problem"]
    with pytest.raises(Refusal) as refused:
        freight.ask("GET", f"/v1/deliveries/{found['key']}")
    assert refused.value.code == "not_found"


def test_a_program_that_says_failed_or_ends_early_fails_the_job_with_its_reason(freight):
    assert "the code failed: no vocabulary" in failed(freight, freight.request(fail="no vocabulary"))
    assert "before it said done" in failed(freight, freight.request(walk="def main():\n    pass\n"))
    assert "no message" in failed(freight, freight.request(walk="def main():\n    print('hello', flush=True)\n"))


def test_the_code_of_a_request_reaches_no_network_and_no_file_it_was_not_handed(freight):
    if not freight.bwrap:
        pytest.skip("bwrap does not confine a program on this machine")
    peek = ("import json, os, socket, sys\n\n\ndef main():\n"
            "    start = json.loads(sys.stdin.readline())\n"
            "    seen = [path for path in start['settings']['paths'] if os.path.exists(path)]\n"
            "    for address in start['settings']['addresses']:\n"
            "        try:\n            socket.create_connection(address, timeout=1)\n"
            "            seen.append('network')\n        except OSError:\n            pass\n"
            "    found = {'seen': seen, 'environ': sorted(os.environ)}\n"
            "    print(json.dumps({'type': 'done', 'result': found}), flush=True)\n")
    (freight.folder / "secret").write_text("x")
    hidden = [str(freight.tokens), str(freight.folder / "secret"), str(freight.home / "queue.sqlite"),
              os.path.expanduser("~/.ssh")]
    addresses = [["192.0.2.1", 80], *(["127.0.0.1", int(one.url.rpartition(":")[2])]
                                      for one in (freight.depot, freight.dock, freight))]
    note = freight.deliver(freight.request(walk=peek, paths=hidden, addresses=addresses))
    assert note["result"]["seen"] == [] and not [one for one in note["result"]["environ"]
                                                 if one.startswith(("DOCK", "FREIGHT", "DEPOT"))]


@pytest.mark.parametrize("readers", ["1", "3"])
def test_reads_asked_ahead_are_answered_in_order_and_logged(stopped, readers):
    freight = stopped.start(FREIGHT_READERS=readers)
    note = freight.deliver(freight.request(walk=AHEAD))
    assert note["result"] == {"asked": 13}
    flags = freight.flags(note)
    assert sorted(flags) == sorted(freight.texts) and all(one == ["listed", "content"] for one in flags.values())
    found = freight.file(note, "read.txt").split(b"\n")
    assert sorted(found[:6]) == sorted(one.encode() for one in freight.depot.texts.values())
    assert found[6:12] == [one[2:9] for one in found[:6]] and found[12] == b"".join(found[:6])


def test_the_reads_asked_ahead_run_side_by_side_as_many_as_the_setting_says(stopped):
    if (os.cpu_count() or 1) < 4:
        pytest.skip("three readers take four cores")
    freight, together, most, now = stopped, threading.Barrier(3), [0], [0]
    given, counting = freight.depot.getContent, threading.Lock()

    def content(*args, **named):
        with counting:
            now[0] += 1
            most[0] = max(most[0], now[0])
        together.wait(LONGEST)  # answered only once three reads came: with fewer readers, never
        with counting:
            now[0] -= 1
        return given(*args, **named)
    freight.depot.getContent = content
    freight.start(FREIGHT_READERS="3")
    assert freight.deliver(freight.request(walk=AHEAD))["result"] == {"asked": 13} and most == [3]


@pytest.mark.parametrize("cut, readers, again", [("getContent", "3", "1"), ("readContents", "1", "3"),
                                                 ("putFile", "3", "3")])
def test_a_job_that_reads_ahead_resumes_to_the_same_delivery_whatever_the_readers(stopped, cut, readers, again):
    freight = stopped.start(FREIGHT_READERS=readers)
    request = freight.request(walk=AHEAD)
    whole = freight.deliver(request)
    flags = freight.flags(whole)
    forget(freight, whole)
    held = freight.hold(cut)
    job = freight.ask("POST", "/v1/jobs", request)["id"]
    assert held.reached.wait(LONGEST)
    freight.stop(signal.SIGKILL)
    held.release.set()
    freight.start(FREIGHT_READERS=again)
    done = freight.ended(job)
    assert done["state"] == "done", done["problem"]
    assert done["answer"]["id"] == whole["id"] and freight.flags(done["answer"]) == flags


@pytest.mark.parametrize("readers", ["1", "3"])
def test_a_read_asked_ahead_that_the_freight_refuses_fails_the_job(stopped, readers):
    freight = stopped.start(FREIGHT_READERS=readers)
    assert "at revision 1, not 7" in failed(freight, freight.request(walk=AHEAD, bad=7))
