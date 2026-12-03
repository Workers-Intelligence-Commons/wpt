"""A job run with the tests' program (conftest.py): what it delivers and
the note and read log beside it; a job cut short resumes to the same
delivery without putting its files again; a run that asks otherwise fails;
the code reaches only its snapshot; an input's read log joins once a file
of it is read; and the messages a job refuses."""

import json
import os

import pytest

from depot import NewText
from dock import api as dock_api
from freight import api, deliveries, job
from freight.job import Job
from freight.program import ProgramFailed


class Stop(Exception):
    """A job cut short."""


def run(freight, request, work="work", **given) -> dict:
    return Job(request, freight.depot.address, freight.dock, freight.tmp_path / work, **given).run()


def read_log(freight, note) -> dict[str, list[str]]:
    """{id: flags} of the delivery's read log."""
    return {one["id"]: one["flags"] for one in api.reads(note["key"], dock=freight.dock)}


def test_a_job_delivers_what_the_code_writes_with_its_note_and_its_read_log(freight):
    request = freight.request(read=4, credit=2, page=4)
    note = run(freight, request)
    assert note == api.delivery(note["key"], dock=freight.dock)
    assert note["key"] == api.key(request) and note["depot"] == "fox" and note["erasures"] == []
    assert note["request"]["code"]["entry"] == "walk:main" and "files" not in note["request"]["code"]
    assert [one["path"] for one in note["files"]] == ["summary.json", "texts.txt"]
    texts = dock_api.fetch(freight.dock, note["files"][1]["key"], note["files"][1]["sha256"]).decode()
    assert texts.count("\n") == 4 and texts.startswith("story ")
    result = note["result"]
    assert (result["count"], result["blob"], result["missing"], result["licenses"]) == (4, "0001", None,
                                                                                        [["MIT"], ["MIT"]])
    assert result["threads"] >= 1 and "kinds" in result["summary"]
    code = json.loads(dock_api.fetch(freight.dock, note["code"]["key"], note["code"]["sha256"]))
    assert code == request["code"]
    flags = read_log(freight, note)
    assert sorted(flags) == sorted(freight.texts) and note["reads"]["revisions"] == 6
    assert sorted(len(one) for one in flags.values()) == [1, 1, 2, 2, 3, 3]  # listed; and content; and credits
    assert all(one[0] == "listed" for one in flags.values())
    credited = [one["id"] for one in api.reads(note["key"], dock=freight.dock) if one["credited"]]
    assert sorted(credited) == sorted(i for i, one in flags.items() if "content" in one)
    assert note["reads"]["credited"] == len(credited) == 4


@pytest.mark.parametrize("cut", [3, 9, 13])
def test_a_job_cut_short_resumes_to_the_same_delivery_without_putting_its_files_again(freight, monkeypatch, cut):
    request = freight.request(read=4)
    whole = Job(request, freight.depot.address, (freight.tmp_path / "whole").as_uri(), freight.tmp_path / "w").run()
    step, put = job.Journal.step, []

    def cut_short(journal, *given):
        if journal.at == cut:
            raise Stop()
        step(journal, *given)
    monkeypatch.setattr(job.Journal, "step", cut_short)
    with pytest.raises(Stop):
        run(freight, request)
    monkeypatch.setattr(job.Journal, "step", step)
    before = {one["key"] for one in dock_api.find(freight.dock, "deliveries/")}
    for name in ("put", "put_from"):
        original = getattr(dock_api, name)
        monkeypatch.setattr(dock_api, name, lambda dock, key, data, original=original: put.append(key) or
                            original(dock, key, data))
    note = run(freight, request, resume=True)
    assert (note["key"], note["id"], note["result"]) == (whole["key"], whole["id"], whole["result"])
    assert not set(put) & before  # a file the stopped run put is not put again
    assert read_log(freight, note) == {one["id"]: one["flags"] for one in api.reads(
        whole["key"], dock=(freight.tmp_path / "whole").as_uri())}


def test_a_resumed_run_that_asks_otherwise_than_the_stopped_one_fails(freight, monkeypatch):
    step = job.Journal.step

    def cut_short(journal, *given):
        if journal.at == 6:
            raise Stop()
        step(journal, *given)
    monkeypatch.setattr(job.Journal, "step", cut_short)
    with pytest.raises(Stop):
        run(freight, freight.request(read=4))
    monkeypatch.setattr(job.Journal, "step", step)
    with pytest.raises(ProgramFailed, match="differs from the one the job's former run sent"):
        run(freight, freight.request(read=4, page=3), resume=True)
    # a run that is no resume starts afresh in the same folder
    assert run(freight, freight.request(read=4, page=3))["result"]["texts"] == 4


def test_the_code_reaches_only_the_revisions_its_snapshot_reads(freight):
    later = freight.depot.add([NewText(text="a text made after the snapshot", licenses=("MIT",), tags=("en",))],
                              freight.me)[0]
    freight.depot.decide("admitted", f"id = '{later}'", freight.me)
    first = freight.texts[0]
    for args in ({"text": later, "revision": 1}, {"text": first, "revision": 2}):
        request = freight.request(raw=[{"type": "depot", "call": "content", "args": args}])
        with pytest.raises(ProgramFailed, match="no text of the snapshot|reads .* at revision 1"):
            run(freight, request)
    with pytest.raises(ProgramFailed, match="does not answer"):
        run(freight, freight.request(raw=[{"type": "depot", "call": "erasures", "args": {}}]))


def test_an_inputs_read_log_joins_the_deliverys_once_a_file_of_it_is_read(freight):
    first = run(freight, freight.request(read=1, credit=0), "a")
    read = run(freight, freight.request(inputs={"earlier": first["key"]}, read=0, credit=0), "b")
    unread = run(freight, freight.request(inputs={"earlier": first["key"]}, read=0, credit=0, read_inputs=False), "c")
    assert read["result"]["inputs"] == {"earlier/summary.json": [12, "\"t"], "earlier/texts.txt": [
        first["files"][1]["bytes"], "to"]}
    flags = read_log(freight, read)
    assert [one for one in flags.values() if "content" in one] == [["listed", "content"]]  # the input's own read
    assert "content" not in sum(read_log(freight, unread).values(), [])
    assert read["inputs"] == {"earlier": first["key"]} and read["key"] != unread["key"]


def test_a_delivery_without_a_read_log_is_never_an_input(freight):
    dock_api.put_json(freight.dock, "deliveries/old/delivery.json", {"key": "old", "files": [], "made_at": "2000"})
    with pytest.raises(api.Refused, match="no read log"):
        run(freight, freight.request(inputs={"old": "old"}))
    with pytest.raises(api.Refused, match="does not hold"):
        run(freight, freight.request(inputs={"none": "none"}))


@pytest.mark.parametrize("raw, said", [
    ([{"type": "write", "path": "texts.txt"}], "written twice"),
    ([{"type": "write", "path": "../out"}], "path is relative"),
    ([{"type": "append", "path": "x"}], "not open"),
    ([{"type": "open", "path": "left-open"}], "files still open: left-open"),
    ([{"type": "input", "name": "none", "path": "x"}], "no input"),
    ([{"type": "ask"}], "does not answer"),
])
def test_a_message_the_freight_refuses_fails_the_job(freight, raw, said):
    with pytest.raises(ProgramFailed, match=said):
        run(freight, freight.request(raw=raw))
    assert api.delivery(api.key(freight.request(raw=raw)), dock=freight.dock) is None


def test_a_program_that_says_failed_or_ends_early_fails_the_job_with_its_reason(freight):
    with pytest.raises(ProgramFailed, match="the code failed: no vocabulary"):
        run(freight, freight.request(fail="no vocabulary"))
    with pytest.raises(ProgramFailed, match="ended .* before it said done"):
        run(freight, freight.request(walk="def main():\n    pass\n"))
    with pytest.raises(ProgramFailed, match="no message"):
        run(freight, freight.request(walk="def main():\n    print('hello', flush=True)\n"))


def test_the_code_of_a_request_reaches_no_network_and_no_file_it_was_not_handed(freight):
    if not freight.bwrap:
        pytest.skip("bwrap does not confine a program on this machine")
    peek = ("import json, os, socket, sys\n\n\ndef main():\n"
            "    start = json.loads(sys.stdin.readline())\n"
            "    seen = [path for path in start['settings']['paths'] if os.path.exists(path)]\n"
            "    try:\n        socket.create_connection(('192.0.2.1', 80), timeout=1)\n"
            "        seen.append('network')\n    except OSError:\n        pass\n"
            "    print(json.dumps({'type': 'done', 'result': {'seen': seen}}), flush=True)\n")
    (freight.tmp_path / "secret").write_text("x")
    hidden = [freight.depot.address, str(freight.tmp_path / "secret"), os.path.expanduser("~/.ssh")]
    note = run(freight, freight.request(walk=peek, paths=hidden))
    assert note["result"]["seen"] == []


# The program ahead: lists the snapshot, then asks the content of each text, a span of each and the contents of all
# without reading an answer, then reads every answer in order and writes them into read.txt, one a line; with `bad`,
# its third question asks that revision of the first text instead.
AHEAD = r'''
import json, sys

stdin, stdout = sys.stdin.buffer, sys.stdout.buffer


def send(message, content=None):
    if content is not None:
        message = {**message, "bytes": len(content)}
    stdout.write(json.dumps(message).encode() + b"\n")
    if content is not None:
        stdout.write(content)
    stdout.flush()


def read():
    message = json.loads(stdin.readline())
    return message, stdin.read(message["bytes"]) if "bytes" in message else None


def ask(message, content=None):
    send(message, content)
    return read()


def depot(call, **args):
    return ask({"type": "depot", "call": call, "args": args})


def main():
    start, _ = read()
    settings = start["settings"]
    answer, _ = depot("listing", limit=100)
    texts = [[one["id"], one["revision"]] for one in answer["answer"]["entries"]]
    asked = [{"call": "content", "args": {"text": text, "revision": revision}} for text, revision in texts]
    if "bad" in settings:
        asked[2] = {"call": "content", "args": {"text": texts[0][0], "revision": settings["bad"]}}
    asked += [{"call": "content", "args": {"text": text, "revision": revision, "span": [2, 9]}}
              for text, revision in texts]
    asked.append({"call": "contents", "args": {"asked": [[text, revision, None] for text, revision in texts]}})
    for one in asked:
        send({"type": "depot", **one})
    found = [read()[1] for _ in asked]
    ask({"type": "write", "path": "read.txt"}, b"\n".join(found))
    send({"type": "done", "result": {"asked": len(asked)}})
'''


def _alone(freight, request) -> dict:
    """The note of the request run with one reader, on a dock and in a work folder of its own; its read log."""
    dock = (freight.tmp_path / "alone").as_uri()
    note = Job(request, freight.depot.address, dock, freight.tmp_path / "alone-work", readers=1).run()
    return note, {one["id"]: one["flags"] for one in api.reads(note["key"], dock=dock)}


@pytest.mark.parametrize("readers", [1, 3])
def test_reads_asked_ahead_are_answered_in_order_and_logged_alike_whatever_the_readers(freight, readers):
    request = freight.request(walk=AHEAD)
    alone, alone_log = _alone(freight, request)
    note = run(freight, request, readers=readers)
    assert (note["key"], note["id"], note["result"]) == (alone["key"], alone["id"], {"asked": 13})
    assert read_log(freight, note) == alone_log
    assert sorted(alone_log) == sorted(freight.texts) and all(one == ["listed", "content"] for one in alone_log.values())
    assert (freight.tmp_path / "work" / "journal").read_bytes() == \
        (freight.tmp_path / "alone-work" / "journal").read_bytes()
    (read,) = note["files"]
    found = dock_api.fetch(freight.dock, read["key"], read["sha256"]).split(b"\n")
    assert sorted(found[:6]) == sorted(freight.depot.content(text).encode() for text in freight.texts)
    assert found[6:12] == [one[2:9] for one in found[:6]] and found[12] == b"".join(found[:6])


@pytest.mark.parametrize("cut, readers, again", [(4, 3, 1), (9, 1, 3), (11, 3, 3)])
def test_a_job_that_reads_ahead_resumes_to_the_same_delivery_whatever_the_readers(freight, monkeypatch, cut,
                                                                                  readers, again):
    request = freight.request(walk=AHEAD)
    alone, alone_log = _alone(freight, request)
    step = job.Journal.step

    def cut_short(journal, *given):
        if journal.at == cut:
            raise Stop()
        step(journal, *given)
    monkeypatch.setattr(job.Journal, "step", cut_short)
    with pytest.raises(Stop):
        run(freight, request, readers=readers)
    monkeypatch.setattr(job.Journal, "step", step)
    note = run(freight, request, resume=True, readers=again)
    assert (note["key"], note["id"]) == (alone["key"], alone["id"]) and read_log(freight, note) == alone_log


@pytest.mark.parametrize("readers", [1, 3])
def test_a_read_asked_ahead_that_the_freight_refuses_fails_the_job(freight, readers):
    with pytest.raises(ProgramFailed, match="reads .* at revision 1, not 7"):
        run(freight, freight.request(walk=AHEAD, bad=7), readers=readers)
