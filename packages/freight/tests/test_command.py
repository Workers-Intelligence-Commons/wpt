"""The freight command as a caller of the service uses it."""

import json

from running import LONGEST, TOKEN


def called(freight, *argv, **settings) -> tuple[int, str]:
    """The exit code of the command and what it printed, run with a caller's settings alone."""
    mine = {name: "" for name in ("FREIGHT_HOME", "FREIGHT_TOKENS", "DEPOT", "DOCK", "DOCK_TOKEN")}
    process = freight.command(*argv, **{**mine, "FREIGHT": freight.url or "", "FREIGHT_TOKEN": TOKEN, **settings})
    said, _ = process.communicate(timeout=LONGEST)
    return process.returncode, said


def test_the_command_asks_the_service_for_everything_a_caller_wants(freight):
    file = freight.folder / "request.json"
    file.write_text(json.dumps(freight.request(read=2)))
    code, said = called(freight, "request", str(file), "--wait")
    note = json.loads(said[said.index("{"):])
    assert code == 0 and note == freight.dock.note(note["key"])
    code, said = called(freight, "request", str(file))
    job = json.loads(said)
    assert (code, job["state"], job["answer"]) == (0, "done", note)
    assert json.loads(called(freight, "jobs")[1])[0] == job
    assert json.loads(called(freight, "job", job["id"], "--follow")[1]) == job
    assert json.loads(called(freight, "deliveries")[1]) == [note] == [json.loads(called(freight, "delivery",
                                                                                        note["key"])[1])]
    code, said = called(freight, "reads", note["key"])
    assert {one["id"]: one["flags"] for one in map(json.loads, said.splitlines())} == freight.flags(note)
    assert json.loads(called(freight, "check")[1]) == {"mark": 0, "erasures": [], "reached": []}
    code, said = called(freight, "cancel", job["id"])
    assert code == 1 and "ended already" in said
    file.write_text(json.dumps(freight.request(fail="boom")))
    code, said = called(freight, "request", str(file), "--wait")
    assert code == 1 and "boom" in said
    code, said = called(freight, "jobs", FREIGHT_TOKEN="a wrong token")
    assert code == 1 and "needs a token" in said and "a wrong token" not in said


def test_a_caller_is_told_what_to_set_and_when_no_freight_answers(stopped):
    code, said = called(stopped, "jobs", FREIGHT="/home/ada/freight")
    assert code == 1 and "FREIGHT names a running freight service" in said and "/home/ada" not in said
    code, said = called(stopped, "jobs", FREIGHT="http://127.0.0.1:9")
    assert code == 1 and "does not answer" in said
    code, said = called(stopped, "jobs", FREIGHT=stopped.dock.url)
    stopped.dock.faults.clear()  # what asked was no freight
    assert code == 1 and "is no freight" in said


def test_the_sandbox_is_checked_on_the_machine_the_command_runs_on(stopped):
    code, said = called(stopped, "sandbox")
    assert code == 0 and "the sandbox runs code" in said
