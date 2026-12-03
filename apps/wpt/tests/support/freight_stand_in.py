"""A stand-in of the freight for the tests, built to its contract
(docs/api/freight.md), so WPT's side of it runs for real while the freight
itself is out of reach of the tests: the exchange with a job, and the calls
of freight.api WPT makes.

    Snapshot(texts, owner)                 a snapshot of those texts held in memory, in that order
    DepotSnapshot.of(address, name)        a snapshot of a depot, read through depot.api
    run(job, snapshot, settings, inputs)   a job of wpt_corpus.jobs run in a thread against either: {result,
                                           files, calls, log}, or Failed
    StandIn()                              freight.api's request, wait, jobs, key, delivery and deliveries_on,
                                           each job's code run in a process of its own on a depot's snapshot
    install(monkeypatch)                   freight.api's calls answered by a new StandIn
    deliver(dock, key, files, result)      a delivery made elsewhere put on the dock, as a vocabulary the dock
                                           holds already

Only what the contract fixes is checked here; what it leaves to the
freight's own choice is read as wpt_corpus.exchange reads it. The stand-in
keeps no queue: a request runs at once, and its job's state is done or
failed when request answers. It writes no real read log, and finds no
erasure: a delivery an erasure reached is one a test marks so itself.
"""

import hashlib
import io
import itertools
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path

from dock import api as dock_api
from wpt_corpus import exchange

FORMAT = "stand-in-1"  # the version of what the stand-in makes of what the code does


class Failed(Exception):
    """The job said failed: its reason."""


def _talk(stdin, stdout, start: dict, answer, inputs) -> dict:
    """The freight's side of one exchange: send start on stdin, answer what the job asks on stdout ({result, files
    {path: bytes}, calls, log}). answer(call, args): (the answer, its bytes or None); inputs(name, path): bytes.
    Failed with the reason the job gave. The answers go to the job from a thread of their own, so a job that asks
    several questions before it reads the answers is never stuck writing one while an answer waits on it."""
    files, store, opened, calls, log = {}, {}, {}, [], []
    outgoing = queue.Queue()

    def write_all():
        try:
            while (one := outgoing.get()) is not None:
                stdin.write(one)
                stdin.flush()
        except (OSError, ValueError):  # the job ended: its side says why
            pass

    def send(message: dict, data: bytes | None = None):
        if data is not None:
            message = {**message, "bytes": len(data)}
        outgoing.put(json.dumps(message).encode() + b"\n" + (data or b""))

    writer = threading.Thread(target=write_all, daemon=True)
    writer.start()
    try:
        send(start)
        while line := stdout.readline():
            message = json.loads(line)
            data = stdout.read(message["bytes"]) if "bytes" in message else None
            calls.append(message)
            kind = message["type"]
            if kind == "depot":
                found, content = answer(message["call"], message["args"])
                send({"type": "depot", "answer": found}, content)
            elif kind == "input":
                send({"type": "input"}, inputs(message["name"], message["path"]))
            elif kind == "write":
                assert message["path"] not in files and message["path"] not in opened, message["path"]
                files[message["path"]] = data
                send({"type": "written", "sha256": hashlib.sha256(data).hexdigest()})
            elif kind == "open":
                assert message["path"] not in files and message["path"] not in opened, message["path"]
                opened[message["path"]] = io.BytesIO()
                send({"type": "opened"})
            elif kind == "append":
                opened[message["path"]].write(data)
                send({"type": "appended"})
            elif kind == "close":
                files[message["path"]] = opened.pop(message["path"]).getvalue()
                send({"type": "written", "sha256": hashlib.sha256(files[message["path"]]).hexdigest()})
            elif kind == "put":
                store[message["name"]] = ("bytes", data) if data is not None else ("value", message["value"])
                send({"type": "put"})
            elif kind == "get":
                held = store.get(message["name"])
                if held is not None and held[0] == "bytes":
                    send({"type": "get"}, held[1])
                else:
                    send({"type": "get", "value": None if held is None else held[1]})
            elif kind == "log":
                log.append(message["text"])
            elif kind == "done":
                assert not opened, f"files still open at done: {sorted(opened)}"
                return {"result": message["result"], "files": files, "calls": calls, "log": log}
            elif kind == "failed":
                raise Failed(message["reason"])
            else:
                raise AssertionError(f"no message {kind} in the exchange")
        raise Failed("the program exited before done or failed")
    finally:
        outgoing.put(None)
        writer.join(10)


def _start(settings: dict, snapshot: dict, inputs: dict) -> dict:
    return {"type": "start", "settings": settings, "snapshot": snapshot, "threads": 1,
            "inputs": {name: {"key": one["key"], "files": [{"path": path, "bytes": len(data)}
                                                           for path, data in one["files"].items()]}
                       for name, one in inputs.items()}}


class Snapshot:
    """A snapshot held in memory: texts, each {id, kind, content (str), tags, licenses, title, notice, pieces (the
    lengths in characters of a long plain text's pieces, None for a whole text)}, in the listing's order."""

    def __init__(self, texts: list[dict], owner: str = "d", licenses=None, notices=None):
        self.owner, self.texts = owner, {one["id"]: {"revision": 1, "tags": [], "licenses": ["MIT"], "title": None,
                                                     "notice": None, "pieces": None, **one} for one in texts}
        self.licenses = licenses or {"MIT": {"id": "MIT", "name": "MIT License", "text": "The MIT text."}}
        self.notices = notices or {}
        self.entries = []
        for number, text in enumerate(self.texts.values()):
            for piece, _ in enumerate(text["pieces"] or [None]):
                at = None if text["pieces"] is None else piece
                self.entries.append({"key": str(number), "owner": owner, "number": number, "id": text["id"],
                                     "piece": at, "name": text["id"] if at is None else f"{text['id']}#{at}",
                                     "revision": text["revision"], "kind": text["kind"], "tags": text["tags"],
                                     "bytes": len(self.content(text["id"], at))})

    def start(self) -> dict:
        """The snapshot as the freight's start gives it."""
        return {"name": "s", "owner": self.owner, "at_change": 1, "digest": "x", "summary": self.summary()}

    def content(self, text: str, piece: int | None = None) -> bytes:
        found = self.texts[text]
        if piece is None:
            return found["content"].encode()
        start = sum(found["pieces"][:piece])
        return found["content"][start:start + found["pieces"][piece]].encode()

    def summary(self) -> dict:
        kinds, tagsets = {}, {}
        for text in self.texts.values():
            into = [kinds.setdefault(text["kind"], [0, 0, 0])]
            if text["kind"] == "plain":
                into.append(tagsets.setdefault("\0".join(sorted(set(text["tags"]))), [0, 0, 0]))
            for one in into:
                one[0] += 1
                one[1] += len(text["content"])
                one[2] += len(text["content"].encode())
        return {"kinds": kinds, "plain_tagsets": tagsets}

    def answer(self, call: str, args: dict) -> tuple:
        """(the answer, the bytes that follow it or None) of a read call."""
        if call == "listing":
            after = 0 if args["after"] is None else args["after"]
            page = self.entries[after:after + args["limit"]]
            return {"entries": page, "after": after + len(page) if after + len(page) < len(self.entries) else None}, None
        if call == "listing_size":
            long = [text for text in self.texts.values() if text["pieces"] is not None]
            return {"entries": len(self.entries), "long_texts": len(long),
                    "pieces": sum(len(text["pieces"]) for text in long), "piece_characters": None}, None
        if call == "content":
            assert args["revision"] == self.texts[args["text"]]["revision"]
            if args.get("span") is not None:
                start, end = args["span"]
                return None, self.texts[args["text"]]["content"][start:end].encode()
            return None, self.content(args["text"], args.get("piece"))
        if call == "contents":
            found = []
            for text, revision, piece in args["asked"]:
                assert revision == self.texts[text]["revision"]
                found.append(self.content(text, piece))
            return [len(one) for one in found], b"".join(found)
        if call == "credits":
            return [{"kind": self.texts[text]["kind"], "title": self.texts[text]["title"], "authors": [],
                     "address": None, "licenses": self.texts[text]["licenses"], "tags": self.texts[text]["tags"],
                     "notice": self.texts[text]["notice"], "scores": []} for text, _ in args["texts"]], None
        if call == "texts":
            return {text: {"revision": self.texts[text]["revision"], "kind": self.texts[text]["kind"],
                           "tags": self.texts[text]["tags"], "bytes": len(self.content(text))}
                    for text in args["texts"] if text in self.texts}, None
        if call == "matched":
            return [self._matched(args["text"], one, args["pieced"]) for one in args["selectors"]], None
        if call in ("licenses", "notices"):
            held = getattr(self, call)
            return [held[one] for one in args["named"] if one in held], None
        raise AssertionError(f"no read call {call}")

    def _matched(self, text: str, selector: dict, pieced: bool):
        content = self.texts[text]["content"]
        places = [found.start() for found in re.finditer(re.escape(selector["exact"]), content)]
        if len(places) != 1:
            return None
        if not pieced:
            return []
        start, end, at, found = places[0], places[0] + len(selector["exact"]), 0, []
        for number, length in enumerate(self.texts[text]["pieces"]):
            if at < end and start < at + length:
                found.append(number)
            at += length
        return found


def run(job, snapshot, settings: dict, inputs: dict | None = None) -> dict:
    """Run job (a function of wpt_corpus.jobs that takes the exchange) in a thread against the snapshot (a Snapshot
    or a DepotSnapshot): {result,
    files {path: bytes}, calls (every message the job sent, in order), log}. inputs: {name: {path: bytes}}. Failed
    with the reason the job gave."""
    to_job, from_freight = os.pipe()
    from_job, to_freight = os.pipe()
    job_in, job_out = os.fdopen(to_job, "rb"), os.fdopen(to_freight, "wb")
    stdin, stdout = os.fdopen(from_freight, "wb"), os.fdopen(from_job, "rb")

    def program():
        try:
            exchange.run(job, job_in, job_out)
        finally:
            job_out.close()
            job_in.close()

    thread = threading.Thread(target=program, daemon=True)
    thread.start()
    inputs = {name: {"key": f"k-{name}", "files": files} for name, files in (inputs or {}).items()}
    try:
        return _talk(stdin, stdout, _start(settings, snapshot.start(), inputs), snapshot.answer,
                     lambda name, path: inputs[name]["files"][path])
    finally:
        stdin.close()
        thread.join(10)
        stdout.close()


class DepotSnapshot:
    """A snapshot of a depot, its read calls answered through depot.api."""

    def __init__(self, address: str, row: dict):
        from depot import api as depot_api
        self.api, self.address, self.id, self.row = depot_api, address, row["id"], row

    @classmethod
    def of(cls, address: str, name: str, owner: str | None = None) -> "DepotSnapshot":
        from depot import api as depot_api
        return cls(address, depot_api.snapshot(address, name=name, owner=owner))

    def start(self) -> dict:
        """The snapshot as the freight's start gives it."""
        row = self.row
        return {"name": row["name"], "owner": row["owner"], "at_change": row["at_change"], "digest": row["digest"],
                "summary": row["summary"]}

    def answer(self, call: str, args: dict) -> tuple:
        api, depot, snapshot = self.api, self.address, self.id
        if call == "listing":
            entries = list(itertools.islice(api.listing(depot, snapshot, args.get("after")), args["limit"]))
            last = entries[-1] if len(entries) == args["limit"] else None
            place = None if last is None else [last["key"], last["owner"], last["number"],
                                               -1 if last["piece"] is None else last["piece"]]
            return {"entries": entries, "after": place}, None
        if call == "contents":
            found = list(api.contents(depot, args["asked"]))
            return [len(one) for one in found], b"".join(found)
        if call == "content":
            return None, b"".join(api.content(depot, args["text"], args["revision"], args.get("piece"),
                                              args.get("span")))
        if call in ("texts", "holds"):
            return getattr(api, call)(depot, snapshot, args["texts"]), None
        if call == "listing_size":
            return api.listing_size(depot, snapshot), None
        if call == "sampled":
            return list(api.sampled(depot, snapshot, args["points"])), None
        if call == "matched":
            return api.matched(depot, args["text"], args["revision"], args["selectors"], args.get("pieced", False)), None
        if call == "quoted":
            return api.quoted(depot, args["text"], args["revision"]), None
        if call == "credits":
            return api.credits(depot, args["texts"]), None
        if call in ("licenses", "notices"):
            return getattr(api, call)(depot, args["named"]), None
        raise AssertionError(f"no read call {call}")


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def code_sha256(code: dict) -> str:
    return hashlib.sha256(_canonical({"entry": code["entry"], "files": code["files"]})).hexdigest()


def key(request: dict) -> str:
    """The delivery key of a request, as the contract says what it covers."""
    snapshot = request["snapshot"]
    return hashlib.sha256(_canonical({"code": code_sha256(request["code"]), "settings": request.get("settings") or {},
                                      "change": snapshot["change"], "digest": snapshot["digest"],
                                      "inputs": request.get("inputs") or {}, "format": FORMAT})).hexdigest()


def _folder(key: str) -> str:
    return f"deliveries/{key}"


def delivery(key: str, dock: str | None = None) -> dict | None:
    return dock_api.get_json(dock or os.environ["DOCK"], f"{_folder(key)}/delivery.json")


def deliveries_on(dock: str | None = None) -> list[dict]:
    dock = dock or os.environ["DOCK"]
    found = [note for name in dock_api.folders(dock, "deliveries/")
             if (note := dock_api.get_json(dock, f"deliveries/{name}/delivery.json")) is not None]
    return sorted(found, key=lambda note: note["made_at"], reverse=True)


def _note(dock: str, key: str, files: dict, result: dict, request: dict, snapshot: dict) -> dict:
    """Put the files and the note of a delivery on the dock: the note."""
    placed = [{"path": path, **dock_api.put(dock, f"{_folder(key)}/files/{path}", data)}
              for path, data in sorted(files.items())]
    reads = dock_api.put(dock, f"{_folder(key)}/reads", b"the stand-in's read log holds nothing")
    shown = {**{name: value for name, value in request.items() if name != "origin"},
             "code": {"sha256": code_sha256(request["code"]), "entry": request["code"]["entry"]}}
    note = {"key": key, "depot": request.get("depot"), "request": shown, "origin": request.get("origin"),
            "snapshot": snapshot, "inputs": request.get("inputs") or {}, "result": result, "files": placed,
            "reads": {**reads, "revisions": 0}, "erasures": [], "made_at": datetime.now(UTC).isoformat(),
            "format": FORMAT}
    note["id"] = hashlib.sha256(_canonical([key, [[one["path"], one["sha256"]] for one in placed],
                                            reads["sha256"]])).hexdigest()
    return dock_api.put_json(dock, f"{_folder(key)}/delivery.json", note)


def deliver(dock: str, key: str, files: dict, result: dict) -> dict:
    """Put a delivery made elsewhere on the dock under key, with those files ({path: bytes}) and result, as one the
    freight made from no code: its note."""
    request = {"depot": None, "snapshot": {}, "code": {"files": {}, "entry": "elsewhere:made"}, "settings": {},
               "inputs": {}}
    return _note(dock, key, files, result, request, {})


class StandIn:
    """freight.api's calls WPT makes, each request run at once: its job's code in a process of its own (the code's
    files first on its path, as the freight runs it), on the snapshot of the depot DEPOT names, its delivery left
    on the dock DOCK names, as the contract lays it out."""

    def __init__(self):
        self.states = {}

    def request(self, request: dict, home=None, depot=None, dock=None) -> dict:
        from freight import api
        depot, dock = depot or os.environ["DEPOT"], dock or os.environ["DOCK"]
        made = key(request)
        held = delivery(made, dock)
        if held is not None and held["erasures"]:
            raise api.Refused(f"an erasure reached the delivery {made}")
        done = ({"state": "done", "answer": held, "problem": None} if held is not None
                else self._made(request, made, depot, dock))
        state = {"id": f"job-{len(self.states) + 1}", "key": made, "request": request, **done, "restarts": 0}
        self.states[state["id"]] = state
        return state

    def _made(self, request: dict, made: str, depot: str, dock: str) -> dict:
        from depot import api as depot_api
        from freight import api
        asked = request["snapshot"]
        row = depot_api.snapshot(depot, name=asked["name"], owner=asked.get("owner"))
        if (row["at_change"], row["digest"]) != (asked["change"], asked["digest"]):
            raise api.Refused(f"the snapshot {asked['name']} is at change {row['at_change']}, digest {row['digest']}")
        inputs = {}
        for name, one in (request.get("inputs") or {}).items():
            note = delivery(one, dock)
            if note is None or note["erasures"] or "reads" not in note:
                raise api.Refused(f"the input {name} names the delivery {one}, which cannot be an input")
            inputs[name] = {"key": one, "files": {file["path"]: dock_api.fetch(dock, file["key"], file["sha256"])
                                                  for file in note["files"]}}
        snapshot = DepotSnapshot(depot, row)
        module, _, function = request["code"]["entry"].partition(":")
        with tempfile.TemporaryDirectory(prefix="freight-stand-in-") as folder:
            for path, text in request["code"]["files"].items():
                (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(folder) / path).write_text(text, encoding="utf-8")
            program = subprocess.Popen(
                [sys.executable, "-c", f"import sys; sys.path.insert(0, {folder!r}); import {module}; "
                                       f"{module}.{function}()"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=folder, env={"PATH": os.environ.get("PATH", "")})
            try:
                done = _talk(program.stdin, program.stdout,
                             _start(request.get("settings") or {}, snapshot.start(), inputs), snapshot.answer,
                             lambda name, path: inputs[name]["files"][path])
            except Failed as error:
                return {"state": "failed", "answer": None, "problem": str(error)}
            finally:
                program.stdin.close()
                program.wait(60)
                program.stdout.close()
        shown = {"id": row["id"], "name": row["name"], "owner": row["owner"], "change": row["at_change"],
                 "digest": row["digest"]}
        return {"state": "done", "answer": _note(dock, made, done["files"], done["result"], request, shown),
                "problem": None}

    def wait(self, job: str, home=None, seconds=None) -> dict:
        return self.states[job]

    def jobs(self, limit=None) -> list[dict]:
        return list(self.states.values())


def install(monkeypatch) -> StandIn:
    """Answer freight.api's request, wait, jobs, key, delivery and deliveries_on with a new StandIn: it."""
    from freight import api
    stand = StandIn()
    for name, value in (("request", stand.request), ("wait", stand.wait), ("jobs", stand.jobs), ("key", key),
                        ("delivery", delivery), ("deliveries_on", deliveries_on)):
        monkeypatch.setattr(api, name, value)
    return stand
