"""The freight's side of the exchange with a job (docs/api/freight.md, "The
exchange with the code"), for a test that runs a job inside its own process
and looks at each message; a test of what a request gives runs the real
freight (services.py).

    Snapshot(texts, owner)                 a snapshot of those texts held in memory, in that order
    DepotSnapshot.of(address, name)        a snapshot of the depot served at address
    run(job, snapshot, settings, inputs)   a job of wpt_corpus.jobs run in a thread against either: {result,
                                           files, calls, log}, or Failed
    elsewhere(sha256)                      the key of the delivery of a vocabulary made elsewhere
    deliver(dock, key, files, result)      a delivery made elsewhere put on the dock, as a vocabulary the dock
                                           holds already

Only what the contract fixes is checked here; what it leaves to the
freight's own choice is read as wpt_corpus.exchange reads it."""

import hashlib
import io
import json
import os
import queue
import re
import threading
from compression import zstd
from datetime import UTC, datetime

import depots
from wpt_corpus import exchange
from wpt_services import dock as dock_api

# the read log of a delivery that read no text (docs/api/freight.md, "The read log")
NOTHING_READ = zstd.compress(b'{"flags":["listed","held","content","places","quotes","credits"],"format":1,'
                             b'"sections":[]}\n')
FORMAT = "elsewhere-1"  # what a delivery made elsewhere says of its making, unlike any the freight writes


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
    """A snapshot of the depot served at address, its read calls answered by that depot over HTTP (depots.py)."""

    def __init__(self, address: str, row: dict):
        self.address, self.id, self.row = address, row["id"], row

    @classmethod
    def of(cls, address: str, name: str) -> "DepotSnapshot":
        return cls(address, depots.Depot(address).snapshot(name))

    def start(self) -> dict:
        """The snapshot as the freight's start gives it."""
        return {name: self.row[name] for name in ("name", "owner", "at_change", "digest", "summary")}

    def answer(self, call: str, args: dict) -> tuple:
        depot, snapshot = self.address, self.id
        if call == "listing":
            return depots.listing_page(depot, snapshot, args.get("after"), args["limit"]), None
        if call == "contents":
            found = list(depots.contents(depot, args["asked"]))
            return [len(one) for one in found], b"".join(found)
        if call == "content":
            return None, b"".join(depots.content(depot, args["text"], args["revision"], args.get("piece"),
                                                 args.get("span")))
        if call in ("texts", "holds"):
            return getattr(depots, call)(depot, snapshot, args["texts"]), None
        if call == "listing_size":
            return depots.listing_size(depot, snapshot), None
        if call == "sampled":
            return depots.sampled(depot, snapshot, args["points"]), None
        if call == "matched":
            return depots.matched(depot, args["text"], args["revision"], args["selectors"],
                                  args.get("pieced", False)), None
        if call == "quoted":
            return depots.quoted(depot, args["text"], args["revision"]), None
        if call == "credits":
            return depots.credits(depot, args["texts"]), None
        if call in ("licenses", "notices"):
            return getattr(depots, call)(depot, args["named"]), None
        raise AssertionError(f"no read call {call}")


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def elsewhere(sha256: str) -> str:
    """The key the tests give the delivery of a vocabulary made elsewhere: a sha256, as every delivery's key is."""
    return hashlib.sha256(f"vocabulary {sha256}".encode()).hexdigest()


def deliver(dock: str, key: str, files: dict, result: dict) -> dict:
    """Put a delivery made elsewhere on the dock under key, with those files ({path: bytes}) and result, as one the
    freight made from no code: its note."""
    folder = f"deliveries/{key}"
    placed = [{"path": path, **dock_api.put(dock, f"{folder}/files/{path}", data)} for path, data in
              sorted(files.items())]
    reads = dock_api.put(dock, f"{folder}/reads", NOTHING_READ)
    note = {"key": key, "depot": None, "origin": None, "snapshot": {}, "inputs": {}, "result": result,
            "request": {"depot": None, "snapshot": {}, "settings": {}, "inputs": {},
                        "code": {"sha256": _hash({"entry": "elsewhere:made", "files": {}}), "entry": "elsewhere:made"}},
            "files": placed, "reads": {**reads, "revisions": 0}, "erasures": [],
            "made_at": datetime.now(UTC).isoformat(), "format": FORMAT}
    note["id"] = _hash([key, [[one["path"], one["sha256"]] for one in placed], reads["sha256"]])
    return dock_api.put_json(dock, f"{folder}/delivery.json", note)
