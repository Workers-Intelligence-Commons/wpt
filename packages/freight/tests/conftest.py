"""Shared setup for the freight's tests: a small depot with a snapshot, a
dock, a freight home, and WALK, the code of the tests' requests. The tests
run in the sandbox the machine offers: bwrap where it confines a program,
else none."""

# Known fault: three of these tests failed on Windows while they passed on Linux, and which ones was not recorded.
# A fix starts by running them there
from types import SimpleNamespace

import pytest

from depot import About, Declaration, Depot, NewText
from freight import sandbox as sandboxes

ME = Declaration("Ada Writer", "ada@example.org", True)
LICENSE = ("MIT", "MIT License", "Copyright (c) 2026 Ada Writer\n\nPermission is hereby granted, free of charge, to "
           "any person.\n")

# The program walk, as its settings say: first sends each message of `raw` as it is and reads its answer; then
# lists the snapshot `page` entries at a time; reads the content of the first `read` texts (every one by default)
# and writes them, one a line, into texts.txt in pieces (open, append, close); asks the credits of the first
# `credit`; keeps a JSON value and bytes in the store and reads them back; reads every file of each input unless
# `read_inputs` is false; writes summary.json; then says failed with the reason `fail`, or done.
WALK = r'''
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
    for one in settings.get("raw", []):
        ask(one)
    entries, after = [], None
    while True:
        answer, _ = depot("listing", after=after, limit=settings.get("page", 5))
        entries += answer["answer"]["entries"]
        after = answer["answer"]["after"]
        if after is None:
            break
    texts = [one for one in entries if one["piece"] is None][:settings.get("read", len(entries))]
    answer, data = depot("contents", asked=[[one["id"], one["revision"], None] for one in texts])
    ask({"type": "open", "path": "texts.txt"})
    at = 0
    for size in answer["answer"]:
        ask({"type": "append", "path": "texts.txt"}, data[at:at + size] + b"\n")
        at += size
    ask({"type": "close", "path": "texts.txt"})
    credited = texts[:settings.get("credit", 1)]
    credits, _ = depot("credits", texts=[[one["id"], one["revision"]] for one in credited])
    ask({"type": "put", "name": "count", "value": len(texts)})
    ask({"type": "put", "name": "blob"}, b"\x00\x01")
    count, _ = ask({"type": "get", "name": "count"})
    _, blob = ask({"type": "get", "name": "blob"})
    missing, _ = ask({"type": "get", "name": "missing"})
    inputs = {}
    for name, one in sorted(start["inputs"].items()):
        if settings.get("read_inputs", True):
            for file in one["files"]:
                _, data = ask({"type": "input", "name": name, "path": file["path"]})
                _, part = ask({"type": "input", "name": name, "path": file["path"], "span": [1, 3]})
                inputs[f"{name}/{file['path']}"] = [len(data), part.decode()]
    ask({"type": "write", "path": "summary.json"}, json.dumps({"texts": len(texts)}).encode())
    if settings.get("fail"):
        send({"type": "failed", "reason": settings["fail"]})
        return
    send({"type": "log", "level": "INFO", "text": "walked"})
    send({"type": "done", "result": {
        "texts": len(texts), "count": count["value"], "blob": blob.hex(), "missing": missing["value"],
        "licenses": [one["licenses"] for one in credits["answer"]], "inputs": inputs, "threads": start["threads"],
        "summary": sorted(start["snapshot"]["summary"])}})
'''


def code(**files) -> dict:
    """Code of the files given (module name: text), entered at walk:main."""
    return {"files": {f"{name}.py": text for name, text in files.items()}, "entry": "walk:main"}


@pytest.fixture(scope="session")
def bwrap_confines() -> bool:
    """Whether bwrap runs and confines a program on this machine."""
    try:
        sandboxes.check(sandboxes.chosen(sandboxes.BWRAP))
        return True
    except sandboxes.SandboxUnavailable:
        return False


@pytest.fixture
def freight(tmp_path, monkeypatch, bwrap_confines):
    """A depot at depot (its Depot; me, the declaration its decisions take), with one snapshot of 6 plain texts;
    a dock, by its URL (dock); a freight home (home); where, the settings of an api call; and request(**settings):
    the request of WALK with those settings on that snapshot, with inputs when given."""
    monkeypatch.chdir(tmp_path)  # no .env of the checkout is read
    monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.BWRAP if bwrap_confines else sandboxes.NONE)
    depot = Depot.new(str(tmp_path / "depot"), About("fox", "Ada Writer", "ada@example.org"))
    depot.add_license(*LICENSE)
    added = depot.add([NewText(text=f"story {n}: the fox ran. " * (2 + n), licenses=("MIT",), tags=("en",))
                       for n in range(6)], ME)
    depot.decide("admitted", f"id IN ({', '.join(repr(one) for one in added)})", ME)
    name = depot.create_snapshot()["name"]
    dock = (tmp_path / "dock").as_uri()
    home = str(tmp_path / "home")

    def request(inputs: dict | None = None, walk: str = WALK, **settings) -> dict:
        snapshot = depot.snapshot(name)
        return {"depot": depot.name(),
                "snapshot": {"name": name, "change": snapshot["at_change"], "digest": snapshot["digest"]},
                "code": code(walk=walk), "settings": settings, "inputs": inputs or {}}

    return SimpleNamespace(me=ME, depot=depot, texts=added, dock=dock, home=home, request=request,
                           where={"home": home, "depot": depot.address, "dock": dock}, tmp_path=tmp_path,
                           bwrap=bwrap_confines)
