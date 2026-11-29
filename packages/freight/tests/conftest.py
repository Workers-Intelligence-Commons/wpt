"""Shared setup for the freight's tests: a small depot with a snapshot, a
dock, and the code of the tests' own parts, sent in each request: the
selection TAKE and the preparation FAKE. The tests run in the sandbox the
machine offers: bwrap where it confines a program, else none."""

from types import SimpleNamespace

import pytest

from depot import About, Declaration, Depot, NewText
from freight import sandbox as sandboxes

ME = Declaration("Ada Writer", "ada@example.org", True)
LICENSE = ("MIT", "MIT License", "Copyright (c) 2026 Ada Writer\n\nPermission is hereby granted, free of charge, to "
           "any person.\n")

# The selection take: chooses the rows of the snapshot in its order, those of its setting kinds (every kind by
# default), leaving out a text an earlier part took unless its setting keep_earlier says otherwise; with a setting
# budget, weighs each row (its setting by_bytes: by the bytes the row gives, else through the preparation) and takes
# those that fit what is left; with a setting choose, chooses exactly those {id, piece} instead, rows or not. Each
# chosen item's pool is its first tag. Its result: {texts, earlier: what the freight said earlier parts took}.
TAKE = r'''
import json, sys

stdin, stdout = sys.stdin.buffer, sys.stdout.buffer


def send(message):
    stdout.write(json.dumps(message).encode() + b"\n")
    stdout.flush()


def read():
    return json.loads(stdin.readline())


def main():
    start = read()
    settings = start["settings"]
    if "choose" in settings:
        send({"type": "choose", "items": [{**one, "pool": ""} for one in settings["choose"]]})
        send({"type": "done", "result": {"texts": len(settings["choose"])}})
        return
    rows, after = [], None
    while True:
        send({"type": "rows", "after": after, "limit": 5, "kinds": settings.get("kinds")})
        page = read()
        rows += [row for row in page["rows"] if settings.get("keep_earlier") or row["earlier"] is None]
        if not page["more"]:
            break
        after = page["next"]
    budget = settings.get("budget")
    if budget is not None:
        if settings.get("by_bytes"):
            weights = [row["bytes"] for row in rows]
        else:
            send({"type": "weigh", "items": [{"id": row["id"], "piece": row["piece"]} for row in rows]})
            weights = read()["weights"]
        kept = []
        for row, weight in zip(rows, weights):
            if weight <= budget:
                kept.append(row)
                budget -= weight
        rows = kept
    send({"type": "choose", "items": [{"id": row["id"], "piece": row["piece"], "pool": (row["tags"] or [""])[0]}
                                      for row in rows]})
    earlier = None
    if start["earlier"]:
        send({"type": "earlier"})
        earlier = read()
        del earlier["type"]
    send({"type": "done", "result": {"texts": len(rows), "earlier": earlier}})
'''

# The preparation fake: weighs an item by its bytes, in the unit its setting unit names ("bytes-of-text" by default;
# null: no unit, weighing nothing); writes each item taken as one line of a file part-NNNNN.txt (its name, its pool
# and its content), closing a file once it holds per_file lines (a setting, 3 by default); answers each take with
# `at` {at_name (a setting, "line" by default): the item's line}; answers on_erasure as its settings say. Its file
# messages carry `lines` (the lines written so far, which a resume reads back) and fields named as the freight names
# its own (`bytes`, `key`, `sha256`), which the freight keeps apart from the dock's.
FAKE = r'''
import json, sys
from pathlib import Path

stdin, stdout = sys.stdin.buffer, sys.stdout.buffer


def read():
    line = stdin.readline()
    if not line:
        return None
    message = json.loads(line)
    return message, stdin.read(message["bytes"]) if message["type"] in ("weigh", "take") else None


def send(message):
    stdout.write(json.dumps(message).encode() + b"\n")


def main():
    start, _ = read()
    settings = start.get("settings") or {}
    per_file = settings.get("per_file", 3)
    at_name = settings.get("at_name", "line")
    unit = settings.get("unit", "bytes-of-text")
    folder = Path(start["out"])
    folder.mkdir(parents=True, exist_ok=True)
    said = (start.get("resume") or {}).get("files") or []
    state = {"number": len(said), "lines": said[-1]["lines"] if said else 0, "batch": []}
    send({"type": "ready", "name": "fake", "version": "1", "unit": unit, "kinds": ["plain", "conversation", "task"],
          "weighs": unit is not None, "on_erasure": settings.get("on_erasure", "stale")})
    stdout.flush()

    def close():
        if state["batch"]:
            path = f"part-{state['number']:05d}.txt"
            (folder / path).write_bytes(b"".join(state["batch"]))
            send({"type": "file", "path": path, "items": len(state["batch"]), "lines": state["lines"],
                  "bytes": 1 << 20, "key": "mine", "sha256": "mine"})
            state["number"], state["batch"] = state["number"] + 1, []

    while (found := read()) is not None:
        message, content = found
        if message["type"] == "weigh":
            send({"type": "weight", "ref": message["ref"], "weight": len(content)})
        elif message["type"] == "take":
            state["batch"].append(f"{message['name']} {message['pool']} ".encode() + content.replace(b"\n", b" ")
                                  + b"\n")
            send({"type": "taken", "ref": message["ref"], "weight": None if unit is None else len(content),
                  "at": {at_name: state["lines"]}})
            state["lines"] += 1
            if len(state["batch"]) >= per_file:
                close()
        elif message["type"] == "end":
            close()
            send({"type": "done", "result": {"lines": state["lines"]}})
            stdout.flush()
            break
        stdout.flush()
'''


def code(text: str, name: str) -> dict:
    """Code of one file, name.py, whose entry is its main."""
    return {"files": {f"{name}.py": text}, "entry": f"{name}:main"}


def part(name: str, selection: dict | None = None, preparation: dict | None = None, inputs: dict | None = None
         ) -> dict:
    """A part of a request: TAKE with the settings selection, FAKE with the settings preparation."""
    return {"name": name, "selection": {"code": code(TAKE, "take"), "settings": selection or {}},
            "preparation": {"code": code(FAKE, "fake"), "settings": preparation or {}, "inputs": inputs or {}}}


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
    """A depot at depot (its Depot; me, the declaration its decisions take), with one snapshot of 12 plain
    texts tagged en and 6 tagged de, of several lengths; a dock, by its URL (dock); a freight home; and
    request(parts, **settings): the request of that snapshot of the parts given, by default one part, all, that
    takes 1,500 bytes of text by the preparation's weights, prepared by FAKE with those settings."""
    monkeypatch.chdir(tmp_path)  # no .env of the checkout is read
    monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.BWRAP if bwrap_confines else sandboxes.NONE)
    depot = Depot.new(str(tmp_path / "depot"), About("fox", "Ada Writer", "ada@example.org"))
    depot.add_license(*LICENSE)
    texts = [NewText(text=f"story {n}: the fox ran. " * (2 + n % 5), licenses=("MIT",), tags=("en",))
             for n in range(12)]
    texts += [NewText(text=f"Geschichte {n}: der Fuchs lief. " * (2 + n % 3), licenses=("MIT",), tags=("de",))
              for n in range(6)]
    added = depot.add(texts, ME)
    depot.decide("admitted", f"id IN ({', '.join(repr(one) for one in added)})", ME)
    name = depot.create_snapshot()["name"]
    dock = (tmp_path / "dock").as_uri()

    def request(parts: list[dict] | None = None, **settings) -> dict:
        snapshot = depot.snapshot(name)
        return {"depot": depot.name(),
                "snapshot": {"name": name, "change": snapshot["at_change"], "digest": snapshot["digest"]},
                "parts": parts or [part("all", {"budget": 1500}, settings)]}

    return SimpleNamespace(me=ME, depot=depot, texts=added, dock=dock, home=str(tmp_path / "home"),
                           request=request, part=part, tmp_path=tmp_path, bwrap=bwrap_confines)
