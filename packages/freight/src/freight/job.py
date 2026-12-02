"""One job: a request run from the depot's snapshot to a delivery on the
dock, part after part, each through the code the request sends
(docs/api/freight.md).

A job reads the depot only through its api module, by the depot's
address (packages/depot/docs/api.md): the snapshot's row, its listing, each text's
content and credits, where a quote matches, the licenses and notices, and
the erasures carried out. It reads the inputs a part's preparation names
(earlier deliveries) from the dock. It holds no rule on what a part takes:
for each part, in the request's order, it

- starts the part's preparation from its code, in the sandbox
  (freight.exchange.Preparation, freight.sandbox);
- runs the part's selection from its code, in the sandbox, answering its
  questions (freight.selecting.Selector): the rows it asks for, what
  earlier parts took, contents, weights (asked of the preparation) and
  quotes; the items it chooses, in order, go into the chosen file of the
  part (work/chosen-<n>.jsonl), kept with its sha256, so a job cut short
  takes the same items when it goes on, and runs the selection again, the
  same, when the file is lost;
- sends the preparation each chosen item, in that order, with its content
  (`take`), reads its answers (weight, `at`) and uploads the files it says
  under files/<part>/ of the delivery's folder, with the part of the items
  table that lists the items they hold, and keeps the state that resumes
  it (checkpoint);
- once the preparation's `done`, counts the part into the note, and its
  texts into the table took of the work folder (walk.sqlite), which tells a
  later part's selection which earlier part took a text.

A job started again with a checkpoint and the same work folder goes on from
the part it was in, the item after the last one its files hold, the
preparation told which files it wrote (`resume`), and gives the same
delivery as a job that never stopped. A state of another key, or from
before an erasure that reached the snapshot, starts over.

The delivery note (freight.deliveries) is written last: {key, id (covers
the key and every file's content: a file by the hash its program gives,
else its sha256; each part of the items table by a hash of its rows; the
licenses and notices), depot (the address the request names), request (as
freight.requests.shown keeps it, each code by its digest), code (each code
the request sent, a file of the delivery), snapshot {id, name, owner,
change, digest}, parts (for each, in order: its name, its selection {code,
settings, result: what its code answered}, its preparation {code,
settings, inputs, version, unit, on_erasure}, result (what the preparation
answered), items {texts, pieces, kinds}, weight (null for a preparation
with no unit) and bytes), files (each {part, path, key, sha256, bytes} and
said, its file message), tables {items: [parts], licenses, notices}, items
{texts, pieces, kinds} over every part, erasures (those the depot had
carried out that reached a text of the snapshot), on_erasure, made_at,
code_commit, format}. Each row of the items table is an item taken, with
its revision, its credits, its tags as of the snapshot, its scores,
`piece` (null for a whole text), `quotes` (a conversation's quoted texts),
`bytes` (what the listing gives it), `part`, the fields of its `at` (which
take none of those names) and its `weight` (null for a preparation with no
unit). A part's rows wait in memory SPILL_ROWS at a time, the others in
local files, until the part is written.

An erasure carried out while the job ran is checked before the note is
written and again after: when it reached an item taken, the note is
written stale, or with the erasure in it when every part's preparation
answered `on_erasure` "note" (freight.deliveries.reached).

    Job(request, source, dock, work, ...).run()   the delivery note
"""

import hashlib
import json
import os
import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from depot import api
from dock import api as dock_api
from wic_utils.lines import say

from . import code as codes
from . import deliveries
from . import sandbox as sandboxes
from .exchange import Preparation, ProgramFailed
from .requests import FORMAT, Refused, canonical, delivery_key, excerpts, fingerprint, origin, shown
from .selecting import Selector

PLAIN, CONVERSATION = "plain", "conversation"
BATCH_BYTES = 8 << 20  # bytes of texts read and sent to the program at a time
BATCH_TEXTS = 4096  # texts one batch holds at most
SPILL_ROWS = 16384  # items rows held in memory at most: more go to a local file until the next part is written
SHARE = 0.75  # the share of the cores a preparation may use
NAMES = pa.list_(pa.string())
SCORES = pa.list_(pa.struct([("name", pa.string()), ("value", pa.float64()), ("content_version", pa.int64())]))
ITEM_FIELDS = [pa.field("depot", pa.string(), False), pa.field("id", pa.string(), False),
               pa.field("revision", pa.int64(), False), pa.field("kind", pa.string(), False),
               pa.field("title", pa.string()), pa.field("authors", NAMES), pa.field("address", pa.string()),
               pa.field("licenses", NAMES, False), pa.field("tags", NAMES, False), pa.field("notice", pa.string()),
               pa.field("scores", SCORES), pa.field("piece", pa.int64()), pa.field("quotes", NAMES),
               pa.field("bytes", pa.int64(), False), pa.field("part", pa.string(), False)]
RESERVED = frozenset({field.name for field in ITEM_FIELDS} | {"weight"})  # names `at` cannot take
TABLES = {"licenses": pa.schema([pa.field("id", pa.string(), False), pa.field("name", pa.string(), False),
                                 pa.field("text", pa.string(), False)]),
          "notices": pa.schema([pa.field("id", pa.string(), False), pa.field("text", pa.string(), False)])}
REBUILT = "made again over its stale note"  # why the files of a note a job replaces are deleted
LAYOUT = 3  # the layout of a job's state and work folder: a state of another layout starts over


def items_schema(at: list[str]) -> pa.Schema:
    """The schema of a part of the items table whose rows' `at` hold those fields."""
    return pa.schema([*ITEM_FIELDS, *(pa.field(name, pa.int64()) for name in at), pa.field("weight", pa.int64())])


def threads() -> int:
    """How many threads a preparation may use: SHARE of the cores."""
    return max(1, int((os.cpu_count() or 1) * SHARE))


def input_notes(dock, inputs: dict[str, dict]) -> dict[str, dict]:
    """{name: the note of the delivery the input names}. Refused for a delivery the dock does not hold fresh, or a
    part it does not have."""
    found = {}
    for name, one in sorted(inputs.items()):
        note = deliveries.of_key(dock, one["delivery"])
        if note is None or "deleted" in note:
            raise Refused(f"the input {name} names the delivery {one['delivery']}, which the dock does not hold")
        if "stale" in note:
            raise Refused(f"the input {name} names the delivery {one['delivery']}, which is stale: an erasure "
                          "reached it")
        if one["part"] is not None and one["part"] not in [part["name"] for part in note.get("parts") or []]:
            raise Refused(f"the input {name} names the part {one['part']} of the delivery {one['delivery']}, "
                          "which has no such part")
        found[name] = note
    return found


class Job:
    """One request run, as the module says. source: the address of the
    depot the job reads; dock: the dock it delivers on; work: its local
    folder; checkpoint: the state a former run of the same request handed
    save; progress: called with {stage, ...} as it goes, and may raise to
    stop the job; cap: the dock's cap in bytes (None: none); code_commit:
    the commit of the freight's code, recorded only; box: the sandbox the
    code runs in (freight.sandbox; None: the one the settings name, freight.sandbox.configured)."""

    def __init__(self, request: dict, source: str, dock, work: Path, *, checkpoint: dict | None = None,
                 save=lambda state: None, progress=lambda state: None, cap: int | None = None,
                 code_commit: str | None = None, log=say, box=None):
        self.given, self.source, self.dock, self.work = request, source, dock, Path(work)
        self.state, self.save, self.progress, self.log = checkpoint or {}, save, progress, log
        self.cap, self.code_commit, self.box = cap, code_commit, box
        self.request = canonical(request)
        self.parts = self.request["parts"]
        self.names = [part["name"] for part in self.parts]

    def snapshot_row(self) -> dict:
        """The snapshot the request names, once its change and digest are the request's."""
        named = self.request["snapshot"]
        row = api.snapshot(self.source, name=named["name"], owner=named.get("owner"))
        if named["change"] != row["at_change"] or named["digest"] != row["digest"]:
            raise Refused(f"snapshot {row['name']} of depot {row['owner']} reads change {row['at_change']} with digest "
                          f"{row['digest']}; the request says {named['change']}, {named['digest']}")
        return row

    def plan(self) -> str:
        """Read the snapshot and the inputs' notes: the delivery key."""
        self.snapshot = self.snapshot_row()
        self.inputs = {part["name"]: input_notes(self.dock, part["preparation"]["inputs"]) for part in self.parts}
        self.key = delivery_key(self.request)
        self.folder = deliveries.folder_of(self.key)
        return self.key

    def run(self) -> dict:
        """The delivery note of the request: the one on the dock when it is fresh, else the one this job makes."""
        self.plan()
        known = deliveries.of_key(self.dock, self.key)
        if known is not None and deliveries.fresh(known):
            self.log(f"delivery {known['key']} of snapshot {self.snapshot['name']} is on the dock already")
            return known
        self.replaced = known
        if self.box is None:
            self.box = sandboxes.configured()
        self.holder = self.snapshot["owner"]  # the depot's name every row carries
        self.room = deliveries.Room(self.dock, self.cap, self.folder, self.log,
                                    inputs=[one["delivery"] for part in self.parts
                                            for one in part["preparation"]["inputs"].values()])
        self.erasures = _erasures(self.source, self.snapshot["id"])
        self.work.mkdir(parents=True, exist_ok=True)
        took = sqlite3.connect(self.work / "walk.sqlite", isolation_level=None)
        try:
            # every text each part took, once a text: which earlier part a later part's selection is told took it
            took.execute("CREATE TABLE IF NOT EXISTS took (id TEXT NOT NULL, part TEXT NOT NULL, PRIMARY KEY (id, part)) "
                         "WITHOUT ROWID")
            took.execute("CREATE TABLE IF NOT EXISTS named (kind TEXT NOT NULL, id TEXT NOT NULL, "
                         "PRIMARY KEY (kind, id)) WITHOUT ROWID")
            self.took = took
            return self._stream()
        finally:
            took.close()

    # The parts

    def _fresh_state(self) -> dict:
        return {"key": self.key, "layout": LAYOUT, "erasures": self.erasures, "files": [], "items_parts": [],
                "code": [], "ref": 0, "part": 0, "parts": [], **self._part_state()}

    @staticmethod
    def _part_state() -> dict:
        """The fields of a job's state that each part starts afresh."""
        return {"said": [], "done": 0, "last_ref": None, "chosen": None, "result": None, "taken": 0, "whole": 0,
                "pieces": 0, "kinds": {}, "weight": 0, "bytes": 0}

    def _stream(self) -> dict:
        state = self.state
        if state.get("layout") != LAYOUT:  # a state of another layout starts nothing
            state = {}
        if state.get("key") == self.key and (gone := deliveries.missing(self.dock, self.folder, _uploaded(state))):
            self.log(f"{len(gone)} files this job uploaded are no longer on the dock: it starts over")
            state = {}
        if state.get("key") == self.key and state.get("erasures") != self.erasures:
            self.log("an erasure reached a text of the snapshot since this job stopped: it starts over")
            state = {}
        if state.get("key") != self.key:  # a state of another request starts nothing
            state = self._fresh_state()
            for table in ("took", "named"):
                self.took.execute(f"DELETE FROM {table}")
            for old in ("out", "inputs"):
                if (self.work / old).exists():
                    shutil.rmtree(self.work / old)
            for old in self.work.glob("chosen-*.jsonl"):
                old.unlink()
        self.state = state
        if not state["code"]:
            self._upload_code()
        self.rows = _Rows(self.work)
        self.named, self.took_ids = set(), []
        while state["part"] < len(self.parts):
            self._run_part(state["part"])
        return self._finish()

    def _upload_code(self):
        """Put each code the request sends on the dock, a file of the delivery: code/<its digest>.json."""
        seen = {}
        for part in self.parts:
            for which in ("selection", "preparation"):
                made = part[which]["code"]
                seen.setdefault(codes.digest(made), made)
        for digest, made in sorted(seen.items()):
            path = self.work / f"code-{digest}.json"
            path.write_text(json.dumps(made, sort_keys=True, ensure_ascii=False), encoding="utf-8", newline="\n")
            self.state["code"].append({"sha256_code": digest, **self._upload(path, f"{self.folder}/code/{digest}.json")})

    def _code_folder(self, made: dict) -> Path:
        """The local folder the code is written in, once."""
        folder = self.work / "code" / codes.digest(made)
        if not folder.exists():
            codes.write(made, folder.with_suffix(".writing"))
            folder.with_suffix(".writing").rename(folder)
        return folder

    def _inputs(self, index: int) -> dict[str, str]:
        """{name: the local folder of the files of the delivery (or of its part) the input names}, each fetched
        from the dock into inputs/<part>/<name>."""
        part = self.parts[index]
        found = {}
        for name, one in sorted(part["preparation"]["inputs"].items()):
            note = self.inputs[part["name"]][name]
            target = self.work / "inputs" / part["name"] / name
            if target.exists():
                shutil.rmtree(target)
            whole = target.parent / f"{name}.whole"
            if whole.exists():
                shutil.rmtree(whole)
            fetched = deliveries.fetch(dock=self.dock, note=note, folder=whole)
            if one["part"] is None:
                fetched.rename(target)
            else:
                (fetched / one["part"]).rename(target)
                shutil.rmtree(fetched)
            found[name] = str(target)
        return found

    def _run_part(self, index: int):
        """Run the part of that number from the state's place on: its selection (unless its chosen file is
        kept), the takes of its chosen items, the preparation's end; then count it into the state's parts."""
        state, part = self.state, self.parts[index]
        name = part["name"]
        self.index, self.part = index, part
        selection, preparation = part["selection"], part["preparation"]
        if state["result"] is None:
            out = self.work / "out" / name
            inputs = self._inputs(index)
            resume = {"files": state["said"], "after": state["last_ref"]} if state["said"] or state["done"] else None
            with Preparation(f"{name}'s preparation", self._code_folder(preparation["code"]),
                             preparation["code"]["entry"], preparation["settings"], inputs, out, threads(), self.box,
                             resume, self.log) as program:
                self.program = program
                ready = program.ready
                self.unit = ready.get("unit")
                if ready.get("weighs") and self.unit is None:
                    raise ProgramFailed(f"{name}'s preparation says it weighs, and names no unit")
                on_erasure = ready.get("on_erasure", deliveries.STALE)
                if on_erasure not in deliveries.ON_ERASURE:
                    raise ProgramFailed(f"{name}'s preparation answered on_erasure {on_erasure!r}, not one of "
                                        f"{', '.join(deliveries.ON_ERASURE)}")
                self.ready = {"version": str(ready.get("version")), "unit": self.unit, "on_erasure": on_erasure}
                chosen = self._chosen(index)
                self._take(chosen)
                state["result"] = program.end()
                self._checkpoint(final=True)
        self._leave(index)

    def _chosen(self, index: int) -> Path:
        """The chosen file of the part: the one the state names when the work folder still holds it, else made by
        the part's selection, and kept with its sha256 in the state."""
        state, part = self.state, self.parts[index]
        path = self.work / f"chosen-{index}.jsonl"
        known = state["chosen"]
        if known is not None and path.exists() and _sha256(path) == known["sha256"]:
            return path
        self.progress({"stage": "choosing", "part": part["name"]})
        selection = part["selection"]
        selector = Selector(part["name"], self.names, self.source, self.snapshot, self.took, self.program, self._refs,
                            self.work / f"selection-{index}", path, self.log)
        result = selector.run(self._code_folder(selection["code"]), selection["code"]["entry"],
                              selection["settings"], self.box)
        sha256 = _sha256(path)
        if known is not None and known["sha256"] != sha256:
            raise ProgramFailed(f"{part['name']}'s selection chose other items than it chose before this job "
                                "stopped: its code does not choose the same for the same snapshot")
        state["chosen"] = {"sha256": sha256, "count": selector.count, "bytes": _bytes_of(path), "result": result}
        self.log(f"{part['name']}: its selection chose {selector.count:,} items")
        return path

    def _take(self, chosen: Path):
        """Send the preparation each chosen item from the state's place on, in order, and take its answers."""
        state = self.state
        batch, size = [], 0
        with open(chosen, encoding="utf-8") as lines:
            for number, line in enumerate(lines):
                if number < state["done"]:
                    continue
                item = json.loads(line)
                batch.append(item)
                size += item["bytes"]
                if size >= BATCH_BYTES or len(batch) >= BATCH_TEXTS:
                    self._batch(batch)
                    batch, size = [], 0
        if batch:
            self._batch(batch)

    def _batch(self, batch: list[dict]):
        """Send one batch of chosen items, in order, and take each answer."""
        state, name = self.state, self.part["name"]
        contents = list(api.contents(self.source, [(one["id"], one["revision"], one["piece"]) for one in batch]))
        credits = api.credits(self.source, [(one["id"], one["revision"]) for one in batch])
        refs = []
        for item, content in zip(batch, contents):
            refs.append(ref := self._refs(1))
            self.program.take({"ref": ref, "id": item["id"], "name": item["name"], "depot": self.holder,
                               "piece": item["piece"], "kind": item["kind"], "pool": item["pool"]}, content)
        for item, content, credit, ref in zip(batch, contents, credits, refs):
            answer = self._taken(ref)
            if item["weight"] is not None and answer["weight"] != item["weight"]:
                raise ProgramFailed(f"{name}'s preparation weighed {item['name']} {item['weight']} and then took it "
                                    f"at {answer['weight']}: a weight depends on the item alone")
            quotes = None
            if item["kind"] == CONVERSATION:
                quotes = list(dict.fromkeys(block["source"] for block in excerpts(json.loads(content))))
            self._took(item, answer, credit, quotes)
            state["done"] += 1
        self.progress({"stage": "taking", "part": name, "items": state["done"],
                       "of": (state["chosen"] or {}).get("count"), "files": len(state["files"])})

    def _refs(self, count: int) -> int:
        """The first of count new refs."""
        first = self.state["ref"]
        self.state["ref"] += count
        return first

    def _taken(self, ref: int) -> dict:
        """The preparation's answer to the take of ref, once the files it said before it are kept (_checkpoint)."""
        answer = self.program.taken()
        if self.program.files:  # said before this answer: they hold the items answered before it
            self._checkpoint()
        name = f"{self.part['name']}'s preparation"
        if answer["ref"] != ref:
            raise ProgramFailed(f"{name} answered the take of {answer['ref']} where {ref} was due")
        weight, at = answer.get("weight"), answer.get("at") or {}
        if self.unit is None and weight is not None:
            raise ProgramFailed(f"{name} has no unit and answered the take of {ref} with a weight")
        if self.unit is not None and (not isinstance(weight, int) or isinstance(weight, bool) or weight < 0):
            raise ProgramFailed(f"{name} answered the take of {ref} with the weight {weight!r}, not a whole "
                                "number of at least 0")
        if not isinstance(at, dict) or any(not isinstance(value, int) or isinstance(value, bool)
                                           for value in at.values()):
            raise ProgramFailed(f"{name} answered the take of {ref} with at {at!r}: each field is a whole number")
        if clash := sorted(set(at) & RESERVED):
            raise ProgramFailed(f"{name} answered the take of {ref} with the at fields {', '.join(clash)}, "
                                "names the freight gives a row of the items table")
        return {**answer, "weight": weight, "at": at}

    def _took(self, item: dict, answer: dict, credit: dict, quotes: list[str] | None):
        """Count one item taken and add its row."""
        state = self.state
        weight = answer["weight"]
        if item["piece"] is None:
            state["whole"] += 1
        else:
            state["pieces"] += 1
            self.named.add(("long text", item["id"]))
        state["kinds"][item["kind"]] = state["kinds"].get(item["kind"], 0) + 1
        state["taken"] += 1
        state["weight"] += weight or 0
        state["bytes"] += item["bytes"]
        state["last_ref"] = answer["ref"]
        self.took_ids.append((item["id"], self.part["name"]))
        row = {"depot": self.holder, "id": item["id"], "revision": item["revision"], **credit, "tags": item["tags"],
               "piece": item["piece"], "bytes": item["bytes"], "part": self.part["name"], **answer["at"],
               "weight": weight}
        if quotes is not None:
            row["quotes"] = quotes
        self.rows.add(row, item["bytes"])
        self.named.update(("license", one) for one in credit["licenses"])
        if credit["notice"] is not None:
            self.named.add(("notice", credit["notice"]))

    def _flush(self):
        """Keep in the work folder the texts taken and the ids named so far."""
        con = self.took
        con.execute("BEGIN")
        con.executemany("INSERT OR IGNORE INTO took (id, part) VALUES (?, ?)", self.took_ids)
        con.executemany("INSERT OR IGNORE INTO named (kind, id) VALUES (?, ?)", sorted(self.named))
        con.execute("COMMIT")
        self.took_ids.clear()
        self.named.clear()

    def _leave(self, index: int):
        """Count the part into the state's parts, and start the next one."""
        state, part = self.state, self.parts[index]
        self._flush()
        long_taken = next(self.took.execute("SELECT count(*) FROM named WHERE kind = 'long text' AND id IN "
                                            "(SELECT id FROM took WHERE part = ?)", (part["name"],)))[0]
        chosen = state["chosen"] or {}
        state["parts"].append({
            "name": part["name"],
            "selection": {"code": {"sha256": codes.digest(part["selection"]["code"]),
                                   "entry": part["selection"]["code"]["entry"]},
                          "settings": part["selection"]["settings"], "result": chosen.get("result")},
            "preparation": {"code": {"sha256": codes.digest(part["preparation"]["code"]),
                                     "entry": part["preparation"]["code"]["entry"]},
                            "settings": part["preparation"]["settings"], "inputs": part["preparation"]["inputs"],
                            **self._ready_of(state)},
            "result": state["result"],
            "items": {"texts": state["whole"] + long_taken, "pieces": state["pieces"],
                      "kinds": dict(sorted(state["kinds"].items()))},
            "weight": None if self._ready_of(state).get("unit") is None else state["weight"],
            "bytes": state["bytes"]})
        state.update(self._part_state())
        state["part"] = index + 1
        state.pop("ready", None)
        self.save(json.loads(json.dumps(state)))

    def _ready_of(self, state: dict) -> dict:
        return state.get("ready") or {}

    def _upload(self, path: Path, key: str) -> dict:
        size = path.stat().st_size
        self.room.make(size)
        file = dock_api.put_from(self.dock, key, path)
        path.unlink()
        return {"key": file["key"], "sha256": file["sha256"], "bytes": size}

    def _checkpoint(self, final: bool = False):
        """Upload the files the preparation said and the part of the items
        table begun, and hand the state that resumes after them; before a
        job's first upload of items, the cap's check of its estimated size
        (Room.expect)."""
        state, name = self.state, self.part["name"]
        state["ready"] = self.ready
        said, self.program.files = self.program.files, []
        # a file's entry: the dock's reference and size, and the program's file message apart (said), so no field
        # the program names takes the place of the freight's
        ready = [(self.work / "out" / name / one["path"], f"{self.folder}/files/{name}/{one['path']}", state["files"],
                  {"part": name, "path": one["path"], "said": one}) for one in said]
        if self.rows.count:
            number = len(state["items_parts"])
            path = self.work / f"items-{number:05d}.parquet"
            ready.append((path, f"{self.folder}/items/part-{number:05d}.parquet", state["items_parts"],
                          self.rows.write(path)))
        if ready and not (state["files"] or state["items_parts"]):
            local = sum(path.stat().st_size for path, *_ in ready)
            chosen = (state["chosen"] or {}).get("bytes") or 0
            self.room.expect(local if final else int(local * max(chosen, 1) / max(state["bytes"], 1)))
        for path, key, kept, added in ready:
            kept.append({**self._upload(path, key), **added})
        state["said"] += said
        self._flush()
        self.save(json.loads(json.dumps(state)))

    # The note

    def _finish(self) -> dict:
        state = self.state
        self.progress({"stage": "finishing", "texts": sum(one["items"]["texts"] for one in state["parts"])})
        named = {kind: [one for (one,) in self.took.execute("SELECT id FROM named WHERE kind = ? ORDER BY id",
                                                            (kind,))] for kind in ("license", "notice")}
        license_rows = api.licenses(self.source, named["license"])
        notice_rows = api.notices(self.source, named["notice"])

        def put(table: str, rows: list[dict]) -> dict:
            path = self.work / f"{table}.parquet"
            pq.write_table(pa.Table.from_pylist(rows, schema=TABLES[table]), path, compression="zstd")
            return self._upload(path, f"{self.folder}/{table}.parquet")

        tables = {"items": state["items_parts"], "licenses": put("licenses", license_rows),
                  "notices": put("notices", notice_rows)}
        delivery_id = fingerprint({"key": self.key,
                                   "files": [[f"{one['part']}/{one['path']}", one["said"].get("hash") or one["sha256"]]
                                             for one in state["files"]],
                                   "items": [part["fingerprint"] for part in state["items_parts"]],
                                   "licenses": license_rows, "notices": notice_rows})
        kinds = {}
        for part in state["parts"]:
            for kind, count in part["items"]["kinds"].items():
                kinds[kind] = kinds.get(kind, 0) + count
        on_erasure = (deliveries.NOTED if all(part["preparation"].get("on_erasure") == deliveries.NOTED
                                              for part in state["parts"]) else deliveries.STALE)
        note = {
            "key": self.key, "id": delivery_id, "depot": self.request.get("depot"), "request": shown(self.request),
            "origin": origin(self.given), "code": state["code"],
            "snapshot": {"id": self.snapshot["id"], "name": self.snapshot["name"], "owner": self.holder,
                         "change": self.snapshot["at_change"], "digest": self.snapshot["digest"]},
            "parts": state["parts"], "files": state["files"], "tables": tables,
            "items": {"texts": sum(one["items"]["texts"] for one in state["parts"]),
                      "pieces": sum(one["items"]["pieces"] for one in state["parts"]), "kinds": dict(sorted(kinds.items()))},
            "erasures": self.erasures, "on_erasure": on_erasure,
            "made_at": datetime.now(UTC).isoformat(), "code_commit": self.code_commit, "format": FORMAT,
        }
        gone = deliveries.missing(self.dock, self.folder, deliveries.files(note))
        if gone:
            raise deliveries.FilesGone(f"{len(gone)} files of this job were deleted while it ran, {gone[0]} first: "
                                       "no note was written; run the request again")
        # an erasure carried out while the job ran may have reached an item it took after the job passed it:
        # checked before the note is written, and again after, for one carried out in between; it makes the
        # delivery stale, or is written into its note (on_erasure)
        now, hit = self._erased_since(self.erasures, note)
        note = deliveries.reached(note, hit)
        note = dock_api.put_json(self.dock, f"{self.folder}/{deliveries.NOTE}", note)
        _, hit = self._erased_since(now, note)
        if hit:
            note = dock_api.put_json(self.dock, f"{self.folder}/{deliveries.NOTE}", deliveries.reached(note, hit))
        self.log(f"delivery {note['key']} of snapshot {self.snapshot['name']}: "
                 + ", ".join(f"{one['name']} {one['items']['texts']:,} texts" for one in state["parts"])
                 + f", {len(state['files'])} files, id {delivery_id}")
        self._drop_replaced(note)
        if not deliveries.fresh(note):
            self.log(f"delivery {note['key']} is stale already: the erasures {', '.join(note['stale']['erasures'])}, "
                     "carried out while it was made, reached an item it holds; run the request again")
        return note

    def _drop_replaced(self, note: dict):
        """Delete the files of the note this job replaced (a stale or deleted one) that the new one does not name."""
        if self.replaced is None:
            return
        kept = {one["key"] for one in deliveries.files(note)}
        for one in deliveries.files(self.replaced):
            if one["key"] not in kept and dock_api.has(self.dock, one["key"]):
                dock_api.delete(self.dock, one["key"])
                self.log(f"{one['key']} deleted: {REBUILT}")

    def _erased_since(self, before: list[str], note: dict) -> tuple[list[str], list[str]]:
        """(the erasures the depot has carried out now that reached a text of the snapshot, the ids of those not in
        before that reached an item the delivery holds)."""
        now = _erasures(self.source, self.snapshot["id"])
        new = set(now) - set(before)
        hit = [one["id"] for one in api.erasures(self.source)["erasures"] if one["id"] in new
               and deliveries.holds(self.dock, note, set(one["texts"]))]
        return now, sorted(hit)


class _Rows:
    """The items rows of the part of the items table being made, in order:
    at most SPILL_ROWS of them in memory, the others in local files of the
    work folder (items-spill-NNNNN.parquet) until write. Those a former run
    left are deleted: a job goes on from the items its last part holds. The
    part's fingerprint is freight.requests.fingerprint of its rows, worked
    out as they come."""

    def __init__(self, work: Path):
        self.work = work
        for old in work.glob("items-spill-*.parquet"):
            old.unlink()
        self._reset()

    def _reset(self):
        self.held, self.spilled, self.at = [], [], set()
        self.count, self.text_bytes, self.hash = 0, 0, hashlib.sha256(b"[")

    def add(self, row: dict, text_bytes: int):
        """Add a row, of an item of text_bytes bytes."""
        self.hash.update((b"," if self.count else b"") + _canonical(row))
        self.count += 1
        self.text_bytes += text_bytes
        self.at.update(set(row) - RESERVED)
        self.held.append(row)
        if len(self.held) >= SPILL_ROWS:
            path = self.work / f"items-spill-{len(self.spilled):05d}.parquet"
            pq.write_table(pa.Table.from_pylist(self.held, schema=items_schema(sorted(self.at))), path,
                           compression="zstd")
            self.spilled.append(path)
            self.held = []

    def write(self, path: Path) -> dict:
        """Write every row added since the last write into the parquet file
        path, one schema for all (the `at` fields of every row, null where a
        row has none): {rows, text_bytes, fingerprint}."""
        schema = items_schema(sorted(self.at))
        with pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for spill in self.spilled:
                table = pq.read_table(spill)
                writer.write_table(pa.Table.from_arrays(
                    [table.column(field.name) if field.name in table.column_names
                     else pa.nulls(table.num_rows, field.type) for field in schema], schema=schema))
                spill.unlink()
            if self.held:
                writer.write_table(pa.Table.from_pylist(self.held, schema=schema))
        self.hash.update(b"]")
        written = {"rows": self.count, "text_bytes": self.text_bytes, "fingerprint": self.hash.hexdigest()}
        self._reset()
        return written


def _canonical(value) -> bytes:
    """value as the canonical JSON freight.requests.fingerprint hashes."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")


def _sha256(path: Path) -> str:
    found = hashlib.sha256()
    with open(path, "rb") as held:
        while chunk := held.read(1 << 20):
            found.update(chunk)
    return found.hexdigest()


def _bytes_of(path: Path) -> int:
    """The bytes the chosen items of a chosen file hold, as the listing gives them."""
    with open(path, encoding="utf-8") as lines:
        return sum(json.loads(line)["bytes"] for line in lines)


def _erasures(source: str, snapshot: str) -> list[str]:
    """The ids of the erasures the depot at the address source has carried
    out that reached a text the snapshot whose id is snapshot holds: an
    erasure of a text it does not hold changes nothing of its delivery."""
    found = api.erasures(source)["erasures"]
    held = set(api.holds(source, snapshot, sorted({text for one in found for text in one["texts"]})))
    return [one["id"] for one in found if any(text in held for text in one["texts"])]


def _uploaded(state: dict) -> list[dict]:
    """The references of the files a job's state says it uploaded."""
    return [*state["files"], *state["items_parts"], *state["code"]]
