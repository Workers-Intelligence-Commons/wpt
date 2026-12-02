"""What a corpus job writes of each part, through the freight
(docs/api/freight.md, "Writing a file of the delivery"), and the credits
of every text it wrote.

Each part's files go under the folder of its name:

    <part>/plain-NNNNN.parquet, <part>/conversation-NNNNN.parquet   the text files (wpt_corpus.texts)
    <part>/tasks.jsonl                                               one line per task, {"content", "depot", "id"}
    <part>/items-NNNNN.parquet                                       the items table of the part, in order

then, once every part is written, licenses.parquet and notices.parquet:
the licenses and notices the items name.

Each item becomes a row of a text file of its kind (plain and conversation
apart): its content, its `source` the snapshot's owner, its `document`
the item's name, its `pool` its share's tag and its `pass` 0. A task
becomes one line of tasks.jsonl, its keys sorted. A text file closes once
it holds shard_bytes bytes of content, and closes the other kind's with
it.

The items table holds a row per item, in order: its credits as
depot.api.credits gives them at its revision, its tags as of the
snapshot, `piece` (null for a whole text), `quotes` (a conversation's
quoted texts), `bytes` (what the listing gives it), `part`, `row` (its row
among the rows of its kind over the part's text files, a task's its line
in tasks.jsonl) and `weight` (the bytes of its content). It is how a
model's notice names what it learned from (wpt.train.notice).

    PartWriter(freight, part, shard_bytes).take(items)   write the items, in order
    writer.finish()                                       the part's last files: what the part holds
    Credits.write(freight)                                licenses.parquet and notices.parquet
"""

import hashlib
import io
import json

import pyarrow as pa
import pyarrow.parquet as pq

from .parts.shares import excerpts
from .texts import write_texts

SHARD_BYTES = 1 << 28  # 256 MiB of content per text file
ITEM_ROWS = 1 << 20  # rows of an items file at most
TASKS = "tasks.jsonl"
PLAIN, CONVERSATION, TASK = "plain", "conversation", "task"
KINDS = (CONVERSATION, PLAIN, TASK)  # the kinds a corpus prepares
TEXT_KINDS = (PLAIN, CONVERSATION)  # the kinds kept as text files, each apart
NAMES = pa.list_(pa.string())
SCORES = pa.list_(pa.struct([("name", pa.string()), ("value", pa.float64()), ("content_version", pa.int64())]))
ITEMS = pa.schema([pa.field("depot", pa.string(), False), pa.field("id", pa.string(), False),
                   pa.field("revision", pa.int64(), False), pa.field("kind", pa.string(), False),
                   pa.field("title", pa.string()), pa.field("authors", NAMES), pa.field("address", pa.string()),
                   pa.field("licenses", NAMES, False), pa.field("tags", NAMES, False),
                   pa.field("notice", pa.string()), pa.field("scores", SCORES), pa.field("piece", pa.int64()),
                   pa.field("quotes", NAMES), pa.field("bytes", pa.int64(), False),
                   pa.field("part", pa.string(), False), pa.field("row", pa.int64()),
                   pa.field("weight", pa.int64())])
TABLES = {"licenses": pa.schema([pa.field("id", pa.string(), False), pa.field("name", pa.string(), False),
                                 pa.field("text", pa.string(), False)]),
          "notices": pa.schema([pa.field("id", pa.string(), False), pa.field("text", pa.string(), False)])}


def task_line(depot: str, item: str, content: bytes) -> bytes:
    """A task's line of tasks.jsonl."""
    return json.dumps({"depot": depot, "id": item, "content": json.loads(content)}, ensure_ascii=False,
                      sort_keys=True).encode("utf-8") + b"\n"


def parquet(table: pa.Table) -> bytes:
    """A table as the bytes of a Parquet file."""
    out = io.BytesIO()
    pq.write_table(table, out, compression="zstd")
    return out.getvalue()


class Credits:
    """The licenses and notices the items of a job name."""

    def __init__(self):
        self.licenses, self.notices = set(), set()

    def add(self, credit: dict):
        self.licenses.update(credit["licenses"] or ())
        if credit["notice"] is not None:
            self.notices.add(credit["notice"])

    def write(self, freight) -> dict:
        """Write licenses.parquet and notices.parquet, each its rows in the order of their ids: {table: path}."""
        found = {}
        for table, named in (("licenses", self.licenses), ("notices", self.notices)):
            rows = freight.depot(table, named=sorted(named)) if named else []
            path = f"{table}.parquet"
            freight.write(path, parquet(pa.Table.from_pylist(rows, schema=TABLES[table])))
            found[table] = path
        return found


class PartWriter:
    """The files of one part of a corpus, written as its items come."""

    def __init__(self, freight, part: str, credits: Credits, shard_bytes: int = SHARD_BYTES):
        self.freight, self.part, self.credits, self.shard_bytes = freight, part, credits, shard_bytes
        self.depot = freight.snapshot["owner"]
        self.files = {kind: _Files(freight, part, kind) for kind in TEXT_KINDS}
        self.tasks = io.BytesIO()
        self.task_count = 0
        self.rows, self.items_files = [], []
        self.total = {"plain": 0, "items": 0}
        self.counted = {"whole": 0, "pieces": 0, "pieced": set(), "kinds": {}, "bytes": 0, "weight": 0}

    def take(self, items: list[dict]):
        """Write the items, in order: their contents, their rows, their credits."""
        contents = self.freight.contents([[one["id"], one["revision"], one["piece"]] for one in items])
        credits = self.freight.credits([[one["id"], one["revision"]] for one in items])
        for item, content, credit in zip(items, contents, credits, strict=True):
            kind = item["kind"]
            if kind not in KINDS:
                raise ValueError(f"a corpus prepares no item of kind {kind}")
            self.total["plain" if kind == PLAIN else "items"] += len(content)
            if kind == TASK:
                row = self.task_count
                self.tasks.write(task_line(self.depot, item["id"], content))
                self.task_count += 1
            else:
                row = self.files[kind].add(content, self.depot, item["name"], item.get("pool") or "")
            quotes = None
            if kind == CONVERSATION:
                quotes = list(dict.fromkeys(block["source"] for block in excerpts(json.loads(content))))
            self.rows.append({"depot": self.depot, "id": item["id"], "revision": item["revision"], **credit,
                              "tags": list(item["tags"] or ()), "piece": item["piece"], "quotes": quotes,
                              "bytes": item["bytes"], "part": self.part, "row": row, "weight": len(content)})
            self.credits.add(credit)
            self._count(item, len(content))
            if any(one.full(self.shard_bytes) for one in self.files.values()):
                self._close()
        if len(self.rows) >= ITEM_ROWS:
            self._items()

    def _count(self, item: dict, weight: int):
        counted = self.counted
        if item["piece"] is None:
            counted["whole"] += 1
        else:
            counted["pieces"] += 1
            counted["pieced"].add(item["id"])
        counted["kinds"][item["kind"]] = counted["kinds"].get(item["kind"], 0) + 1
        counted["bytes"] += item["bytes"]
        counted["weight"] += weight

    def _close(self):
        for one in self.files.values():
            one.close()

    def _items(self):
        if not self.rows:
            return
        path = f"{self.part}/items-{len(self.items_files):05d}.parquet"
        self.freight.write(path, parquet(pa.Table.from_pylist(self.rows, schema=ITEMS)))
        self.items_files.append(path)
        self.rows = []

    def finish(self, selection: dict) -> dict:
        """Write the part's last files; what it holds: {name, selection (what its rule said of itself), items
        {texts, pieces, kinds}, bytes, weight, plain_bytes, items_bytes (of conversations and tasks), files {kind:
        [{path, text_sha256, rows, bytes, sources}]}, tasks ({path, count}, None without one), items_files,
        fingerprints {plain, conversation, task: what a training step reading that kind reads, before it becomes
        tokens}}."""
        self._close()
        self._items()
        tasks = self.tasks.getvalue()
        if self.task_count:
            self.freight.write(f"{self.part}/{TASKS}", tasks)
        counted = self.counted
        files = {kind: one.done for kind, one in self.files.items()}
        return {"name": self.part, "selection": selection,
                "items": {"texts": counted["whole"] + len(counted["pieced"]),
                          "pieces": counted["pieces"],
                          "kinds": dict(sorted(counted["kinds"].items()))},
                "bytes": counted["bytes"], "weight": counted["weight"],
                "plain_bytes": self.total["plain"], "items_bytes": self.total["items"], "files": files,
                "tasks": {"path": f"{self.part}/{TASKS}", "count": self.task_count} if self.task_count else None,
                "items_files": self.items_files,
                "fingerprints": {**{kind: _fingerprint([one["text_sha256"] for one in kept])
                                    for kind, kept in files.items()},
                                 TASK: _fingerprint(hashlib.sha256(tasks).hexdigest())}}


class _Files:
    """The text files of one kind of a part, written one at a time; the row numbers go on over the files."""

    def __init__(self, freight, part: str, kind: str):
        self.freight, self.part, self.kind = freight, part, kind
        self.row, self.number = 0, 0
        self.batch, self.batch_bytes = [], 0
        self.done = []  # {path, text_sha256, rows, bytes, sources} of each file written

    def add(self, content: bytes, depot: str, text: str, pool: str) -> int:
        """Add one item's row: its number among the rows of the kind."""
        self.batch.append((content, depot, str(text), pool, 0))
        self.batch_bytes += len(content)
        self.row += 1
        return self.row - 1

    def full(self, size: int) -> bool:
        return self.batch_bytes >= size

    def close(self):
        """Write the text file of the rows added since the last one, when there are any."""
        if not self.batch:
            return
        path = f"{self.part}/{self.kind}-{self.number:05d}.parquet"
        out = io.BytesIO()
        digest = write_texts(out, self.batch)
        self.freight.write(path, out.getvalue())
        self.done.append({"path": path, "text_sha256": digest, "rows": len(self.batch), "bytes": self.batch_bytes,
                          "sources": sorted({row[1] for row in self.batch})})
        self.batch, self.batch_bytes = [], 0
        self.number += 1


def _fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
