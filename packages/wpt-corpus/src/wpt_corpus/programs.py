"""The program wpt-texts, which the freight runs for WPT (docs/api/preparation.md):
it reads the freight's messages on its standard input and answers on its
standard output.

wpt-texts writes a corpus as the texts the part's selection chose, as they
came: each plain text, piece and conversation becomes a row of a text file
of its kind (wpt_corpus.texts; plain and conversation apart): its content,
its `source` the depot named in the take message, its `document` the
item's name, its `pool` the share's tag and its `pass` 0. A task becomes
one line of tasks.jsonl, {"content", "depot", "id"} as JSON text, its keys
sorted. Its unit is bytes: an item weighs the bytes of its content. A text
file closes once it holds shard_bytes bytes of content (a setting,
SHARD_BYTES by default), and closes the other kind's with it; each is said
to the freight as it closes, and tasks.jsonl at the end. An item's `at`
is its row among the rows of its kind in order over the text files (a
task's: its line in tasks.jsonl), as `row`. Its result: {plain_bytes,
items_bytes (of conversations and tasks), files {kind: [{path,
text_sha256, rows, bytes, sources}]}, tasks ({path, count}, None without
one), fingerprints {plain, conversation, task: what a training step
reading that kind reads, before it becomes tokens}}.

It knows no vocabulary and no format of the model: training turns the
texts into tokens (wpt_corpus.tokens).

It runs as the preparation of one part of a delivery, from the code WPT
sends (docs/api/freight.md): the freight puts the files of each part under
the folder of its name, so the program knows nothing of the parts. Its
version (VERSION), which the delivery note records, is part of that code.
The tasks file's message carries its sha256 (`tasks_sha256`), which a
resume in a fresh folder reads back.
"""

import hashlib
import json
import sys
from pathlib import Path

from . import channel
from .texts import write_texts

VERSION = "4"  # raised whenever the files or weights the same messages give change
SHARD_BYTES = 1 << 28  # 256 MiB of content per text file
TASKS = "tasks.jsonl"
SETTINGS = {"shard_bytes"}
PLAIN, CONVERSATION, TASK = "plain", "conversation", "task"
KINDS = (CONVERSATION, PLAIN, TASK)  # the kinds a corpus prepares
TEXT_KINDS = (PLAIN, CONVERSATION)  # the kinds kept as text files, each apart


class Failed(Exception):
    """The program cannot do its part: the reason goes to the freight."""


def wpt_texts():
    """The program wpt-texts."""
    sys.exit(_Program().run(sys.stdin.buffer, sys.stdout.buffer))


def task_line(depot: str, item: str, content: bytes) -> bytes:
    """A task's line of tasks.jsonl."""
    return json.dumps({"depot": depot, "id": item, "content": json.loads(content)}, ensure_ascii=False,
                      sort_keys=True).encode("utf-8") + b"\n"


class _Program:
    name = "wpt-texts"

    def run(self, stdin, stdout) -> int:
        self.out = stdout
        try:
            first = channel.read(stdin, channel.CONTENT)
            if first is None:
                return 0
            start, _ = first
            if start["type"] != "start":
                raise Failed(f"the first message is {start['type']}, not start")
            self._start(start)
            self._send({"type": "ready", "name": self.name, "version": VERSION,
                        "unit": "bytes", "kinds": list(KINDS), "weighs": True})
            stdout.flush()
            while (found := channel.read(stdin, channel.CONTENT)) is not None:
                message, content = found
                kind = message["type"]
                if kind == "weigh":
                    self._send({"type": "weight", "ref": message["ref"], "weight": len(content)})
                elif kind == "take":
                    self._take(message, content)
                elif kind == "end":
                    self._end()
                    stdout.flush()
                    return 0
                else:
                    raise Failed(f"no message {kind} comes from the freight")
                stdout.flush()
            return 0  # the freight closed the channel before end: it wants nothing more
        except Exception as error:  # noqa: BLE001 every failure is told to the freight
            self._send({"type": "failed", "reason": f"{type(error).__name__}: {error}"})
            stdout.flush()
            return 1

    def _send(self, message: dict):
        channel.write(self.out, message)

    def _start(self, start: dict):
        settings = start.get("settings") or {}
        if set(settings) - SETTINGS:
            raise Failed(f"no setting {', '.join(sorted(set(settings) - SETTINGS))}: {self.name} takes "
                         f"{', '.join(sorted(SETTINGS))}")
        self.shard_bytes = settings.get("shard_bytes", SHARD_BYTES)
        if not isinstance(self.shard_bytes, int) or isinstance(self.shard_bytes, bool) or self.shard_bytes < 1:
            raise Failed(f"shard_bytes is a whole number above 0: {self.shard_bytes!r}")
        self.folder = Path(start["out"])
        self.folder.mkdir(parents=True, exist_ok=True)
        self.written = written = _Written(self.folder)
        for one in (start.get("resume") or {}).get("files") or []:
            if one.get("kind") in written.files:
                written.files[one["kind"]].append({key: one[key] for key in (
                    "path", "text_sha256", "rows", "bytes", "sources")})
                written.writers[one["kind"]].resumed(one)
            if one.get("kind") == TASK:
                written.tasks_said, written.tasks_sha256 = True, one.get("tasks_sha256")
            if "so_far" in one:
                written.tasks, written.kept = one["so_far"]["tasks"], one["so_far"]["tasks_bytes"]
                written.total = {"plain": one["so_far"]["plain"], "items": one["so_far"]["items"]}
        self._enter(written)

    def _enter(self, written: "_Written"):
        """Open the tasks file, cut to what the files uploaded hold."""
        if written.tasks_said:
            return
        tasks = self.folder / TASKS
        with open(tasks, "ab") as held:
            if held.tell() < written.kept:
                raise Failed(f"{TASKS} holds {held.tell()} bytes, fewer than the {written.kept} the files to resume "
                             "after say: the folder of the former run is gone")
            held.truncate(written.kept)
        written.tasks_file = open(tasks, "ab")

    def _take(self, message: dict, content: bytes):
        kind = message["kind"]
        if kind not in KINDS:
            raise Failed(f"{self.name} prepares no item of kind {kind}")
        written = self.written
        written.total["plain" if kind == PLAIN else "items"] += len(content)
        if kind == TASK:
            at = written.tasks
            written.tasks_file.write(task_line(message["depot"], message["id"], content))
            written.tasks += 1
        else:
            at = written.writers[kind].add(content, message["depot"], message["name"], message.get("pool") or "")
        self._send({"type": "taken", "ref": message["ref"], "weight": len(content), "at": {"row": at}})
        if any(writer.full(self.shard_bytes) for writer in written.writers.values()):
            self._close(written)

    def _close(self, written: "_Written"):
        """Close the text file of each kind begun, and say each to the freight."""
        written.tasks_file.flush()
        so_far = {"tasks": written.tasks, "tasks_bytes": written.tasks_file.tell(), **written.total}
        for kind in TEXT_KINDS:
            done = written.writers[kind].close()
            if done is not None:
                written.files[kind].append(done)
                self._send({"type": "file", "path": done["path"], "items": done["rows"], "kind": kind,
                            "bytes": done["bytes"], "text_sha256": done["text_sha256"], "rows": done["rows"],
                            "sources": done["sources"], "hash": done["text_sha256"], "so_far": so_far})

    def _end(self):
        written = self.written
        if not written.tasks_said:
            self._close(written)
            so_far = {"tasks": written.tasks, "tasks_bytes": written.tasks_file.tell(), **written.total}
            written.tasks_file.close()
            written.tasks_said = True
            written.tasks_sha256 = hashlib.sha256((self.folder / TASKS).read_bytes()).hexdigest()
            if written.tasks:
                # the tasks file carries its hash, which the result reads on a resume in a fresh folder
                self._send({"type": "file", "path": TASKS, "items": written.tasks, "kind": TASK,
                            "so_far": so_far, "tasks_sha256": written.tasks_sha256})
        self._send({"type": "done", "result": written.result()})


class _Written:
    """What wpt-texts writes: its text files by kind and its tasks file."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.writers = {kind: _Files(folder, kind) for kind in TEXT_KINDS}
        self.files = {kind: [] for kind in TEXT_KINDS}
        self.total = {"plain": 0, "items": 0}
        self.tasks = self.kept = 0
        self.tasks_file, self.tasks_said = None, False
        self.tasks_sha256 = None  # the sha256 of its tasks file once said

    def result(self) -> dict:
        """{plain_bytes, items_bytes, files, tasks, fingerprints}, once the files are said."""
        tasks = self.folder / TASKS
        tasks_sha256 = self.tasks_sha256 or hashlib.sha256(tasks.read_bytes() if tasks.exists() else b"").hexdigest()
        return {"plain_bytes": self.total["plain"], "items_bytes": self.total["items"], "files": self.files,
                "tasks": {"path": TASKS, "count": self.tasks} if self.tasks else None,
                "fingerprints": {**{kind: _fingerprint([one["text_sha256"] for one in kept])
                                    for kind, kept in self.files.items()},
                                 TASK: _fingerprint(tasks_sha256)}}


class _Files:
    """Rows of one kind written as local text files, one at a time; the row
    numbers go on over the files."""

    def __init__(self, folder: Path, kind: str):
        self.folder, self.kind, self.row, self.number = folder, kind, 0, 0
        self.batch, self.batch_bytes = [], 0

    def resumed(self, file: dict):
        """Go on after a text file a former run wrote."""
        self.row += file["rows"]
        self.number += 1

    def add(self, content: bytes, depot: str, text: str, pool: str) -> int:
        """Add one item's row: its number among the rows of the kind."""
        self.batch.append((content, depot, str(text), pool, 0))
        self.batch_bytes += len(content)
        self.row += 1
        return self.row - 1

    def full(self, size: int) -> bool:
        return self.batch_bytes >= size

    def close(self) -> dict | None:
        """The text file of the rows added since the last one, written:
        {path (under the folder), text_sha256, rows, bytes, sources}; None without a row."""
        if not self.batch:
            return None
        path = f"{self.kind}-{self.number:05d}.parquet"
        digest = write_texts(self.folder / path, self.batch)
        done = {"path": path, "text_sha256": digest, "rows": len(self.batch), "bytes": self.batch_bytes,
                "sources": sorted({row[1] for row in self.batch})}
        self.batch, self.batch_bytes = [], 0
        self.number += 1
        return done


def _fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
