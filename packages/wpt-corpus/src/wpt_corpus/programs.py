"""The programs the freight runs for WPT (docs/api/preparation.md): each
reads the freight's messages on its standard input and answers on its
standard output.

wpt-tokens (wpt_tokens) writes a corpus: each plain text, piece and
conversation it takes becomes its tokens (wpt_corpus.encoding) in a token
file of its kind (wpt_corpus.shards; plain and conversation apart), a row
for each item: its `source` the depot named in the take message, its
`document` the item's name, its `pool` the share's tag and its `pass` 0. A
task becomes one line of tasks.jsonl, {"depot", "id", "content"} as JSON
text (wpt_corpus.encoding.task_text). A token file closes once it holds
shard_tokens tokens (a setting, SHARD_TOKENS by default), and closes the
other kind's with it; each is said to the freight as it closes, and
tasks.jsonl at the end. An item's `at` is the position of its first token
over the token files of its kind in order (a task's: its line in
tasks.jsonl), as `tokens`. Its result: {total_tokens (of plain text),
items_tokens (of conversations and tasks), shards {kind: [{path,
token_sha256, rows, tokens, sources}]}, tasks ({path, count}, None
without one), fingerprints {plain, conversation, task: what a training
step reading that kind reads, the vocabulary and the files}, vocabulary
{sha256, size}}.

Each runs as the preparation of one part of a delivery, from the code WPT
sends (docs/api/freight.md): the freight puts the files of each part under
the folder of its name, so the program knows nothing of the parts. Its
version (VERSION), which the delivery note records, is part of that code.
The tasks file's message carries its sha256 (`tasks_sha256`), which a
resume in a fresh folder reads back.

wpt-count (wpt_count) gives the same weights and writes nothing: its result is
{total, plain, items}, the tokens of what it took.

Both read the vocabulary from the input `vocabulary`, a folder holding
vocabulary.json, the canonical vocabulary file (wpt_tokenizer), and weigh
an item in tokens as wpt_corpus.encoding.weight does. The items are
encoded on `threads` threads and answered in the order they came, so the
files never depend on the threads.
"""

import hashlib
import json
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wpt_tokenizer import Tokenizer

from . import channel
from .encoding import KINDS, PLAIN, TASK, TOKEN_KINDS, task_text, tokens, weight
from .shards import write_shard

VERSION = "3"  # raised whenever the files or weights the same messages give change
SHARD_TOKENS = 1 << 26  # about 64M tokens (256 MB of uint32) per token file
WAITING = 4  # items read ahead of the one being answered, for each thread
TASKS = "tasks.jsonl"
SETTINGS = {"shard_tokens"}


class Failed(Exception):
    """The program cannot do its part: the reason goes to the freight."""


def wpt_tokens():
    """The program wpt-tokens."""
    sys.exit(_Program("wpt-tokens", files=True).run(sys.stdin.buffer, sys.stdout.buffer))


def wpt_count():
    """The program wpt-count."""
    sys.exit(_Program("wpt-count", files=False).run(sys.stdin.buffer, sys.stdout.buffer))


class _Program:
    def __init__(self, name: str, files: bool):
        self.name, self.files = name, files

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
        except (Failed, channel.BadMessage, OSError, ValueError, KeyError) as error:
            self._send({"type": "failed", "reason": f"{type(error).__name__}: {error}"})
            return 1
        self._send({"type": "ready", "name": self.name, "version": VERSION,
                    "unit": "tokens", "kinds": list(KINDS), "weighs": True})
        stdout.flush()
        waiting = queue.Queue(maxsize=WAITING * self.threads)
        reader = threading.Thread(target=self._read, args=(stdin, waiting), daemon=True)
        with ThreadPoolExecutor(self.threads, thread_name_prefix=self.name) as self.pool:
            self.reading_failed = None
            reader.start()
            try:
                while True:
                    found = waiting.get()
                    if found is None:
                        if self.reading_failed is not None:
                            raise Failed(self.reading_failed)
                        return 0  # the freight closed the channel before end: it wants nothing more
                    message, done = found
                    kind = message["type"]
                    if kind == "weigh":
                        self._send({"type": "weight", "ref": message["ref"], "weight": done.result()[0]})
                    elif kind == "take":
                        self._take(message, done.result())
                    elif kind == "end":
                        self._end()
                        stdout.flush()
                        return 0
                    else:
                        raise Failed(f"no message {kind} comes from the freight")
                    if waiting.empty():
                        stdout.flush()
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
        self.shard_tokens = settings.get("shard_tokens", SHARD_TOKENS)
        if not isinstance(self.shard_tokens, int) or isinstance(self.shard_tokens, bool) or self.shard_tokens < 1:
            raise Failed(f"shard_tokens is a whole number above 0: {self.shard_tokens!r}")
        folder = (start.get("inputs") or {}).get("vocabulary")
        if folder is None:
            raise Failed(f"{self.name} needs the input vocabulary, a folder holding vocabulary.json")
        self.vocabulary = (Path(folder) / "vocabulary.json").read_bytes()
        self.tokenizer = Tokenizer.from_bytes(self.vocabulary)
        self.threads = max(1, int(start.get("threads") or 1))
        self.folder = Path(start["out"])
        self.folder.mkdir(parents=True, exist_ok=True)
        self.current = written = _Written(self.folder)
        resume = start.get("resume")
        files = (resume or {}).get("files") or []
        for one in files:
            if one.get("kind") in written.shards:
                written.shards[one["kind"]].append({key: one[key] for key in (
                    "path", "token_sha256", "rows", "tokens", "sources")})
                written.writers[one["kind"]].resumed(one)
            if one.get("kind") == TASK:
                written.tasks_said, written.tasks_sha256 = True, one.get("tasks_sha256")
            if "so_far" in one:
                written.tasks, written.kept = one["so_far"]["tasks"], one["so_far"]["tasks_bytes"]
                written.total = {"plain": one["so_far"]["plain"], "items": one["so_far"]["items"]}
        if self.files:
            self._enter(written)

    def _enter(self, written: "_Written"):
        """Open the tasks file, cut to what the files uploaded hold."""
        if written.tasks_said:
            return
        tasks = self.folder / written.tasks_path
        tasks.parent.mkdir(parents=True, exist_ok=True)
        with open(tasks, "ab") as held:
            if held.tell() < written.kept:
                raise Failed(f"{written.tasks_path} holds {held.tell()} bytes, fewer than the {written.kept} the "
                             "files to resume after say: the folder of the former run is gone")
            held.truncate(written.kept)
        written.tasks_file = open(tasks, "ab")

    def _read(self, stdin, waiting: queue.Queue):
        """Read the freight's messages and start the work of each on the pool, in order."""
        try:
            while (found := channel.read(stdin, channel.CONTENT)) is not None:
                message, content = found
                if message["type"] in ("weigh", "take"):
                    waiting.put((message, self.pool.submit(self._work, message, content)))
                else:
                    waiting.put((message, None))
                    if message["type"] == "end":
                        return
        except Exception as error:  # noqa: BLE001 the main thread tells the freight
            self.reading_failed = f"{type(error).__name__}: {error}"
        waiting.put(None)

    def _work(self, message: dict, content: bytes):
        """(the item's weight, its tokens or a task's content), worked out on a thread."""
        kind = message["kind"]
        if kind not in KINDS:
            raise Failed(f"{self.name} prepares no item of kind {kind}")
        if kind == TASK:
            return weight(self.tokenizer, kind, content), content
        found = tokens(self.tokenizer, kind, content)
        return len(found), found

    def _take(self, message: dict, done: tuple):
        size, data = done
        kind = message["kind"]
        written = self.current
        written.total["plain" if kind == PLAIN else "items"] += size
        at = {}
        if self.files and kind == TASK:
            at["tokens"] = written.tasks
            written.tasks_file.write(task_text({"depot": message["depot"], "id": message["id"],
                                                "content": json.loads(data)}).encode("utf-8") + b"\n")
            written.tasks += 1
        elif self.files:
            at["tokens"] = written.writers[kind].add(data, message["depot"], message["name"],
                                                     message.get("pool") or "")
        self._send({"type": "taken", "ref": message["ref"], "weight": size, **({"at": at} if self.files else {})})
        if self.files and any(writer.full(self.shard_tokens) for writer in written.writers.values()):
            self._close(written)

    def _close(self, written: "_Written"):
        """Close the token file of each kind begun, and say each to the freight."""
        written.tasks_file.flush()
        so_far = {"tasks": written.tasks, "tasks_bytes": written.tasks_file.tell(), **written.total}
        for kind in TOKEN_KINDS:
            done = written.writers[kind].close()
            if done is not None:
                written.shards[kind].append(done)
                self._send({"type": "file", "path": done["path"], "items": done["rows"], "kind": kind,
                            "tokens": done["tokens"], "token_sha256": done["token_sha256"], "rows": done["rows"],
                            "sources": done["sources"], "hash": done["token_sha256"], "so_far": so_far})

    def _finish(self, written: "_Written"):
        """Close every file and say them: the token files, then the tasks file when it holds a task."""
        if written.tasks_said:
            return
        self._close(written)
        so_far = {"tasks": written.tasks, "tasks_bytes": written.tasks_file.tell(), **written.total}
        written.tasks_file.close()
        written.tasks_said = True
        written.tasks_sha256 = hashlib.sha256((self.folder / written.tasks_path).read_bytes()).hexdigest()
        if written.tasks:
            # the tasks file carries its hash, which the result reads on a resume in a fresh folder
            self._send({"type": "file", "path": written.tasks_path, "items": written.tasks, "kind": TASK,
                        "so_far": so_far, "tasks_sha256": written.tasks_sha256})

    def _end(self):
        if not self.files:
            plain, items = self.current.total["plain"], self.current.total["items"]
            self._send({"type": "done", "result": {"total": plain + items, "plain": plain, "items": items}})
            return
        self._finish(self.current)
        sha256 = hashlib.sha256(self.vocabulary).hexdigest()
        self._send({"type": "done", "result": {**self.current.result(sha256),
                                               "vocabulary": {"sha256": sha256, "size": self.tokenizer.vocab_size}}})


class _Written:
    """What wpt-tokens writes: its token files by kind and its tasks file."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.tasks_path = TASKS
        self.writers = {kind: _Shards(folder, kind) for kind in TOKEN_KINDS}
        self.shards = {kind: [] for kind in TOKEN_KINDS}
        self.total = {"plain": 0, "items": 0}
        self.tasks = self.kept = 0
        self.tasks_file, self.tasks_said = None, False
        self.tasks_sha256 = None  # the sha256 of its tasks file once said

    def result(self, vocabulary: str) -> dict:
        """{total_tokens, items_tokens, shards, tasks, fingerprints}, once the files are said."""
        tasks = self.folder / self.tasks_path
        tasks_sha256 = self.tasks_sha256 or hashlib.sha256(tasks.read_bytes() if tasks.exists() else b"").hexdigest()
        return {"total_tokens": sum(one["tokens"] for one in self.shards[PLAIN]), "items_tokens": self.total["items"],
                "shards": self.shards, "tasks": {"path": self.tasks_path, "count": self.tasks} if self.tasks else None,
                "fingerprints": {**{kind: _fingerprint([vocabulary, [one["token_sha256"] for one in kept]])
                                    for kind, kept in self.shards.items()},
                                 TASK: _fingerprint([vocabulary, tasks_sha256])}}


class _Shards:
    """Rows of one kind written as local token files, one at a time; the
    token positions go on over the files (position)."""

    def __init__(self, folder: Path, kind: str, prefix: str = ""):
        self.folder, self.kind, self.prefix, self.position, self.number = folder, kind, prefix, 0, 0
        self.batch, self.batch_tokens = [], 0

    def resumed(self, file: dict):
        """Go on after a token file a former run wrote."""
        self.position += file["tokens"]
        self.number += 1

    def add(self, tokens, depot: str, text: str, pool: str) -> int:
        """Add one item's row: the position of its first token."""
        start = self.position
        self.batch.append((tokens, depot, str(text), pool, 0))
        self.batch_tokens += len(tokens)
        self.position += len(tokens)
        return start

    def full(self, size: int) -> bool:
        return self.batch_tokens >= size

    def close(self) -> dict | None:
        """The token file of the rows added since the last one, written:
        {path (under the folder), token_sha256, rows, tokens, sources}; None without a row."""
        if not self.batch:
            return None
        path = f"{self.prefix}{self.kind}-{self.number:05d}.parquet"
        (self.folder / path).parent.mkdir(parents=True, exist_ok=True)
        digest = write_shard(self.folder / path, self.batch)
        done = {"path": path, "token_sha256": digest, "rows": len(self.batch), "tokens": self.batch_tokens,
                "sources": sorted({row[1] for row in self.batch})}
        self.batch, self.batch_tokens = [], 0
        self.number += 1
        return done


def _fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
