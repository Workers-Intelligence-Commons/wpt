"""A corpus delivery's texts as tokens, made where training runs and kept
in the dock's cache.

A corpus delivery holds texts (wpt_corpus.writing, wpt_corpus.texts). Training reads
token files (wpt_corpus.shards): each text file of a part becomes one token
file of the same rows in the same order, every row rendered through the
model's formats (wpt_formats.render, through wpt_corpus.encoding). What
the tokens of a part are depends on the delivery (its id, which covers
every file), the vocabulary (its sha256) and the formats
(wpt_formats.fingerprint), so the cache is keyed by those three, then by
part:

    cache/tokens/<key>/<part>/<kind>-NNNNN.parquet   the token file of the text file of that name
    cache/tokens/<key>/<part>/<kind>-starts.bin      each row's first token over the kind's token files, uint64
    cache/tokens/<key>/<part>/tokens.json            what the part holds as tokens, written last

The key is the sha256 of [delivery id, vocabulary sha256, formats
fingerprint] as JSON. A part whose tokens.json the dock holds is read from
it and made again by nothing; a part without one is made whole, and a run
cut short leaves no tokens.json, so the next one makes it again.

    tokenized(dock, note, tokenizer, vocabulary, parts, threads)   {part: what it holds as tokens}
    fingerprints(note, part, vocabulary)                            what a step reading a kind of the part reads
    part_of(note, part)                                             what the corpus job said of a part
    forget(dock, note)                                              every token file of a delivery deleted

An erasure that reaches a corpus delivery has the freight delete its
files, and its tokens hold the same texts: each tokens.json names the
delivery's id (`delivery`), so forget finds and deletes them too.

What a part holds as tokens: {shards {kind: [{path, key, sha256, bytes,
token_sha256, rows, tokens, sources}]}, starts {kind: {key, sha256,
bytes}}, total_tokens (of plain text), items_tokens (of conversations and
tasks), seconds (what making it took, 0 for a part the cache held)}.
"""

import hashlib
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import wpt_formats
from wpt_services import dock as api

from .encoding import TASK, tokens
from .shards import write_shard
from .texts import read_texts

CACHE = "cache/tokens"
MANIFEST = "tokens.json"


def key(note: dict, vocabulary: str) -> str:
    """The cache key of a delivery's tokens with the vocabulary of that sha256."""
    return hashlib.sha256(json.dumps([note["id"], vocabulary, wpt_formats.fingerprint()]).encode()).hexdigest()


def fingerprints(note: dict, part: str, vocabulary: str) -> dict:
    """{kind: fingerprint} of what a training step reading that kind of the part reads: the texts the job
    said, the vocabulary and the formats."""
    made = part_of(note, part)
    return {kind: _hash([found, vocabulary, wpt_formats.fingerprint()])
            for kind, found in made["fingerprints"].items()}


def tokenized(dock: str, note: dict, tokenizer, vocabulary: str, parts, threads: int = 4, log=lambda _: None) -> dict:
    """{part: what it holds as tokens} of each part named of the corpus delivery note, read from the cache or
    made into it. vocabulary: the tokenizer's sha256."""
    folder = f"{CACHE}/{key(note, vocabulary)}"
    found = {}
    for part in parts:
        held = api.get_json(dock, f"{folder}/{part}/{MANIFEST}")
        if held is None:
            started = time.perf_counter()
            held = _made(dock, note, part, f"{folder}/{part}", tokenizer, threads)
            held["seconds"] = round(time.perf_counter() - started, 3)
            held["delivery"] = note["id"]
            api.put_json(dock, f"{folder}/{part}/{MANIFEST}", held)
            log(f"part {part} of corpus delivery {note['key']} made into tokens in {held['seconds']:.1f} s: "
                f"{held['total_tokens']:,} tokens of plain text, {held['items_tokens']:,} of conversations and "
                f"tasks, under {folder}/{part}")
        else:
            held = {**held, "seconds": 0}
        found[part] = held
    return found


def forget(dock: str, note: dict) -> list[str]:
    """Delete from the cache every token file made of the corpus delivery note, whatever the vocabulary and the
    formats: what an erasure that reached the delivery obliges, since its tokens hold its texts. The folders
    emptied."""
    gone = []
    for folder in api.folders(dock, f"{CACHE}/"):
        for part in api.folders(dock, f"{CACHE}/{folder}/"):
            held = api.get_json(dock, f"{CACHE}/{folder}/{part}/{MANIFEST}")
            if held is not None and held.get("delivery") == note["id"]:
                for one in api.find(dock, f"{CACHE}/{folder}/"):
                    api.delete(dock, one["key"])
                gone.append(f"{CACHE}/{folder}")
                break
    return gone


def part_of(note: dict, part: str) -> dict:
    """What the corpus job said of the part of that name (wpt_corpus.writing.PartWriter.finish)."""
    (made,) = [one for one in note["result"]["parts"] if one["name"] == part]
    return made


def _made(dock: str, note: dict, part: str, folder: str, tokenizer, threads: int) -> dict:
    result = part_of(note, part)
    by_path = {one["path"]: one for one in note["files"]}
    with tempfile.TemporaryDirectory(prefix="wpt-tokens-") as scratch:
        scratch = Path(scratch)

        def one(kind: str, file: dict) -> tuple[dict, np.ndarray]:
            stored = by_path[file["path"]]
            name = file["path"].rpartition("/")[2]
            local = scratch / name
            api.fetch_into(dock, stored["key"], local, stored["sha256"])
            rows = [(tokens(tokenizer, kind, content), source, document, pool, pass_)
                    for content, source, document, pool, pass_ in read_texts(local)]
            local.unlink()
            out = scratch / f"tokens-{name}"
            digest = write_shard(out, rows)
            lengths = np.array([len(row[0]) for row in rows], dtype=np.uint64)
            placed = api.put_from(dock, f"{folder}/{name}", out)
            out.unlink()
            return ({"path": name, **placed, "token_sha256": digest, "rows": len(rows),
                     "tokens": int(lengths.sum()), "sources": file["sources"]}, lengths)

        shards, starts = {}, {}
        with ThreadPoolExecutor(max(1, threads)) as pool:
            for kind, files in result["files"].items():
                done = list(pool.map(lambda file, kind=kind: one(kind, file), files))
                shards[kind] = [shard for shard, _ in done]
                lengths = np.concatenate([held for _, held in done]) if done else np.zeros(0, np.uint64)
                first = (np.cumsum(lengths) - lengths).astype("<u8")
                starts[kind] = api.put(dock, f"{folder}/{kind}-starts.bin", first.tobytes())
        task_tokens = 0
        if result.get("tasks"):
            stored = by_path[result["tasks"]["path"]]
            for line in api.fetch(dock, stored["key"], stored["sha256"]).splitlines():
                task_tokens += len(wpt_formats.render(tokenizer, json.loads(line)["content"], TASK).ids)
    plain = sum(one["tokens"] for one in shards.get("plain", []))
    items = sum(one["tokens"] for kind, kept in shards.items() if kind != "plain" for one in kept) + task_tokens
    return {"shards": shards, "starts": starts, "total_tokens": plain, "items_tokens": items}


def starts(dock: str, reference: dict) -> np.ndarray:
    """Each row's first token over the token files of a kind, from the file of a part's `starts`."""
    return np.frombuffer(api.fetch(dock, reference["key"], reference["sha256"]), dtype="<u8")


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
