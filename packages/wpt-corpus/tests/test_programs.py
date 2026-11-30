"""wpt-texts spoken to as the freight speaks to it
(docs/api/preparation.md), and its texts made into tokens where training
runs (wpt_corpus.tokens)."""

import io
import json

import numpy as np
from dock import api
from wpt_formats import render
from wpt_tokenizer import Tokenizer

from wpt_corpus import channel, programs, tokens
from wpt_corpus.shards import read_shard

TEXTS = [f"text {n}: the quick brown fox jumps over the lazy dog. ".encode() * 3 for n in range(6)]
CONVERSATION = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]},
                             {"role": "assistant", "content": [{"type": "text", "text": "the fox"}]}]}
TASK = {"task": {"instructions": "say hello"}}


def talk(start: dict, items=()) -> list[dict]:
    """The messages wpt-texts answers to start, then a take for each of items ({ref, kind, content}), then end."""
    sent = io.BytesIO()
    channel.write(sent, {"type": "start", "threads": 1, **start})
    for item in items:
        channel.write(sent, {"type": "take", "ref": item["ref"], "depot": "d", "id": f"i{item['ref']}",
                             "name": f"i{item['ref']}", "piece": None, "kind": item["kind"], "pool": "",
                             "bytes": len(item["content"])}, item["content"])
    if items:
        channel.write(sent, {"type": "end"})
    sent.seek(0)
    answered = io.BytesIO()
    programs._Program().run(sent, answered)
    return [json.loads(line) for line in answered.getvalue().splitlines()]


def items():
    return [{"ref": 0, "kind": "task", "content": json.dumps(TASK).encode()},
            {"ref": 1, "kind": "conversation", "content": json.dumps(CONVERSATION).encode()},
            *({"ref": n, "kind": "plain", "content": TEXTS[n]} for n in range(2, 6))]


def test_a_run_resumed_after_a_file_gives_the_result_of_a_run_that_never_stopped(tmp_path):
    # each item weighs its bytes; the tasks file is said after the last text file; a run resumed after the second
    # text file, in the folder of the run cut short, gives the result of the whole run
    start = {"settings": {"shard_bytes": 10}}
    whole = talk({**start, "out": str(tmp_path / "whole")}, items())
    assert [one["weight"] for one in whole if one["type"] == "taken"] == [len(one["content"]) for one in items()]
    files = [one for one in whole if one["type"] == "file"]
    assert files[-1]["path"] == "tasks.jsonl" and len(files) > 3
    after = [one["ref"] for one in whole[:whole.index(files[1])] if one["type"] == "taken"][-1]
    talk({**start, "out": str(tmp_path / "cut")}, [one for one in items() if one["ref"] <= after])
    resumed = talk({**start, "out": str(tmp_path / "cut"), "resume": {"files": files[:2], "after": after}},
                   [one for one in items() if one["ref"] > after])
    assert resumed[-1]["type"] == "done" and whole[-1]["type"] == "done"
    assert resumed[-1]["result"] == whole[-1]["result"]
    result = whole[-1]["result"]
    assert result["tasks"] == {"path": "tasks.jsonl", "count": 1}
    assert result["plain_bytes"] == sum(map(len, TEXTS[2:]))


def test_a_corpus_s_texts_become_the_tokens_render_gives_once_kept_in_the_dock_s_cache(tmp_path):
    # every row becomes the ids wpt_formats.render gives its item, in the rows' order, each row's first token
    # over its kind's token files kept in starts; a second reader takes the cache and makes nothing
    out = tmp_path / "out"
    said = talk({"settings": {"shard_bytes": 200}, "out": str(out)}, items())
    dock = (tmp_path / "dock").as_uri()
    files = [{"part": "pretrain", "path": one["path"], **api.put_from(dock, f"d/pretrain/{one['path']}",
                                                                      out / one["path"])}
             for one in said if one["type"] == "file"]
    note = {"id": "delivery-1", "key": "k", "files": files,
            "parts": [{"name": "pretrain", "result": said[-1]["result"]}]}
    tokenizer = Tokenizer.train(TEXTS, vocab_size=540)
    made = tokens.tokenized(dock, note, tokenizer, "v", ["pretrain"])["pretrain"]
    rows = [row for shard in made["shards"]["plain"]
            for row in read_shard(api.fetch_into(dock, shard["key"], tmp_path / "s.parquet", shard["sha256"])
                                  and tmp_path / "s.parquet")]
    expected = [render(tokenizer, text, "plain").ids for text in TEXTS[2:]]
    assert [row[0].tolist() for row in rows] == expected
    assert tokens.starts(dock, made["starts"]["plain"]).tolist() == list(np.cumsum([0] + [len(one) for one
                                                                                       in expected])[:-1])
    (conversation,) = made["shards"]["conversation"]
    assert conversation["tokens"] == len(render(tokenizer, CONVERSATION).ids)
    task = len(render(tokenizer, TASK, "task").ids)
    assert (made["total_tokens"], made["items_tokens"]) == (sum(map(len, expected)), conversation["tokens"] + task)
    again = tokens.tokenized(dock, note, tokenizer, "v", ["pretrain"])["pretrain"]
    assert again["seconds"] == 0 and again["shards"] == made["shards"]
    other = tokens.tokenized(dock, note, Tokenizer.train(TEXTS, vocab_size=600), "w", ["pretrain"])["pretrain"]
    assert other["seconds"] > 0 and other["shards"]["plain"][0]["key"] != made["shards"]["plain"][0]["key"]
