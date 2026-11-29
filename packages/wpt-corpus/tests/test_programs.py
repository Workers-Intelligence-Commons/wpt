"""wpt-tokens spoken to as the freight speaks to it
(docs/api/preparation.md): a run resumed in a fresh folder gives the
result of a run that never stopped."""

import io
import json

import pytest

from wpt_corpus import channel, programs
from wpt_tokenizer import Tokenizer

TEXTS = [f"text {n}: the quick brown fox jumps over the lazy dog. ".encode() * 3 for n in range(6)]


@pytest.fixture
def vocabulary(tmp_path):
    """A folder holding vocabulary.json, a small vocabulary learned from TEXTS."""
    folder = tmp_path / "vocabulary"
    folder.mkdir()
    (folder / "vocabulary.json").write_bytes(Tokenizer.train(TEXTS, vocab_size=540).to_bytes())
    return folder


def talk(start: dict, items=()) -> list[dict]:
    """The messages wpt-tokens answers to start, then a take for each of items ({ref, kind, content}), then end."""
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
    programs._Program("wpt-tokens", files=True).run(sent, answered)
    return [json.loads(line) for line in answered.getvalue().splitlines()]


def test_a_run_resumed_after_a_file_gives_the_result_of_a_run_that_never_stopped(vocabulary, tmp_path):
    # the tasks file is said after the last token file; a run resumed after the second token file, in the folder
    # of the run cut short, gives the result of the whole run
    task = json.dumps({"task": {"instructions": "say hello"}}).encode()
    items = [{"ref": 0, "kind": "task", "content": task},
             *({"ref": n, "kind": "plain", "content": TEXTS[n]} for n in range(1, 6))]
    start = {"inputs": {"vocabulary": str(vocabulary)}, "settings": {"shard_tokens": 10}}
    whole = talk({**start, "out": str(tmp_path / "whole")}, items)
    files = [one for one in whole if one["type"] == "file"]
    assert files[-1]["path"] == "tasks.jsonl" and len(files) > 3
    after = [one["ref"] for one in whole[:whole.index(files[1])] if one["type"] == "taken"][-1]
    talk({**start, "out": str(tmp_path / "cut")}, [one for one in items if one["ref"] <= after])
    resumed = talk({**start, "out": str(tmp_path / "cut"), "resume": {"files": files[:2], "after": after}},
                   [one for one in items if one["ref"] > after])
    assert resumed[-1]["type"] == "done" and whole[-1]["type"] == "done"
    assert resumed[-1]["result"] == whole[-1]["result"]
    assert whole[-1]["result"]["tasks"] == {"path": "tasks.jsonl", "count": 1}
