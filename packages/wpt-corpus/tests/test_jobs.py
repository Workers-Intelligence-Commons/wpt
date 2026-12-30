"""The jobs of wpt_corpus.jobs run as the freight runs them, over the
exchange (a stand-in of the freight's side, freight_stand_in), and a
corpus's texts made into tokens where training runs (wpt_corpus.tokens)."""

import io
import json

import numpy as np
import pyarrow.parquet as pq
import services
from wpt_services import dock as api
from freight_stand_in import Failed, Snapshot, run
from wpt_formats import render
from wpt_tokenizer import Tokenizer
import pytest

from wpt_corpus import exchange, jobs, tokens
from wpt_corpus.shards import read_shard
from wpt_corpus.texts import read_texts

TASK = {"task": {"instructions": "say hello"}}


def conversation(quoted: str | None = None, exact: str = "") -> str:
    question = [{"type": "text", "text": "hello"}]
    if quoted is not None:
        question.append({"type": "excerpt", "source": quoted, "selector": {"type": "TextQuoteSelector",
                                                                           "exact": exact}})
    return json.dumps({"messages": [{"role": "user", "content": question},
                                    {"role": "assistant", "content": [{"type": "text", "text": "the fox"}]}]})


def snapshot() -> Snapshot:
    """Plain texts in English and German, a long one in three pieces, conversations quoting a text, a task."""
    plain = [{"id": f"d-{n}", "kind": "plain", "tags": ["en"] if n % 3 else ["de"],
              "content": f"text {n}: the quick brown fox found cheese {n}. " + "it sang and the fox took it. " * 3}
             for n in range(9)]
    long_text = {"id": "d-long", "kind": "plain", "tags": ["en"], "title": "A long one", "notice": "N1",
                 "content": "aaaa first part. " * 5 + "bbbb second part. " * 5 + "cccc third part. " * 5,
                 "pieces": [85, 90, 85]}
    items = [{"id": "d-c0", "kind": "conversation", "content": conversation("d-1", "found cheese 1.")},
             {"id": "d-c1", "kind": "conversation", "content": conversation("d-long", "second part. cccc")},
             {"id": "d-c2", "kind": "conversation", "content": conversation()},
             {"id": "d-t0", "kind": "task", "content": json.dumps(TASK)},
             {"id": "d-p0", "kind": "probe", "content": "{}"}]
    return Snapshot([*plain, long_text, *items], notices={"N1": {"id": "N1", "text": "Keep this notice."}})


def table(files: dict, path: str) -> list[dict]:
    return pq.read_table(io.BytesIO(files[path])).to_pylist()


def rows(files: dict, result: dict, part: str) -> list[dict]:
    (made,) = [one for one in result["parts"] if one["name"] == part]
    return [row for path in made["items_files"] for row in table(files, path)]


SETTINGS = {"parts": [{"name": "held_out", "kinds": ["plain"], "shares": [{"tag": "de", "share": 1.0}],
                       "bytes": 400},
                      {"name": "all", "kinds": None, "shares": [], "bytes": None}],
            "shard_bytes": 500}


def test_each_part_leaves_out_what_an_earlier_part_took_and_writes_its_texts_items_and_credits():
    held = snapshot()
    done = run(jobs.corpus_job, held, SETTINGS)
    result, files = done["result"], done["files"]
    held_out, everything = rows(files, result, "held_out"), rows(files, result, "all")
    assert held_out and not {one["id"] for one in held_out} & {one["id"] for one in everything}
    taken = {one["id"] for one in held_out} | {one["id"] for one in everything if one["kind"] == "plain"}
    assert taken == {f"d-{n}" for n in range(9)} | {"d-long"}  # every plain text, each in one part
    assert "d-p0" not in {one["id"] for one in everything}  # no kind a corpus does not prepare
    assert {one["id"] for one in held_out} <= {"d-0", "d-3", "d-6"}  # its share's tag alone
    # a conversation comes when the passage it quotes lies in a text the same part took, in the pieces it took
    by_id = {one["id"]: one for one in everything}
    assert {"d-c0", "d-c1", "d-c2", "d-t0"} <= by_id.keys()
    assert (by_id["d-c0"]["quotes"], by_id["d-c1"]["quotes"], by_id["d-c2"]["quotes"]) == (["d-1"], ["d-long"], [])
    # each row of the text files is an item's content, in the items table's order, at the row the table names
    (made,) = [one for one in result["parts"] if one["name"] == "all"]
    texts = {kind: [row for one in made["files"][kind] for row in read_texts(io.BytesIO(files[one["path"]]))]
             for kind in ("plain", "conversation")}
    for one in everything:
        if one["kind"] in texts:
            content, source, document, _, _ = texts[one["kind"]][one["row"]]
            assert (source, document) == ("d", one["id"] if one["piece"] is None else f"{one['id']}#{one['piece']}")
            assert len(content) == one["weight"]
    assert len(made["files"]["plain"]) > 1  # the text files close at shard_bytes
    tasks = files[made["tasks"]["path"]].decode().splitlines()
    assert [json.loads(line) for line in tasks] == [{"content": TASK, "depot": "d", "id": "d-t0"}]
    # the credits of each text, and the licenses and notices they name
    long_rows = [one for one in held_out + everything if one["id"] == "d-long"]
    assert long_rows and all(one["title"] == "A long one" and one["notice"] == "N1" for one in long_rows)
    assert table(files, result["tables"]["licenses"]) == [{"id": "MIT", "name": "MIT License", "text": "The MIT text."}]
    assert table(files, result["tables"]["notices"]) == [{"id": "N1", "text": "Keep this notice."}]
    assert made["items"]["texts"] == len({one["id"] for one in everything})


def test_the_same_answers_make_the_same_calls_and_files_whatever_the_size_of_a_piece_written(monkeypatch):
    # the freight resumes a job by answering each call as before: the job makes the same calls in the same order;
    # a file larger than a piece goes in pieces, and is the same file
    first = run(jobs.corpus_job, snapshot(), SETTINGS)
    monkeypatch.setattr(exchange, "PIECE", 100)
    again = run(jobs.corpus_job, snapshot(), SETTINGS)
    assert again["files"] == first["files"] and again["result"] == first["result"]
    assert any(one["type"] == "append" for one in again["calls"])
    written = [one for one in first["calls"] if one["type"] != "write"]
    assert written == [one for one in again["calls"] if one["type"] not in ("write", "open", "append", "close")]


def test_a_vocabulary_measures_itself_on_its_sample_as_the_measure_job_measures_it():
    settings = {"shares": [{"tag": "en", "share": 1.0}], "alpha": 0.7, "bytes": 2000}
    learned = run(jobs.vocabulary_job, snapshot(), {**settings, "vocab_size": 540})
    data = learned["files"]["vocabulary.json"]
    assert learned["result"]["size"] == 540 and learned["result"]["selection"]["texts"] > 0
    measured = run(jobs.measure_job, snapshot(), settings, {"vocabulary": {"vocabulary.json": data}})
    assert measured["result"]["bytes_per_token"] == learned["result"]["bytes_per_token"]
    assert measured["result"]["sha256"] == learned["result"]["sha256"]


@pytest.mark.parametrize("settings, why", [
    ({"parts": [{"name": "a", "colour": 1}]}, "no setting colour"),
    ({"parts": [{"name": "a"}, {"name": "a"}]}, "names a part twice"),
    ({"parts": [{"name": "a/b"}]}, "each named by"),
])
def test_settings_no_corpus_can_have_fail_the_job(settings, why):
    with pytest.raises(Failed, match=why):
        run(jobs.corpus_job, snapshot(), settings)


def test_a_corpus_s_texts_become_the_tokens_render_gives_once_kept_in_the_dock_s_cache(tmp_path):
    # every row becomes the ids wpt_formats.render gives its item, in the rows' order, each row's first token
    # over its kind's token files kept in starts; a second reader takes the cache and makes nothing
    done = run(jobs.corpus_job, snapshot(), {"parts": [{"name": "pretrain", "kinds": None}], "shard_bytes": 200})
    dock = services.dock(tmp_path / "dock")
    files = [{"path": path, **api.put(dock, f"d/files/{path}", data)} for path, data in done["files"].items()]
    note = {"id": "delivery-1", "key": "k", "files": files, "result": done["result"]}
    (made_part,) = done["result"]["parts"]
    plain = [row[0] for one in made_part["files"]["plain"] for row in read_texts(io.BytesIO(done["files"][one["path"]]))]
    tokenizer = Tokenizer.train(plain, vocab_size=540)
    made = tokens.tokenized(dock, note, tokenizer, "v", ["pretrain"])["pretrain"]
    found = []
    for shard in made["shards"]["plain"]:
        api.fetch_into(dock, shard["key"], tmp_path / "s.parquet", shard["sha256"])
        found += [row[0].tolist() for row in read_shard(tmp_path / "s.parquet")]
    expected = [render(tokenizer, text, "plain").ids for text in plain]
    assert found == expected
    assert tokens.starts(dock, made["starts"]["plain"]).tolist() == list(np.cumsum([0] + [len(one) for one
                                                                                       in expected])[:-1])
    task = len(render(tokenizer, TASK, "task").ids)
    conversations = sum(one["tokens"] for one in made["shards"]["conversation"])
    assert (made["total_tokens"], made["items_tokens"]) == (sum(map(len, expected)), conversations + task)
    again = tokens.tokenized(dock, note, tokenizer, "v", ["pretrain"])["pretrain"]
    assert again["seconds"] == 0 and again["shards"] == made["shards"]
