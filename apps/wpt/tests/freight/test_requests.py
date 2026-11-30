"""A corpus asked of the freight, its program wpt-texts preparing it and
its texts made into tokens as training makes them (wpt_corpus.tokens),
against the corpus corpus_build.build builds from the same snapshot and
data section, with no size and no budget split over two tags or more
(where the two rules agree), and vocabulary: the same rows of tokens in the
token files of each kind, cut into files at other places, and the same rows of the texts table (the bytes and weight
of each beside them, each row's first token read from the tokens'
starts)."""

import base64
import hashlib
import json

import pyarrow.parquet as pq
from wpt_corpus.shards import TokenHash, read_shard
import pytest

from freight import api
from depot import Declaration, NewText
from wpt_corpus import parts
from wpt_corpus import tokens as tokenized
from wpt_corpus.corpora import rows as corpus_rows
from corpus_build import build
import io
import dock_files

ME = Declaration("Ada Writer", "ada@example.org", True)
TASK = {"task": {"instructions": "Write hello into out.txt.", "image": "base",
                 "limits": {"max_turns": 4, "max_tokens": 512, "command_seconds": 10}, "needs": []},
        "files": {"notes.txt": {"mode": "100644", "content": base64.b64encode(b"say hello\n").decode("ascii")}},
        "check": {"mode": "100755", "content": base64.b64encode(b"#!/bin/sh\necho 1\n").decode("ascii")}}
SHORT = 600  # tokens a token file holds before it closes in the reference build: a corpus of several files
SHORT_BYTES = 1200  # bytes a text file holds before it closes


def item(kind, content, *tags):
    return NewText(kind=kind, content=json.dumps(content), licenses=("MIT",), tags=tags or ("en",))


def quoting(source, exact):
    """A conversation whose question quotes exact of the text source (docs/chat-format.md, "Excerpts")."""
    return item("conversation", {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "What is it?"},
                                     {"type": "excerpt", "source": source,
                                      "selector": {"type": "TextQuoteSelector", "exact": exact}}]},
        {"role": "assistant", "content": [{"type": "text", "text": "A fox."}]}]})


def rich(built) -> str:
    """The name of the snapshot "rich" of the test depot: its 16 stories (tagged en), plain texts of other tags (en with a
    second tag, de, a tag no share names), a text longer than a piece, conversations that quote a text, a text no
    share takes or a piece, a conversation that quotes nothing, a task and a probe."""
    line = "the quick brown fox jumps over the lazy dog\n"
    long_text = "".join(f"=== src/file{n}.c\n" + line * 3000 for n in range(10))  # past pieces.LENGTH
    plain = [NewText(text=f"fable {n}: a crow found cheese number {n}. " + "it sang and the fox took it. " * 6,
                     licenses=("MIT",), tags=("en", "fable")) for n in range(6)]
    plain += [NewText(text=f"news {n}: the river rose by {n} metres. " * 5, licenses=("MIT",), tags=("en", "news"))
              for n in range(5)]
    plain += [NewText(text=f"die Geschichte {n}: der Fuchs springt. " * 6, licenses=("MIT",), tags=("de",))
              for n in range(7)]
    plain += [NewText(text="a text no share takes", licenses=("MIT",), tags=("xx",)),
              NewText(text=long_text, licenses=("MIT",), title="A repository", tags=("en", "code"))]
    added = built.depot.add(plain, ME)
    built.depot.decide("admitted", f"id IN ({', '.join(repr(one) for one in added)})", ME)
    fable, nobody, repository = added[0], added[-2], added[-1]
    items = [quoting(fable, "found cheese number 0"), quoting(nobody, "no share"),
             quoting(repository, "=== src/file7.c"), item("conversation", {"messages": [
                 {"role": "user", "content": [{"type": "text", "text": "Hello?"}]},
                 {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]}]}),
             item("task", TASK), item("probe", {"question": "q?", "patterns": ["x"]})]
    built.snapshot("rich", items)
    return built.names["rich"]


def section(built, name, kinds, shares, size) -> dict:
    name = built.names.get(name, name)  # a test's label of a snapshot, the depot's name of it
    snapshot = built.depot.snapshot(name)
    return {"depot": built.depot.name(), "snapshot": name, "change": snapshot["at_change"],
            "digest": snapshot["digest"], "kinds": kinds, "shares": [{"tag": tag, "share": share}
                                                                     for tag, share in shares],
            "total_tokens": size, "vocabulary": {"sha256": built.vocabulary, "size": built.tokenizer.vocab_size}}


def request_of(built, name, kinds, shares, size, settings=None) -> dict:
    """The request of one part, all, of that snapshot: WPT's rule on those kinds, shares and size in bytes (the
    selection select), prepared by wpt-texts."""
    name = built.names.get(name, name)  # a test's label of a snapshot, the depot's name of it
    snapshot = built.depot.snapshot(name)
    return {"depot": built.depot.name(),
            "snapshot": {"name": name, "change": snapshot["at_change"], "digest": snapshot["digest"]},
            "parts": [parts.part("all", "select", {"kinds": kinds or None,
                                                   "shares": [{"tag": tag, "share": share} for tag, share in shares],
                                                   "bytes": size}, "wpt-texts",
                                 {"shard_bytes": SHORT_BYTES} if settings is None else settings)]}


def asked(built, tmp_path, name, kinds, shares, size) -> dict:
    """The delivery note of the corpus request of that snapshot, kinds, shares and size, run by the freight."""
    request = request_of(built, name, kinds, shares, size)
    where = {"home": str(tmp_path / "freight"), "depot": built.depot.address, "dock": built.dock}
    state = api.request(request, **where)
    done = api.wait(state["id"], home=where["home"])
    assert done["state"] == "done", done["problem"]
    assert done["answer"]["key"] == api.key(request)
    return done["answer"]


def token_rows(dock, shards, folder) -> str:
    """The token hash of the rows of token files in order, whatever files they are cut into."""
    digest = TokenHash()
    for shard in shards:
        path = folder / "shard.parquet"
        path.write_bytes(dock_files.fetch(dock, shard))
        for row in read_shard(path):
            digest.add(*row)
    return digest.hexdigest()


def same(built, record: dict, note: dict, folder):
    """The corpus record and the delivery note, its texts made into tokens of the record's vocabulary, hold the
    same corpus."""
    (part,) = note["parts"]
    dock, result = built.dock, part["result"]
    made = tokenized.tokenized(dock, note, built.tokenizer, built.vocabulary, ["all"])["all"]
    for kind in ("plain", "conversation"):
        assert token_rows(dock, made["shards"][kind], folder) == token_rows(dock, record["shards"][kind], folder), kind
    starts = {kind: tokenized.starts(dock, reference) for kind, reference in made["starts"].items()}
    built_rows = corpus_rows(dock, record, "texts")
    rows = api.items(note["key"], dock=dock)
    # the rows of the corpus's texts table, with the bytes the freight counted each at and its weight beside them,
    # each at its first token (a task at its line)
    assert [{**{key: value for key, value in row.items() if key not in ("bytes", "weight", "part", "row")},
             "tokens": row["row"] if row["kind"] == "task" else int(starts[row["kind"]][row["row"]])}
            for row in rows] == built_rows
    assert made["total_tokens"] == record["total_tokens"] and made["items_tokens"] == record["items_tokens"]
    tasks = next((one for one in note["files"] if one["path"] == "tasks.jsonl"), None)
    assert (tasks is None) == ("tasks" not in record)
    if tasks is not None:
        assert tasks["sha256"] == record["tasks"]["file"]["sha256"] and result["tasks"]["count"] == record["tasks"]["count"]
    for table in ("licenses", "notices"):
        assert pq.read_table(io.BytesIO(dock_files.fetch(dock, note["tables"][table]))).to_pylist() == \
            corpus_rows(dock, record, table)
    assert (note["items"]["texts"], note["items"]["pieces"], note["items"]["kinds"].get("conversation", 0)) == (
        record["texts"], record["pieces"], record["conversations"])
    left = part["selection"]["result"]["left_out"]  # the conversations WPT's rule left out, for their quotes
    assert left == {why: record["left_out"].get(why, 0) for why in left}
    # each item weighs the bytes of its content (a piece's, of the piece alone)
    assert [row["weight"] for row in rows if row["piece"] is None] == [row["bytes"] for row in rows
                                                                     if row["piece"] is None]
    assert sum(row["weight"] for row in rows) == result["plain_bytes"] + result["items_bytes"]


@pytest.mark.parametrize("kinds, shares", [
    ([], [("de", 0.4), ("fable", 0.6)]),     # the scarcest share whole, the other, of one tag set, trimmed
    ([], []),                                  # every text
    (["plain", "conversation"], [("en", 1.0)]),
])
def test_a_corpus_request_gives_the_token_files_and_rows_depot_build_gives(built, tmp_path, kinds, shares):
    name = rich(built)
    record = build(built.depot, built.depot.snapshot(name)["id"], section(built, name, kinds, shares, None),
                   built.dock, built.tokenizer, address=built.depot.name(), shard_tokens=SHORT,
                   log=lambda *_: None)
    note = asked(built, tmp_path, name, kinds, shares, None)
    assert len(record["shards"]["plain"]) > 1 and len(note["parts"][0]["result"]["files"]["plain"]) > 1
    if not shares:  # every text: the pieces of the long one, every conversation and the task
        assert (record["pieces"], record["conversations"], record["tasks"]["count"]) == (2, 4, 1)
    same(built, record, note, tmp_path)
    assert hashlib.sha256(json.dumps(note["request"], sort_keys=True).encode()).hexdigest()  # the request kept


def test_the_same_request_again_is_answered_at_once_with_its_delivery(built, tmp_path):
    first = asked(built, tmp_path, "d", [], [("en", 1.0)], None)
    record = build(built.depot, built.depot.snapshot(built.names["d"])["id"], section(built, "d", [], [("en", 1.0)], None),
                   built.dock, built.tokenizer, address=built.depot.name(), shard_tokens=SHORT, log=lambda *_: None)
    same(built, record, first, tmp_path)
    request = request_of(built, "d", [], [("en", 1.0)], None)
    state = api.request(request, home=str(tmp_path / "freight"), depot=built.depot.address,
                        dock=built.dock)
    assert state["state"] == "done" and state["answer"]["id"] == first["id"]


def test_the_command_queues_a_request_waits_for_it_and_finds_its_delivery(built, tmp_path, monkeypatch, capsys):
    from freight_app import main

    request = request_of(built, "d", [], [("en", 1.0)], None, settings={})
    (tmp_path / "request.json").write_text(json.dumps(request))
    for name, value in (("FREIGHT_HOME", str(tmp_path / "freight")), ("DEPOT", built.depot.address),
                        ("DOCK", built.dock)):
        monkeypatch.setenv(name, value)
    assert main(["request", str(tmp_path / "request.json"), "--wait"]) == 0
    note = json.loads(capsys.readouterr().out)
    assert note["parts"][0]["result"]["plain_bytes"] > 0
    assert note["parts"][0]["preparation"]["code"]["entry"] == "wpt_corpus.programs:wpt_texts"
    assert main(["delivery", note["key"]]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == note["id"]
    assert main(["jobs"]) == 0
    assert [one["state"] for one in json.loads(capsys.readouterr().out)] == ["done"]
    assert main(["delivery", "0" * 64]) == 1
