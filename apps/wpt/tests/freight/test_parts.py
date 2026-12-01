"""The corpus of an order made of the parts of its roles
(wpt_corpus.roles), asked of the freight and prepared by wpt-texts: the
held-out part first, on HELD_OUT_BYTES bytes with the order's shares, the
others on the bytes of the order's sizes in tokens; wpt-texts writes each
part's files under the folder of its name, by kind, and lists them by
part; training's view of the delivery, its texts made into tokens, names
no file of the held-out part; two corpora of one snapshot and one set of
shares hold the same held-out texts whatever their sizes, one corpus gives
the tokens of each vocabulary, and wpt eval's bits_per_byte measures two
vocabularies on the same bytes;
a job cut short goes on to the same delivery; the order schemas and
checks of wpt-orders, which cannot import wpt_corpus, name the roles and
refuse a held-out part in too small a corpus as wpt_corpus.roles does;
and wpt build-resources refuses such an order before it asks for
anything."""

import base64
import importlib.util
import io
import json
import math
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from depot import Declaration, NewText
from freight import api
from freight.job import Job
from wpt import resources
from wpt.resources import main as build_resources
from wpt.eval import BUILT_IN, SPLITS, Context
from wpt_corpus import corpora, roles
from wpt_corpus import tokens as tokenized
from wpt_corpus.parts.shares import LEFT_OUT
from wpt_training.plugins import part_view
from wpt_orders import orders
from wpt_tokenizer import Tokenizer
from wic_utils.lines import bare
import dock_files

ME = Declaration("Ada Writer", "ada@example.org", True)
HELD_OUT = 4000  # the held-out part's bytes here: a few of the test texts
SHORT = 1200  # bytes a text file holds before it closes: each part in several files
TASK = {"task": {"instructions": "Write hello into out.txt.", "image": "base",
                 "limits": {"max_turns": 4, "max_tokens": 512, "command_seconds": 10}, "needs": []},
        "files": {"notes.txt": {"mode": "100644", "content": base64.b64encode(b"say hello\n").decode("ascii")}},
        "check": {"mode": "100755", "content": base64.b64encode(b"#!/bin/sh\necho 1\n").decode("ascii")}}


def talk(messages: list) -> NewText:
    return NewText(kind="conversation", content=json.dumps({"messages": messages}), licenses=("MIT",), tags=("en",))


@pytest.fixture
def cut(built, monkeypatch):
    """The test depot with a snapshot "talk": its 16 stories, 8 fables (en), 6 stories in German (de), two
    conversations (one quotes a fable) and a task; the held-out part HELD_OUT bytes. Gives what built gives,
    with vocabulary_key (the test vocabulary's delivery) and data(**changes), an order's data section of "talk"
    with the roles held_out, pretrain and finetune and the shares en 0.8, de 0.2."""
    monkeypatch.setattr(roles, "HELD_OUT_BYTES", HELD_OUT)
    plain = [NewText(text=f"fable {n}: a crow found cheese number {n}. " + "it sang and the fox took it. " * 8,
                     licenses=("MIT",), tags=("en", "fable")) for n in range(8)]
    plain += [NewText(text=f"Geschichte {n}: der schnelle Fuchs springt. " * 10, licenses=("MIT",), tags=("de",))
              for n in range(6)]
    added = built.depot.add(plain, ME)
    built.depot.decide("admitted", f"id IN ({', '.join(repr(one) for one in added)})", ME)
    quoted = {"type": "excerpt", "source": added[0],
              "selector": {"type": "TextQuoteSelector", "exact": "found cheese number 0"}}
    built.snapshot("talk", [
        talk([{"role": "user", "content": [{"type": "text", "text": "Hello?"}]},
              {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]}]),
        talk([{"role": "user", "content": [{"type": "text", "text": "What is it?"}, quoted]},
              {"role": "assistant", "content": [{"type": "text", "text": "A crow."}]}]),
        NewText(kind="task", content=json.dumps(TASK), licenses=("MIT",), tags=("en",))])
    key = f"{api.ADOPTED}{built.vocabulary}"
    api.adopt(key, {"vocabulary.json": built.tokenizer.to_bytes()},
              {"sha256": built.vocabulary, "size": built.tokenizer.vocab_size}, {"by": "a test"}, on_erasure="note",
              dock=built.dock)

    def data(**changes) -> dict:
        return {**built.data("talk", 1500), "roles": ["held_out", "pretrain", "finetune"],
                "shares": [{"tag": "en", "share": 0.8}, {"tag": "de", "share": 0.2}], **changes}

    built.vocabulary_key, built.cut_data = key, data
    return built


def short(request: dict) -> dict:
    """The request with its text files closing every SHORT bytes."""
    return {**request, "parts": [{**one, "preparation": {**one["preparation"], "settings": {"shard_bytes": SHORT}}}
                                 for one in request["parts"]]}


def asked(built, tmp_path, request: dict) -> dict:
    """The delivery note of the request, run by the freight, its text files closing every SHORT bytes."""
    request = short(request)
    where = {"home": str(tmp_path / "freight"), "depot": built.depot.address, "dock": built.dock}
    done = api.wait(api.request(request, **where)["id"], home=where["home"])
    assert done["state"] == "done", done["problem"]
    return done["answer"]


def documents(dock: str, note: dict, part: str, path: str) -> list[str]:
    (file,) = [one for one in note["files"] if (one["part"], one["path"]) == (part, path)]
    return pq.read_table(io.BytesIO(dock_files.fetch(dock, file)), columns=["document"])["document"].to_pylist()


def test_an_order_s_corpus_is_made_of_its_parts_each_in_its_own_files(cut, tmp_path):
    request = resources.corpus_request(cut.cut_data(), 4.0)
    parts = request["parts"]
    assert [one["name"] for one in parts] == ["held_out", "pretrain", "finetune"]
    assert [one["selection"]["settings"] for one in parts] == [
        {"shares": cut.cut_data()["shares"], "alpha": 0.7, "bytes": HELD_OUT},
        # 1,500 tokens at 4 bytes a token and 2 percent more
        {"shares": cut.cut_data()["shares"], "alpha": 0.7, "bytes": 6120, "tokens": 1500},
        {"bytes": None, "tokens": None}]
    note = asked(cut, tmp_path, request)
    made, rows = {one["name"]: one for one in note["parts"]}, api.items(note["key"], dock=cut.dock)
    assert list(made) == ["held_out", "pretrain", "finetune"]
    for name, part in made.items():
        taken = [row for row in rows if row["part"] == name]
        for kind, files in part["result"]["files"].items():
            # the text files of a part and a kind hold its items of that kind, in order, from the row 0
            assert all(one["path"].startswith(f"{kind}-") for one in files)
            held = [document for one in files for document in documents(cut.dock, note, name, one["path"])]
            mine = [row for row in taken if row["kind"] == kind]
            assert held == [row["id"] if row["piece"] is None else f"{row['id']}#{row['piece']}" for row in mine]
            assert [row["row"] for row in mine] == list(range(len(mine)))
    assert {row["kind"] for row in rows if row["part"] != "finetune"} == {"plain"}
    assert len(made["held_out"]["result"]["files"]["plain"]) >= 1
    assert len(made["pretrain"]["result"]["files"]["plain"]) > 1
    assert made["finetune"]["result"]["tasks"] == {"path": "tasks.jsonl", "count": 1}
    assert made["held_out"]["result"]["tasks"] is None and made["finetune"]["result"]["files"]["plain"] == []
    # the conversation that quotes a fable takes it in its own part only: the fable is plain, so it is left out
    finetune = made["finetune"]
    assert finetune["items"]["kinds"] == {"conversation": 1, "task": 1}
    assert finetune["selection"]["result"]["left_out"][LEFT_OUT] == 1
    assert made["held_out"]["bytes"] <= HELD_OUT
    # every text in one part at most, and each of its pieces once
    parts_of = {}
    for row in rows:
        parts_of.setdefault(row["id"], set()).add(row["part"])
    assert all(len(held) == 1 for held in parts_of.values())
    assert len({(row["id"], row["piece"]) for row in rows}) == len(rows)

    vocabulary = api.delivery(cut.vocabulary_key, dock=cut.dock)
    tokens = resources.corpus_tokens(cut.dock, note, vocabulary)
    record = resources.corpus_record(note, vocabulary, tokens)
    # training is told of the held-out part's token files alone, which its validation reads, never of its rows
    held_out = ({one["key"] for one in note["files"] if one["part"] == "held_out"}
                | {one["key"] for one in tokens["held_out"]["shards"]["plain"]})
    plain = {one["key"] for one in tokens["held_out"]["shards"]["plain"]}
    assert plain and {one["key"] for one in record["held_out"]["shards"]} == plain
    assert record["held_out"]["total_tokens"] == tokens["held_out"]["total_tokens"] > 0
    without = json.dumps({key: value for key, value in record.items() if key not in ("held_out", "request")})
    assert not any(key in without for key in held_out)
    assert record["trains_on"] == ["pretrain", "finetune"] and list(record["parts"]) == ["pretrain", "finetune"]
    # a step reads the part it names: its own token files, tasks, fingerprints and rows
    pretrain, tuning = (part_view(record, name) for name in ("pretrain", "finetune"))
    assert [one["token_sha256"] for one in pretrain["shards"]["plain"]] == [
        one["token_sha256"] for one in tokens["pretrain"]["shards"]["plain"]]
    assert len(pretrain["shards"]["plain"]) == len(made["pretrain"]["result"]["files"]["plain"])
    assert [one["token_sha256"] for one in tuning["shards"]["conversation"]] == [
        one["token_sha256"] for one in tokens["finetune"]["shards"]["conversation"]]
    assert tuning["tasks"]["count"] == 1 and "tasks" not in pretrain
    assert pretrain["total_tokens"] == tokens["pretrain"]["total_tokens"] and record["max_tokens"] == 1500
    # what a step reads of a kind: its texts, the vocabulary and the formats
    assert (pretrain["fingerprints"]["plain"], tuning["fingerprints"]["task"]) == (
        tokenized.fingerprints(note, "pretrain", cut.vocabulary)["plain"],
        tokenized.fingerprints(note, "finetune", cut.vocabulary)["task"])
    assert pretrain["fingerprints"]["plain"] != tokenized.fingerprints(note, "pretrain", "0" * 64)["plain"]
    assert {row["part"] for row in corpora.rows(cut.dock, record, "texts")} == {"pretrain", "finetune"}
    assert {row["part"] for row in corpora.rows(cut.dock, tuning, "texts")} == {"finetune"}
    with pytest.raises(ValueError, match="safety"):
        part_view(record, "safety")
    found = resources.held_out(note, tokens["held_out"])
    assert {one["key"] for one in found["shards"]} == plain
    assert found["texts"] == sum(1 for row in rows if row["part"] == "held_out")
    assert "held_out" in resources.label(note) and "finetune" in resources.label(note)


def test_an_order_s_alpha_reaches_every_part_of_plain_texts_and_changes_the_keys(cut):
    data = cut.cut_data(vocabulary={"size": 600, "sample_bytes": 1000})
    for alpha, given in ((None, 0.7), (0.5, 0.5), (1, 1.0)):
        section = {**data, "alpha": alpha} if alpha is not None else data
        parts = resources.corpus_request(section, 4.0)["parts"]
        plain = [one for one in parts if one["name"] != "finetune"]
        assert [one["selection"]["settings"]["alpha"] for one in plain] == [given, given]
        assert "alpha" not in parts[-1]["selection"]["settings"]  # the fine-tuning part balances nothing
        (sample,) = resources.vocabulary_request(section)["parts"]
        (measure,) = roles.measure_parts(section, {"delivery": "v", "part": None})
        assert sample["selection"]["settings"]["alpha"] == measure["selection"]["settings"]["alpha"] == given
    keys = {alpha: api.key(resources.corpus_request({**data, "alpha": alpha}, 4.0)) for alpha in (0.5, 0.7, 1)}
    assert len(set(keys.values())) == 3
    assert keys[0.7] == api.key(resources.corpus_request(data, 4.0))
    assert api.key(resources.vocabulary_request({**data, "alpha": 0.5})) != api.key(resources.vocabulary_request(data))


def test_two_corpora_of_one_snapshot_and_shares_hold_the_same_held_out_texts_whatever_their_sizes(cut, tmp_path):
    small = asked(cut, tmp_path, resources.corpus_request(cut.cut_data(roles=["held_out", "pretrain"]), 4.0))
    large = asked(cut, tmp_path, resources.corpus_request(cut.cut_data(total_tokens=4000, finetune_tokens=100), 4.0))
    held = [[(row["id"], row["piece"]) for row in api.items(note["key"], dock=cut.dock) if row["part"] == "held_out"]
            for note in (small, large)]
    assert held[0] and held[0] == held[1]
    assert small["key"] != large["key"]
    # one corpus, the tokens of each vocabulary: the same texts make the same tokens with the same vocabulary
    other = Tokenizer.train([f"fable {n}: der Fuchs. ".encode() * 40 for n in range(30)], vocab_size=600)
    hashes = [[one["token_sha256"] for one in tokenized.tokenized(cut.dock, note, tokenizer, vocabulary, ["held_out"])[
        "held_out"]["shards"]["plain"]] for note, tokenizer, vocabulary in (
        (small, cut.tokenizer, cut.vocabulary), (large, cut.tokenizer, cut.vocabulary), (small, other, "6" * 64))]
    assert hashes[0] == hashes[1] != hashes[2]


def test_bits_per_byte_measures_two_vocabularies_on_the_same_bytes(cut, tmp_path):
    other = Tokenizer.train([f"Geschichte {n}: der schnelle Fuchs springt. ".encode() * 40 for n in range(30)],
                            vocab_size=700)
    spec = importlib.util.spec_from_file_location("bits_per_byte_under_test", BUILT_IN / "bits_per_byte.py")
    bits_per_byte = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bits_per_byte)

    def one_nat_each(windows):
        return [{"loss": np.ones(len(window) - 1), "rank": np.ones(len(window) - 1, int),
                 "entropy": np.zeros(len(window) - 1), "top_probability": np.ones(len(window) - 1)}
                for window in windows]

    note = asked(cut, tmp_path, resources.corpus_request(cut.cut_data(total_tokens=2000), 4.0))
    found = {}
    for name, tokenizer in (("own", cut.tokenizer), ("other", other)):
        model = SimpleNamespace(config=SimpleNamespace(block_size=16, vocab_size=tokenizer.vocab_size),
                                measures=one_nat_each)
        for split in SPLITS:
            context = Context(tmp_path / "model", model, tokenizer, "cpu",
                              {"deliveries": {"corpus": {"key": note["key"]}}}, cut.dock, split=split)
            found[name, split] = bits_per_byte.run(context).data
    # the two splits together hold every byte of the same held-out texts, read in tokens of two vocabularies
    (held_out,) = [one for one in note["parts"] if one["name"] == "held_out"]
    for name in ("own", "other"):
        assert sum(found[name, split]["bytes"] for split in SPLITS) == held_out["bytes"] > 0
    for split in SPLITS:
        own, theirs = found["own", split], found["other", split]
        assert own["bytes"] == theirs["bytes"] and own["texts"] == theirs["texts"]
        if own["bytes"]:  # a held-out part of one chunk holds nothing of the other split
            assert own["tokens"] != theirs["tokens"]
            for data in (own, theirs):  # one nat a token
                assert data["figures"]["bits_per_byte"] == pytest.approx(data["tokens"] / math.log(2) / data["bytes"])


@pytest.mark.parametrize("stop", [1, 3, 5])
def test_a_job_of_parts_cut_short_goes_on_to_the_same_files(cut, tmp_path, stop):
    request = short(resources.corpus_request(cut.cut_data(), 4.0))
    docks = {name: (tmp_path / name).as_uri() for name in ("whole", "cut")}
    whole = Job(request, cut.depot.address, docks["whole"], tmp_path / "first").run()
    assert len(whole["files"]) > stop
    saved = []

    class Stop(Exception):
        pass

    def save(state):
        saved.append(state)
        if len(saved) == stop:
            raise Stop()
    dock = docks["cut"]
    with pytest.raises(Stop):
        Job(request, cut.depot.address, dock, tmp_path / "work", save=save).run()
    note = Job(request, cut.depot.address, dock, tmp_path / "work", checkpoint=saved[-1]).run()
    assert (note["id"], note["parts"]) == (whole["id"], whole["parts"])
    assert [(one["part"], one["path"], one["sha256"]) for one in note["files"]] == [
        (one["part"], one["path"], one["sha256"]) for one in whole["files"]]


def _roles_field(schema):
    """The field `roles` of an order schema, wherever it lies."""
    if isinstance(schema, dict):
        if isinstance(schema.get("properties"), dict) and "roles" in schema["properties"]:
            return schema["properties"]["roles"]
        schema = list(schema.values())
    for one in schema if isinstance(schema, list) else []:
        found = _roles_field(one)
        if found is not None:
            return found
    return None


def test_the_order_schema_names_the_roles_their_order_pretrain_and_the_default_as_wpt_corpus_does():
    # a family's size resolves to a model order, which this schema checks
    schema = files("wpt_orders") / "schemas" / "model.schema.json"
    field = _roles_field(json.loads(schema.read_text(encoding="utf-8")))
    assert field["items"]["enum"] == list(roles.ROLES) and field["contains"] == {"const": roles.PRETRAIN}
    assert f"left out: {' and '.join(roles.DEFAULT)}" in field["description"]


@pytest.mark.parametrize("named", [None, ["pretrain"], ["held_out", "pretrain"], ["pretrain", "finetune"],
                                   ["held_out", "pretrain", "finetune"]])
def test_the_order_check_refuses_a_size_of_the_finetune_part_where_wpt_corpus_does(named):
    data = {"finetune_tokens": 10, **({"roles": named} if named else {})}
    try:
        orders._finetune("an order", data, "data.")
        checked = True
    except orders.InvalidOrder:
        checked = False
    try:
        roles.names(data)
        cut = True
    except roles.Refused:
        cut = False
    assert checked == cut == ("finetune" in (named or roles.DEFAULT))


@pytest.mark.parametrize("named", [None, ["pretrain"], ["held_out", "pretrain"]])
@pytest.mark.parametrize("total", [roles.HELD_OUT_MIN_TOKENS - 1, roles.HELD_OUT_MIN_TOKENS])
def test_the_order_check_refuses_a_held_out_part_in_too_small_a_corpus_where_wpt_corpus_does(named, total):
    # the real sizes, which the tests that build corpora set smaller
    assert orders.HELD_OUT_MIN_TOKENS == roles.HELD_OUT_MIN_TOKENS == roles.HELD_OUT_BYTES == 64 * 1024 * 1024
    data = {"snapshot": "s", "total_tokens": total, **({"roles": named} if named else {})}
    try:
        orders._held_out("an order", data, "data.")
        checked = True
    except orders.InvalidOrder:
        checked = False
    try:
        roles.names(data)
        cut = True
    except roles.Refused:
        cut = False
    assert checked == cut == ("held_out" not in (named or roles.DEFAULT) or total >= roles.HELD_OUT_MIN_TOKENS)


def test_wpt_build_resources_refuses_a_held_out_part_its_corpus_is_too_small_for_before_any_request(
        built, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FREIGHT_HOME", str(tmp_path / "freight"))
    monkeypatch.setattr(roles, "HELD_OUT_MIN_TOKENS", 10**6)  # the order "d" asks for a few thousand tokens
    assert build_resources(["d:s"]) == 1
    said = bare(capsys.readouterr().err)
    assert "too small for a held-out part" in said and 'name the roles without held_out, such as ["pretrain"]' in said
    assert api.jobs() == []
