"""An order's vocabulary and corpus, asked of the freight by `wpt
build-resources` and trained on by `wpt train` (wpt.resources): the
vocabulary named by its sha256, a delivery the dock holds, or learned for
the order; the keys worked out from the order and the dock; what the
model folder keeps of both deliveries; a corpus delivery given by its id
or key, as `wpt manager` gives it; a run of `wpt build-resources` that
finds a job of its key already queued; and a corpus delivery an erasure
reached, which training refuses."""

import hashlib
import json

import pytest

from wpt_services import dock as dock_api
from wpt import resources
from wpt.resources import main as build_resources
from wpt.train import main as train
from wpt_corpus import jobs
from wpt_model import load_tokenizer
from wpt_services import freight as api
from wpt_utils.lines import bare
from wpt_utils.programs import repository
import freight_stand_in
from wpt import wheels
from wpt_corpus.code import code, imported
from before_contract import as_texts


def tokens_of(dock: str, corpus: dict) -> list[str]:
    """The keys of the cache's token files made of the corpus delivery."""
    named = [one["key"].rpartition("/")[0] for one in dock_api.find(dock, "cache/tokens/")
             if one["key"].endswith("/tokens.json")
             and dock_api.get_json(dock, one["key"]).get("delivery") == corpus["id"]]
    return [one["key"] for one in dock_api.find(dock, "cache/tokens/") if one["key"].rpartition("/")[0] in named]


def order(tmp_path, name="d") -> dict:
    return json.loads((tmp_path / "data" / "orders" / f"{name}.json").read_text())


def learn(tmp_path, sample_bytes=10**6, name="d") -> dict:
    """Rewrite the family so it learns its vocabulary, of the size it names, on sample_bytes bytes: its data."""
    path = tmp_path / "data" / "orders" / f"{name}.json"
    document = json.loads(path.read_text())
    document["data"]["vocabulary"] = {"size": document["data"]["vocabulary"]["size"], "sample_bytes": sample_bytes}
    path.write_text(json.dumps(document))
    return document["data"]


def printed_notes(out: str) -> dict:
    return json.loads(out[out.index("\n{\n") + 1:])  # printed last, after the lines of the jobs


@pytest.mark.parametrize("trained", ["named", "learned"], indirect=True)
def test_a_model_trains_from_an_order_whose_vocabulary_is_named_by_its_sha256_or_learned(trained, tmp_path):
    data = order(tmp_path)["data"]
    vocabulary, corpus = trained.notes["vocabulary"], trained.notes["corpus"]
    # the keys come from the order and the dock's notes (the vocabulary named by its sha256, the measure)
    assert vocabulary["key"] == resources.vocabulary_key(data, trained.dock)
    assert corpus["key"] == resources.corpus_note(data, trained.dock, resources.bytes_per_token(data, trained.dock))["key"]
    # the wheels the freight installed for each job are on the dock, and no other package of WPT goes with it
    kept = json.loads(dock_api.fetch(trained.dock, corpus["code"]["key"], corpus["code"]["sha256"]))
    assert kept["packages"] == wheels.named(imported(code(jobs.CORPUS)), trained.dock)
    assert corpus["request"]["code"]["entry"] == jobs.CORPUS and corpus["inputs"] == {}  # no vocabulary
    # each note the command's requests made says the checkout they were sent from
    assert corpus["origin"] == repository() and corpus["origin"]["repository_commit"] is not None
    # the corpus is sized at the bytes per token of the vocabulary: its own measure when the freight learned it,
    # else the measure the freight made of it on the snapshot's plain texts
    ratio = resources.bytes_per_token(data, trained.dock)
    if "sha256" in data["vocabulary"]:
        measure = trained.notes["measure"]
        assert measure["inputs"] == {"vocabulary": vocabulary["key"]} and vocabulary["key"] == freight_stand_in.elsewhere(trained.vocabulary)
        assert ratio == measure["result"]["bytes_per_token"] and measure["result"]["sha256"] == trained.vocabulary
    else:  # learned from every story, as the order's sample of bytes allows
        assert "measure" not in trained.notes and ratio == vocabulary["result"]["bytes_per_token"]
        assert vocabulary["request"]["code"]["entry"] == jobs.VOCABULARY
        assert vocabulary["request"]["settings"]["bytes"] == data["vocabulary"]["sample_bytes"]
        assert vocabulary["result"]["selection"]["texts"] == 16
    assert 1 < ratio < 10
    (pretrain,) = [one for one in corpus["request"]["settings"]["parts"] if one["name"] == "pretrain"]
    assert pretrain["tokens"] == data["total_tokens"] and pretrain["bytes"] >= data["total_tokens"] * ratio
    # the model reads the vocabulary of the delivery, and its folder names both deliveries
    assert hashlib.sha256(load_tokenizer(trained.folder)).hexdigest() == resources.vocabulary_result(vocabulary)["sha256"]
    provenance = json.loads((trained.folder / "provenance.json").read_text())
    assert provenance["data"] == data
    assert {role: (one["key"], one["id"]) for role, one in provenance["deliveries"].items()} == {
        "vocabulary": (vocabulary["key"], vocabulary["id"]), "corpus": (corpus["key"], corpus["id"])}
    assert provenance["deliveries"]["corpus"]["code"] == corpus["request"]["code"]
    assert (provenance["corpus"]["id"], provenance["corpus"]["delivery"]) == (corpus["id"], corpus["key"])
    # every story but the two of the held-out part (conftest.HELD_OUT), which no training reads
    assert len((trained.folder / "CREDITS").read_text().split("\n\n", 1)[0].splitlines()) == 14
    assert f"delivery `{corpus['key']}`" in (trained.folder / "README.md").read_text()


def test_a_corpus_delivery_an_erasure_reached_is_refused_and_says_to_build_on_a_newer_snapshot(trained, capsys):
    # the freight writes the erasure into the note and deletes the delivery's files; training reads none of it
    corpus = trained.notes["corpus"]
    assert tokens_of(trained.dock, corpus)  # training made its tokens
    note = api.delivery(corpus["key"], dock=trained.dock)
    dock_api.put_json(trained.dock, f"deliveries/{corpus['key']}/delivery.json",
                      {**note, "erasures": [{"id": "erasure-1", "found": "2026-12-02T00:00:00+00:00"}]})
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        train(["d:s", "--out", "again"])
    said = bare(capsys.readouterr().err)
    assert refused.value.code == 2 and f"corpus delivery {corpus['key']} of the order was reached by the erasures " \
                                       "erasure-1" in said
    assert "newer snapshot" in said and "wpt build-resources" in said
    assert tokens_of(trained.dock, corpus) == []  # its tokens hold its texts: they go too


def test_an_order_naming_a_vocabulary_the_dock_does_not_hold_makes_no_request(built, freight, capsys):
    assert build_resources(["d:s"]) == 1
    said = bare(capsys.readouterr().err)
    assert f"the dock holds no vocabulary {built.vocabulary}" in said and "let the order learn" in said
    assert api.jobs(freight) == []
    with pytest.raises(SystemExit) as refused:  # the corpus the depot built of every token is not of its size
        train(["d:s", "--out", "model"])
    said = bare(capsys.readouterr().err)
    assert refused.value.code == 2 and f"no vocabulary {built.vocabulary}" in said
    assert "run `wpt build-resources FAMILY:SIZE`" in said


@pytest.mark.parametrize("trained", ["learned"], indirect=True)
def test_wpt_train_given_a_corpus_delivery_by_its_id_or_key_trains_on_it_when_it_is_the_order_s(trained, tmp_path,
                                                                                                  capsys):
    # wpt manager hands the corpus's id to wpt train on the machine it rents
    corpus = trained.notes["corpus"]
    for given, out in ((corpus["id"][:16], "by-id"), (corpus["key"][:16], "by-key")):
        train(["d:s", given, "--out", out])
        assert json.loads((tmp_path / out / "provenance.json").read_text())["corpus"]["id"] == corpus["id"]
    capsys.readouterr()
    learn(tmp_path, sample_bytes=10**5)  # another vocabulary, which the dock does not hold: no tokens to make
    with pytest.raises(SystemExit) as refused:
        train(["d:s", corpus["id"][:16], "--out", "other"])
    said = bare(capsys.readouterr().err)
    assert refused.value.code == 2 and "the dock holds no vocabulary delivery" in said


@pytest.mark.parametrize("trained", ["learned"], indirect=True)
def test_wpt_train_reads_a_corpus_of_texts_made_before_the_freight_s_contract_read_only(trained, tmp_path, capsys):
    # a corpus delivery the freight made before its current contract has no read log; training still reads it when
    # named, and learns from the same texts as from the same corpus made today
    corpus, old = trained.notes["corpus"], "c" * 64
    dock_api.put_json(trained.dock, f"deliveries/{old}/delivery.json", as_texts(corpus, old))
    train(["d:s", old[:16], "--out", "old"])
    provenance = json.loads((tmp_path / "old" / "provenance.json").read_text())
    assert provenance["corpus"]["delivery"] == old
    assert [one["name"] for one in provenance["deliveries"]["corpus"]["parts"]] == ["held_out", "pretrain"]
    assert (tmp_path / "old" / "CREDITS").read_text() == (trained.folder / "CREDITS").read_text()
    stale = "d" * 64  # one the freight of then marked stale is refused
    dock_api.put_json(trained.dock, f"deliveries/{stale}/delivery.json",
                      {**as_texts(corpus, stale), "stale": {"erasures": ["erasure-1"]}})
    capsys.readouterr()
    with pytest.raises(SystemExit):
        train(["d:s", stale[:16], "--out", "stale"])
    assert "is stale: the depot carried out the erasures erasure-1" in bare(capsys.readouterr().err)
    assert not (tmp_path / "stale").exists()


def test_wpt_build_resources_waits_for_a_job_of_its_key_already_queued(built, freight, tmp_path, capsys):
    # a run stopped while its job was queued or running leaves that job; the freight refuses the next run's request
    # for that key (Busy), which waits for the job left instead
    request = resources.vocabulary_request(learn(tmp_path))
    packages = wheels.made(imported(request["code"]), built.dock)
    left = api.request(freight, {**request, "code": {**request["code"], "packages": packages}})
    assert left["state"] in ("queued", "running")
    assert build_resources(["d:s"]) == 0
    said = capsys.readouterr()
    assert printed_notes(said.out)["vocabulary"]["key"] == left["key"]
    assert f"vocabulary: job {left['id']} " in bare(said.out)
    assert sum(one["key"] == left["key"] for one in api.jobs(freight)) == 1


def as_before_the_wheels(dock: str, note: dict) -> str:
    """The delivery of that note put back as the freight of before wrote it, which a job named no wheel to: under the
    key of then, its code.json without packages. Its key."""
    held = json.loads(dock_api.fetch(dock, note["code"]["key"], note["code"]["sha256"]))
    held.pop("packages", None)
    asked = {**note["request"], "code": held}
    key = api.key(asked)
    code_file = dock_api.put(dock, f"deliveries/{key}/code.json", json.dumps(held).encode())
    dock_api.put_json(dock, f"deliveries/{key}/delivery.json",
                      {**{name: value for name, value in note.items() if name != "record_sha256"}, "key": key,
                       "code": code_file, "request": {**note["request"], "code": {
                           "entry": held["entry"], "sha256": api.code_digest(held)}}})
    dock_api.delete(dock, f"deliveries/{note['key']}/delivery.json")
    return key


@pytest.mark.parametrize("trained", ["learned"], indirect=True)
def test_the_vocabulary_and_the_corpus_made_before_requests_named_wheels_are_found_and_trained_on(
        trained, serve_freight, tmp_path, capsys):
    vocabulary, corpus = (as_before_the_wheels(trained.dock, trained.notes[one]) for one in ("vocabulary", "corpus"))
    assert vocabulary != trained.notes["vocabulary"]["key"] and corpus != trained.notes["corpus"]["key"]
    # training needs no freight to find them
    train(["d:s", "--out", "again"])
    provenance = json.loads((tmp_path / "again" / "provenance.json").read_text())
    assert {role: one["key"] for role, one in provenance["deliveries"].items()} == {
        "vocabulary": vocabulary, "corpus": corpus}
    # and asking for them again makes nothing
    freight = serve_freight(tmp_path / "freight-again")
    capsys.readouterr()
    assert build_resources(["d:s"]) == 0
    notes = printed_notes(capsys.readouterr().out)
    assert (notes["vocabulary"]["key"], notes["corpus"]["key"]) == (vocabulary, corpus)
    assert api.jobs(freight) == []


def test_a_vocabulary_named_by_its_sha256_is_a_delivery_of_it_one_with_a_read_log_first(built, tmp_path):
    data = order(tmp_path)["data"]
    assert resources.vocabulary_key(data, built.dock) is None
    file = {"vocabulary.json": built.tokenizer.to_bytes()}
    result = {"sha256": built.vocabulary, "size": built.tokenizer.vocab_size}
    made = freight_stand_in.deliver(built.dock, "b-made", file, result)
    old = {**made, "key": "a-old", "id": "old"}
    old.pop("reads")  # a delivery made before the freight kept read logs
    dock_api.put_json(built.dock, "deliveries/a-old/delivery.json", old)
    assert resources.vocabulary_key(data, built.dock) == "b-made"
    reached = {**made, "erasures": [{"id": "erasure-1"}]}
    dock_api.put_json(built.dock, "deliveries/b-made/delivery.json", reached)
    assert resources.vocabulary_key(data, built.dock) == "a-old"  # the only one no erasure reached
    assert resources.label(made).startswith(f"vocabulary {built.tokenizer.vocab_size:,}")
    # before the contract, a note's erasures were those carried out before it was made; stale or deleted marked
    # the ones an erasure reached
    dock_api.put_json(built.dock, "deliveries/a-old/delivery.json", {**old, "erasures": ["e-before"]})
    assert resources.vocabulary_key(data, built.dock) == "a-old"
    for mark, said in (("stale", {"erasures": ["e-2"]}), ("deleted", {"at": "2026-01-01"})):
        dock_api.put_json(built.dock, "deliveries/a-old/delivery.json", {**old, mark: said})
        assert resources.vocabulary_key(data, built.dock) is None
        assert resources.reached({**old, mark: said}) == (["e-2"] if mark == "stale" else ["deleted"])
