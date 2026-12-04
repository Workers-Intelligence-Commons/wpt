"""Shared setup for the app's tests: a corpus built from a snapshot of a
depot of 16 plain texts, and a tiny model trained through wpt train on the
corpus the freight delivers for the same order, trained once per test
process and copied for each test. Test files
reach them as fixtures (they cannot import this file under
--import-mode=importlib). The freight is a stand-in built to its contract
(support/freight_stand_in.py), which runs each job's code in a process of
its own."""

import copy
import hashlib
import io
import json
import secrets
import shutil
import socket
from contextlib import redirect_stdout
from dataclasses import replace
from types import SimpleNamespace

import pytest

from depot import About, Declaration, Depot, NewText
from wpt_corpus import corpora, roles
from depot.errors import NotFound
from corpus_build import build
import freight_stand_in
from dock import api as dock_api
from wpt_tokenizer import Tokenizer
from wpt.resources import main as build_resources
from wpt.train import main as train

ME = Declaration("Ada Writer", "ada@example.org", True)
LICENSE = ("MIT", "MIT License", "Copyright (c) 2026 Ada Writer\n\nPermission is hereby granted, free of charge, to "
           "any person.\n")
NOTICE = "Fox Stories, copyright (c) 2026 Ada Writer"
TAG = "en"  # every test text's tag, and the orders' one share
TOKENIZER = "t"  # the tokenizer recipe every test corpus names as its vocabulary's
VOCAB_SIZE = 556


TINY_MODEL = {"window_layers": 1, "sparse_groups": 1, "sparse_layers": 1, "d_model": 16, "attention_heads": 2,
              "attention_head_dim": 64, "n_experts": 4, "top_k": 2, "expert_width": 8, "latent_width": 8,
              "shared_width": 16, "engram_layers": [2], "engram_order": 3, "engram_heads": 2, "engram_dim": 4,
              "engram_table_size": 31, "residual_groups": 3, "loops": 0}
# the read-text step of the order "d:s": the optimizer, its settings, the step's text windows (updates of 4 windows
# of 16 tokens over the size's tokens, the step cut after its first update), an evaluation every 2 updates, the
# order's seed
ONE_STEP = {"optimizer": "by-part", "settings": {}, "stages": [{"block_size": 16, "share": 1}],
            "tokens_per_update": 64, "last_update": 1, "eval_tokens": 128, "eval_batches": 20, "seed": 1337}
SIZE = "s"  # the one size of every family the tests write
TEXT_WINDOWS = ("stages", "tokens_per_update", "last_update", "eval_tokens", "eval_batches")


def one_stage(updates, block_size=16, batch_size=4):
    """The text windows of a read-text step of `updates` updates of batch_size windows of block_size tokens: the
    size's schedule in updates of that many tokens, cut after `updates` of them."""
    return {"stages": [{"block_size": block_size, "share": 1}], "tokens_per_update": block_size * batch_size,
            "last_update": updates}
# the drafter of every order here, as small and short as still trains and calibrates one; a run trains it at its
# end only in a test marked drafter, and for trained
TINY_DRAFTER = {"epochs": 1, "prompts": 4, "prompt_tokens": 8, "answer_tokens": 8, "batch": 2, "anchors": 4,
                "held_out": 0.25}


# the fixed texts every test repository holds (data/eval-texts/<set>/<file>): a few short texts of each set, in
# their files' shapes (a line separator, U+2028, inside a text, which JSON leaves as it is); the depot's
# licenses.jsonl is not a file of texts
FIXED_TEXTS = {
    "depot": {
        "texts.jsonl": [
            {"id": "wic-1", "domain": "books", "language": "en", "license": "CC0-1.0",
             "text": "Chapter one. The fox ran over the hill and the dog slept by the fire.\r\n"},
            {"id": "wic-2", "domain": "code", "language": "en", "license": "CC0-1.0",
             "text": "def lazy(dog):\n    return dog.sleeps()\n"},
            {"id": "wic-3", "domain": "books", "language": "fr", "license": "CC0-1.0",
             "text": "Le renard brun saute par-dessus le chien paresseux, à l'aube."}],
        "licenses.jsonl": [{"id": "CC0-1.0", "name": "Creative Commons Zero v1.0 Universal", "text": "No rights."}]},
    "written": {
        "en.jsonl": [
            {"id": "en-0001", "language": "English", "kind": "story", "title": "The fox",
             "text": "The quick brown fox came back at dusk, and the lazy dog did not wake."},
            {"id": "en-0003", "language": "English", "kind": "letter", "title": "Dear dog",
             "text": "Dear dog,\n\nI jumped over you again today.\u2028Sorry.\n\nThe fox"}],
        "zh.jsonl": [
            {"id": "zh-0001", "language": "Chinese", "kind": "story", "title": "狐狸",
             "text": "敏捷的棕色狐狸跳过了懒狗。"}]},
}


def write_fixed_texts(root, sets=FIXED_TEXTS):
    """Write the fixed texts sets ({set: {file: rows}}) into the repository at root, in place of any there."""
    for name, files in sets.items():
        folder = root / "data" / "eval-texts" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for file, rows in files.items():
            (folder / file).write_text("".join(json.dumps(one, ensure_ascii=False) + "\n" for one in rows),
                                       encoding="utf-8")


@pytest.fixture
def fixed_texts():
    """write_fixed_texts, to give the test repository other fixed texts: write(root, sets)."""
    return write_fixed_texts


def pytest_configure(config):
    config.addinivalue_line("markers", "drafter: the test's runs of wpt train end by training the drafter, as "
                                       "outside the tests; unmarked, built and trained set WPT_DRAFTER=0")


def _drafter(request) -> bool:
    """Whether the test's runs of wpt train train the drafter: only when the test is marked drafter."""
    return request.node.get_closest_marker("drafter") is not None


@pytest.fixture(autouse=True)
def freight(monkeypatch):
    """The stand-in that answers freight.api's calls in this test (freight_stand_in.StandIn)."""
    return freight_stand_in.install(monkeypatch)


@pytest.fixture
def built(request, tmp_path, monkeypatch):
    """A corpus of a depot's snapshot "d": 16 plain texts. The working folder tmp_path is the
    repository, the dock is DOCK and the depot DEPOT. Gives dock, depot (the Depot),
    corpus_id (the corpus of every token of "d", which the order "d:s", a tiny model
    trained one step, names), tokenizer (the vocabulary every corpus here is built with), records(command) (the record folders of that
    command's runs, oldest first), notice (the texts' notice), vocabulary
    (the sha256 of the vocabulary every corpus here is built with),
    data(name, size) (the data section of an order of the snapshot name at
    that size, as order writes it),
    order(name, model=..., training=..., drafter=..., steps=...,
    snapshot="d"), which writes the family `name` of one size, SIZE, every
    setting common, of that snapshot (its data section: the depot by its
    name, the snapshot's change and digest, the one share TAG, the
    vocabulary, and as total_tokens the tokens of plain text of the
    snapshot's corpus of every token, 3000 before one is built), with
    those changes to "d" (training: to ONE_STEP, its read-text step;
    steps: the entries that follow it), and returns the order NAME:SIZE,
    write(name, family), which writes data/orders/<name>.json,
    snapshot(label, items=()), which adds the items (NewText, licensed
    MIT and tagged TAG unless they say otherwise) to the depot, admitted,
    makes a snapshot of every admitted text that the test calls label (the
    depot names it by the time it is made; names[label] is that name),
    builds its corpus of every token and returns its id, and sized(label,
    size, url=None), which builds the corpus of the snapshot label at that
    size, its record naming the depot by url (default: its name), and
    returns its record. Every corpus made of parts here has a held-out
    part of HELD_OUT bytes and takes it whatever its total_tokens: the
    sizes wpt_corpus.roles sets for real corpora would hold every text of
    these small depots (the least total_tokens a held-out part needs has
    a test of its own). The test's runs of wpt train end without training
    the drafter (WPT_DRAFTER=0), a few seconds each, unless the test is
    marked drafter. The repository holds the fixed texts FIXED_TEXTS."""
    return _built(tmp_path, monkeypatch, drafter=_drafter(request))


def _built(tmp_path, monkeypatch, kept=None, drafter=False):
    """What built gives, in the folder tmp_path: made there or, with kept
    (what this gave in another folder, whose files tmp_path now holds a
    copy of), opened from that copy; its runs of wpt train train the
    drafter only when drafter says so."""
    monkeypatch.setattr(roles, "HELD_OUT_BYTES", HELD_OUT)
    monkeypatch.setattr(roles, "HELD_OUT_MIN_TOKENS", 0)
    dock = (tmp_path / "dock").as_uri()
    stories = [f"story {i}: the quick brown fox jumps over the lazy dog. " * 30 for i in range(16)]
    if kept is None:
        depot = Depot.new(str(tmp_path / "depot"), About("fox", "Ada Writer", "ada@example.org"))
        depot.add_license(*LICENSE)
        tokenizer = Tokenizer.train([story.encode() for story in stories], vocab_size=VOCAB_SIZE)
    else:
        depot, tokenizer = Depot.open(str(tmp_path / "depot")), kept.tokenizer
    vocabulary = {"sha256": hashlib.sha256(tokenizer.to_bytes()).hexdigest(), "size": tokenizer.vocab_size}

    # the name the depot gave each snapshot, by the label the test calls it
    names = {} if kept is None else dict(kept.names)

    def data_of(label, size):
        """The data section of an order of the snapshot label at that size."""
        name = names.get(label, label)
        try:
            snapshot = depot.snapshot(name)
        except NotFound:  # an order of a snapshot not made: its change and digest are not known
            snapshot = {"at_change": 0, "digest": ""}
        return {"depot": depot.name(), "snapshot": name, "change": snapshot["at_change"],
                "digest": snapshot["digest"], "shares": [{"tag": TAG, "share": 1.0}], "total_tokens": size,
                "vocabulary": vocabulary}

    def sized(label, size, url=None) -> dict:
        snapshot = depot.snapshot(names[label])
        return build(depot, snapshot["id"], data_of(label, size), dock, tokenizer, address=url or depot.name(),
                     order=label, tokenizer_recipe=TOKENIZER, tokenizer_version=1, log=lambda *_: None)

    def write(name, document):
        path = tmp_path / "data" / "orders" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document))
        return name

    def snapshot(label, items=()):
        items = [replace(item, licenses=item.licenses or (LICENSE[0],), tags=item.tags or (TAG,)) for item in items]
        if items:
            added = depot.add(items, ME)
            depot.decide("admitted", f"id IN ({', '.join(repr(one) for one in added)})", ME)
        names[label] = depot.create_snapshot()["name"]
        return sized(label, None)["id"]

    def order(name="d", model=None, training=None, drafter=None, steps=(), snapshot="d"):
        text = {**ONE_STEP, **(training or {})}
        whole = next((one for one in corpora.records(dock)
                      if one.get("snapshot", {}).get("name") == names.get(snapshot, snapshot)
                      and one["max_tokens"] is None), None)
        total = whole["total_tokens"] if whole else 3000
        read_text = {"step": "read-text", "optimizer": {"name": text["optimizer"], "settings": text["settings"]},
                     "settings": {key: text[key] for key in TEXT_WINDOWS if key in text}}
        write(name, {"data": data_of(snapshot, total), "model": {**TINY_MODEL, **(model or {})}, "seed": text["seed"],
                     "steps": [read_text, *steps], "drafter": {**TINY_DRAFTER, **(drafter or {})},
                     "sizes": {"columns": ["size"], "rows": [[SIZE]]}})
        return f"{name}:{SIZE}"

    if kept is None:
        corpus_id = snapshot("d", [NewText(text=story, notice=NOTICE) for story in stories])
        order()
        write_fixed_texts(tmp_path)
    else:
        corpus_id = kept.corpus_id
    monkeypatch.setenv("DOCK", dock)  # where each command run also writes its record
    monkeypatch.setenv("DEPOT", depot.address)  # the depot the orders name (by its name: it has no public address)
    monkeypatch.delenv("DEPOT_URL", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)  # no live backend, whatever this machine sets
    monkeypatch.setenv("WPT_MAX_RESTARTS", "0")  # wpt train runs in the test's own process, unless a test says
    monkeypatch.setenv("WPT_DRAFTER", "1" if drafter else "0")
    monkeypatch.chdir(tmp_path)

    def records(command):
        found = []
        for folder in dock_api.record_folders(dock):
            start = json.loads(dock_api.read_record(dock, folder, "start.json"))
            if start["command"] == command:
                found.append(SimpleNamespace(
                    folder=folder, start=start, ids=json.loads(dock_api.read_record(dock, folder, "ids.json")),
                    events=[json.loads(line) for line in
                            dock_api.read_record(dock, folder, "events.jsonl").splitlines()],
                    end=json.loads(dock_api.read_record(dock, folder, "end.json"))
                    if "end.json" in dock_api.record_files(dock, folder) else None))
        return sorted(found, key=lambda run: run.start["started"])

    return SimpleNamespace(dock=dock, depot=depot, corpus_id=corpus_id, notice=NOTICE, order=order, write=write,
                           records=records, snapshot=snapshot, sized=sized, vocabulary=vocabulary["sha256"],
                           tokenizer=tokenizer, data=data_of, names=names)


@pytest.fixture
def worker_port():
    """Gives a port for a gpu worker that meets others on the port after its
    own: an even one below the range
    the system takes the ports of its connections from, since a port there
    stays taken for a minute after a connection that used it, and PyTorch
    cannot listen on it. Even, so one worker's port is never another's next."""
    def free() -> int:
        while True:
            port = 20000 + 2 * secrets.randbelow(6000)
            try:
                with socket.socket() as first, socket.socket() as second:
                    first.bind(("127.0.0.1", port))
                    second.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port

    return free


LEARNED = {"size": VOCAB_SIZE, "sample_bytes": 10**6}  # every byte of the 16 stories
HELD_OUT = 3500  # the held-out part's bytes in the app's tests: two of the 16 stories


@pytest.fixture(scope="session")
def _trained_once(tmp_path_factory):
    """made(form): (the folder that holds what trained gives, what built gave
    there, the two delivery notes, the keys wpt train fetched) for that form
    of the order's vocabulary, made the first time this test process asks
    for it."""
    made = {}

    def make(form):
        if form not in made:
            root = tmp_path_factory.mktemp(f"trained-{form}")
            with pytest.MonkeyPatch.context() as monkeypatch:
                freight_stand_in.install(monkeypatch)
                monkeypatch.setenv("FREIGHT_HOME", str(root / "freight"))
                built = _built(root, monkeypatch)
                made[form] = (root, built, *_train(built, root, monkeypatch, form))
            dock_api._forget_opened()
        return made[form]

    return make


def _train(built, root, monkeypatch, form) -> tuple[dict, list[str]]:
    """(the delivery notes, the keys fetched): the model of the order "d:s"
    trained into root/model as trained says, from built in root."""
    if form == "named":
        freight_stand_in.deliver(built.dock, f"vocabulary-{built.vocabulary}",
                                 {"vocabulary.json": built.tokenizer.to_bytes()},
                                 {"sha256": built.vocabulary, "size": built.tokenizer.vocab_size,
                                  "tokenizer_version": json.loads(built.tokenizer.to_bytes())["tokenizer_version"]})
    else:
        path = root / "data" / "orders" / "d.json"
        order = json.loads(path.read_text())
        order["data"]["vocabulary"] = LEARNED
        path.write_text(json.dumps(order))
    printed = io.StringIO()
    with redirect_stdout(printed):
        assert build_resources([f"d:{SIZE}"]) == 0
    out = printed.getvalue()
    notes = json.loads(out[out.index("\n{\n") + 1:])  # printed last, after the lines of the jobs
    fetched = []
    for name in ("fetch", "fetch_into", "fetch_range", "stream"):
        def reading(dock, key, *args, _read=getattr(dock_api, name), **kwargs):
            fetched.append(key)
            return _read(dock, key, *args, **kwargs)
        monkeypatch.setattr(dock_api, name, reading)
    train([f"d:{SIZE}", "--out", "model", "--drafter"])  # a whole model folder, its drafter included
    return notes, fetched


@pytest.fixture(params=["named"])
def trained(request, tmp_path, monkeypatch, _trained_once):
    """tmp_path/model, trained by the order "d:s" on deliveries of the freight
    (its home FREIGHT_HOME, tmp_path/freight), as a person makes it:
    `wpt build-resources d:s`, then `wpt train d:s`, its drafter included
    (the test's own runs of wpt train train none unless the test is marked
    drafter, as with built). By default ("named") the
    order names its vocabulary by its sha256, the test vocabulary, which
    the dock holds as the delivery `vocabulary-<sha256>`, made elsewhere
    (freight_stand_in.deliver), with no measure of its own; with the parameter "learned"
    (indirect), the order learns its vocabulary of VOCAB_SIZE entries from
    the stories instead (LEARNED). The order's corpus has the default roles,
    its held-out part HELD_OUT bytes. Gives what built gives, folder,
    notes (the delivery notes `wpt build-resources` printed: the
    vocabulary, the measure of a vocabulary named by its sha256, the corpus),
    corpus_id, the corpus delivery's id, and fetched, the keys of every
    file `wpt train` fetched from the dock. Each form is trained once per
    test process, and each test gets a copy of everything it made (the
    depot, the dock, the freight's home, the orders and the model), so a
    test changes none of what another reads."""
    root, kept, notes, fetched = _trained_once(request.param)
    shutil.copytree(root, tmp_path, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*-shm"))
    built = _built(tmp_path, monkeypatch, kept, drafter=_drafter(request))
    monkeypatch.setenv("FREIGHT_HOME", str(tmp_path / "freight"))
    return SimpleNamespace(**{**vars(built), "corpus_id": notes["corpus"]["id"]}, folder=tmp_path / "model",
                           notes=copy.deepcopy(notes), fetched=list(fetched))


@pytest.fixture
def s3(tmp_path, monkeypatch):
    """An S3 dock that DOCK now names (moto answers its requests inside
    the test process).
    Gives dock, copy(local), which puts a local dock's files into it, its
    run records left out (the built corpus, for a command that reads it),
    and refuse(marker), after which the bucket refuses every group of
    record lines that holds marker: once such a line is added, every send
    of the lines held back fails, as it would on S3, where they stay held
    back."""
    import boto3
    from moto import mock_aws

    for name, value in {"DOCK_ACCESS_KEY_ID": "test", "DOCK_SECRET_ACCESS_KEY": "test", "AWS_DEFAULT_REGION": "us-east-1",
                        "XDG_CACHE_HOME": str(tmp_path / "cache"), "LOCALAPPDATA": str(tmp_path / "cache")}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    with mock_aws():
        boto3.client("s3").create_bucket(Bucket="wpt-test")
        dock = "s3://wpt-test/dock"
        monkeypatch.setenv("DOCK", dock)

        def copy(local):
            for found in dock_api.find(local, ""):
                if not found["key"].startswith("runs/"):
                    dock_api.put(dock, found["key"], dock_api.stream(local, found["key"]))

        def refuse(marker):
            append, flush, held = dock_api.append_record, dock_api.flush_records, []

            def appending(url, run, name, data):
                append(url, run, name, data)
                if url == dock and marker in data:
                    held.append(name)

            def refusing(url):
                if url == dock and held:
                    raise OSError("the bucket refused the request")
                flush(url)

            monkeypatch.setattr(dock_api, "append_record", appending)
            monkeypatch.setattr(dock_api, "flush_records", refusing)

        yield SimpleNamespace(dock=dock, copy=copy, refuse=refuse)
