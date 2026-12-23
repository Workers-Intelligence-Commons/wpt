"""Training on a corpus made of the parts of its order (wpt_corpus.roles):
each step reads the part it names, the steps that read text windows the
pretraining one and those that read conversations the fine-tuning one; of
the held-out part only the token files the validation reads are fetched,
and the texts a model learned from never name one of its texts; a corpus
without a held-out part says its validation is on training text."""

import io
import json

import pyarrow.parquet as pq
import pytest

from depot import NewText
from dock import api as dock_api
from wpt.resources import main as build_resources
from wpt.train import main as train
from wpt_corpus import roles
import dock_files
import freight_stand_in

TALK = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                     {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]}]}
HELD_OUT = 3500  # two of the 16 stories


def part_files(note: dict, name: str, kind: str = "") -> set[str]:
    """The keys of the files of a delivery's part (of a kind, when one is given)."""
    return {one["key"] for one in note["files"] if one["path"].startswith(f"{name}/{kind}")}


def parts(note: dict) -> list[dict]:
    return note["result"]["parts"]


def items(dock: str, note: dict) -> list[dict]:
    """The rows of the items tables of every part of a corpus delivery, in order."""
    placed = {one["path"]: one for one in note["files"]}
    return [row for part in parts(note) for path in part["items_files"]
            for row in pq.read_table(io.BytesIO(dock_files.fetch(dock, placed[path]))).to_pylist()]


def credited(folder) -> list[str]:
    """The lines of the texts a model folder's CREDITS names."""
    return (folder / "CREDITS").read_text().split("\n\n", 1)[0].splitlines()


@pytest.fixture
def delivered(built, tmp_path, monkeypatch, capsys):
    """resources(name, roles, steps): writes the family name, of one size, of the snapshot "chat" (the 16 stories and two
    conversations tagged answer-as-assistant) with those roles and steps after its read-text step, asks the freight
    for its corpus through `wpt build-resources` and gives its delivery note. The vocabulary is the test one, which
    the dock holds as a delivery made elsewhere; the held-out part is HELD_OUT bytes."""
    monkeypatch.setenv("FREIGHT_HOME", str(tmp_path / "freight"))
    monkeypatch.setattr(roles, "HELD_OUT_BYTES", HELD_OUT)
    built.snapshot("chat", [NewText(kind="conversation", content=json.dumps(TALK), tags=("answer-as-assistant",))] * 2)
    freight_stand_in.deliver(built.dock, f"vocabulary-{built.vocabulary}",
                             {"vocabulary.json": built.tokenizer.to_bytes()},
                             {"sha256": built.vocabulary, "size": built.tokenizer.vocab_size})

    def resources(name, order_roles, steps=()):
        order = built.order(name, training={"stages": [{"block_size": 64, "share": 1}], "tokens_per_update": 256,
                                    "last_update": 1}, steps=steps, snapshot="chat")
        path = tmp_path / "data" / "orders" / f"{name}.json"
        family = json.loads(path.read_text())
        family["data"]["roles"] = order_roles
        path.write_text(json.dumps(family))
        capsys.readouterr()
        assert build_resources([order]) == 0
        out = capsys.readouterr().out
        return json.loads(out[out.index("\n{\n") + 1:])["corpus"]

    return resources


def test_the_held_out_part_is_validated_on_and_never_trained_on_nor_credited(trained):
    note = trained.notes["corpus"]
    assert [one["name"] for one in parts(note)] == ["held_out", "pretrain"]
    # its token files, which the read-text step's validation reads, and nothing else of it
    held_out = part_files(note, "held_out")
    assert held_out & set(trained.fetched) == part_files(note, "held_out", "plain-")
    assert part_files(note, "pretrain", "plain-") <= set(trained.fetched)  # what the read-text step read
    rows = items(trained.dock, note)
    lines = credited(trained.folder)
    for row in rows:
        named = any(line.startswith(f"{row['depot']} {row['id']}:") for line in lines)
        assert named == (row["part"] == "pretrain"), row  # the step read the whole pretraining part
    provenance = json.loads((trained.folder / "provenance.json").read_text())
    assert provenance["texts"] == sum(1 for row in rows if row["part"] == "pretrain")
    assert provenance["steps"][0]["validation"] == "held_out"
    assert "validated on held-out text" in (trained.folder / "README.md").read_text()


def test_the_conversation_step_reads_the_fine_tuning_part(built, delivered, tmp_path, monkeypatch, capsys):
    chat_step = [{"step": "answer-as-assistant"}]
    note = delivered("talks", ["held_out", "pretrain", "finetune"], chat_step)
    assert [one["name"] for one in parts(note)] == ["held_out", "pretrain", "finetune"]
    fetched = []
    for name in ("fetch", "fetch_into", "fetch_range", "stream"):
        def reading(dock, key, *args, _read=getattr(dock_api, name), **kwargs):
            fetched.append(key)
            return _read(dock, key, *args, **kwargs)
        monkeypatch.setattr(dock_api, name, reading)
    train(["talks:s", "--out", "model"])
    assert part_files(note, "finetune", "conversation-") <= set(fetched)
    assert part_files(note, "held_out") & set(fetched) == part_files(note, "held_out", "plain-")
    provenance = json.loads((tmp_path / "model" / "provenance.json").read_text())
    assert provenance["steps"][1]["learned"]["conversation"] == 2
    talks = [row for row in items(built.dock, note) if row["kind"] == "conversation"]
    assert {row["part"] for row in talks} == {"finetune"}
    assert all(any(line.startswith(f"{row['depot']} {row['id']}:") for line in credited(tmp_path / "model"))
               for row in talks)
    # the same step, its order's corpus without a fine-tuning part: the step names the part it lacks
    delivered("plain", ["held_out", "pretrain"], chat_step)
    with pytest.raises(SystemExit) as stopped:
        train(["plain:s", "--out", "other"])
    assert stopped.value.code == 2
    assert ("step 2 answer-as-assistant: the step reads the part finetune of the corpus, which holds the parts "
            "pretrain") in capsys.readouterr().err


def test_a_corpus_without_a_held_out_part_validates_on_training_text(built, delivered, tmp_path):
    note = delivered("whole", ["pretrain"])
    assert [one["name"] for one in parts(note)] == ["pretrain"]
    train(["whole:s", note["id"], "--out", "model"])
    provenance = json.loads((tmp_path / "model" / "provenance.json").read_text())
    assert provenance["corpus"]["id"] == note["id"]
    assert provenance["texts"] == parts(note)[0]["items"]["kinds"]["plain"]  # every story: none held out
    # nothing held out to validate on: the record and the card say the validation loss is on training text
    assert provenance["steps"][0]["validation"] == "training"
    assert "validated on training text" in (tmp_path / "model" / "README.md").read_text()
    run = built.records("wpt train")[-1]
    assert any("validation on windows of the training tokens" in event.get("text", "") for event in run.events)


@pytest.mark.parametrize("given", [False, True], ids=["by-the-order", "by-its-id"])
def test_a_corpus_search_lists_the_dock_s_deliveries_once(built, delivered, tmp_path, monkeypatch, given):
    # each listing reads every delivery's note, one request each: the vocabulary's key and the corpus share one
    from freight import api
    from wpt.train import find_corpus, load_data
    note = delivered("whole", ["pretrain"])
    data = load_data("whole:s")
    listed, real = [], api.deliveries_on

    def counted(**asked):
        listed.append(asked)
        return real(**asked)

    monkeypatch.setattr(api, "deliveries_on", counted)
    assert find_corpus(built.dock, note["id"] if given else None, data)["id"] == note["id"]
    assert len(listed) == 1
