"""An order that starts from a trained model (its `start`; docs/training.md,
"Starting from a model"): what wpt train finds and checks, the steps it runs
from the start's weights, and what the new folder says of the start."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

import wpt.train
from depot import NewText
from wpt.models import keep_model, put_model
from wpt.train import start as starts
from wpt.train import main as train
from wpt.train.notice import START_HEADING, texts, with_start
from wpt_model import PARTS
from wpt_training import load_step
from wic_utils.files import sha256_file

TALKS = [{"messages": [{"role": "user", "content": [{"type": "text", "text": f"Hi number {number}"}]},
                       {"role": "assistant", "content": [{"type": "text", "text": f"Hello {number}"}]}]}
         for number in range(3)]


def from_trained(trained, name, steps, model=None, snapshot="d") -> str:
    """The family `name` of one size: the family "d" of the model `trained` made, starting from that model, with
    those steps, of that snapshot and, given, other model numbers; its order's name."""
    family = json.loads((trained.folder.parent / "data" / "orders" / "d.json").read_text())
    family["data"] = trained.data(snapshot, family["data"]["total_tokens"])
    sha256 = sha256_file(trained.folder / "model.safetensors")
    family.update(start={"model": "base", "sha256": sha256}, steps=steps)
    family["model"].update(model or {})
    trained.write(name, family)
    return f"{name}:s"


@pytest.mark.drafter  # the fine-tuned model trains its drafter from the conversations
def test_a_run_from_a_start_model_trains_only_its_steps_from_the_start_s_weights(trained, tmp_path, capsys):
    # an order with a start runs its own steps alone, from the start's weights: at a learning rate of 0 its one
    # step leaves them as they are; the folder's provenance, CREDITS, NOTICE and card name the start and carry
    # the texts it learned from; its drafter is trained as every run's, on the conversations the step read
    corpus = trained.snapshot("chat", [NewText(kind="conversation", content=json.dumps(talk),
                                               tags=("answer-as-assistant",)) for talk in TALKS])
    # a context of 64 tokens, which a conversation fits (the model was trained on windows of 16): no weight
    # depends on it
    config = json.loads((trained.folder / "config.json").read_text())
    (trained.folder / "config.json").write_text(json.dumps({**config, "block_size": 64}))
    still = [{"step": "answer-as-assistant", "settings": {"epochs": 1},
              "optimizer": {"name": "by-part", "settings": {"lr": 0.0}}}]
    order = from_trained(trained, "tuned", still, snapshot="chat")
    sha256 = sha256_file(trained.folder / "model.safetensors")
    capsys.readouterr()
    train([order, corpus, "--out", "tuned", "--start", str(trained.folder)])
    out = capsys.readouterr().out
    assert "read-text" not in out and f"start: the model base ({trained.folder}), weights {sha256[:12]}" in out

    start, model = load_file(trained.folder / "model.safetensors"), load_file(tmp_path / "tuned" / "model.safetensors")
    assert start.keys() == model.keys() and all(torch.equal(start[name], model[name]) for name in start)

    provenance = json.loads((tmp_path / "tuned" / "provenance.json").read_text())
    base = json.loads((trained.folder / "provenance.json").read_text())
    [step] = provenance["steps"]
    assert step["step"]["name"] == "answer-as-assistant" and not step["reused"] and step["updates"] >= 1
    assert step["learned"] == {"conversation": len(TALKS)}
    assert provenance["start"] == {"model": "base", "sha256": sha256, "provenance": base}
    assert provenance["model"]["block_size"] == 64  # the start's context: no step reads text windows

    credits = (tmp_path / "tuned" / "CREDITS").read_text()
    own, carried = credits.split(f"\n\n\n{START_HEADING}base (weights sha256 {sha256}) learned from\n\n")
    assert carried == (trained.folder / "CREDITS").read_text()
    assert len(own.split("\n\n", 1)[0].splitlines()) == len(TALKS)  # the conversations; no plain text learned
    assert provenance["texts"] == texts(credits) == len(TALKS) + base["texts"]
    said = f"Started from the model base (weights sha256 {sha256}), trained on snapshot"
    assert said in (tmp_path / "tuned" / "NOTICE").read_text()
    card = (tmp_path / "tuned" / "README.md").read_text()
    assert f"- {said}" in card and "beginnings of the conversations of corpus" in card
    assert json.loads((tmp_path / "tuned" / "drafter" / "provenance.json").read_text())["target"]["weights"] == {
        "model.safetensors": sha256_file(tmp_path / "tuned" / "model.safetensors")}


def test_an_order_whose_architecture_is_not_its_start_s_is_refused_before_anything_trains(trained, tmp_path, capsys):
    order = from_trained(trained, "wider", [{"step": "answer-as-assistant"}], model={"d_model": 32, "shared_width": 32})
    capsys.readouterr()
    with pytest.raises(SystemExit) as stopped:
        train([order, "--out", "tuned", "--start", str(trained.folder)])
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert ("StartRefused: the order's architecture is not the one of its start model base "
            f"({trained.folder}, config.json): d_model 16 in the start, 32 in the order; shared_width 16 in the "
            "start, 32 in the order") in err
    assert not (tmp_path / "tuned").exists()


# the numbers of a model order's architecture, of a model small enough to stand for any
TINY = {"window_layers": 1, "sparse_groups": 1, "sparse_layers": 1, "d_model": 16, "attention_heads": 2,
        "attention_head_dim": 64, "n_experts": 4, "top_k": 2, "expert_width": 8, "latent_width": 8, "shared_width": 16,
        "engram_layers": [2], "engram_order": 3, "engram_heads": 2, "engram_dim": 4, "engram_table_size": 31,
        "residual_groups": 3, "loops": 0}


def folder(tmp_path, **files) -> SimpleNamespace:
    """A model folder of fake files: weights, config.json (TINY's numbers at a vocabulary of 556 and a
    context of 16), provenance.json, CREDITS and vocabulary.json, each replaced or left out (None) as files says."""
    made = tmp_path / "start"
    made.mkdir()
    defaults = {"model.safetensors": b"weights", "config.json": json.dumps({"vocab_size": 556, "block_size": 16,
                                                                            **TINY}).encode(),
                "provenance.json": b"{}", "CREDITS": b"a 1: one; MIT\n", "vocabulary.json": b"vocabulary"}
    for name, data in {**defaults, **files}.items():
        if data is not None:
            (made / name).write_bytes(data)
    return SimpleNamespace(path=made, sha256=sha256_file(made / "model.safetensors")
                           if (made / "model.safetensors").exists() else "0" * 64,
                           vocabulary=sha256_file(made / "vocabulary.json")
                           if (made / "vocabulary.json").exists() else None)


def order_of(start, vocabulary, **model) -> dict:
    return {"start": {"model": "m", "sha256": start}, "model": {**TINY, **model},
            "data": {"vocabulary": {"sha256": vocabulary, "size": 556}}}


def test_a_start_is_found_in_a_folder_or_on_the_dock_its_weights_checked(tmp_path, dock):
    made = folder(tmp_path)
    found = starts.find({"model": "m", "sha256": made.sha256}, dock, made.path)
    assert (found.weights, found.vocabulary, found.credits) == (
        {"path": str(made.path / "model.safetensors"), "sha256": made.sha256}, made.vocabulary, "a 1: one; MIT\n")
    starts.check(found, order_of(made.sha256, made.vocabulary))
    with pytest.raises(starts.StartRefused, match=f"has the weights model.safetensors of sha256 {made.sha256}, not "
                                                  f"the {'1' * 64} the order names in start.sha256"):
        starts.find({"model": "m", "sha256": "1" * 64}, dock, made.path)
    # on the dock: the model the dock keeps under that name, its weights the dock's file, never fetched here
    with pytest.raises(starts.StartRefused, match="which the dock .* does not hold under models/m/"):
        starts.find({"model": "m", "sha256": made.sha256}, dock)
    keep_model(dock, "m", put_model(dock, "m", made.path))
    kept = starts.find({"model": "m", "sha256": made.sha256}, dock)
    assert kept.weights == {"key": "models/m/model.safetensors", "sha256": made.sha256}
    assert replace(kept, where="", weights={}) == replace(found, where="", weights={})


@pytest.mark.parametrize("missing", ["CREDITS", "provenance.json", "config.json", "vocabulary.json"])
def test_a_start_folder_without_a_file_the_new_model_reads_is_refused(tmp_path, dock, missing):
    made = folder(tmp_path, **{missing: None})
    with pytest.raises(starts.StartRefused, match=f"has no {missing}: a start is a whole model folder"):
        starts.find({"model": "m", "sha256": made.sha256}, dock, made.path)


def test_a_start_of_another_vocabulary_than_the_order_s_or_the_corpus_s_is_refused(tmp_path, dock):
    made = folder(tmp_path)
    found = starts.find({"model": "m", "sha256": made.sha256}, dock, made.path)
    with pytest.raises(starts.StartRefused, match=f"the order names the vocabulary {'f' * 64}, and its start model m "
                                                  f".* was trained with the vocabulary {made.vocabulary}"):
        starts.check(found, order_of(made.sha256, "f" * 64))
    with pytest.raises(starts.StartRefused, match="vocab_size 556 in the start, 600 in the order"):
        starts.check(found, {**order_of(made.sha256, made.vocabulary),
                             "data": {"vocabulary": {"sha256": made.vocabulary, "size": 600}}})
    record = {"id": "c", "tokenizer": {"vocabulary": {"sha256": "e" * 64}}}
    with pytest.raises(starts.StartRefused, match=f"corpus c is made into tokens of the vocabulary {'e' * 64}"):
        starts.check_corpus(found, record)
    starts.check_corpus(found, {"id": "c", "tokenizer": {"vocabulary": {"sha256": made.vocabulary}}})
    with pytest.raises(starts.StartRefused, match="the order names no start model"):
        wpt.train.find_start({"model": {}}, dock, made.path)


def test_a_step_s_fingerprint_chains_to_the_start_s_weights_instead_of_the_model_s_shape():
    steps = [load_step({"step": "answer-as-assistant"}, PARTS)]
    record = {"fingerprints": {"conversation": "b" * 64}}

    class Shape:
        def __init__(self, width):
            self.width = width

        def numbers(self):
            return {"d_model": self.width}

    def mark(width, start):
        return wpt.train.fingerprints(steps, Shape(width), record, 1337, {}, start)

    assert mark(16, "a" * 64) == mark(32, "a" * 64) != mark(16, "c" * 64)
    assert mark(16, None) != mark(16, "a" * 64) and mark(16, None) != mark(32, None)


def test_a_run_from_a_start_whose_steps_read_neither_text_nor_conversations_needs_no_drafter():
    steps = [load_step({"step": "finish-tasks"}, PARTS)]
    with pytest.raises(wpt.train.InputError, match="no step reads either: add --no-drafter"):
        wpt.train.drafter_reads(steps)
    wpt.train.drafter_reads([load_step({"step": "answer-as-assistant"}, PARTS)])
    _, context = wpt.train.plan({"steps": [{"step": "answer-as-assistant"}]},
                                SimpleNamespace(config={"block_size": 4096}))
    assert context == 4096
    with pytest.raises(wpt.train.InputError, match="no step reads text windows"):
        wpt.train.plan({"steps": [{"step": "answer-as-assistant"}]})


def test_a_credits_carries_its_start_s_after_its_own_and_counts_each_text_once():
    start = "d 1: one; MIT\nd 2: two; MIT\n\nLicenses\n\nMIT (MIT License)\ntext\n"
    first = with_start("d 3: three; MIT\nd 1: one; MIT\n\nLicenses\n\nMIT (MIT License)\ntext\n", "s", "a" * 64, start)
    assert first.endswith(f"\n\n\n{START_HEADING}s (weights sha256 {'a' * 64}) learned from\n\n{start}")
    assert texts(start) == 2 and texts(first) == 3
    assert texts(with_start("d 4: four; MIT\n", "t", "b" * 64, first)) == 4  # a chain of starts nests
