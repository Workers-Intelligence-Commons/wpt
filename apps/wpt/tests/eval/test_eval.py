import copy
import dataclasses
import hashlib
import json
import threading

import pytest
from wpt_model.notice import documents

import wpt_telemetry
from wpt import resources
from wpt_corpus import tokens as tokenized
from wpt_model import load_tokenizer
from wpt_tokenizer import Tokenizer
from wpt.eval import BATTERIES, BUILT_IN, built_in_names, held_out, main, probes
from wpt.eval.probes import openings
from wpt.eval.probes.families import FAMILIES
from before_contract import as_texts, as_tokens
from wpt_services import dock as dock_api
from wpt_telemetry import FLUSH_THREAD


def test_a_folder_whose_drafter_was_trained_against_other_weights_is_refused(trained):
    # a model and its drafter are one unit
    provenance = trained.folder / "drafter" / "provenance.json"
    provenance.write_text(json.dumps({"target": {"weights": {"model.safetensors": "0" * 64}}}))
    with pytest.raises(SystemExit, match="EvalError: .*its drafter was trained against weights"):
        main(["--battery", "pretraining", str(trained.folder)])
    assert not (trained.folder / "evals").exists()


def test_a_run_names_its_battery_whose_tests_are_built_in(trained, capsys):
    with pytest.raises(SystemExit):
        main([str(trained.folder)])  # no default battery
    assert "--battery" in capsys.readouterr().err
    assert not (trained.folder / "evals").exists()
    assert BATTERIES.keys() == {"pretraining", "assistant"}
    assert all(set(tests) <= set(built_in_names()) for tests in BATTERIES.values())
    assert "bits_per_byte" in BATTERIES["assistant"]  # what an assistant forgot of plain text


def test_any_python_file_can_be_a_test(trained, tmp_path):
    folder = trained.folder
    test = tmp_path / "count_tokens.py"
    test.write_text(
        "from wpt.eval import Result\n\n"
        "def run(context):\n"
        "    corpus = context.provenance['corpus']['id']\n"
        "    return Result({'corpus': corpus}, f'trained on {corpus}')\n")
    main(["--battery", "pretraining", str(folder), str(test)])

    result = json.loads((folder / "evals" / "count_tokens.json").read_text())
    assert result["file"] == "count_tokens.py" and result["data"]["corpus"] == trained.corpus_id
    assert f"trained on {trained.corpus_id}" in card_of(folder)


def test_a_folder_holding_a_result_of_another_wpt_eval_version_is_evaluated_again(trained, tmp_path):
    # a result written by another version of wpt eval stays in the model card beside the new ones, once written
    folder = trained.folder
    (folder / "evals").mkdir()
    (folder / "evals" / "earlier.json").write_text(json.dumps({
        "name": "earlier", "file": "earlier.py", "file_sha256": "0" * 64, "wpt_eval": "0.1.0",
        "device": "cpu", "data": {}, "text": "an earlier result"}))
    test = tmp_path / "count_tokens.py"
    test.write_text("from wpt.eval import Result\n\ndef run(context):\n    return Result({}, 'a new result')\n")
    main(["--battery", "pretraining", str(folder), str(test)])

    card = card_of(folder)
    assert "an earlier result" in card and "wpt eval 0.1.0" in card and "a new result" in card
    assert "schema" not in json.loads((folder / "evals" / "count_tokens.json").read_text())


def test_a_test_that_returns_no_result_writes_nothing(trained, tmp_path):
    folder = trained.folder
    test = tmp_path / "broken.py"
    test.write_text("def run(context):\n    return 'all good'\n")
    with pytest.raises(SystemExit, match="returned str, not wpt.eval.Result"):
        main(["--battery", "pretraining", str(folder), str(test)])
    assert not (folder / "evals" / "broken.json").exists()


def test_a_record_the_dock_refuses_stops_the_evaluation_with_code_3(trained, monkeypatch, capsys, tmp_path):
    # every command stops without its record, with the one exit code
    # that says so, before writing the result it could not record
    real = dock_api.append_record

    def disk_full_at_the_result(dock, folder, name, data):
        if b'"name": "eval.result"' in data:
            raise OSError(28, "No space left on device")
        real(dock, folder, name, data)

    monkeypatch.setattr(dock_api, "append_record", disk_full_at_the_result)
    test = tmp_path / "constant.py"
    test.write_text("from wpt.eval import Result\n\ndef run(context):\n    return Result(data={'x': 1}, text='x is 1')\n")
    with pytest.raises(SystemExit) as stopped:
        main(["--battery", "pretraining", str(trained.folder), str(test)])
    assert stopped.value.code == 3 and "No space left on device" in capsys.readouterr().err
    assert not (trained.folder / "evals").exists()


def test_a_result_is_written_only_once_its_record_is_on_the_dock(trained, refuse, tmp_path):
    # record lines are held back: each file's sha256 must be on the dock
    # before the file is written, so a refused send leaves the earlier files
    test = tmp_path / "constant.py"
    test.write_text("from wpt.eval import Result\n\ndef run(context):\n    return Result(data={'x': 1}, text='x is 1')\n")
    before = {path.name: path.read_bytes() for path in trained.folder.iterdir() if path.is_file()}
    refuse(b'"eval_constant"')
    with pytest.raises(SystemExit) as stopped:
        main(["--battery", "pretraining", str(trained.folder), str(test)])
    assert stopped.value.code == 3
    assert {path.name: path.read_bytes() for path in trained.folder.iterdir() if path.is_file()} == before
    assert not (trained.folder / "evals" / "constant.json").exists()


def test_an_evaluation_changes_none_of_the_model_files(trained, tmp_path):
    # its weights, LICENSE, NOTICE and model card stay as training wrote them, and nothing else lands beside them
    test = tmp_path / "constant.py"
    test.write_text("from wpt.eval import Result\n\ndef run(context):\n    return Result(data={'x': 1}, text='x is 1')\n")
    before = {path.name: path.read_bytes() for path in trained.folder.iterdir() if path.is_file()}
    main(["--battery", "pretraining", str(trained.folder), str(test)])
    assert {path.name: path.read_bytes() for path in trained.folder.iterdir() if path.is_file()} == before
    assert (trained.folder / "evals" / "constant.json").exists()


def test_a_send_refused_in_the_background_stops_the_evaluation_before_its_next_record_call(trained, tmp_path,
                                                                                           monkeypatch, capsys):
    # the command must stop when the send fails, not at its next record call,
    # and exit as a record failure (3), not as a stop asked for (130)
    real = dock_api.flush_records

    def refused_in_the_background(dock, once=False):
        if threading.current_thread().name == FLUSH_THREAD:
            raise OSError(28, "No space left on device")
        real(dock, once)

    monkeypatch.setattr(wpt_telemetry, "FLUSH_SECONDS", 0.02)
    monkeypatch.setattr(dock_api, "flush_records", refused_in_the_background)
    finished = tmp_path / "finished"
    test = tmp_path / "long.py"  # works without recording anything, far longer than a loaded machine delays the stop
    test.write_text("import pathlib, time\nfrom wpt.eval import Result\n\ndef run(context):\n"
                    "    started = time.monotonic()\n    while time.monotonic() - started < 120:\n        pass\n"
                    f"    pathlib.Path({str(finished)!r}).touch()\n"
                    "    return Result(data={}, text='')\n")
    with pytest.raises(SystemExit) as stopped:
        main(["--battery", "pretraining", str(trained.folder), str(test)])
    assert stopped.value.code == 3
    assert not finished.exists()  # the end of the run would give the same code
    assert "No space left on device" in capsys.readouterr().err
    assert not (trained.folder / "evals").exists()


def test_general_knowledge_asks_each_question_in_both_languages(trained, tmp_path):
    # the built-in test, beside a file of two of its questions (one ends with an apostrophe in French)
    built_in = BUILT_IN / "general_knowledge.py"
    questions = json.loads(built_in.with_suffix(".json").read_text(encoding="utf-8"))
    two = [questions[0], next(one for one in questions if one["fr"]["prompt"].endswith("'"))]
    test = tmp_path / "general_knowledge.py"
    test.write_text(built_in.read_text(encoding="utf-8"), encoding="utf-8")
    test.with_suffix(".json").write_text(json.dumps(two), encoding="utf-8")
    main(["--battery", "pretraining", str(trained.folder), str(test)])
    data = json.loads((trained.folder / "evals" / "general_knowledge.json").read_text())["data"]
    assert data["questions"] == 2 and set(data["languages"]) == {"fr", "en"}
    assert [one["prompt"] for one in data["answers"]["fr"]] == [one["fr"]["prompt"] for one in two]
    assert all(0 <= figures["choice"] <= 1 for figures in data["languages"]["en"].values())
    assert all(one["rank"] >= 1 and 0 < one["probability"] <= 1 for found in data["answers"].values() for one in found)
    figures = data["languages"]["fr"]["all"]
    assert figures["rank"] >= 1 and 0 <= figures["top_1"] <= figures["top_10"] <= 1
    card = card_of(trained.folder)
    assert "| **all** |" in card and "| fr rank | fr top 1 | fr top 10 | fr probability |" in card


def short_continuations(tmp_path):
    """The built-in test continuations with few, short prompts and continuations."""
    test = tmp_path / "continuations.py"
    test.write_text((BUILT_IN / "continuations.py").read_text(encoding="utf-8").replace(
        "PROMPT = 256", "PROMPT = 4").replace("CONTINUATION = 256", "CONTINUATION = 8").replace(
        "SHORTEST = 16", "SHORTEST = 2").replace("SAMPLES = 4", "SAMPLES = 2").replace(
        "OPENINGS = 32", "OPENINGS = 3"), encoding="utf-8")
    return test


def test_continuations_compare_what_the_model_writes_with_the_true_continuation(trained, tmp_path):
    # the held-out part holds two short texts (chunk 0)
    test = short_continuations(tmp_path)
    main(["--battery", "pretraining", str(trained.folder), str(test)])
    record = json.loads((trained.folder / "evals" / "continuations.json").read_text())
    scores = {one["name"]: one for one in record["scores"]}
    assert record["data"]["prompts"] == 2
    # each figure of what the model writes beside the same figure on the true continuation
    for name in ("repeated", "language", "self_loss", "dependence_early"):
        assert scores[f"continuations.sampled.{name}"]["human"] is not None
        assert set(scores[f"continuations.greedy.{name}"]["items"]) == {text["id"] for text in record["data"]["texts"]}
        # after the openings written here, the same figures, with no true continuation
        assert scores[f"continuations.openings.sampled.{name}"]["human"] is None
    assert all("prompt" not in one for one in record["data"]["shown"])  # held-out text stays out of the result
    main(["--battery", "pretraining", str(trained.folder), str(test)])  # the seed gives the same texts again
    assert json.loads((trained.folder / "evals" / "continuations.json").read_text())["data"] == record["data"]
    assert len(record["data"]["openings"]) == 3


def test_answer_from_context_scores_each_format_greedy_and_sampled(trained, tmp_path):
    test = tmp_path / "answer_from_context.py"
    test.write_text((BUILT_IN / "answer_from_context.py").read_text(encoding="utf-8").replace(
        "PROMPTS = 50", "PROMPTS = 3"), encoding="utf-8")
    main(["--battery", "pretraining", str(trained.folder), str(test)])
    data = json.loads((trained.folder / "evals" / "answer_from_context.json").read_text())["data"]
    assert list(data["formats"]) == ["fr, question", "fr, chat", "en, question", "en, chat"]
    assert len(data["items"]) == 12 and all("\n" not in one["greedy_line"] + one["sampled_line"]
                                            for one in data["items"])
    assert all(len(one["wrong"]) == 3 and one["answer"] not in one["wrong"] for one in data["items"])
    assert all(0 <= one[key] <= 1 for one in data["formats"].values() for key in ("greedy", "sampled", "probability"))
    assert all(one["rank"] >= 1 for one in data["kinds"].values())
    assert "| en, chat |" in card_of(trained.folder)


def test_copying_measures_what_the_model_reuses_from_its_prompt(trained, tmp_path):
    # the built-in test, with fewer prompts and levels and a lower floor of words: the test vocabulary is small
    source = (BUILT_IN / "copying.py").read_text(encoding="utf-8")
    test = tmp_path / "copying.py"
    test.write_text(source.replace("PROMPTS = 8", "PROMPTS = 1").replace("KEPT_LEVELS = 15", "KEPT_LEVELS = 4")
                    .replace("FEWEST_WORDS = 16", "FEWEST_WORDS = 8"), encoding="utf-8")
    main(["--battery", "pretraining", str(trained.folder), str(test)])
    record = json.loads((trained.folder / "evals" / "copying.json").read_text())
    data, scores = record["data"], {one["name"]: one for one in record["scores"]}
    # two sequences of each length the vocabulary's whole words can fill
    assert data["words"] >= 8 and data["sequence"]["prompts"] == 2 * data["sequence"]["levels"] > 0
    assert 0 <= data["sequence"]["tokens"] <= 1 and data["sequence"]["first_nats"] > 0
    assert scores["copying.stated.level"]["ceiling"] == 4 and scores["copying.sequence.level"]["value"] >= 0
    assert set(data["stated"]) == {"en", "fr"}
    assert all(0 <= figures[key] <= 1 for found in data["stated"].values() for figures in found.values()
               for key in ("choice", "written", "first_probability"))
    assert all(figures["first_rank"] >= 1 for found in data["stated"].values() for figures in found.values())
    assert "| en, word |" in card_of(trained.folder)


def test_copying_measures_nothing_with_a_vocabulary_of_too_few_whole_words(trained, tmp_path):
    test = tmp_path / "copying.py"
    test.write_text((BUILT_IN / "copying.py").read_text(encoding="utf-8").replace(
        "FEWEST_WORDS = 16", "FEWEST_WORDS = 10**6"), encoding="utf-8")
    main(["--battery", "pretraining", str(trained.folder), str(test)])
    record = json.loads((trained.folder / "evals" / "copying.json").read_text())
    assert "sequence" not in record["data"] and "nothing measured" in record["text"]


def test_bits_per_byte_measures_the_model_on_the_held_out_part_of_its_corpus(trained):
    # the part's two short texts lie in chunk 0
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    record = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())
    data, note = record["data"], trained.notes["corpus"]
    vocabulary = load_tokenizer(trained.folder)  # the tokens the test read, which it made into the dock's cache
    held = resources.held_out(note, tokenized.tokenized(dock_api.url(), note, Tokenizer.from_bytes(vocabulary),
                                                        hashlib.sha256(vocabulary).hexdigest(), ["held_out"])["held_out"])
    # every text of the held-out part, and its bytes as the depot's listing gives them
    assert data["held_out"]["delivery"] == note["key"] and record["held_out"] == data["held_out"]
    assert (data["texts"], data["bytes"]) == (held["texts"], held["bytes"]) == (
        2, sum(one["bytes"] for one in note["result"]["parts"] if one["name"] == "held_out"))
    assert data["tokens"] == held["total_tokens"] and data["block_size"] == 16 and data["chunks"] == 1
    scores = {one["name"]: one for one in record["scores"]}
    whole = scores["bits_per_byte"]
    assert whole["value"] > 0 and whole["items"] == {"chunk:0": [pytest.approx(whole["value"] * data["bytes"]),
                                                                 data["bytes"]]}
    assert scores["bits_per_byte.share.en"]["value"] == pytest.approx(whole["value"])
    assert f"{whole['value']:.4f}" in card_of(trained.folder)


def changed(trained, change):
    """The model folder's provenance.json, changed by change(provenance)."""
    path = trained.folder / "provenance.json"
    provenance = json.loads(path.read_text())
    change(provenance)
    path.write_text(json.dumps(provenance))


def fine_tuning(provenance):
    """The model as a fine-tuning on conversations of a start, pocket, on a corpus no freight delivered."""
    start = copy.deepcopy(provenance)
    provenance.pop("deliveries")
    provenance["start"] = {"model": "pocket", "sha256": "p" * 64, "provenance": start}
    provenance["learned"] = {"conversation": 3, "plain": 100}


def test_held_out_from_measures_the_model_on_the_corpus_it_names_whatever_its_provenance_says(trained):
    # a fine-tuning on a corpus no freight delivered, which learned plain text, is refused its start's held-out
    # part; named, that corpus gives the same figures as when it was the model's own
    key = trained.notes["corpus"]["key"]
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    own = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())
    assert own["held_out"] == {"kind": "held-out part", "delivery": key, "start": None, "named": False}
    changed(trained, fine_tuning)
    with pytest.raises(SystemExit, match="EvalError: .*the model learned plain text of a corpus other than the one of "
                                         "its start model pocket"):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte", "--held-out-from", key])
    record = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())
    assert record["held_out"] == {**own["held_out"], "named": True}
    assert record["data"] == {**own["data"], "held_out": record["held_out"]}


def test_a_held_out_part_of_tokens_of_another_vocabulary_is_read_in_the_model_s_tokens(trained, monkeypatch):
    # a corpus delivered as tokens holds them in the vocabulary it was made with: wpt eval decodes them with it and
    # makes them again with the model's, so the model reads what it would read of the same texts
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    own = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())
    note, made_with = trained.notes["corpus"], Tokenizer([])  # no merge: a token is a byte
    bytes_only = resources.held_out(note, tokenized.tokenized(dock_api.url(), note, made_with, "b" * 64,
                                                              ["held_out"])["held_out"])
    monkeypatch.setattr(held_out, "held_out_part", lambda context: (note["key"], bytes_only, made_with, None))
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    record = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())
    assert bytes_only["total_tokens"] > own["data"]["tokens"]  # the bytes were read as other tokens
    assert record["data"] == own["data"]


def test_a_held_out_part_the_dock_does_not_hold_or_an_erasure_reached_refuses_the_evaluation(trained):
    vocabulary = trained.notes["vocabulary"]["key"]
    with pytest.raises(SystemExit, match="EvalError: the dock holds no corpus delivery 0{64}, the one "
                                         "--held-out-from names"):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte", "--held-out-from", "0" * 64])
    with pytest.raises(SystemExit, match=f"EvalError: the corpus delivery {vocabulary}, the one --held-out-from "
                                         "names, has no held-out part"):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte", "--held-out-from", vocabulary])
    note = trained.notes["corpus"]
    # the freight writes an erasure that reached a delivery into its note, and deletes its files
    dock_api.put_json(dock_api.url(), f"deliveries/{note['key']}/delivery.json",
                      {**note, "erasures": [{"id": "erasure-1", "found": "2026-12-02T00:00:00+00:00"}]})
    with pytest.raises(SystemExit, match=f"EvalError: .*the corpus delivery {note['key']}, the one the model learned "
                                         "from, was reached by the erasures erasure-1"):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    with pytest.raises(SystemExit, match=f"EvalError: the corpus delivery {note['key']}, the one --held-out-from "
                                         "names, was reached by the erasures erasure-1"):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte", "--held-out-from", note["key"]])
    assert not list((trained.folder / "evals").glob("bits_per_byte*.json"))


def test_a_corpus_made_before_the_freight_s_contract_is_measured_read_only_in_either_shape(trained):
    # a model trained from a corpus the freight made before its current contract is still measured on its held-out
    # part, in either shape it was made in, and finds the same figures as on the same texts made now; one the
    # freight of then marked stale is refused
    note = trained.notes["corpus"]
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    own = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())["data"]
    tokenizer = Tokenizer.from_bytes((trained.folder / "vocabulary.json").read_bytes())
    tokens = tokenized.tokenized(dock_api.url(), note, tokenizer, hashlib.sha256(tokenizer.to_bytes()).hexdigest(),
                                 ["held_out"])["held_out"]
    texts, tokens_key, stale = "c" * 64, "d" * 64, "e" * 64
    for key, old in ((texts, as_texts(note, texts)),
                     (tokens_key, as_tokens(note, tokens_key, tokens,
                                                               trained.notes["vocabulary"]["key"])),
                     (stale, {**as_texts(note, stale), "stale": {"erasures": ["erasure-1"]}})):
        dock_api.put_json(dock_api.url(), f"deliveries/{key}/delivery.json", old)
    for key in (texts, tokens_key):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte", "--held-out-from", key])
        record = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())
        assert record["held_out"]["delivery"] == key
        assert {**record["data"], "held_out": None} == {**own, "held_out": None}
    with pytest.raises(SystemExit, match=f"EvalError: the corpus delivery {stale}, the one --held-out-from names, "
                                         "made before the freight's current contract, was reached by the erasures "
                                         "erasure-1"):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte", "--held-out-from", stale])


def without_held_out(provenance, notes):
    """A corpus delivery without a held-out part: the vocabulary's stands for one here."""
    provenance["deliveries"]["corpus"].update(key=notes["vocabulary"]["key"])


def started(provenance, start, name="base"):
    """provenance, now of a model trained from the model of the provenance start, named name, on conversations
    alone."""
    provenance["start"] = {"model": name, "sha256": name[0] * 64, "provenance": start}
    provenance["learned"] = {"conversation": 3}


def tuned_twice(notes, reader=None):
    """The change that makes the model a fine-tuning without a held-out part of a start, base, whose corpus no
    freight delivered, itself trained from the model as it was, pocket, whose corpus has one; reader, "model" or
    "base", learned plain text besides."""
    def change(provenance):
        pocket, base = copy.deepcopy(provenance), copy.deepcopy(provenance)
        base.pop("deliveries")
        started(base, pocket, "pocket")
        without_held_out(provenance, notes)
        started(provenance, base)
        if reader is not None:
            (provenance if reader == "model" else provenance["start"]["provenance"])["learned"] = {"plain": 100}
    return change


def test_a_model_without_a_held_out_part_is_measured_on_the_one_of_the_nearest_start_with_one(trained):
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    own = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())
    # the held-out part of a fine-tuning's own corpus, of another snapshot, could hold texts its start read: the
    # model is measured on its start's, along the chain of starts, the same figure as the start's weights give there
    changed(trained, tuned_twice(trained.notes))
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    record = json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())
    pocket = {"model": "pocket", "sha256": "p" * 64}
    assert record["data"] == {**own["data"], "held_out": {**own["held_out"], "start": pocket}}
    assert (f"held-out part of corpus delivery {trained.notes['corpus']['key']}, the corpus of the start model "
            "pocket (weights sha256 ") in record["text"]


@pytest.mark.parametrize("reader", ["model", "base"])
def test_a_start_s_held_out_part_is_refused_after_a_model_that_learned_plain_text(trained, reader):
    # the model, or base between it and pocket, read plain texts of another corpus, which may be held-out texts of
    # pocket's: nothing held out is known to be unread
    changed(trained, tuned_twice(trained.notes, reader))
    whose = "the model" if reader == "model" else "its start model base"
    with pytest.raises(SystemExit, match=f"EvalError: .*{whose} learned plain text of a corpus other than the one of "
                                         "its start model pocket"):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    assert json.loads((trained.folder / "evals" / "bits_per_byte.json").read_text())["data"]["measured"] is False


def test_a_model_whose_corpora_hold_no_held_out_part_is_not_measured_by_the_tests_that_need_one(
        trained, monkeypatch):
    changed(trained, lambda provenance: without_held_out(provenance, trained.notes))
    with pytest.raises(SystemExit, match="EvalError: .*has no held-out part"):
        main(["--battery", "pretraining", str(trained.folder), "bits_per_byte"])
    every, two = probes.items, {name: FAMILIES[name] for name in ("repeat_count", "knowledge")}
    monkeypatch.setattr(probes, "items", lambda per_cell, families=None: every(1, two))
    written = openings.openings
    monkeypatch.setattr(openings, "openings", lambda count: written(4))
    main(["--battery", "pretraining", str(trained.folder)])
    records = {path.stem: json.loads(path.read_text()) for path in (trained.folder / "evals").glob("*.json")}
    assert set(records) == set(BATTERIES["pretraining"])  # the run went on past them
    data = records["bits_per_byte"]["data"]
    assert data["measured"] is False and "has no held-out part" in data["reason"]
    assert str(trained.folder) not in data["reason"]  # the folder never records where it lives
    assert records["continuations"]["data"]["held_out"]["measured"] is False  # the openings alone
    assert records["probes"]["scores"]


# a whole run of the battery is a minute on the CPU
def test_the_pretraining_battery_runs_each_of_its_tests_once_on_its_fixed_set(trained, monkeypatch):
    # one probe of each language and level of two families of short items, and of said_once's first two levels,
    # read beside their twins: the full set is long on the CPU
    every = probes.items
    few = {name: FAMILIES[name] for name in ("repeat_count", "knowledge")} | {
        "said_once": dataclasses.replace(FAMILIES["said_once"], levels=2)}
    monkeypatch.setattr(probes, "items", lambda per_cell, families=None: every(1, few))
    written = openings.openings
    monkeypatch.setattr(openings, "openings", lambda count: written(4))
    main(["--battery", "pretraining", str(trained.folder)])
    records = {path.stem: json.loads(path.read_text()) for path in (trained.folder / "evals").glob("*.json")}
    assert set(records) == set(BATTERIES["pretraining"])
    # a result names the held-out text only when its test read it, even after a test that read it
    assert records["bits_per_byte"]["held_out"]["delivery"] == trained.notes["corpus"]["key"]
    assert records["fixed_written_texts"]["held_out"] is None and records["probes"]["held_out"] is None
    promise = {one["name"]: one for one in records["probes"]["scores"]}["probes.said_once.level"]
    assert promise["chance"] == 0 and promise["value"] is not None  # its ceiling the full set's, from FAMILIES
    # every score but health's, a diagnostic of a fixed reading, says how many items its fixed set holds
    for record in records.values():
        for one in record["scores"] if record["test"] != "health" else []:
            assert 0 < one["read"] <= one["of"], (record["name"], one["name"])
    report = (trained.folder / "evals" / "report" / "report.md").read_text()
    assert "## Not measured" not in report
    assert "| probes | probes.margin (nats) |" in report


def card_of(folder) -> str:
    """The model card the folder's files give, its results included (wpt_model.notice.documents)."""
    return documents(folder)["README.md"]
