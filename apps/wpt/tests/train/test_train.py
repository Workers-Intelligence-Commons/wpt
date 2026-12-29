import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from wpt_inference import COSTS_FILE, DRAFT, costs_setup, replayed_costs
from wpt_model import DrafterMismatch, load_drafter, load_model, load_tokenizer, tokenizer_identity, weight_hashes
import wpt_telemetry
from wpt_services.dock import DockError
from wpt_services import dock as dock_api
from wpt_telemetry import FLUSH_THREAD
from wpt_tokenizer import Tokenizer
from wpt_utils.device import select_device
from wpt.eval import open_context
from wpt.train import InputError, DockCheckpoint, check_record, main
from wpt.train import remote, unfinished
from wpt.train.notice import model_notice
from wpt_training import load_state
from wpt_utils.lines import bare
import corpus_marks as corpora
from wpt_corpus import corpora as readers
from wpt_corpus.shards import shard_file
import dock_files
import services

ROOT = Path(__file__).resolve().parents[4]


def one_stage(steps, block_size=16, batch_size=4):
    """A read-text step of one stage: `steps` updates of batch_size windows of
    block_size tokens, the size's schedule in updates of that many tokens cut after them."""
    return {"stages": [{"block_size": block_size, "share": 1}], "tokens_per_update": block_size * batch_size,
            "last_update": steps}


def checkpoint(dock, name):
    """The file of the checkpoint of the run name, None without one."""
    return DockCheckpoint(dock, name, None, set()).state_file()


def forget_steps(dock):
    """Forget every step result the dock keeps, as a dock that never saw
    these orders: the next run trains every step again."""
    shutil.rmtree(dock_files.folder(dock) / "cache" / "steps", ignore_errors=True)


def test_training_writes_a_model_with_its_provenance(built, tmp_path, monkeypatch, capsys):
    dock, corpus_id = built.dock, built.corpus_id
    order = built.order("three", training=one_stage(3))
    monkeypatch.setenv("WPT_ORDER", order)  # the order and the corpus come from the environment too
    monkeypatch.setenv("WPT_CORPUS", corpus_id)
    main(["--out", "model"])

    model = load_model(tmp_path / "model")
    assert model.config.n_layer == 5 and model.config.block_size == 16  # the order's numbers
    record = readers.find(dock, corpus_id)
    # the weights name the corpus's vocabulary, and only that file loads with them
    assert tokenizer_identity(tmp_path / "model") == ("t version 1", record["tokenizer"]["vocabulary"]["sha256"])
    tokenizer = Tokenizer.from_bytes(load_tokenizer(tmp_path / "model"))
    assert model.config.vocab_size == tokenizer.vocab_size
    provenance = json.loads((tmp_path / "model" / "provenance.json").read_text())
    # the snapshot, the order and the code build the corpus again: the corpus itself is a cache
    assert provenance["corpus"] == {"id": corpus_id, "build_key": record["build_key"], "rules": record["rules"],
                                    "depot": built.depot.name(), "snapshot": record["snapshot"],
                                    "data": record["data"]}
    assert provenance["data"] == json.loads((tmp_path / "data" / "orders" / "three.json").read_text())["data"]
    assert (provenance["data"]["snapshot"], provenance["data"]["change"], provenance["data"]["digest"]) == (
        built.names["d"], record["snapshot"]["change"], record["snapshot"]["digest"])
    assert provenance["repository_commit"] is not None
    assert provenance["vocabulary"] == record["tokenizer"]["vocabulary"]
    assert provenance["learned"] == {"plain": record["total_tokens"]}  # the order trains on the whole corpus
    assert (provenance["order_name"], provenance["family"], provenance["size"]) == ("three:s", "three", "s")
    assert provenance["order"]["steps"][0]["settings"]["stages"] == [{"block_size": 16, "share": 1}]
    # the record holds the updates each stage makes, computed: the size's schedule cut after 3
    assert [(s["steps"], s["batch_size"], s["block_size"]) for s in provenance["steps"][0]["stages"]] == [(3, 4, 16)]
    [step] = provenance["steps"]
    assert step["step"]["name"] == "read-text" and step["updates"] == 3 and not step["reused"]
    # the step's result is kept on the dock, under its fingerprint
    assert hashlib.sha256(dock_api.get_result(dock, "steps", step["fingerprint"])[0]).hexdigest() == step["result"]
    assert [s["token_sha256"] for s in provenance["shards"]] == [s["token_sha256"] for s in record["shards"]["plain"]]


def test_a_seed_given_on_the_command_line_trains_as_an_order_of_that_seed_and_is_recorded(built, tmp_path):
    # --seed 7 is the order with seed 7: the run's provenance names it, and the order written with seed 7
    # finds the same step already kept (its fingerprint names the seed)
    main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "given", "--seed", "7"])
    provenance = json.loads((tmp_path / "given" / "provenance.json").read_text())
    assert provenance["order"]["seed"] == 7 and provenance["options"]["seed"] == 7
    main([built.order("seven", training={**one_stage(3), "seed": 7}), built.corpus_id, "--out", "written"])
    [step] = json.loads((tmp_path / "written" / "provenance.json").read_text())["steps"]
    assert step["reused"] and step["fingerprint"] == provenance["steps"][0]["fingerprint"]
    given, written = (load_model(tmp_path / name).state_dict() for name in ("given", "written"))
    assert given.keys() == written.keys() and all(torch.equal(given[key], written[key]) for key in given)
    from wpt.train import parse_args
    with pytest.raises(SystemExit):
        parse_args(["r", "--seed", "-1"], environ={})


def test_observe_every_records_the_observations_and_the_parts_norms_in_the_run_s_record(built):
    # the option reaches the gpu worker's runner: its events are in the run's record
    main([built.order("watched", training=one_stage(3)), built.corpus_id, "--out", "watched", "--observe-every", "2"])
    events = built.records("wpt train")[-1].events
    [observed] = [event for event in events if event.get("name") == "training.observation"]
    assert observed["attributes"]["step"] == 2 and observed["attributes"]["block_size"] == 16
    assert {"attention", "lens"} <= set(observed["attributes"]["sets"])
    steps = [event for event in events if event.get("name") == "training.step"]
    assert len(steps) == 3 and all("gradient_norm_attention" in event["values"] for event in steps)


@pytest.mark.drafter
def test_a_order_with_one_vocabulary_table_trains_a_model_and_its_drafter(built, tmp_path):
    # tied_tables in the order's model: the run, its drafter (which reads the model's embedding and head)
    # and the saved folder hold one table
    main([built.order("tied", model={"tied_tables": True}), built.corpus_id, "--out", "tied"])
    model = load_model(tmp_path / "tied")
    assert model.config.tied_tables and "embedding.weight" not in model.state_dict()
    load_drafter(tmp_path / "tied")


def test_a_training_run_records_what_it_read_every_step_and_what_it_wrote(built, tmp_path, capsys):
    # afterwards one must know exactly what happened, from the dock alone:
    # the corpus read, each step's loss, the evaluations, the files written
    main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])
    captured = capsys.readouterr()
    printed, warned = bare(captured.out), bare(captured.err)

    [run] = built.records("wpt train")
    assert run.end["status"] == "succeeded" and run.end["exit_code"] == 0
    assert run.ids["inputs"]["order"] == "three:s" and run.ids["inputs"]["corpus"] == built.corpus_id
    assert (run.ids["inputs"]["family"], run.ids["inputs"]["size"]) == ("three", "s")
    assert f"-wpt-train-{built.corpus_id[:8]}-" in run.folder  # its folder is found by the corpus it trained on
    steps = [e for e in run.events if e.get("name") == "training.step"]
    assert [e["attributes"]["step"] for e in steps] == [1, 2, 3]
    assert all(math.isfinite(e["values"]["train_loss"]) for e in steps)
    evaluations = [e["attributes"]["step"] for e in run.events if e.get("name") == "training.evaluation"]
    assert evaluations == [2, 3]  # eval_every 2, and the stage's last update
    folder = tmp_path / "model"
    weights = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    assert run.ids["outputs"]["weights"] == {"model.safetensors": weights}
    [files] = [e["attributes"]["files"] for e in run.events if e.get("name") == "model.files"]
    assert files["NOTICE"] == hashlib.sha256((folder / "NOTICE").read_bytes()).hexdigest()
    assert {"LICENSE", "README.md", "provenance.json", "vocabulary.json", "config.json"} <= set(files)
    def logged(*severities):
        return "".join(e["text"] + "\n" for e in run.events if e["kind"] == "log" and e["severity"] in severities)
    # every line it printed, nothing else: its 3 updates are a part of its schedule, which it says without a warning
    assert logged("info") == printed and logged("warning", "error") == warned
    assert "it ends after update 3 of its schedule (last_update)" in printed and "read-text reads" not in warned


def test_what_the_gpu_worker_records_reaches_the_live_backend_once_through_this_side(built, otlp_backend, monkeypatch,
                                                                                     capsys):
    # the local worker's environment names the backend too: it must still send nothing itself, or its spans come twice
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", otlp_backend.endpoint)
    main(["d:s", built.corpus_id, "--out", "model"])

    run = built.records("wpt train")[-1]
    update = next(line for line in run.events if line["kind"] == "event" and line["name"] == "training.step")
    assert otlp_backend.gauges()["wpt.training.step.train_loss"] == update["values"]["train_loss"]
    in_the_record = sorted(line["span"] for line in run.events if line["kind"] == "span_end")
    assert sorted(span.span_id.hex() for _, span in otlp_backend.spans()) == in_the_record
    assert {resource["service.instance.id"] for resource, _ in otlp_backend.spans()} == {run.folder}
    printed = sum(line["kind"] in ("log", "event") for line in run.events)
    assert len(otlp_backend.logs()) == printed
    assert "OpenTelemetry" not in capsys.readouterr().err


@pytest.mark.drafter
def test_training_ends_with_the_drafter_against_the_final_weights_and_the_scheduler_s_times(built, tmp_path,
                                                                                             capsys):
    # a model and its drafter are one
    # unit; the run trains the drafter at its end, the model frozen, and
    # measures the scheduler's pass times once, into its record; a later run
    # replays them
    main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])
    folder = tmp_path / "model"
    drafter = load_drafter(folder).provenance
    assert drafter["target"] == {"weights": weight_hashes(folder)}
    assert drafter["trained_by"] == {"command": "wpt train", "order_name": "three:s"}
    assert drafter["corpus"] == built.corpus_id and drafter["prompts"]["count"] == 4
    [run] = built.records("wpt train")
    names = [e.get("name") for e in run.events]
    assert names.index("drafter.settings") > max(i for i, name in enumerate(names) if name == "training.step")
    assert run.ids["outputs"]["drafter"] == hashlib.sha256((folder / "drafter" / "model.safetensors").read_bytes()
                                                           ).hexdigest()
    recorded = dock_api.read_record(built.dock, run.folder, COSTS_FILE)
    # the times carry the setup they were measured on
    setup = costs_setup(load_model(folder).config, 1, DRAFT, select_device())
    assert json.loads(recorded)["setup"] == setup
    costs = replayed_costs(recorded, setup)
    assert len(costs) == DRAFT + 1 and all(seconds > 0 for seconds in costs)

    main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "again", "--scheduler-costs",
          run.folder])
    replayed = built.records("wpt train")[-1]
    assert dock_api.read_record(built.dock, replayed.folder, COSTS_FILE) == recorded
    # refused before training, not after: no such record, or times measured on another setup
    for order, record, why in ((built.order("three", training=one_stage(3)), "no-such-run", "MissingFile"),
                                (built.order("block", training=one_stage(3), drafter={"block": 4}), run.folder,
                                 "another setup: draft 5, here 4"),
                                (built.order("longer", training=one_stage(3, block_size=32)), run.folder,
                                 "another setup: model block_size 16, here 32")):
        with pytest.raises(SystemExit) as refused:
            main([order, built.corpus_id, "--out", "never", "--scheduler-costs", record])
        assert refused.value.code == 2 and not (tmp_path / "never").exists()
        assert why in capsys.readouterr().err
        assert not [e for e in built.records("wpt train")[-1].events if e.get("name") == "training.step"]


@pytest.mark.drafter
def test_a_run_without_its_drafter_saves_the_same_weights_and_the_same_command_trains_the_drafter_later(
        built, tmp_path, capsys):
    # --no-drafter ends the run once the last step's result is kept; the
    # weights are those of a run that trains the drafter, bit for bit; the folder says it has none, loads,
    # and the same command without the option reuses every step and trains only the drafter
    order = built.order("three", training=one_stage(3))
    main([order, built.corpus_id, "--out", "with"])
    forget_steps(built.dock)  # trained again from the start, not reused
    main([order, built.corpus_id, "--out", "without", "--no-drafter"])
    with_drafter, without = tmp_path / "with", tmp_path / "without"
    same = lambda: all(torch.equal(value, weights(with_drafter)[name]) for name, value in weights(without).items())
    assert same() and weights(without).keys() == weights(with_drafter).keys()  # bit for bit
    assert not (without / "drafter").exists()
    assert json.loads((without / "provenance.json").read_text())["options"]["drafter"] is False
    assert load_model(without).config == load_model(with_drafter).config
    with pytest.raises(DrafterMismatch, match="saved without a drafter"):
        load_drafter(without)
    assert "`wpt train --no-drafter` saved the model without one" in (without / "README.md").read_text()
    open_context(without, built.dock)  # wpt eval reads it
    run = built.records("wpt train")[-1]
    assert [e["attributes"]["step"] for e in run.events if e.get("name") == "training.step"] == [1, 2, 3]
    assert not [e for e in run.events if e.get("name", "").startswith("drafter")]
    assert run.ids["outputs"]["drafter"] is None
    with pytest.raises(Exception):
        dock_api.read_record(built.dock, run.folder, COSTS_FILE)  # nothing is measured for a scheduler
    assert "drafter: none (--no-drafter)" in capsys.readouterr().out

    main([order, built.corpus_id, "--out", "without", "--resume"])
    again = built.records("wpt train")[-1]
    assert not [e for e in again.events if e.get("name") == "training.step"]
    assert [e["attributes"]["step"] for e in again.events if e.get("name") == "training.step_reused"] == ["read-text"]
    assert same()
    assert load_drafter(without).provenance["target"] == {"weights": weight_hashes(without)}

    from wpt.train import parse_args
    assert [parse_args(["r", *given], environ=environ).drafter for given, environ in (
        ([], {}), (["--no-drafter"], {}), ([], {"WPT_DRAFTER": "0"}), (["--drafter"], {"WPT_DRAFTER": "0"}))] == [
        True, False, False, True]
    with pytest.raises(SystemExit):
        parse_args(["r", "--no-drafter", "--scheduler-costs", "some-run"], environ={})
    assert "--no-drafter trains no drafter" in capsys.readouterr().err


def test_the_model_folder_is_written_from_the_state_the_run_holds_without_fetching_it_back(built, tmp_path,
                                                                                          monkeypatch):
    # the state the gpu worker sends at the step's end goes onto the dock and stays as the run's local copy, from
    # which the folder's weights come: the same weights, bit for bit, as the kept state, never fetched back; a run
    # that reuses the step fetches that state once, for the worker, and writes the folder from the same copy
    order = built.order("three", training=one_stage(3))
    fetched = []
    for name in ("fetch", "fetch_into"):
        def reading(dock, key, *args, _read=getattr(dock_api, name), **kwargs):
            fetched.append(key)
            return _read(dock, key, *args, **kwargs)
        monkeypatch.setattr(dock_api, name, reading)
    main([order, built.corpus_id, "--out", "model"])
    [step] = json.loads((tmp_path / "model" / "provenance.json").read_text())["steps"]
    state = json.loads(dock_api.get_result(built.dock, "steps", step["fingerprint"])[0])["state"]
    assert state["key"] not in fetched
    kept = load_state(dock_files.into(built.dock, state, tmp_path / "kept"), only=("model", "best_model"))
    kept = kept["best_model"] if kept["best_model"] is not None else kept["model"]
    assert all(torch.equal(value, kept[name]) for name, value in weights(tmp_path / "model").items())

    fetched.clear()
    main([order, built.corpus_id, "--out", "again"])  # every step reused: nothing trains
    assert fetched.count(state["key"]) == 1
    assert all(torch.equal(value, kept[name]) for name, value in weights(tmp_path / "again").items())


@pytest.mark.drafter
def test_what_the_model_folder_reads_from_the_dock_is_read_while_the_drafter_trains(built, tmp_path, monkeypatch):
    # the vocabulary and CREDITS do not depend on the drafter: they are read on a thread of their own from the
    # last step's end, or from the plan when every step is reused, before the gpu worker sends its drafter, and the
    # folder holds what reading them at the end gives
    from wpt.train import remote
    order = built.order("three", training=one_stage(3))
    started, finished = [], remote.Training._finished

    def finishing(self, header, body):
        started.append(self.reading_end is not None)
        return finished(self, header, body)

    monkeypatch.setattr(remote.Training, "_finished", finishing)
    main([order, built.corpus_id, "--out", "model"])
    main([order, built.corpus_id, "--out", "reused"])  # every step reused
    assert started == [True, True]
    record = readers.find(built.dock, built.corpus_id)
    learned = json.loads((tmp_path / "model" / "provenance.json").read_text())["learned"]
    for folder in ("model", "reused"):
        assert (tmp_path / folder / "CREDITS").read_text() == model_notice(built.dock, record, learned)
        assert (tmp_path / folder / "vocabulary.json").read_bytes() == dock_files.fetch(
            built.dock, record["tokenizer"]["vocabulary"])


@pytest.mark.drafter
def test_drafter_feature_layers_the_model_does_not_have_are_refused_before_training(built, tmp_path, capsys):
    # checked against the model's layers at startup
    with pytest.raises(SystemExit) as refused:
        main([built.order("three", training=one_stage(3), drafter={"features": [9]}), built.corpus_id, "--out",
              "model"])
    assert refused.value.code == 2 and "9 is not a layer of a" in capsys.readouterr().err
    assert not [e for e in built.records("wpt train")[-1].events if e.get("name") == "training.step"]


@pytest.mark.parametrize("given", ["option", "environment"])
def test_compiling_asked_for_off_a_cuda_device_refuses_the_run_before_training(built, on_the_cpu, monkeypatch, capsys,
                                                                               given):
    # as --kernels names what cannot work here
    if given == "environment":
        monkeypatch.setenv("WPT_COMPILE", "1")
    with pytest.raises(SystemExit) as refused:
        main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model",
              *(["--compile"] if given == "option" else [])])
    assert refused.value.code == 2
    assert "--compile: the passes compile on a CUDA device only, and this process runs on cpu" in \
        capsys.readouterr().err
    assert not [e for e in built.records("wpt train")[-1].events if e.get("name") == "training.step"]


def test_a_run_that_cannot_compile_trains_uncompiled_and_says_why_in_one_line(built, on_the_cpu, capsys):
    # unasked, the passes compile wherever they can; here they cannot, and --no-compile is never refused
    main([built.order("two", training=one_stage(2)), built.corpus_id, "--out", "model"])
    said = [line for line in bare(capsys.readouterr().out).splitlines() if "compile:" in line]
    assert len(said) == 1 and "compile: off, since the passes compile on a CUDA device only" in said[0]
    forget_steps(built.dock)  # it trains again
    main([built.order("two", training=one_stage(2)), built.corpus_id, "--out", "other", "--no-compile"])
    assert "compile:" not in capsys.readouterr().out
    from wpt.train import parse_args
    assert [parse_args(["r", *given], environ=environ).compile for given, environ in (
        ([], {}), (["--compile"], {}), (["--no-compile"], {}), ([], {"WPT_COMPILE": "0"}),
        ([], {"WPT_COMPILE": "yes"}), (["--no-compile"], {"WPT_COMPILE": "1"}))] == [None, True, False, False, True,
                                                                                     False]


def test_kernels_named_that_cannot_work_on_the_gpu_worker_refuse_the_run_before_training(built, on_the_cpu, monkeypatch,
                                                                                         capsys):
    # a named form is the one that runs or the
    # run stops with the reason, never another form; here a worker with no
    # GPU asked for Triton's kernels. A name that is no form is refused too
    with pytest.raises(SystemExit) as refused:
        main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model", "--kernels", "triton"])
    assert refused.value.code == 2
    assert "KernelUnavailable: Triton kernels run on a GPU, and this process runs on cpu" in capsys.readouterr().err
    assert not [e for e in built.records("wpt train")[-1].events if e.get("name") == "training.step"]

    monkeypatch.setenv("WPT_KERNELS", "fast")
    with pytest.raises(SystemExit) as refused:
        main(["d:s", built.corpus_id, "--out", "model"])
    assert refused.value.code == 2 and "WPT_KERNELS='fast': not one of tilelang, triton, pytorch" in \
        capsys.readouterr().err


@pytest.mark.drafter
def test_a_drafter_that_cannot_be_trained_refuses_the_run_and_its_steps_stay_kept(built, tmp_path, capsys):
    # held_out keeps both prompts apart: nothing is left to learn from. The
    # step's result was kept when it ended, even with no checkpoint during
    # training, so the same command, its drafter fixed, takes no update and
    # trains the drafter again
    failing = built.order("three", training=one_stage(3), drafter={"prompts": 2, "held_out": 0.9})
    with pytest.raises(SystemExit) as refused:
        main([failing, built.corpus_id, "--out", "model", "--checkpoint-every", "0"])
    assert refused.value.code == 2
    assert capsys.readouterr().err.strip().endswith(
        "DrafterFailed: held_out 0.9 keeps every one of the 2 prompts apart; nothing was written; every step's "
        "result is kept on the dock: the same command trains the drafter again without training")
    assert not (tmp_path / "model" / "config.json").exists() and not (tmp_path / "model" / "checkpoint").exists()
    [run] = built.records("wpt train")
    names = [e.get("name") for e in run.events if e["kind"] != "span_start"]
    assert names.count("training.checkpoint") == 1 and names.count("dock.result_set") == 1  # the step's result
    assert names.index("training.checkpoint") > max(i for i, name in enumerate(names) if name == "training.step")
    # the drafter's section takes no part in a step's fingerprint: a fixed one reuses the kept step
    main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])
    again = built.records("wpt train")[-1]
    assert not [e for e in again.events if e.get("name") == "training.step"]
    assert [e["attributes"]["step"] for e in again.events if e.get("name") == "training.step_reused"] == ["read-text"]
    assert load_drafter(tmp_path / "model").provenance["target"] == {"weights": weight_hashes(tmp_path / "model")}


def test_a_record_the_dock_refuses_stops_the_run_once_its_checkpoint_is_saved(built, tmp_path, monkeypatch, capsys):
    # without its record a run must do nothing more than keep its work: it
    # finishes the step and saves its checkpoint, takes no further step,
    # writes no model, and says why
    real = dock_api.append_record

    def disk_full_at_step_3(dock, folder, name, data):
        if b'"name": "training.step"' in data and b'"step": 3,' in data:
            raise OSError(28, "No space left on device")
        real(dock, folder, name, data)

    monkeypatch.setattr(dock_api, "append_record", disk_full_at_step_3)
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")  # the checkpoint it saves comes to this machine
    with pytest.raises(SystemExit) as stopped:
        main([built.order("five", training=one_stage(5)), built.corpus_id, "--out", "model"])

    assert stopped.value.code == 3 and "No space left on device" in capsys.readouterr().err
    [run] = built.records("wpt train")
    # the lines held back when step 3's was refused are lost with it (they would have gone to the dock
    # together); none comes after it
    steps = [e["attributes"]["step"] for e in run.events if e.get("name") == "training.step"]
    assert steps == [1, 2][:len(steps)]
    assert run.end is None and [path.name for path in (tmp_path / "model").iterdir()] == ["checkpoint"]
    # update 3's event is recorded once update 4's work is queued: the
    # update the record broke in is 4, which the run finishes and saves
    assert load_state(tmp_path / "model" / "checkpoint" / "checkpoint.safetensors")["step"] == 4


def test_a_send_refused_in_the_background_keeps_the_step_in_the_dock_checkpoint(built, tmp_path, monkeypatch, capsys):
    # a record that breaks while the process trains (here a send refused in
    # the background, which arrives as a stop signal) must not cost the steps
    # done: the step ends, the dock's checkpoint holds it, unrecorded, and
    # --resume gives the model of an unbroken run. The checkpoint it replaced
    # is not deleted, since its deletion could not be recorded first
    real, now = dock_api.flush_records, tmp_path / "refuse-now"  # the gpu worker's job makes now at update 3

    def refused_in_the_background(dock, once=False):
        if threading.current_thread().name == FLUSH_THREAD and now.exists():
            raise OSError(28, "No space left on device")
        real(dock, once)

    monkeypatch.setattr(wpt_telemetry, "FLUSH_SECONDS", 0.02)
    monkeypatch.setattr(dock_api, "flush_records", refused_in_the_background)
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")
    options = [*interrupting(built, tmp_path, "if os.environ.get('REFUSE'): open(os.environ['REFUSE'], 'w').close(); "
                                              "__import__('time').sleep(2)"), "--checkpoint-every", "1"]
    main([*options, "--out", "whole"])
    forget_steps(built.dock)

    monkeypatch.setenv("REFUSE", str(now))
    with pytest.raises(SystemExit) as stopped:
        main([*options, "--out", "here", "--run", "fox-1"])
    monkeypatch.delenv("REFUSE")
    now.unlink()
    assert stopped.value.code == 3 and "No space left on device" in capsys.readouterr().err
    saved = checkpoint(built.dock, "fox-1")
    assert load_state(dock_files.into(built.dock, saved, tmp_path / "saved"))["step"] == 3
    run = built.records("wpt train")[-1]
    named = [e["attributes"]["state"] for e in run.events
             if e.get("name") == "training.checkpoint_saved"]
    assert len(named) == 2 and saved["key"] not in named and dock_files.has(built.dock, named[-1])  # steps 1 and 2; 2's file stays

    main([*options, "--out", "there", "--run", "fox-1", "--resume"])
    whole, there = weights(tmp_path / "whole"), weights(tmp_path / "there")
    assert all(torch.equal(whole[k], there[k]) for k in whole)
    assert checkpoint(built.dock, "fox-1") is None and dock_files.has(built.dock, named[-1])


def test_training_into_a_model_folder_replaces_it_whole_and_only_once_recorded(built, tmp_path, monkeypatch):
    # the folder appears only after the record names its files, so a record
    # that fails leaves the earlier folder as it was; a run that succeeds
    # replaces it as a whole, results of other weights and stray files included
    order = built.order("two", training=one_stage(2))
    main([order, built.corpus_id, "--out", "model"])
    folder = tmp_path / "model"
    (folder / "evals").mkdir()
    (folder / "evals" / "memorization.json").write_text("{}\n")
    (folder / "notes.txt").write_text("mine\n")
    before = {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}

    real = dock_api.append_record

    def disk_full_at_the_files(dock, record, name, data):
        if b'"name": "model.files"' in data:
            raise OSError(28, "No space left on device")
        real(dock, record, name, data)

    with monkeypatch.context() as patch:
        patch.setattr(dock_api, "append_record", disk_full_at_the_files)
        with pytest.raises(SystemExit) as stopped:
            main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])
    assert stopped.value.code == 3
    assert {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()} == before
    assert (folder / "evals" / "memorization.json").exists()
    # the step's result is kept: the same command finishes the run without training
    assert not (folder / "checkpoint").exists()

    main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])
    assert not (folder / "evals").exists() and not (folder / "notes.txt").exists()
    assert json.loads((folder / "provenance.json").read_text())["order_name"] == "three:s"
    run = built.records("wpt train")[-1]
    assert run.ids["outputs"]["weights"] == {
        "model.safetensors": hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()}
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".model")] == []  # nothing left beside it


def test_the_model_folder_is_replaced_only_once_its_record_is_on_the_dock(built, refuse, tmp_path):
    # record lines are held back: the lines naming the new files must be on
    # the dock before the earlier folder goes, so a refused send leaves it
    # as it was
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "notes.txt").write_text("mine\n")
    refuse(b'"training.checkpoint_removed"')
    with pytest.raises(SystemExit) as stopped:
        main(["d:s", built.corpus_id, "--out", "model"])
    assert stopped.value.code == 3
    # as it was: the step's checkpoint went once its result was kept
    assert sorted(path.name for path in folder.iterdir()) == ["notes.txt"]
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".model")] == []


def test_a_later_run_takes_the_corpus_shards_of_a_dock_elsewhere_from_the_machines_cache(built, tmp_path, monkeypatch):
    # the first run keeps the shards it copies from a dock on another machine in the machine's file cache; a later run on another
    # order of the same corpus takes them from there, each checked against its sha256, and fetches none; with
    # --shard-cache 0 nothing is kept
    monkeypatch.setattr("wpt.train.on_this_machine", lambda dock: False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    record = readers.find(built.dock, built.corpus_id)
    shards = {one["key"] for part in [*record["shards"].values(), (record.get("held_out") or {}).get("shards", [])]
              for one in part}
    fetched, real = [], dock_api.fetch_into

    def fetch_into(dock, key, *args, **kwargs):
        fetched.append(key)
        return real(dock, key, *args, **kwargs)

    monkeypatch.setattr(dock_api, "fetch_into", fetch_into)
    main(["d:s", built.corpus_id, "--out", "first"])
    read = shards & set(fetched)
    assert read  # the shards the step reads, each fetched once
    kept = tmp_path / "cache" / "wpt" / "files"
    assert {path.name for path in kept.glob("*/*")} >= {one["sha256"] for part in record["shards"].values()
                                                       for one in part if one["key"] in read}
    fetched.clear()
    main([built.order("seven", training={"seed": 7}), built.corpus_id, "--out", "later"])
    assert not shards & set(fetched)

    shutil.rmtree(kept)
    main([built.order("eight", training={"seed": 8}), built.corpus_id, "--out", "none", "--shard-cache", "0"])
    assert shards & set(fetched) and not kept.exists()


def test_every_checkpoint_deleted_from_the_dock_is_named_in_the_record_first(built, tmp_path, monkeypatch):
    # a file leaves the dock only once the record says which one went:
    # each replaced checkpoint; the last one loses its name only, its file
    # kept as it is as the step's state
    real, deleted = dock_api.delete, []

    def delete(dock, key):
        [run] = built.records("wpt train")
        named = [e["attributes"]["state"] for e in run.events if e.get("name") == "training.checkpoint_deleted"]
        if key.startswith("models/fox-1/state-"):
            deleted.append((key, key in named))
        real(dock, key)

    monkeypatch.setattr(dock_api, "delete", delete)
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")  # each checkpoint comes to the dock
    main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model", "--checkpoint-every", "1",
          "--run", "fox-1"])
    assert len({sha for sha, _ in deleted}) == 2 and all(named for _, named in deleted)
    assert checkpoint(built.dock, "fox-1") is None
    [step] = json.loads((tmp_path / "model" / "provenance.json").read_text())["steps"]
    state = json.loads(dock_api.get_result(built.dock, "steps", step["fingerprint"])[0])["state"]
    assert dock_files.has(built.dock, state) and state["key"] not in {key for key, _ in deleted}
    assert state["key"].startswith("models/fox-1/")  # beside the run's checkpoint record


def test_a_checkpoint_is_deleted_only_once_its_deletion_is_on_the_dock(built, refuse, tmp_path, monkeypatch):
    # record lines are held back: a deletion the dock did not record must
    # not happen, so the previous checkpoint stays
    deleted, real = [], dock_api.delete
    monkeypatch.setattr(dock_api, "delete", lambda dock, key: deleted.append(key) if "/state-" in key else real(dock, key))
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")
    refuse(b'"training.checkpoint_deleted"')
    with pytest.raises(SystemExit) as stopped:
        main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model",
              "--checkpoint-every", "1", "--run", "fox-1"])
    assert stopped.value.code == 3 and deleted == []
    assert checkpoint(built.dock, "fox-1") is not None


class Said:
    """Stands for the run's telemetry where wpt.train._replace_folder reports: its events and lines."""

    def __init__(self):
        self.events, self.lines = [], []

    def event(self, name, **attributes):
        self.events.append((name, attributes))

    def log(self, text, level=None):
        self.lines.append(text)


def folders(root):
    """An earlier model folder root/model and a new one beside it, each holding a file that says which it is."""
    for name in ("model", ".model-new"):
        (root / name).mkdir()
        (root / name / "which").write_text(name)
    return root / ".model-new", root / "model"


@pytest.mark.parametrize("error", [PermissionError(13, "Permission denied"), KeyboardInterrupt()],
                         ids=["refused", "interrupted"])
def test_an_earlier_folder_that_cannot_be_removed_is_left_beside_with_a_warning(tmp_path, monkeypatch, error):
    # the new model is in place and complete: an earlier folder that the
    # system will not remove must not fail the run, but must be named, as the
    # target was named (relative to the working folder); a Ctrl+C during its
    # removal names it the same way, and still stops
    from wpt.train import _replace_folder

    monkeypatch.chdir(tmp_path)
    new, target = folders(Path("."))
    real = shutil.rmtree

    def refuse_the_replaced_one(path, *args, **options):
        if "-replaced-" in Path(path).name:
            raise error
        return real(path, *args, **options)

    monkeypatch.setattr(shutil, "rmtree", refuse_the_replaced_one)
    said = Said()
    with pytest.raises(KeyboardInterrupt) if isinstance(error, KeyboardInterrupt) else contextlib.nullcontext():
        _replace_folder(new, target, said)

    [left] = [path for path in Path(".").iterdir() if path.name.startswith(".model-replaced-")]
    assert (left / "which").read_text() == "model" and (target / "which").read_text() == ".model-new"
    assert [(name, attributes["folder"]) for name, attributes in said.events] == [
        ("model.replaced_folder_left", str(left))]
    [warning] = said.lines
    assert str(left) in warning and "remove it by hand" in warning


def test_an_earlier_folder_that_cannot_be_put_back_is_named_with_the_new_one(tmp_path, monkeypatch):
    # when the earlier folder cannot be moved back either, the target is
    # missing: neither model may be deleted, and the error names both
    from wpt.train import RestoreFailed, _replace_folder

    new, target = folders(tmp_path)
    real = os.replace

    def refuse_every_move_into_the_target(source, into):
        if Path(into).name == "model":
            raise PermissionError(13, "Permission denied", str(source))
        real(source, into)

    monkeypatch.setattr(os, "replace", refuse_every_move_into_the_target)
    with pytest.raises(RestoreFailed) as failed:
        _replace_folder(new, target, Said())
    assert not target.exists() and str(failed.value.aside) in str(failed.value) and str(new) in str(failed.value)
    assert (failed.value.aside / "which").read_text() == "model"
    assert (failed.value.new / "which").read_text() == ".model-new"


def test_an_earlier_folder_is_put_back_when_the_new_one_cannot_take_its_place(built, tmp_path, monkeypatch):
    # moving the earlier folder aside and the new one in are one step: when
    # the second fails, the target must be the earlier folder again
    main(["d:s", built.corpus_id, "--out", "model"])
    before = {path.name: path.read_bytes() for path in (tmp_path / "model").iterdir() if path.is_file()}
    real = os.replace

    def refuse_the_new_one(source, target):
        if Path(target).name == "model" and not Path(source).name.startswith(".model-replaced-"):
            raise PermissionError(13, "Permission denied", str(source))
        real(source, target)

    monkeypatch.setattr(os, "replace", refuse_the_new_one)
    with pytest.raises(PermissionError):
        main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])
    assert {path.name: path.read_bytes() for path in (tmp_path / "model").iterdir() if path.is_file()} == before
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".model")] == []


def test_a_trained_model_folder_names_its_licenses_and_the_texts_it_learned_from(built, tmp_path):
    # whoever receives the folder, or only a weight file, must learn the licenses,
    # and each text the model learned from, with its notice and license text
    main(["d:s", built.corpus_id, "--out", "model"])
    folder = tmp_path / "model"

    credits = (folder / "CREDITS").read_text()
    learned = credits.split("\n\n", 1)[0].splitlines()
    texts = {(one["depot"], one["id"]): one
             for one in readers.rows(built.dock, readers.find(built.dock, built.corpus_id), "texts")}
    assert len(learned) == len(texts) == 16  # the step read every token of the plain texts
    assert all(line.startswith(f"{built.depot.name()} ") and "; MIT; notice " in line for line in learned)
    assert f"\n{built.notice}\n" in credits and "MIT (MIT License)\nCopyright (c) 2026 Ada Writer" in credits
    notice = (folder / "NOTICE").read_text()
    assert "Weights: AGPL-3.0-or-later" in notice and "Generated text: CC0-1.0" in notice
    snapshot = readers.find(built.dock, built.corpus_id)["snapshot"]
    trained_on = (f"Trained on snapshot {built.names['d']} (change {snapshot['change']}, digest {snapshot['digest']}) of the depot "
                  f"{built.depot.name()}, family d, size s, code at commit ")
    assert trained_on in notice and f"corpus {built.corpus_id}:" in notice
    assert credits.rstrip("\n") in notice
    assert notice.endswith((ROOT / "OUTPUT-NOTICE").read_text())
    assert (folder / "LICENSE").read_text() == (ROOT / "LICENSE").read_text()
    card = (folder / "README.md").read_text()
    assert card.startswith("---\nlicense: agpl-3.0\n---\n") and "Weights: AGPL-3.0-or-later" in card
    assert built.corpus_id in card and f"- {trained_on}" in card and "None yet: run `wpt eval" in card
    assert json.loads((folder / "provenance.json").read_text())["texts"] == len(learned)
    with safe_open(folder / "model.safetensors", "pt") as weights:
        assert weights.metadata()["license"] == "AGPL-3.0-or-later"
        assert weights.metadata()["output_license"] == "CC0-1.0"


def test_a_damaged_shard_stops_training_before_it_starts(built, tmp_path, capsys):
    dock, corpus_id = built.dock, built.corpus_id
    record = readers.find(dock, corpus_id)
    shard = shard_file(record["shards"]["plain"][0])
    [path] = (dock_files.folder(dock) / shard["key"]).parent.glob(shard["key"].rsplit("/", 1)[1] + "*")  # as it is, or compressed
    path.write_bytes(path.read_bytes()[:-10] + b"0123456789")
    with pytest.raises(SystemExit) as refused:
        main(["d:s", corpus_id, "--out", "model"])
    assert refused.value.code == 2 and "CorruptFile" in capsys.readouterr().err  # 2: never restarted
    assert not (tmp_path / "model").exists()


def test_a_corpus_of_another_snapshot_or_other_shares_than_the_order_s_is_refused(built, tmp_path, capsys):
    # the model must train on what its order names, so a corpus of another
    # snapshot, or of the same one with other shares, stops the run before it starts
    other = built.snapshot("other")
    with pytest.raises(SystemExit) as refused:
        main(["d:s", other, "--out", "model"])
    said = bare(capsys.readouterr().err)
    assert refused.value.code == 2 and f"was built from snapshot {built.names['other']}" in said \
        and f"this order names snapshot {built.names['d']} " in said
    folder = tmp_path / "data" / "orders"
    order = json.loads((folder / "d.json").read_text())
    order["data"]["shares"] = [{"tag": "en", "share": 0.5}]
    (folder / "half.json").write_text(json.dumps(order))
    with pytest.raises(SystemExit) as refused:
        main(["half:s", built.corpus_id, "--out", "model"])
    assert refused.value.code == 2 and "with parts, shares or vocabulary other than the order's" in capsys.readouterr().err
    assert not (tmp_path / "model").exists()


def weights(folder):
    return load_file(folder / "model.safetensors")


def test_two_processes_train_the_same_model_as_one(built, on_the_cpu, tmp_path):
    # the batch is global: 2 processes of 2 windows each, or 1 process adding up
    # 2 passes of 2 windows, must take the same steps, dropout included
    order = built.order("four", training=one_stage(4))
    for out, command in [("one", ["-m", "wpt", "train", "--micro-batch", "2"]), ("two", ["-m", "wpt", "train", "--processes", "2", "--strategy", "ddp"])]:
        forget_steps(built.dock)  # the hardware is no part of a step's fingerprint: each run trains
        subprocess.run([sys.executable, *command, order, built.corpus_id, "--out", out], cwd=tmp_path, check=True)

    one, two = weights(tmp_path / "one"), weights(tmp_path / "two")
    assert one.keys() == two.keys()
    # gloo adds gradients in varying order: up to 4e-6 apart; other dropout gives 2e-3
    assert all(torch.allclose(one[k], two[k], atol=1e-4) for k in one)
    provenance = json.loads((tmp_path / "two" / "provenance.json").read_text())
    assert provenance["strategy"]["processes"] == 2
    # each process counts its slices: together, the whole windows' FLOPs
    alone = json.loads((tmp_path / "one" / "provenance.json").read_text())
    assert provenance["steps"][0]["flops"] == alone["steps"][0]["flops"] > 0


def test_split_windows_in_segments_train_the_same_model_as_one_process(built, on_the_cpu, tmp_path):
    # 2 processes split each 512-token
    # window, each running its slice in segments of 128 tokens, one window
    # per pass; the batch of 2 windows takes 2 passes in each process, and
    # the model is the one a single process trains on whole windows
    # one validation batch: the claim is about the weights, and twenty batches of 512-token windows take longest
    order = built.order("split", training={**one_stage(2, 512, 2), "eval_batches": 1})
    for out, options in [("one", []), ("two", ["--processes", "2", "--strategy", "split", "--micro-batch", "1",
                                              "--segment", "128"])]:
        forget_steps(built.dock)
        subprocess.run([sys.executable, "-m", "wpt", "train", order, built.corpus_id, "--out", out, *options],
                       cwd=tmp_path, check=True)

    one, two = weights(tmp_path / "one"), weights(tmp_path / "two")
    assert one.keys() == two.keys()
    assert all(torch.allclose(one[k], two[k], atol=1e-4) for k in one)
    provenance = json.loads((tmp_path / "two" / "provenance.json").read_text())
    assert provenance["strategy"]["processes"] == 2


def crash(capsys, argv):
    """Run argv, whose gpu worker's job crashes with RuntimeError('power
    cut'): the command ends with exit code 1 and the job's traceback on its
    error output."""
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 1 and "RuntimeError: power cut" in capsys.readouterr().err


def interrupting(built, tmp_path, at_step_3, at_step=3, best=None):
    """The order and options of a 5-update run on the CPU whose optimizer
    does at_step_3 (Python code) at update 3 (or at_step), just before the
    update; with best (an update), it judges only that update's evaluation
    the best."""
    strategy = tmp_path / "cpu.py"
    strategy.write_text("import torch\nfrom wpt_training import Strategy\n\n"
                        "def start():\n    return Strategy(torch.device('cpu'))\n")
    method = tmp_path / "interrupting.py"
    method.write_text(
        "import os\nimport signal\nimport torch\nfrom wpt_training import Optimizer, Verdict\n\n"
        "SETTINGS = {'lr': 0.01}\n\n"
        "class Interrupting(Optimizer):\n"
        "    def __init__(self, model, settings):\n"
        "        self.optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], "
        "lr=settings['lr'])\n\n"
        "    def before_update(self, step):\n"
        f"        if step == {at_step}:\n"
        f"            {at_step_3}\n\n"
        + ("" if best is None else
           "    def evaluated(self, step, val_loss):\n"
           f"        return Verdict(best=step == {best}, stop=False)\n\n")
        + "def start(model, settings, run):\n    return Interrupting(model, settings)\n")
    return [built.order("interrupting", training={**one_stage(5), "optimizer": str(method)}), built.corpus_id,
            "--strategy", str(strategy)]


def test_a_crashed_run_resumes_where_its_checkpoint_left_it(built, tmp_path, monkeypatch, capsys):
    # after a crash, --resume must give the same model as a run never interrupted
    options = [*interrupting(built, tmp_path, "if os.environ.get('CRASH'): raise RuntimeError('power cut')"),
               "--checkpoint-every", "2"]
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")  # the checkpoint the crash leaves is on this machine
    main([*options, "--out", "whole"])
    forget_steps(built.dock)

    monkeypatch.setenv("CRASH", "1")
    crash(capsys, [*options, "--out", "resumed"])
    assert (tmp_path / "resumed" / "checkpoint" / "checkpoint.safetensors").is_file()
    with pytest.raises(SystemExit) as refused:
        main([*options, "--out", "resumed"])
    assert refused.value.code == 2 and "--resume" in capsys.readouterr().err
    monkeypatch.delenv("CRASH")
    main([*options, "--out", "resumed", "--resume"])

    whole, resumed = weights(tmp_path / "whole"), weights(tmp_path / "resumed")
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)
    assert not (tmp_path / "resumed" / "checkpoint").exists()


def before_the_separation() -> str:
    """The last commit whose dock and freight were not services of their own."""
    found = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--diff-filter=D", "--",
                            "packages/wic-utils/pyproject.toml"], capture_output=True, text=True, check=True)
    if not found.stdout.strip():
        pytest.skip("this checkout's history does not reach the separation")
    return f"{found.stdout.strip()}^"


@pytest.mark.parametrize("where", ["folder", "dock"])
def test_a_run_the_code_from_before_the_separation_left_goes_on_and_a_later_change_of_the_code_still_ends_one(
        built, tmp_path, monkeypatch, capsys, where):
    # a checkpoint names its step with the code that trained it, so moving the services out would end every run
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", before_the_separation()], capture_output=True,
                            text=True, check=True).stdout.strip()
    options = [*interrupting(built, tmp_path, "if os.environ.get('CRASH'): raise RuntimeError('power cut')"),
               "--checkpoint-every", "2"]
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")
    main([*options, "--out", "whole"])
    forget_steps(built.dock)
    out = ["--out", "resumed", *(["--run", "left"] if where == "dock" else [])]

    def crashed_under(code, steps):
        with monkeypatch.context() as then:
            then.setenv("CRASH", "1")
            then.setattr(wpt_telemetry, "code", lambda: code)
            then.setattr(remote, "as_left", lambda run, _: (code, run.fingerprints(code, steps(run))))
            crash(capsys, [*options, *out])

    crashed_under({"commit": commit, "changes": None}, lambda run: unfinished._steps(run.steps, commit))
    main([*options, *out, "--resume"])

    assert "this run was left by the code" in "".join(capsys.readouterr())
    whole, resumed = weights(tmp_path / "whole"), weights(tmp_path / "resumed")
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)
    [settings] = [event for event in built.records("wpt train")[-1].events if event.get("name") == "training.settings"]
    assert settings["attributes"]["fingerprints_of"]["commit"] == commit

    forget_steps(built.dock)
    shutil.rmtree(tmp_path / "resumed")
    crashed_under({"commit": "0" * 40, "changes": None}, lambda run: None)
    with pytest.raises(SystemExit) as refused:
        main([*options, *out, "--resume"])
    assert refused.value.code != 0


def test_a_dock_that_stops_during_a_run_loses_none_of_its_record_lines_nor_checkpoints(built, tmp_path, monkeypatch,
                                                                                       capsys):
    # the run trains on while its dock is down: the lines and the checkpoint made then arrive once it answers
    down, up = tmp_path / "down", tmp_path / "up"
    options = interrupting(built, tmp_path, f"""import pathlib, time
            pathlib.Path({str(up)!r}).touch()
            while not pathlib.Path({str(down)!r}).exists(): time.sleep(0.02)""")
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")

    def outage():
        while not up.exists():
            time.sleep(0.02)
        services.stop(built.dock, kill=True)
        down.touch()  # updates 3 to 5 and the checkpoint after update 4 meet no dock
        time.sleep(3)
        services.start_again(built.dock)

    cut = threading.Thread(target=outage)
    cut.start()
    main([*options, "--checkpoint-every", "2", "--run", "outlived", "--out", "model"])
    cut.join()

    [run] = [one for one in built.records("wpt train") if one.start["inputs"]["order"] == options[0]]
    assert [event["attributes"]["step"] for event in run.events if event.get("name") == "training.step"] == [1, 2, 3, 4, 5]
    assert run.end["status"] == "succeeded" and (tmp_path / "model" / "model.safetensors").is_file()
    assert "the dock does not answer" in "".join(capsys.readouterr())


class Command:
    """wpt train run as a person runs it, in a process of its own, its lines read as they come."""

    def __init__(self, arguments, folder, **settings):
        self.process = subprocess.Popen([sys.executable, "-m", "wpt", "train", *arguments], cwd=folder,
                                        env={**os.environ, **settings}, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", process_group=0)
        self.lines, self.came = [], threading.Condition()
        self.reader = threading.Thread(target=self._read)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            with self.came:
                self.lines.append(line)
                self.came.notify_all()

    def said(self, text, longest=120):
        with self.came:
            assert self.came.wait_for(lambda: any(text in line for line in self.lines), longest), "".join(self.lines)

    def ended(self, longest) -> int:
        try:
            return self.process.wait(longest)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            raise AssertionError("it did not end:\n" + "".join(self.lines)) from None
        finally:
            self.reader.join(30)

    @property
    def output(self):
        return "".join(self.lines)


def cut_off(built, tmp_path, gone=lambda dock: services.stop(dock, kill=True), **settings):
    """(the options of a run whose dock goes for good during update 3, the command that runs it, once the dock is
    gone)."""
    up, down = tmp_path / "up", tmp_path / "down"
    options = interrupting(built, tmp_path, f"""import pathlib, time
            pathlib.Path({str(up)!r}).touch()
            while not pathlib.Path({str(down)!r}).exists(): time.sleep(0.02)""")
    options += ["--checkpoint-every", "2", "--out", "model"]
    command = Command([*options, *settings.pop("more", [])], tmp_path, **settings)
    while not up.exists():
        assert command.process.poll() is None, command.output
        time.sleep(0.02)
    gone(built.dock)
    down.touch()
    return options, command


def goes_on_from_the_kept_checkpoint(built, options, tmp_path, at_least):
    """The checkpoint kept in the model folder holds at least that update, and --resume makes the model from it."""
    kept = load_state(tmp_path / "model" / "checkpoint" / "checkpoint.safetensors", only=("step",))
    assert kept["step"] >= at_least
    services.stop(built.dock, kill=True)
    services.start_again(built.dock)
    main([*options, "--resume"])
    assert (tmp_path / "model" / "model.safetensors").is_file()


@pytest.mark.parametrize("gone, waits", [(lambda dock: services.stop(dock, kill=True), "the dock does not answer"),
                                         (services.freeze, "update     4")], ids=["stopped", "frozen"])
def test_a_second_ctrl_c_ends_a_run_whose_dock_is_silent_and_what_did_not_reach_it_is_kept_or_named(
        built, tmp_path, gone, waits):
    # frozen: it takes the connections and never answers, so the run is held inside a call rather than between two
    options, command = cut_off(built, tmp_path, gone, more=["--run", "left"], WPT_LINK_CHECKPOINTS="every",
                               DOCK_RETRY_SECONDS="3600")
    command.said(waits)
    time.sleep(1)
    command.process.send_signal(signal.SIGINT)
    time.sleep(1)
    assert command.process.poll() is None  # one asks the run to stop once everything is on the dock
    command.process.send_signal(signal.SIGINT)
    assert command.ended(45) == 3, command.output  # its record is not whole
    assert "model/checkpoint" in command.output and "without --run" in command.output  # where it is, how to go on
    assert re.search(r"[1-9]\d* lines of its record", command.output)
    goes_on_from_the_kept_checkpoint(built, options, tmp_path, 4)


@pytest.mark.parametrize("more", [[], ["--run", "left"]], ids=["folder", "dock"])
def test_a_run_whose_dock_never_comes_back_waits_once_and_leaves_its_last_update_on_this_machine(built, tmp_path, more):
    options, command = cut_off(built, tmp_path, more=more, DOCK_RETRY_SECONDS="8")
    command.said("the dock does not answer")
    began = time.monotonic()
    assert command.ended(100) == 3, command.output
    assert time.monotonic() - began < 8 + 30  # the patience once, then the end: never the patience again per call
    assert re.search(r"[1-9]\d* lines of its record", command.output)
    assert "model/checkpoint" in command.output
    goes_on_from_the_kept_checkpoint(built, options, tmp_path, 3)


def staged(built, tmp_path, crash_at, best=None):
    """The options of a run of two stages on the CPU: updates of 256 tokens over the size's tokens, shared 1 to
    11 (the corpus's 4,608 to 7,680 tokens make 2 updates of the first
    stage), cut after update 6: 2 updates of 16 windows of 16 tokens, then
    4 updates of 1 window of 256 tokens, whose optimizer raises at update
    crash_at when CRASH is set."""
    options = interrupting(built, tmp_path, "if os.environ.get('CRASH'): raise RuntimeError('power cut')", crash_at,
                           best)
    options[0] = built.order("staged", training={
        "stages": [{"block_size": 16, "share": 1}, {"block_size": 256, "share": 11}], "tokens_per_update": 256,
        "last_update": 6,
        "optimizer": str(tmp_path / "interrupting.py")})
    return [*options, "--checkpoint-every", "2"]


def stage_spans(run):
    return [event["attributes"] for event in run.events
            if event["kind"] == "span_start" and event["name"] == "training.stage"]


def step_windows(run):
    return [(event["attributes"]["step"], event["attributes"]["block_size"]) for event in run.events
            if event.get("name") == "training.step"]


def test_stages_train_in_order_and_a_run_resumes_across_their_boundary(built, tmp_path, monkeypatch, capsys):
    # a crash at the first step of the second stage resumes from the
    # checkpoint the first stage's end wrote, and gives the model of a run
    # never interrupted (the long windows in segments of 128 tokens, as a
    # 16 GB GPU would run them); each stage draws its own batch
    options = staged(built, tmp_path, 3)
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")
    main([*options, "--out", "whole", "--segment", "128"])
    forget_steps(built.dock)
    monkeypatch.setenv("CRASH", "1")
    crash(capsys, [*options, "--out", "resumed"])
    monkeypatch.delenv("CRASH")
    main([*options, "--out", "resumed", "--segment", "128", "--resume"])

    whole, resumed = weights(tmp_path / "whole"), weights(tmp_path / "resumed")
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)
    assert load_model(tmp_path / "resumed").config.block_size == 256  # the model's context: the last stage's
    provenance = json.loads((tmp_path / "resumed" / "provenance.json").read_text())
    assert provenance["steps"][0]["stages"] == [
        {"block_size": 16, "steps": 2, "batch_size": 16, "first_step": 1, "last_step": 2},
        {"block_size": 256, "steps": 4, "batch_size": 1, "first_step": 3, "last_step": 6}]

    uninterrupted, crashed, again = built.records("wpt train")
    assert [(s["stage"], s["block_size"], s["batch_size"], s["first_step"], s["last_step"])
            for s in stage_spans(uninterrupted)] == [(1, 16, 16, 1, 2), (2, 256, 1, 3, 6)]
    assert step_windows(uninterrupted) == [(1, 16), (2, 16), (3, 256), (4, 256), (5, 256), (6, 256)]
    assert [(s["stage"], s["resumed_at"]) for s in stage_spans(again)] == [(2, 3)]
    assert step_windows(again) == [(3, 256), (4, 256), (5, 256), (6, 256)]


def test_a_run_resumed_in_the_middle_of_a_later_stage_keeps_its_best_weights(built, tmp_path, monkeypatch, capsys):
    # the method judges only step 4's evaluation the best: a crash at step 5
    # resumes from step 4's checkpoint, inside the second stage, with that
    # best kept, so the folder holds the same weights from the same step as
    # a run never interrupted, and the resumed run trains steps 5 and 6 only
    options = staged(built, tmp_path, 5, best=4)
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")
    main([*options, "--out", "whole"])
    forget_steps(built.dock)
    monkeypatch.setenv("CRASH", "1")
    crash(capsys, [*options, "--out", "resumed"])
    monkeypatch.delenv("CRASH")
    main([*options, "--out", "resumed", "--resume"])

    whole, resumed = weights(tmp_path / "whole"), weights(tmp_path / "resumed")
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)
    for out in ("whole", "resumed"):
        provenance = json.loads((tmp_path / out / "provenance.json").read_text())
        assert (provenance["steps"][0]["weights_update"], provenance["steps"][0]["updates"]) == (4, 6)
    uninterrupted, crashed, again = built.records("wpt train")
    assert [(s["stage"], s["first_step"], s["resumed_at"]) for s in stage_spans(again)] == [(2, 3, 5)]
    assert step_windows(again) == [(5, 256), (6, 256)]


def test_the_model_card_names_the_updates_trained_and_the_update_of_its_weights(built, tmp_path):
    # a published model says how far each step trained and which update its
    # weights come from, even when its optimizer stopped early and kept an
    # earlier update
    strategy = tmp_path / "cpu.py"
    strategy.write_text("import torch\nfrom wpt_training import Strategy\n\n"
                        "def start():\n    return Strategy(torch.device('cpu'))\n")
    method = tmp_path / "early.py"
    method.write_text(
        "import torch\nfrom wpt_training import Optimizer, Verdict\n\nSETTINGS = {}\n\n"
        "class Early(Optimizer):\n"
        "    def __init__(self, model):\n"
        "        self.optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)\n\n"
        "    def evaluated(self, step, val_loss):\n"
        "        return Verdict(best=step == 2, stop=step == 4)\n\n"
        "def start(model, settings, run):\n    return Early(model)\n")
    order = built.order("early", training={**one_stage(10), "optimizer": str(method)})
    main([order, built.corpus_id, "--out", "model", "--strategy", str(strategy)])

    provenance = json.loads((tmp_path / "model" / "provenance.json").read_text())
    assert (provenance["steps"][0]["updates"], provenance["steps"][0]["weights_update"]) == (4, 2)
    card = (tmp_path / "model" / "README.md").read_text()
    assert "1. `read-text`: method next-token, optimizer early, environment text-windows; 4 updates (limit 10), " \
           "the weights of update 2" in card


def test_streamed_training_never_copies_the_whole_corpus_to_disk(built, tmp_path, monkeypatch):
    # --stream trains from a few token files at a time, so the gpu worker
    # needs disk only for those, and the model folder names its texts as usual
    monkeypatch.setenv("WPT_WORKER_FOLDER", str(tmp_path / "worker"))  # the local worker's, kept
    main([built.order("two", training=one_stage(2)), built.corpus_id, "--out", "model", "--stream",
          "--stream-shards", "1"])

    assert not list((tmp_path / "worker" / "job" / "scratch" / "tokens").glob("*.u32"))  # no copy of the tokens
    provenance = json.loads((tmp_path / "model" / "provenance.json").read_text())
    assert provenance["corpus"]["id"] == built.corpus_id and provenance["texts"] > 0
    assert load_model(tmp_path / "model").config.block_size == 16


def test_a_stop_saves_a_checkpoint_even_when_the_run_writes_none_during_a_step(built, tmp_path, monkeypatch):
    # a stop keeps what the machines did, whatever --checkpoint-every says
    options = [*interrupting(built, tmp_path, "signal.raise_signal(signal.SIGTERM)"), "--checkpoint-every", "0"]
    with pytest.raises(SystemExit) as stopped:
        main([*options, "--out", "here"])
    assert stopped.value.code == 130
    assert load_state(tmp_path / "here" / "checkpoint" / "checkpoint.safetensors")["step"] == 3


def test_a_run_stops_at_its_limit_prints_what_it_measured_and_resumes(built, tmp_path, capsys):
    # a short run to measure speed needs nobody to stop it: the speed and the
    # time of the whole run come from the updates after the first, which also
    # compiles the kernels, and the run goes on from its checkpoint
    command = [built.order("five", training=one_stage(5)), built.corpus_id, "--out", "model"]
    with pytest.raises(SystemExit) as stopped:
        main([*command, "--stop-after-updates", "3"])
    assert stopped.value.code == 130
    printed = capsys.readouterr().out
    assert "measured 2 updates in " in printed and " tokens per second" in printed
    assert "the run's 320 tokens of text windows take " in printed  # 5 updates of 4 windows of 16 tokens
    assert load_state(tmp_path / "model" / "checkpoint" / "checkpoint.safetensors")["step"] == 3
    [run] = built.records("wpt train")
    [measured] = [e for e in run.events if e.get("name") == "training.measured"]
    assert measured["values"]["updates"] == 2 and measured["values"]["tokens_per_second"] > 0
    assert measured["values"]["projected_hours_left"] == pytest.approx(measured["values"]["projected_hours"] * 2 / 5)
    assert run.end["exit_code"] == 130

    main([*command, "--resume"])
    assert (tmp_path / "model" / "config.json").is_file()
    assert [e["attributes"]["step"] for e in built.records("wpt train")[-1].events
            if e.get("name") == "training.resumed"] == [3]


def test_the_update_asked_for_is_profiled_into_the_record_and_training_goes_on(built, tmp_path):
    # the profile of update 2 lands in the run's record, whatever the device; a run that does not ask has none
    order = built.order("three", training=one_stage(3))
    main([order, built.corpus_id, "--out", "model", "--profile-update", "2"])
    [run] = built.records("wpt train")
    text = dock_api.read_record(built.dock, run.folder, "profile.txt").decode()
    assert text.startswith("update 2: ") and "seconds by part:" in text and "data (environment.batch)" in text
    assert "learn 1" in text and "optimizer step" in text and "everything after" in text
    assert "top 40 by self CPU time:" in text and "os.cpu_count()" in text
    assert load_model(tmp_path / "model").config.block_size == 16  # the run finished

    main([order, built.corpus_id, "--out", "other"])
    assert "profile.txt" not in dock_api.record_files(built.dock, built.records("wpt train")[-1].folder)


def test_a_dock_that_fails_while_the_last_corpus_is_found_refuses_the_run_in_one_line(built, monkeypatch, capsys):
    from wpt_services import freight as api

    def failing(key, dock=None):
        raise DockError("the bucket does not answer")

    monkeypatch.setattr(api, "delivery", failing)  # the run asks the dock for the deliveries the order names
    monkeypatch.setattr(api, "deliveries_on", lambda dock=None: failing(None))
    with pytest.raises(SystemExit) as refused:
        main(["d:s"])
    assert refused.value.code == 2 and bare(capsys.readouterr().err) == "DockError: the bucket does not answer\n"


def test_wpt_train_without_a_corpus_id_reads_the_corpus_the_depot_built_for_its_data_section(built, tmp_path, capsys):
    # without a corpus delivery of the order on the dock, a corpus the depot built from the order's snapshot, with
    # its data section and vocabulary, at its size, is the order's: the dock holds it, no depot is read
    whole = built.snapshot("later")  # every token
    order = built.order("three", training=one_stage(3), snapshot="later")  # total_tokens: every token of later
    size = json.loads((tmp_path / "data" / "orders" / "three.json").read_text())["data"]["total_tokens"]
    with pytest.raises(SystemExit) as refused:  # only the corpus of every token is built, not that size
        main([order, "--out", "model"])
    said = bare(capsys.readouterr().err)
    assert refused.value.code == 2 and f"no fresh corpus of snapshot {built.names['later']} of the depot fox with the vocabulary " \
        f"{built.vocabulary} at the size {size:,}" in said and "run `wpt build-resources FAMILY:SIZE`" in said

    sized = built.sized("later", size)["id"]
    main([order, "--out", "model"])
    assert json.loads((tmp_path / "model" / "provenance.json").read_text())["corpus"]["id"] == sized

    main([order, whole, "--out", "given"])  # a corpus id given wins
    assert json.loads((tmp_path / "given" / "provenance.json").read_text())["corpus"]["id"] == whole
    with pytest.raises(SystemExit) as refused:  # a start of an id that names no corpus
        main([order, "0" * 8, "--out", "other"])
    assert refused.value.code == 2 and "no corpus 00000000" in capsys.readouterr().err


def test_a_order_whose_snapshot_reads_another_change_or_digest_or_is_missing_finds_no_corpus(built, tmp_path):
    # the change and the digest prove which texts the snapshot holds: an order that says others names other texts,
    # and no corpus built or delivered from them; no depot is read to say so
    from wpt.train import InputError, find_corpus, load_data
    data = load_data(built.order("three", training=one_stage(3)))
    built.sized("d", data["total_tokens"])
    assert find_corpus(built.dock, None, data)["build_key"]
    for wrong in ({"change": data["change"] + 1}, {"digest": "0" * 64}, {"snapshot": "never"},
                  {"depot": "elsewhere"}):
        with pytest.raises(InputError, match="no fresh corpus of snapshot .*run `wpt build-resources FAMILY:SIZE`"):
            find_corpus(built.dock, None, {**data, **wrong})


def test_a_corpus_the_depot_built_under_other_selection_rules_is_not_the_order_s(built):
    # its build key covered the rules: one built under rules that no longer hold chose other texts
    from wpt.train import find_corpus, load_data
    from corpus_build import RULES
    data = load_data(built.order("three", training=one_stage(3)))
    record = built.sized("d", data["total_tokens"])
    dock_api.put_json(built.dock, f"{corpora.folder_of(record)}/{corpora.RECORD}", {**record, "rules": RULES - 1})
    with pytest.raises(InputError, match="no fresh corpus of snapshot .*run `wpt build-resources FAMILY:SIZE`"):
        find_corpus(built.dock, None, data)


def test_a_order_whose_only_corpus_lists_its_token_files_in_one_list_is_told_the_build_that_makes_one(built):
    # without a corpus id, an old corpus of the build key must not pass for one never built
    from wpt.train import InputError, find_corpus, load_data
    data = load_data(built.order("old-layout", training=one_stage(3)))
    record = built.sized("d", data["total_tokens"])
    dock_api.put_json(built.dock, f"{corpora.folder_of(record)}/{corpora.RECORD}",
                         {**record, "shards": [one for kept in record["shards"].values() for one in kept]})

    with pytest.raises(InputError, match=r"does not list its token files by kind.*wpt build-resources"):
        find_corpus(built.dock, None, data)


def test_an_order_that_names_a_dataset_and_a_corpus_built_from_one_are_refused(built, tmp_path, capsys):
    # the orders and the corpora of before snapshots: an order names a snapshot, and a corpus built from a
    # dataset, which the dock may still hold, trains no order; neither reaches a depot
    record = readers.find(built.dock, built.corpus_id)
    legacy = {key: value for key, value in record.items() if key not in ("build_key", "snapshot", "data")}
    legacy.update(id="1e9acy" + record["id"][6:], dataset={"id": "fox-1", "name": "classics", "revision": 1})
    dock_api.put_json(built.dock, f"{corpora.FOLDER}/classics-1e9acy00/{corpora.RECORD}", legacy)  # its files stay where they are
    folder = tmp_path / "data" / "orders"
    order = json.loads((folder / "d.json").read_text())
    order["data"] = {"depot": built.depot.name(), "dataset": "classics", "total_tokens": record["total_tokens"]}
    (folder / "old.json").write_text(json.dumps(order))

    assert "at data: names a dataset; an order names a snapshot" in refusal(capsys, ["old:s", "--out", "model"])
    said = refusal(capsys, ["d:s", legacy["id"][:12], "--out", "model"])
    assert f"corpus {legacy['id']} was built from dataset 'classics'" in said and "wpt build-resources" in said
    assert not (tmp_path / "model").exists()


def test_a_order_naming_its_depot_by_a_web_address_finds_its_corpus_without_reading_the_depot(built, monkeypatch):
    # a machine without the depot's file finds the corpus of an order of a snapshot on the dock alone: the corpus
    # names the depot by the address the order gives, and the snapshot by its name, change and digest
    from wpt.train import InputError, find_corpus, load_corpus

    monkeypatch.delenv("DEPOT")
    address = "https://depot.example.org"
    size = readers.find(built.dock, built.corpus_id)["total_tokens"]
    data = {**built.data("d", size), "depot": address}
    public = built.sized("d", size, url=address)

    record = find_corpus(built.dock, None, data)

    assert record["id"] == public["id"] and record["depot"] == address
    load_corpus(built.dock, record, {"data": data})
    with pytest.raises(InputError, match="wpt build-resources"):
        find_corpus(built.dock, None, {**data, "total_tokens": size - 1})  # that size is not built


def test_a_stopped_run_saves_its_step_and_continues_on_another_machine(built, tmp_path, monkeypatch):
    # a machine taken back (SIGTERM) or Ctrl+C loses no step; with --run the
    # checkpoint is on the dock, so another model folder, as on another machine
    # using the same dock, continues it and gives the model of an unbroken run,
    # though WPT_LINK_CHECKPOINTS leaves it at its default, step-ends.
    # SIGTERM, not SIGINT: a shell starts background commands with SIGINT
    # ignored, and an ignored signal stays ignored
    options = [*interrupting(built, tmp_path, "if os.environ.get('STOP'): signal.raise_signal(signal.SIGTERM)"),
               "--checkpoint-every", "100"]
    main([*options, "--out", "whole"])
    forget_steps(built.dock)

    monkeypatch.setenv("STOP", "1")
    with pytest.raises(SystemExit) as stopped:
        main([*options, "--out", "here", "--run", "fox-1"])
    monkeypatch.delenv("STOP")
    assert stopped.value.code == 130 and not (tmp_path / "here" / "checkpoint").exists()
    saved = checkpoint(built.dock, "fox-1")
    assert load_state(dock_files.into(built.dock, saved, tmp_path / "saved"))["step"] == 3  # not a multiple of 100: the signal
    main([*options, "--out", "there", "--run", "fox-1", "--resume"])

    whole, there = weights(tmp_path / "whole"), weights(tmp_path / "there")
    assert all(torch.equal(whole[k], there[k]) for k in whole)
    assert checkpoint(built.dock, "fox-1") is None and not dock_files.has(built.dock, saved)


def test_a_crashed_run_starts_again_on_its_own(built, on_the_cpu, tmp_path):
    # a long run must survive a crash nobody watches: the processes start again
    # and continue from the checkpoint, without anyone typing --resume
    options = [*interrupting(
        built, tmp_path, "if os.environ.get('CRASH') and os.environ['TORCHELASTIC_RESTART_COUNT'] == '0': "
                         "raise RuntimeError('power cut')"), "--checkpoint-every", "2"]
    subprocess.run([sys.executable, "-m", "wpt", "train", *options, "--out", "whole"], cwd=tmp_path, check=True)
    forget_steps(built.dock)
    run = subprocess.run([sys.executable, "-m", "wpt", "train", *options, "--out", "restarted"],
                         cwd=tmp_path, env={**os.environ, "CRASH": "1", "WPT_MAX_RESTARTS": "1"},
                         capture_output=True, text=True)

    assert run.returncode == 0, run.stderr
    assert "power cut" in run.stderr and "starting every process again (1 of 1 restarts)" in run.stderr
    assert "read-text: resumed from update 2" in run.stdout
    whole, restarted = weights(tmp_path / "whole"), weights(tmp_path / "restarted")
    assert all(torch.equal(whole[k], restarted[k]) for k in whole)
    # one command, one record: both attempts and the restart between them
    record = built.records("wpt train")[-1]
    assert record.start["arguments"][-2:] == ["--out", "restarted"] and record.end["status"] == "succeeded"
    assert [e["attributes"]["step"] for e in record.events if e.get("name") == "training.step"] == [1, 2, 3, 4, 5]
    assert any("starting every process again" in e.get("text", "") for e in record.events)
    assert record.ids["outputs"]["weights"] == {
        "model.safetensors": hashlib.sha256((tmp_path / "restarted" / "model.safetensors").read_bytes()).hexdigest()}


def test_a_new_model_that_cannot_take_an_empty_place_is_kept_and_named(built, tmp_path, monkeypatch, capsys):
    # with no earlier folder, a refused rename must not delete the only copy of the new model; the checkpoint
    # lives on the dock (--run), so no checkpoint folder takes the target's place first
    real = os.replace

    def refuse_the_target(source, target):
        if Path(target).name == "model":
            raise PermissionError(13, "Permission denied", str(source))
        real(source, target)

    monkeypatch.setattr(os, "replace", refuse_the_target)
    with pytest.raises(PermissionError):
        main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model", "--run", "fox-2"])
    [kept] = [path for path in tmp_path.iterdir() if path.name.startswith(".model-")]
    assert not (tmp_path / "model").exists()
    assert json.loads((kept / "provenance.json").read_text())["order_name"] == "three:s"
    assert str(kept) in capsys.readouterr().err


def test_a_new_model_that_cannot_take_the_place_of_its_own_checkpoint_folder_is_kept_and_named(built, tmp_path,
                                                                                             monkeypatch, capsys):
    # without --run, the target holds only what this run's checkpoint left
    # there: a refused rename keeps the new model, which has no other copy,
    # and names it
    real = os.replace

    def refuse_the_new_one(source, target):
        if Path(target).name == "model" and not Path(source).name.startswith(".model-replaced-"):
            raise PermissionError(13, "Permission denied", str(source))
        real(source, target)

    monkeypatch.setattr(os, "replace", refuse_the_new_one)
    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "every")  # the step's last checkpoint comes into the model folder
    with pytest.raises(PermissionError):
        main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])
    assert list((tmp_path / "model").iterdir()) == []
    [kept] = [path for path in tmp_path.iterdir() if path.name.startswith(".model-")]
    assert json.loads((kept / "provenance.json").read_text())["order_name"] == "three:s"
    assert f"it is kept in {kept}" in capsys.readouterr().err
    monkeypatch.setattr(os, "replace", real)
    main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])  # reuses the step
    assert (tmp_path / "model" / "config.json").exists()
    assert kept.is_dir()  # the run wrote its own folder: the kept one is left to remove by hand


def test_a_restore_failure_inside_a_broken_record_still_keeps_both_models(built, tmp_path, monkeypatch, capsys):
    # a broken record turns RestoreFailed into RecordError on its way out of
    # the span: the folders, not the error's type, decide what is kept
    import wpt.train
    from wpt_telemetry import RecordError

    main(["d:s", built.corpus_id, "--out", "model"])
    earlier = (tmp_path / "model" / "model.safetensors").read_bytes()
    real_replace, real_folder = os.replace, wpt.train._replace_folder

    def refuse_every_move_into_the_target(source, target):
        if Path(target).name == "model":
            raise PermissionError(13, "Permission denied", str(source))
        real_replace(source, target)

    def replace_while_the_record_breaks(new, target, telemetry):
        try:
            real_folder(new, target, telemetry)
        except wpt.train.RestoreFailed as failed:
            raise RecordError("the record broke too") from failed

    monkeypatch.setattr(os, "replace", refuse_every_move_into_the_target)
    monkeypatch.setattr(wpt.train, "_replace_folder", replace_while_the_record_breaks)
    with pytest.raises(SystemExit) as stopped:
        main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", "model"])
    assert stopped.value.code == 3 and not (tmp_path / "model").exists()
    [aside] = [path for path in tmp_path.iterdir() if path.name.startswith(".model-replaced-")]
    [new] = [path for path in tmp_path.iterdir() if path.name.startswith(".model-") and path != aside]
    assert (aside / "model.safetensors").read_bytes() == earlier
    assert json.loads((new / "provenance.json").read_text())["order_name"] == "three:s"
    err = capsys.readouterr().err
    assert str(new) in err and str(aside) in err


def test_only_each_step_s_end_comes_back_from_the_gpu_worker_unless_every_checkpoint_is_asked(built, tmp_path,
                                                                                              monkeypatch, capsys):
    # by default (an empty value too, as a copied .env.example gives) the
    # dock gets no checkpoint during a step, only the step's result at its
    # end; WPT_LINK_CHECKPOINTS=every sends each checkpoint; another value is
    # refused before the gpu worker starts
    def checkpoints_set(out, mode):
        monkeypatch.setenv("WPT_LINK_CHECKPOINTS", mode)
        forget_steps(built.dock)
        main([built.order("three", training=one_stage(3)), built.corpus_id, "--out", out, "--checkpoint-every",
              "1", "--run", "fox-1"])
        run = built.records("wpt train")[-1]
        assert [e["attributes"]["step"] for e in run.events
                if e["kind"] == "span_start" and e["name"] == "training.step_kept"] == ["read-text"]
        return len([e for e in run.events
                    if e.get("name") == "training.checkpoint_saved"])

    assert checkpoints_set("ends", "") == 0
    assert checkpoints_set("every", "every") == 3

    monkeypatch.setenv("WPT_LINK_CHECKPOINTS", "sometimes")
    with pytest.raises(SystemExit) as refused:
        main(["d:s", built.corpus_id, "--out", "model"])
    assert refused.value.code == 2 and "WPT_LINK_CHECKPOINTS='sometimes': one of every, step-ends" in \
        capsys.readouterr().err


def refusal(capsys, argv) -> str:
    """What wpt train wrote on its error output when it refused argv (exit code 2)."""
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 2
    return capsys.readouterr().err


def test_a_stale_corpus_is_refused_until_it_is_built_again(built, tmp_path, capsys):
    # an admitted erasure reached a text the corpus holds: training on it would learn the erased passage
    record = readers.find(built.dock, built.corpus_id)
    text = readers.rows(built.dock, record, "texts")[0]["id"]
    corpora.mark_stale(built.dock, [text], [f"{built.depot.name()}-1"])

    said = refusal(capsys, [built.order("stale"), built.corpus_id, "--out", "model"])
    assert "is stale" in said
    assert "run `wpt build-resources FAMILY:SIZE`" in said
    assert not (tmp_path / "model").exists()


def test_a_corpus_that_does_not_list_its_token_files_by_kind_is_refused_with_the_build_that_makes_one():
    # each step reads the token files of the kinds it names: a corpus of one list cannot say which are which
    record = {"id": "old", "build_key": "k", "shards": [{"path": "shard-0.bin"}], "total_tokens": 10}

    with pytest.raises(InputError, match=r"does not list its token files by kind.*wpt build-resources"):
        check_record(record, {"data": {"total_tokens": 10}})


def test_a_corpus_with_fewer_tokens_than_the_order_s_total_is_refused(built, tmp_path, capsys):
    record = readers.find(built.dock, built.corpus_id)
    order = json.loads((tmp_path / "data" / "orders" / "d.json").read_text())
    order["data"]["total_tokens"] = record["total_tokens"] + 1
    (tmp_path / "data" / "orders" / "long.json").write_text(json.dumps(order))

    assert "holds" in refusal(capsys, ["long:s", built.corpus_id, "--out", "model"])  # built at no size


def test_a_corpus_built_at_the_order_s_size_trains_on_what_it_holds_and_the_record_says_how_much(built, tmp_path):
    # total_tokens is the size the order asks for and a ceiling: a corpus built at that size never passes it, so
    # it may hold fewer tokens of plain text, and training reads them all, found by its size or given by its id
    whole = readers.find(built.dock, built.corpus_id)["total_tokens"]
    asked = whole + 500  # more than the snapshot holds: the corpus built at that size holds every token, fewer
    folder = tmp_path / "data" / "orders"
    order = json.loads((folder / "d.json").read_text())
    order["data"]["total_tokens"] = asked
    (folder / "ceiling.json").write_text(json.dumps(order))
    sized = built.sized("d", asked)
    assert sized["max_tokens"] == asked and sized["total_tokens"] == whole

    main(["ceiling:s", "--out", "model"])

    provenance = json.loads((tmp_path / "model" / "provenance.json").read_text())
    assert provenance["corpus"]["id"] == sized["id"] and provenance["learned"]["plain"] == whole
    warned = [event["text"] for event in built.records("wpt train")[-1].events
              if event["kind"] == "log" and event["severity"] == "warning"]
    assert any(f"step 1 read-text reads the first {whole:,} tokens of plain text, all that corpus {sized['id']} "
               f"holds, not the {asked:,} it asks for" in text for text in warned)
    main(["ceiling:s", sized["id"], "--out", "given"])  # given by its id, the same rule
    assert json.loads((tmp_path / "given" / "provenance.json").read_text())["learned"]["plain"] == whole


def test_each_size_reads_the_smaller_of_its_prefix_and_what_a_corpus_built_at_the_order_s_size_holds():
    # a size of a family reads its own prefix; a corpus built at the family's size reads at most what it holds
    from wpt.train import with_prefixes

    def stepped(prefix):
        return {"step": "read-text", "settings": {"stages": [{"block_size": 16, "share": 1}],
                                                  "tokens_per_update": 16, "prefix_tokens": prefix}}
    order = {"data": {"total_tokens": 5000}, "steps": [stepped(4000), stepped(800)]}
    record = {"id": "c", "total_tokens": 900, "tokenizer": {"sha256": "0" * 64}}
    said = []

    at_size = with_prefixes(order, {**record, "max_tokens": 5000}, said.append)
    other = with_prefixes(order, {**record, "max_tokens": None}, said.append)

    assert [one["settings"]["prefix_tokens"] for one in at_size["steps"]] == [900, 800]
    assert len(said) == 1 and said[0].startswith("step 1 read-text reads the first 900 tokens")
    assert [one["settings"]["prefix_tokens"] for one in other["steps"]] == [4000, 800]  # check_corpus refuses it


def test_a_plain_order_trains_on_the_first_total_tokens_of_its_corpus(built, tmp_path):
    folder = tmp_path / "data" / "orders"
    order = json.loads((folder / "d.json").read_text())
    order["data"]["total_tokens"] = 3000  # fewer than the corpus holds
    (folder / "short.json").write_text(json.dumps(order))

    main(["short:s", built.corpus_id, "--out", "model"])

    provenance = json.loads((tmp_path / "model" / "provenance.json").read_text())
    assert provenance["learned"]["plain"] == 3000 < readers.find(built.dock, built.corpus_id)["total_tokens"]


def test_an_order_that_reads_its_text_twice_trains_twice_the_updates_and_says_so_in_its_record_and_card(built,
                                                                                                         tmp_path):
    # the same prefix, read twice; the run's record, provenance.json and the
    # model card say how many times and how many tokens
    folder = tmp_path / "data" / "orders"
    order = json.loads((folder / "d.json").read_text())
    order["data"]["total_tokens"] = 3000
    del order["steps"][0]["settings"]["last_update"]  # the whole schedule: 6,000 tokens in updates of 64
    order["steps"][0]["settings"]["readings"] = 2
    (folder / "twice.json").write_text(json.dumps(order))

    main(["twice:s", built.corpus_id, "--out", "model"])

    provenance = json.loads((tmp_path / "model" / "provenance.json").read_text())
    [step] = provenance["steps"]
    # 6,000 tokens in updates of 64: 93.75 updates, 94; one reading would make 47 (46.875)
    assert step["settings"]["readings"] == 2 and step["updates"] == 94
    assert [(one["steps"], one["batch_size"]) for one in step["stages"]] == [(94, 4)]
    assert provenance["learned"]["plain"] == 3000
    said = [event["text"] for event in built.records("wpt train")[-1].events if event["kind"] == "log"]
    times = 94 * 64 / 3000
    assert (f"step 1 read-text reads the first 3,000 tokens of plain text {times:.2f} times (readings 2): 94 "
            "updates, 6,016 tokens trained") in said
    assert f"its 3,000 tokens of plain text read {times:.2f} times (readings 2)" in \
        (tmp_path / "model" / "README.md").read_text()
    # the weight decay used, the order's over the readings, is in the run's record
    decay = order["steps"][0]["optimizer"]["settings"].get("weight_decay", 0.1)
    assert any(f"; weight decay {decay / 2:g} (weight_decay {decay:g} over 2 readings)" in text for text in said)


def test_each_step_that_reads_text_says_how_many_times_its_stages_read_it_and_warns_when_not_its_readings():
    from wpt.train import readings
    from wpt_model import PARTS
    from wpt_training import load_step

    def step(readings_, prefix, **more):
        return load_step({"step": "read-text", "settings": {
            "stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 64, "prefix_tokens": prefix,
            "readings": readings_, **more}}, PARTS)
    assert readings([step(2, 6400)]) == [("step 1 read-text reads the first 6,400 tokens of plain text 2.00 times "
                                          "(readings 2): 200 updates, 12,800 tokens trained", False)]
    # 100 tokens make 1.56 updates, 2: the rounding of a very short step strays from its reading, and says so
    [(line, strays)] = readings([step(1, 100)])
    assert strays and line.startswith("step 1 read-text reads the first 100 tokens of plain text 1.28 times "
                                      "(readings 1)")
    # a step cut by last_update is a part of its schedule: it says where it ends, and warns of nothing
    [(line, strays)] = readings([step(1, 6400, last_update=10)])
    assert not strays and line.endswith("it ends after update 10 of its schedule (last_update)")


def test_recompute_from_narrows_recompute_and_is_refused_alone(capsys):
    # --recompute-from (or WPT_RECOMPUTE_FROM) goes with --recompute
    from wpt.train import parse_args

    assert parse_args(["r", "--recompute", "--recompute-from", "8192"], environ={}).recompute_from == 8192
    assert parse_args(["r", "--recompute"], environ={"WPT_RECOMPUTE_FROM": "4096"}).recompute_from == 4096
    assert parse_args(["r"], environ={}).recompute_from == 0
    for refused in (["r", "--recompute-from", "8192"], ["r", "--recompute", "--recompute-from", "-1"]):
        with pytest.raises(SystemExit):
            parse_args(refused, environ={})
    said = capsys.readouterr().err
    assert "give --recompute too" in said and "0 (every stage) or a number of tokens" in said
