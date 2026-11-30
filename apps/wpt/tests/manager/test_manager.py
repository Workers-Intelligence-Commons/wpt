"""The wpt manager (docs/machines.md): one command that trains an order on
its corpus, already built onto the dock, through a local gpu worker, and
keeps the model on the dock under the run's name."""

import base64
import json

import pytest

from depot import NewText
from wpt_corpus import corpora
from wpt.manager import RUN_FILE, main, mount_point, task_images
from wpt.docked import main as dock_command
from wpt_telemetry import file_hashes


def test_the_manager_refuses_to_start_without_an_order(built, monkeypatch, capsys):
    monkeypatch.delenv("WPT_ORDER", raising=False)
    with pytest.raises(SystemExit) as refused:
        main([])
    assert refused.value.code == 2 and "WPT_ORDER is not set" in capsys.readouterr().err
    assert not built.records("wpt manager")


@pytest.mark.drafter
def test_one_command_trains_on_the_order_s_corpus_and_keeps_the_model_under_the_run_s_name(built, tmp_path,
                                                                                            monkeypatch, capsys):
    # with no run name, the manager makes one and writes it, with the
    # command to copy, into the git-ignored file; the model it trained comes
    # back out of the dock as the folder wpt train wrote, file for file,
    # and the manager's own copy of that folder is gone; it trains on the
    # corpus of the order's build key: its snapshot, data section and
    # vocabulary
    size = json.loads((tmp_path / "data" / "orders" / "d.json").read_text())["data"]["total_tokens"]
    corpus = built.sized("d", size)["id"]
    monkeypatch.setenv("WPT_ORDER", "d:s")
    monkeypatch.delenv("WPT_RUN", raising=False)
    main([])
    [copy_out] = [line for line in (tmp_path / RUN_FILE).read_text().splitlines() if not line.startswith("#")]
    name = copy_out.split()[4]
    assert name.startswith("d-")
    assert copy_out == f"uv run wpt copy-out {name} runs/{name}"
    assert copy_out in capsys.readouterr().out

    assert not (tmp_path / "runs" / "manager" / name).exists()
    assert dock_command(["copy-out", name, str(tmp_path / "copy")]) == 0
    [train] = built.records("wpt train")
    [written] = [e["attributes"]["files"] for e in train.events if e.get("name") == "model.files"]
    assert file_hashes(tmp_path / "copy") == written
    assert (tmp_path / "copy" / "config.json").is_file()
    assert (tmp_path / "copy" / "drafter" / "model.safetensors").is_file()

    [run] = built.records("wpt manager")
    assert run.end["status"] == "succeeded"
    assert [e["name"] for e in run.events if e["kind"] == "span_start" and e["name"].startswith("manager.")] == [
        "manager.corpus", "manager.workers", "manager.train", "manager.model"]
    assert [e["attributes"]["model"] for e in run.events if e.get("name") == "dock.model_kept"] == [name]
    assert train.start["arguments"][:2] == ["d:s", corpus] and "--run" in train.start["arguments"]


def test_a_corpus_the_settings_name_is_trained_on(built, monkeypatch):
    other = built.snapshot("later")  # the corpus last built, of another snapshot than the order's
    monkeypatch.setenv("WPT_ORDER", "d:s")
    monkeypatch.setenv("WPT_CORPUS", built.corpus_id[:12])
    main([])
    [run] = built.records("wpt manager")
    assert run.end["status"] == "succeeded"
    [train] = built.records("wpt train")
    assert built.corpus_id in train.start["arguments"] and other not in train.start["arguments"]


def test_a_order_whose_corpus_is_not_built_stops_the_run_before_anything_starts(built, monkeypatch, capsys):
    order = built.order("unbuilt")  # the snapshot d at the size of its whole corpus, a build key never built
    monkeypatch.setenv("WPT_ORDER", order)
    with pytest.raises(SystemExit) as refused:
        main([])
    err = capsys.readouterr().err
    assert refused.value.code == 2 and f"no fresh corpus of snapshot {built.names['d']}" in err and "wpt build-resources" in err
    [run] = built.records("wpt manager")
    assert [e["name"] for e in run.events if e["kind"] == "span_start" and e["name"].startswith("manager.")] == [
        "manager.corpus"]
    assert built.records("wpt train") == []


def test_the_images_to_build_are_those_the_corpus_s_tasks_name_each_once(built):
    def task(image):
        check = {"mode": "100755", "content": base64.b64encode(b"#!/bin/sh\necho 1\n").decode()}
        return NewText(kind="task", content=json.dumps({"task": {
            "instructions": "Say hello.", "image": image, "needs": [],
            "limits": {"max_turns": 2, "max_tokens": 6, "command_seconds": 5}}, "files": {}, "check": check}))

    assert task_images(built.dock, corpora.find(built.dock, built.corpus_id)) == []
    found = built.snapshot("tasks", [task("tiny"), task("agent"), task("tiny")])
    assert task_images(built.dock, corpora.find(built.dock, found)) == ["agent", "tiny"]


def test_the_manager_reads_its_settings_from_dot_env_when_the_environment_leaves_them_unset(built, tmp_path,
                                                                                          monkeypatch, capsys):
    monkeypatch.setenv("WPT_ORDER", "")  # empty, as Compose passes an unset setting: the .env file's counts
    (tmp_path / ".env").write_text("WPT_ORDER=no-such-order\n", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        main([])
    assert refused.value.code == 2 and "no-such-order" in capsys.readouterr().err


def test_a_dock_folder_counts_as_mounted_only_under_a_mount_point_other_than_the_root():
    # /proc/self/mountinfo's fifth field is the mount point, with a space written as \040
    mountinfo = ("1 0 0:1 / / rw - overlay overlay rw\n"
                 "2 1 0:2 / /store rw - ext4 /dev/a rw\n"
                 "3 1 0:3 / /my\\040repo rw - ext4 /dev/b rw\n")
    assert mount_point("/store/objects", mountinfo) == "/store"
    assert mount_point("/my repo/store", mountinfo) == "/my repo"
    assert mount_point("/home/user/dock", mountinfo) == "/"  # in the container's own layer
    assert mount_point("/storehouse", mountinfo) == "/"
