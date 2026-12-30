"""wpt doctor: one pass over what a machine needs, naming what is missing
and how to fix it."""

import os
import subprocess
from pathlib import Path

import pytest
import torch

import services
from scripted import healthy
from wpt.doctor import main
from wpt_utils.lines import bare

GIT = ["git", "-c", "user.name=T", "-c", "user.email=t@example.org"]


@pytest.fixture
def clean(built, tmp_path, monkeypatch):
    """A checkout with nothing uncommitted, and gpu workers named, so this
    machine's own GPU does not matter."""
    # not the files of the services, which run and so write and remove them meanwhile
    (tmp_path / ".gitignore").write_text(".env\n/dock*\n/depot*\n/freight*\n")
    subprocess.run([*GIT, "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run([*GIT, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*GIT, "commit", "-qm", "c"], cwd=tmp_path, check=True)
    monkeypatch.setenv("WPT_GPU_WORKERS", "wpt-worker://t@example.org:8470#pin")


def test_a_ready_machine_has_nothing_missing(clean, built, capsys):
    main([])
    printed = bare(capsys.readouterr().out)
    assert "MISSING" not in printed and printed.splitlines()[-1] == "nothing is missing"
    assert "dock: " in printed and "no GPU here, and WPT_GPU_WORKERS names the gpu workers" in printed
    assert "attention" not in printed  # decided on the gpu workers
    assert "GB free in" in printed


def test_a_machine_that_trains_here_names_what_computes_the_attention(clean, monkeypatch, capsys):
    monkeypatch.delenv("WPT_GPU_WORKERS")
    monkeypatch.setenv("WPT_KERNELS", "pytorch")
    monkeypatch.setattr("wpt.doctor.check_torch", lambda environ: ([], torch.device("cpu")))
    main([])
    assert "ok  attention: PyTorch" in bare(capsys.readouterr().out)


def test_every_gap_is_named_with_its_fix_in_one_pass(clean, built, tmp_path, monkeypatch, capsys):
    # three gaps at once: the dock does not open, the tools are not found, a file changes every key on the code
    (tmp_path / "new.txt").write_text("untracked")
    monkeypatch.delenv("DOCK")
    (tmp_path / "bin").mkdir()
    os.symlink(subprocess.run(["which", "git"], capture_output=True, text=True).stdout.strip(),
               tmp_path / "bin" / "git")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    with pytest.raises(SystemExit) as gaps:
        main([])
    assert gaps.value.code == 1
    printed = bare(capsys.readouterr().out)
    assert "MISSING  dock: " in printed and "fix: set DOCK" in printed
    assert "MISSING  rustc: not found" in printed and "MISSING  cargo: not found" in printed
    assert "fix: install a Rust toolchain" in printed
    assert "MISSING  checkout: 0 uncommitted and 2 untracked files" in printed  # bin/ and new.txt
    assert printed.splitlines()[-1] == "4 thing(s) missing"


def test_a_dock_named_by_its_folder_says_how_to_start_the_service_on_it(clean, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DOCK", (tmp_path / "dock").as_uri())
    with pytest.raises(SystemExit) as gaps:
        main([])
    assert gaps.value.code == 1
    printed = bare(capsys.readouterr().out)
    assert f"DOCK_STORE={(tmp_path / 'dock').as_uri()}, by `dock serve`" in printed
    assert "MISSING  dock: DOCK names a folder" in printed


def test_a_dock_that_does_not_answer_and_a_missing_token_are_each_named(clean, built, monkeypatch, capsys):
    monkeypatch.delenv("DOCK_TOKEN")
    with pytest.raises(SystemExit):
        main([])
    assert "MISSING  dock: DOCK_TOKEN is not set" in bare(capsys.readouterr().out)
    services.stop(built.dock)
    with pytest.raises(SystemExit):
        main([])
    printed = bare(capsys.readouterr().out)
    assert f"MISSING  dock: the dock at {built.dock}" in printed and "start the dock" in printed


def test_the_version_of_the_dock_is_shown_and_one_wpt_was_not_made_for_is_named_with_both(clean, scripted, monkeypatch,
                                                                                         capsys):
    main([])
    assert "ok  dock: http" in (printed := bare(capsys.readouterr().out)) and ", version 0.1.0" in printed
    monkeypatch.setenv("DOCK", scripted(lambda method, path: healthy("0.2.0")))
    monkeypatch.setenv("FREIGHT", scripted(lambda method, path: healthy("0.3.0", {})))
    with pytest.raises(SystemExit):
        main([])
    printed = bare(capsys.readouterr().out)
    assert "MISSING  dock: " in printed and "its version is 0.2.0, and this WPT was made for 0.1.0" in printed
    assert "MISSING  freight: " in printed and "its version is 0.3.0, and this WPT was made for 0.1.0" in printed


def test_the_example_settings_as_they_are_name_no_option_of_a_command(tmp_path, monkeypatch):
    # the quick start copies them: a line left empty gives nothing, where an empty --run would be refused
    from wpt.train import parse_args, settings

    example = Path(__file__).resolve().parents[4] / ".env.example"
    (tmp_path / ".env").write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert parse_args(["first:128"], settings()).run is None


@pytest.mark.parametrize("command", ["wpt.eval", "wpt.chat"])
def test_a_setting_left_empty_in_the_environment_is_one_left_unset(command, monkeypatch):
    # a Compose file passes a setting it was given no value for as an empty variable
    import importlib

    monkeypatch.setenv("WPT_KERNELS", "")
    with pytest.raises(SystemExit) as ended:
        importlib.import_module(command).main(["--help"])
    assert ended.value.code == 0
