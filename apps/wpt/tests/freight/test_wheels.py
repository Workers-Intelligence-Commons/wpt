"""The wheels a request names for its job (wpt.wheels): each made once and
then found on the dock, none naming this machine."""

import io
import shutil
import zipfile
from pathlib import Path

import pytest

import services
from wpt import wheels
from wpt_corpus import jobs
from wpt_corpus.code import code, imported
from wpt_services import dock as dock_api


@pytest.fixture
def known(job_wheels, tmp_path):
    """A dock that holds the wheels every job imports."""
    shutil.copytree(job_wheels, tmp_path / "dock")
    return services.dock(tmp_path / "dock")


def none_made(*_):
    raise AssertionError("a wheel the dock holds was made again")


def test_wheels_are_made_once_then_found_and_a_request_names_the_same_ones(known, monkeypatch):
    names = sorted({name for job in (jobs.CORPUS, jobs.MEASURE) for name in imported(code(job))})
    assert {"numpy", "pyarrow", "wpt_tokenizer"} <= {name.replace("-", "_") for name in names}
    monkeypatch.setattr(wheels, "_build", none_made)
    monkeypatch.setattr(wheels, "_download", none_made)
    packages = wheels.made(names, known)
    assert packages == wheels.named(names, known) and len(packages) >= 3
    for one in packages:  # each a whole wheel, under the key its content gives
        assert one["key"] == dock_api.content_key(one["sha256"])
        data = dock_api.fetch(known, one["key"], one["sha256"])
        assert any(name.endswith(".dist-info/METADATA") for name in zipfile.ZipFile(io.BytesIO(data)).namelist())


def test_the_tokenizer_s_wheel_names_no_folder_of_this_machine(known):
    # anyone may read what a dock holds
    [tokenizer] = wheels.named(["wpt_tokenizer"], known)
    held = zipfile.ZipFile(io.BytesIO(dock_api.fetch(known, tokenizer["key"], tokenizer["sha256"])))
    here = [str(Path.home()).encode(), str(wheels.ROOT).encode()]
    assert not any(place in held.read(name) for name in held.namelist() for place in here)


def test_a_dock_that_never_saw_this_checkout_s_tokenizer_knows_no_key(dock):
    # the lock names every other wheel; only the tokenizer's is known once it is built
    assert wheels.named(["wpt_tokenizer", "numpy"], dock) is None
    [numpy] = wheels.named(["numpy"], dock)
    assert len(numpy["sha256"]) == 64 and dock_api.find(dock, "") == []


def test_a_wheel_for_another_kind_of_machine_is_the_lock_s_and_the_tokenizer_s_is_asked_of_such_a_machine(
        dock, monkeypatch):
    [here] = wheels.named(["numpy"], dock)
    other = "linux-aarch64" if wheels.system() == "linux-x86_64" else "linux-x86_64"
    monkeypatch.setenv("FREIGHT_SYSTEM", other)
    [there] = wheels.named(["numpy"], dock)
    assert there != here
    with pytest.raises(wheels.NoWheel, match=f"for {other}, and this machine builds"):
        wheels.made(["wpt_tokenizer"], dock)
    monkeypatch.setenv("FREIGHT_SYSTEM", "amiga")
    with pytest.raises(wheels.NoWheel, match="FREIGHT_SYSTEM is"):
        wheels.named(["numpy"], dock)
