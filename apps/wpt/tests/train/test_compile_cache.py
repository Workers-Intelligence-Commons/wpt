"""The compile cache through both sides, the gpu worker's job
(wpt_worker.compile_cache) and the manager (wpt.train.compile_cache), over
a link that calls the manager's answers directly and a local dock."""

import time

import pytest

from dock import api as dock_api
from wpt.train import compile_cache as manager_side
from wpt_worker import compile_cache, job
from wpt_worker.compile_cache import INDUCTOR, TRITON, Cache, key, pack, unpack
from wpt_worker.manager import Files

WATCH = Cache.watch
ABOUT = {"gpu": "NVIDIA GeForce RTX 5080 Laptop GPU", "capability": "12.0", "arch": None, "torch": "2.14.1+cu130",
         "cuda": "13.0", "hip": None, "triton": "3.8.0", "python": "3.14.0", "implementation": "cpython",
         "system": "Windows", "machine": "AMD64"}


class Link:
    """A job's link whose calls the manager's answers take directly."""

    def __init__(self, handlers):
        self.handlers = handlers

    def call(self, kind, body=b"", **fields):
        found = self.handlers[kind]({"kind": kind, **fields}, body)
        return found if found is not None else ({}, b"")


class Run:
    """One run of a job on its own gpu worker folder: the manager's answers
    and the job's cache."""

    def __init__(self, dock, folder, monkeypatch, lines, about=ABOUT, on=True, watch=None):
        # the watch's sends at each quiet moment: none unless the test gives its (quiet, look)
        original = WATCH
        monkeypatch.setattr(Cache, "watch", (lambda cache: original(cache, *watch)) if watch else lambda cache: None)
        for setting in (TRITON, INDUCTOR):  # the job's own folders, the environment given back after the test
            monkeypatch.setenv(setting, "unset")
            monkeypatch.delenv(setting)
        monkeypatch.setattr(compile_cache, "describe", lambda device: about)
        files = Files(folder / "link")
        self.manager = manager_side.CompileCaches(dock, files, folder / "link" / "compile-cache",
                                                  lambda text, level=None: lines.append(text))
        link = Link({**self.manager.handlers(), **files.handlers()})
        self.cache = Cache.start(link, folder / "worker" / "compile-cache", None,
                                 lambda text, level=None: lines.append(text), on=on)

    def compile(self, files: dict):
        """Files the job writes, as Triton and inductor would: {"triton/a": bytes}."""
        for name, data in files.items():
            top, _, rest = name.partition("/")
            path = self.cache.folders[top] / rest
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


@pytest.fixture
def dock(tmp_path):
    folder = tmp_path / "dock"
    folder.mkdir()
    return folder.as_uri()


def archives(dock):
    return [one["key"] for one in dock_api.find(dock, manager_side.PREFIX) if one["key"].endswith(".tar")]


def held(cache) -> dict:
    return {name: path.read_bytes() for name, path in compile_cache._files(cache.folders).items()}


def test_a_run_keeps_what_it_compiled_and_the_next_run_on_another_machine_of_the_key_starts_with_it(
        dock, tmp_path, monkeypatch):
    lines = []
    first = Run(dock, tmp_path / "a", monkeypatch, lines)
    assert first.cache.folders == {"triton": tmp_path / "a/worker/compile-cache/triton",
                                   "inductor": tmp_path / "a/worker/compile-cache/inductor"}
    assert "the dock holds nothing" in lines[-1]
    first.compile({"triton/k1/kernel.cubin": b"cubin", "inductor/fxgraph/g/entry": b"graph",
                   "inductor/locks/x.lock": b"", "triton/tmp.pid_1_2/kernel.cubin": b"half",
                   "inductor/ab/.123.tmp": b"half"})
    first.cache.send()
    assert len(archives(dock)) == 1
    about = dock_api.get_json(dock, f"{manager_side.PREFIX}{key(ABOUT)}/about.json")
    assert about["about"] == ABOUT

    second = Run(dock, tmp_path / "b", monkeypatch, lines)
    assert "2 files from the dock" in lines[-1]
    assert held(second.cache) == {"triton/k1/kernel.cubin": b"cubin", "inductor/fxgraph/g/entry": b"graph"}
    second.compile({"triton/k2/kernel.cubin": b"another"})
    second.cache.send()
    assert len(archives(dock)) == 2  # only what the second run added

    third = Run(dock, tmp_path / "c", monkeypatch, lines)
    assert held(third.cache) == {**held(second.cache)}
    third.cache.send()  # it compiled nothing: nothing is sent
    assert len(archives(dock)) == 2


def test_the_job_s_folders_replace_those_its_environment_held(tmp_path, monkeypatch):
    # a local worker inherits the manager's environment, where importing inductor names the user's own cache
    monkeypatch.setenv(INDUCTOR, str(tmp_path / "user"))
    monkeypatch.setenv(TRITON, str(tmp_path / "user-triton"))
    cache = Cache(None, tmp_path / "worker", lambda text, level=None: None)
    assert cache.folders == {"triton": tmp_path / "worker/triton", "inductor": tmp_path / "worker/inductor"}


def test_another_machine_gets_another_key_and_nothing_of_the_first(dock, tmp_path, monkeypatch):
    lines = []
    first = Run(dock, tmp_path / "a", monkeypatch, lines)
    first.compile({"triton/k1/kernel.cubin": b"cubin"})
    first.cache.send()
    for field, value in (("gpu", "NVIDIA H100 80GB HBM3"), ("capability", "9.0"), ("torch", "2.15.0+cu130"),
                         ("triton", "3.9.0"), ("python", "3.14.1"), ("system", "Linux"), ("cuda", "13.1")):
        other = {**ABOUT, field: value}
        assert key(other) != key(ABOUT)
        run = Run(dock, tmp_path / field, monkeypatch, lines, about=other)
        assert held(run.cache) == {}
    assert key(ABOUT).startswith("nvidia-geforce-rtx-5080-laptop-gpu-")
    assert key(dict(reversed(ABOUT.items()))) == key(ABOUT)


def test_a_damaged_archive_or_a_failing_manager_only_costs_the_kernels_compiled_again(dock, tmp_path, monkeypatch):
    lines = []
    first = Run(dock, tmp_path / "a", monkeypatch, lines)
    first.compile({"triton/k1/kernel.cubin": b"cubin"})
    first.cache.send()
    [stored] = archives(dock)
    folder = tmp_path / "dock"
    for path in folder.rglob("*.tar*"):
        path.write_bytes(b"not an archive")
    second = Run(dock, tmp_path / "b", monkeypatch, lines)
    assert held(second.cache) == {}
    assert any("damaged" in line for line in lines)
    assert archives(dock) == []  # removed: the next run's compiled files take its place
    second.compile({"triton/k1/kernel.cubin": b"cubin"})
    second.cache.send()
    assert archives(dock) == [stored]  # the same files make the same archive

    class Broken:
        def call(self, kind, body=b"", **fields):
            raise OSError("the link broke")

    monkeypatch.setenv(TRITON, "unset")
    monkeypatch.delenv(TRITON)
    cache = Cache.start(Broken(), tmp_path / "c", None, lambda text, level=None: lines.append(text))
    assert "every kernel compiles here" in lines[-1]
    cache.send()  # nothing to send to: no failure either


def test_many_archives_are_gathered_into_one_and_a_key_too_large_starts_over(dock, tmp_path, monkeypatch):
    monkeypatch.setattr(manager_side, "MOST", 2)
    lines = []
    for number in range(2):
        run = Run(dock, tmp_path / str(number), monkeypatch, lines)
        run.compile({f"triton/k{number}/kernel.cubin": bytes([number]) * 10})
        run.cache.send()
    assert len(archives(dock)) == 2
    gathering = Run(dock, tmp_path / "g", monkeypatch, lines)
    assert gathering.cache.whole
    gathering.compile({"triton/k9/kernel.cubin": b"new"})
    gathering.cache.send()
    assert len(archives(dock)) == 1
    after = Run(dock, tmp_path / "after", monkeypatch, lines)
    assert set(held(after.cache)) == {"triton/k0/kernel.cubin", "triton/k1/kernel.cubin", "triton/k9/kernel.cubin"}

    monkeypatch.setattr(manager_side, "CAP", 1)
    over = Run(dock, tmp_path / "over", monkeypatch, lines)
    assert held(over.cache) == {} and archives(dock) == []
    assert "starts over" in " ".join(lines)


def test_a_key_no_run_read_for_a_month_is_removed(dock, tmp_path, monkeypatch):
    lines = []
    old = {**ABOUT, "torch": "2.13.0"}
    run = Run(dock, tmp_path / "old", monkeypatch, lines, about=old)
    run.compile({"triton/k/kernel.cubin": b"old"})
    run.cache.send()
    monkeypatch.setattr(manager_side.time, "time", lambda: 1e12)  # long after
    Run(dock, tmp_path / "new", monkeypatch, lines)
    assert dock_api.find(dock, f"{manager_side.PREFIX}{key(old)}/") == []
    assert dock_api.has(dock, f"{manager_side.PREFIX}{key(ABOUT)}/about.json")


def test_an_archive_depends_on_its_files_alone_and_gives_nothing_outside_the_cache(tmp_path):
    source = tmp_path / "source"
    (source / "k").mkdir(parents=True)
    (source / "k" / "a").write_bytes(b"a")
    first, second = tmp_path / "1.tar", tmp_path / "2.tar"
    pack({"triton/k/a": source / "k" / "a"}, first)
    (source / "k" / "a").touch()
    pack({"triton/k/a": source / "k" / "a"}, second)
    assert first.read_bytes() == second.read_bytes()

    import io
    import tarfile
    hostile = tmp_path / "hostile.tar"
    with tarfile.open(hostile, "w") as archive:
        for name in ("triton/../../escaped", "elsewhere/file", "triton/ok", "inductor/locks/x.lock"):
            info = tarfile.TarInfo(name)
            info.size = 2
            archive.addfile(info, io.BytesIO(b"xx"))
    folders = {"triton": tmp_path / "t", "inductor": tmp_path / "i"}
    assert unpack(hostile, folders) == 1
    assert (tmp_path / "t" / "ok").read_bytes() == b"xx"
    assert not (tmp_path / "escaped").exists() and not (tmp_path / "i").exists()


def wait_for(found, seconds=60):
    """found(), waited for while it is falsy, at most seconds."""
    end = time.monotonic() + seconds
    while not found():
        assert time.monotonic() < end, "never happened"
        time.sleep(0.05)
    return found()


def test_what_a_run_compiled_goes_to_the_dock_at_each_quiet_moment_while_it_runs(dock, tmp_path, monkeypatch):
    # a machine lost in the middle of the run keeps what it compiled up to its last quiet moment, as once each
    # stage's first passes have compiled
    lines = []
    run = Run(dock, tmp_path / "a", monkeypatch, lines, watch=(0.3, 0.05))
    run.compile({"triton/check/kernel.cubin": b"check"})
    wait_for(lambda: len(archives(dock)) == 1)
    run.compile({"triton/stage1/kernel.cubin": b"one", "inductor/fxgraph/g/entry": b"graph"})
    wait_for(lambda: len(archives(dock)) == 2)
    run.cache.send()  # the job's end: nothing is left to send
    assert len(archives(dock)) == 2
    after = Run(dock, tmp_path / "b", monkeypatch, lines)
    assert set(held(after.cache)) == {"triton/check/kernel.cubin", "triton/stage1/kernel.cubin",
                                      "inductor/fxgraph/g/entry"}


def test_the_whole_cache_goes_once_then_what_is_added(dock, tmp_path, monkeypatch):
    monkeypatch.setattr(manager_side, "MOST", 1)
    lines = []
    first = Run(dock, tmp_path / "a", monkeypatch, lines)
    first.compile({"triton/k0/kernel.cubin": b"zero"})
    first.cache.send()
    second = Run(dock, tmp_path / "b", monkeypatch, lines)
    assert second.cache.whole
    second.compile({"triton/k1/kernel.cubin": b"one"})
    second.cache._send()  # a quiet moment: the whole cache, which replaces what the dock held
    assert len(archives(dock)) == 1 and not second.cache.whole
    second.compile({"triton/k2/kernel.cubin": b"two"})
    second.cache.send()
    assert len(archives(dock)) == 2
    third = Run(dock, tmp_path / "c", monkeypatch, lines)
    assert set(held(third.cache)) == {"triton/k0/kernel.cubin", "triton/k1/kernel.cubin", "triton/k2/kernel.cubin"}


def test_a_cache_too_large_to_gather_sends_only_what_it_added(dock, tmp_path, monkeypatch):
    monkeypatch.setattr(manager_side, "MOST", 1)
    lines = []
    first = Run(dock, tmp_path / "a", monkeypatch, lines)
    first.compile({"triton/k0/a": b"zero", "triton/k0/b": b"zero"})
    first.cache.send()
    gathering = Run(dock, tmp_path / "b", monkeypatch, lines)
    assert gathering.cache.whole
    monkeypatch.setattr(compile_cache, "GATHER_FILES", 2)  # three files with the one added
    gathering.compile({"triton/k1/c": b"one"})
    gathering.cache.send()
    assert not gathering.cache.whole
    assert len(archives(dock)) == 2 and any("too many to gather" in line for line in lines)
    after = Run(dock, tmp_path / "c", monkeypatch, lines)
    assert set(held(after.cache)) == {"triton/k0/a", "triton/k0/b", "triton/k1/c"}


def test_wpt_compile_cache_0_reads_and_sends_nothing(dock, tmp_path, monkeypatch):
    from wpt.train import parse_args

    assert [parse_args(["r", *given], environ=environ).compile_cache for given, environ in (
        ([], {}), (["--no-compile-cache"], {}), ([], {"WPT_COMPILE_CACHE": "0"}),
        (["--compile-cache"], {"WPT_COMPILE_CACHE": "0"}))] == [True, False, False, True]
    lines = []
    first = Run(dock, tmp_path / "a", monkeypatch, lines)
    first.compile({"triton/k0/kernel.cubin": b"zero"})
    first.cache.send()
    off = Run(dock, tmp_path / "off", monkeypatch, lines, on=False)
    assert "off (WPT_COMPILE_CACHE=0)" in lines[-1]
    assert held(off.cache) == {}
    off.compile({"triton/k1/kernel.cubin": b"one"})
    off.cache.send()
    assert len(archives(dock)) == 1


def test_a_job_in_a_folder_that_outlives_its_jobs_fetches_only_the_archives_it_never_unpacked(
        dock, tmp_path, monkeypatch):
    lines = []
    first = Run(dock, tmp_path / "a", monkeypatch, lines)
    first.compile({"triton/k1/kernel.cubin": b"cubin"})
    first.cache.send()
    fetched = []
    original = job.download
    monkeypatch.setattr(job, "download", lambda link, offer, path: (fetched.append(offer["sha256"]),
                                                                     original(link, offer, path))[1])
    Run(dock, tmp_path / "b", monkeypatch, lines)
    assert len(fetched) == 1
    again = Run(dock, tmp_path / "b", monkeypatch, lines)  # the same worker folder: nothing fetched again
    assert len(fetched) == 1 and "1 of them unpacked here before" in lines[-1]
    assert held(again.cache) == {"triton/k1/kernel.cubin": b"cubin"}


def test_a_set_compile_cache_folder_replaces_the_worker_s_own(tmp_path, monkeypatch):
    monkeypatch.delenv(compile_cache.LASTING, raising=False)
    assert compile_cache.folder_of(tmp_path / "worker") == tmp_path / "worker" / "compile-cache"
    monkeypatch.setenv(compile_cache.LASTING, str(tmp_path / "lasting"))
    assert compile_cache.folder_of(tmp_path / "worker") == tmp_path / "lasting"
