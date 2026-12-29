"""The caches torch.compile and Triton write on a gpu worker, kept on the
manager's dock from one run to the next.

A training job points Triton's cache (TRITON_CACHE_DIR: its compiled
kernels and its autotuner's choices) and inductor's (TORCHINDUCTOR_CACHE_DIR:
torch.compile's graphs, kernels and tuned configs) at the folders triton/
and inductor/ of the worker's own compile-cache/ folder, whatever its
environment held. Before its first kernel, the job's first process
on the machine asks the manager for what the dock keeps under the key of
this machine (compile.fetch) and adds every file it lacks. A thread then
sends the files added (compile.keep), as one tar archive, each time none
was added for QUIET seconds (once a stage's first passes have compiled),
while the GPU trains on; when the job ends, it sends what is
left. An archive already unpacked into the same folder by an earlier job
(a worker whose folder outlives its jobs, WPT_WORKER_FOLDER, or a local
worker, which keeps its cache in lasting_folder()) is not fetched again. The worker never reaches the dock itself. WPT_COMPILE_CACHE=0
(wpt train --no-compile-cache) keeps the folders and asks nothing of the
dock.

    describe(device)   what a cache made on device depends on: the GPU and its compute capability, the
                       versions of torch, its CUDA or ROCm, Triton and Python, the system and the processor
    key(about)         the name of the dock's folder for a description: the GPU's name and a hash of it all
    Cache.start()      the job's side, before the first kernel: the folders set, the dock's files added
    Cache.watch()      the files added sent at each quiet moment, on a thread of its own
    Cache.send()       when the job ends: the watch stopped, and what it has not sent, to the manager

A cache that is absent, partial or damaged never stops a run: every
failure is one warning, and the job compiles what it lacks. Triton and
inductor key every file by what made it (the source, the compiler and
library versions, the device), so a file another machine of the same key
wrote is only ever read where it is right; the key keeps one folder's
files to the machines that can use them.
"""

import hashlib
import io
import json
import os
import platform
import re
import shutil
import sys
import tarfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from wic_utils.lines import WARNING

TRITON, INDUCTOR = "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"
QUIET = 30.0  # seconds with no file added after which the files added are sent while the job goes on
LOOK = 10.0  # seconds between two looks at the folders
SHUTDOWN = 30.0  # seconds the job waits for a quiet send to finish at its end
GATHER_FILES = 4096  # the most files gathered into one archive; larger caches grow with their files
GATHER_BYTES = 128 << 20  # and the most bytes gathered into one archive
FOLDERS = {"triton": TRITON, "inductor": INDUCTOR}  # an archive's first folder: the setting naming it here
FOLDER = "compile-cache"  # under the worker's folder
LASTING = "WPT_COMPILE_CACHE_FOLDER"  # set: the folder itself, which then outlives the worker's (folder_of)
UNPACKED = "unpacked.txt"  # in it: the sha256 of each archive of the dock unpacked there, one a line


def folder_of(worker_folder: Path) -> Path:
    """The job's compile-cache folder: WPT_COMPILE_CACHE_FOLDER when set,
    else compile-cache/ in the worker's folder."""
    return Path(os.environ[LASTING]) if os.environ.get(LASTING) else Path(worker_folder) / FOLDER


def lasting_folder() -> Path:
    """Where a local worker, whose own folder is gone when it ends, keeps
    its compile cache from one run to the next: wpt/compile-cache under
    LOCALAPPDATA on Windows, under XDG_CACHE_HOME elsewhere, or under
    ~/.cache without either."""
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return Path(base or Path.home() / ".cache") / "wpt" / FOLDER


def describe(device) -> dict | None:
    """What a cache written on device depends on, or None when nothing is
    compiled there (not a GPU)."""
    import torch

    if device.type != "cuda":
        return None
    properties = torch.cuda.get_device_properties(device)
    try:
        import triton
        triton_version = triton.__version__
    except Exception:  # torch.compile and the kernels are off without it, and nothing is cached
        triton_version = None
    return {"gpu": properties.name, "capability": f"{properties.major}.{properties.minor}",
            "arch": getattr(properties, "gcnArchName", None), "torch": torch.__version__, "cuda": torch.version.cuda,
            "hip": torch.version.hip, "triton": triton_version, "python": platform.python_version(),
            "implementation": sys.implementation.name, "system": platform.system(), "machine": platform.machine()}


def key(about: dict) -> str:
    """The name of the dock's folder for a description: the GPU's name in
    the characters a dock allows, then the first 16 characters of the
    sha256 of the whole description."""
    digest = hashlib.sha256(json.dumps(about, sort_keys=True).encode()).hexdigest()[:16]
    name = re.sub(r"[^a-z0-9]+", "-", str(about.get("gpu", "")).lower()).strip("-") or "gpu"
    return f"{name}-{digest}"


def _kept(relative: str) -> bool:
    """Whether a file of a cache folder is one to keep: not a lock, nor a
    file or folder Triton or inductor writes before giving it its name."""
    parts = relative.split("/")
    return not any(part.startswith((".", "tmp")) or part == "locks" or part.endswith((".lock", ".tmp"))
                   for part in parts)


def _files(folders: dict[str, Path]) -> dict[str, Path]:
    """{name in an archive: its path} of every file to keep in the folders."""
    found = {}
    for top, folder in folders.items():
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path.is_file():
                relative = f"{top}/{path.relative_to(folder).as_posix()}"
                if _kept(relative):
                    found[relative] = path
    return found


def _gatherable(files: dict[str, Path]) -> bool:
    """Whether files are few and small enough to pack into one whole-cache archive."""
    if len(files) > GATHER_FILES:
        return False
    try:
        return sum(path.stat().st_size for path in files.values()) <= GATHER_BYTES
    except OSError:
        return False


def pack(files: dict[str, Path], target: Path):
    """The files as a tar archive whose bytes depend on their names and
    content alone (sorted, no times nor owners), so two machines that add
    the same files send the same archive."""
    with tarfile.open(target, "w", format=tarfile.PAX_FORMAT) as archive:
        for name in sorted(files):
            data = files[name].read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), 0
            info.mode = 0o755 if files[name].stat().st_mode & 0o100 else 0o644
            archive.addfile(info, io.BytesIO(data))


UNPACK_WORKERS = 8  # threads unpacking downloaded archives concurrently


def unpack(archive_path: Path, folders: dict[str, Path]) -> int:
    """The files of an archive that the folders lack, each written whole
    before it takes its name; a file already there stays as it is. How
    many were added. Members outside the folders, or not plain files, are
    left out. tarfile.TarError or OSError when the archive is damaged:
    the files written before stay, each whole."""
    added, seen_dirs = 0, set()
    suffix = f".{os.getpid()}.{threading.get_ident()}.partial"
    with tarfile.open(archive_path, "r:") as archive:
        for member in archive:
            top, _, rest = member.name.partition("/")
            parts = rest.split("/")
            if (not member.isfile() or top not in folders or not rest or ".." in parts or rest.startswith("/")
                    or ":" in rest or not _kept(member.name)):
                continue
            target = folders[top].joinpath(*parts)
            if target.exists():
                continue
            parent = target.parent
            if parent not in seen_dirs:
                parent.mkdir(parents=True, exist_ok=True)
                seen_dirs.add(parent)
            partial = target.with_name(f".{target.name}{suffix}")
            source = archive.extractfile(member)
            with open(partial, "wb") as out:
                out.write(source.read())
            if member.mode & 0o100:
                partial.chmod(0o755)
            os.replace(partial, target)
            added += 1
    return added


class Cache:
    """One job's compile cache on this machine; see the module's
    docstring. link: the job's link to the manager, folder: the worker's
    compile-cache/ folder, log: how a line is printed."""

    def __init__(self, link, folder: Path, log):
        self.link, self.folder, self.log = link, Path(folder), log
        # set whatever the environment held: a local worker inherits the manager's, where importing inductor
        # sets TORCHINDUCTOR_CACHE_DIR to the user's own cache, which the job would then fill and read
        os.environ[TRITON] = str(self.folder / "triton")
        os.environ[INDUCTOR] = str(self.folder / "inductor")
        self.folders = {top: Path(os.environ[setting]) for top, setting in FOLDERS.items()}
        self.key, self.whole = None, False
        self.sent = set()  # the files the dock holds: those found at the start, then those sent
        self.sending = threading.Lock()  # one archive at a time: the watch's, or the job's last one
        self.watching = self.stopping = None

    @classmethod
    def start(cls, link, folder: Path, device, log, on=True) -> "Cache":
        """The folders set for every process of the job, and the files the
        dock keeps for this machine added; a failure is a warning, and the
        job compiles what it lacks. on=False (WPT_COMPILE_CACHE=0): the
        folders alone, nothing asked of the dock nor sent to it."""
        from .job import call, download

        cache = cls(link, folder, log)
        if not on:
            log("compile cache: off (WPT_COMPILE_CACHE=0); every kernel compiles here, and nothing goes to the dock")
            return cache
        try:
            about = describe(device)
            if about is None:
                return cache
            header, _ = call(link, "compile.fetch", about=about)
            cache.key, cache.whole = header["key"], header["whole"]
            incoming = cache.folder / ".incoming"
            unpacked = cache.folder / UNPACKED
            known = set(unpacked.read_text(encoding="utf-8").split()) if unpacked.exists() else set()
            added, started, last_log = 0, time.monotonic(), time.monotonic()
            offers = header["archives"]
            pending = [offer for offer in offers if offer["sha256"] not in known]
            done_count = 0

            def _extract(sha: str, path: Path) -> tuple[str, int]:
                try:
                    return sha, unpack(path, cache.folders)
                finally:
                    path.unlink(missing_ok=True)

            def _collect(completed):
                nonlocal added, done_count, last_log
                for fut in completed:
                    sha = in_flight.pop(fut)
                    try:
                        _, count = fut.result()
                        added += count
                        with open(unpacked, "a", encoding="utf-8", newline="\n") as record:
                            record.write(sha + "\n")
                    except Exception as error:
                        log(f"compile cache: an archive of {cache.key} could not be read ({type(error).__name__}: "
                            f"{error}); what it lacks is compiled", WARNING)
                    done_count += 1
                now = time.monotonic()
                if done_count < len(pending) and now - last_log >= 60.0:
                    log(f"compile cache: {done_count} of {len(pending)} archives unpacked ({added:,} files) after "
                        f"{now - started:.0f} s")
                    last_log = now

            workers = min(UNPACK_WORKERS, max(1, len(pending)))
            in_flight = {}
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wpt-unpack") as pool:
                for offer in pending:
                    while len(in_flight) >= workers * 2:
                        finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                        _collect(finished)
                    path = incoming / f"{offer['sha256']}.tar"
                    try:
                        download(link, offer, path)
                    except Exception as error:
                        path.unlink(missing_ok=True)
                        log(f"compile cache: an archive of {cache.key} could not be read ({type(error).__name__}: "
                            f"{error}); what it lacks is compiled", WARNING)
                        done_count += 1
                        continue
                    in_flight[pool.submit(_extract, offer["sha256"], path)] = offer["sha256"]
                while in_flight:
                    finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    _collect(finished)
            shutil.rmtree(incoming, ignore_errors=True)
            if offers:
                log(f"compile cache: {added:,} files from the dock's {cache.key} ({len(offers)} "
                    f"archives, {len(known & {offer['sha256'] for offer in offers}):,} of them "
                    "unpacked here before)")
            else:
                log(f"compile cache: the dock holds nothing for {cache.key} yet; every kernel compiles here")
        except Exception as error:
            log(f"compile cache: none from the dock ({type(error).__name__}: {error}); every kernel compiles here",
                WARNING)
        cache.sent = set(_files(cache.folders))
        cache.watch()
        return cache

    def watch(self, quiet=QUIET, look=LOOK):
        """Send the files added so far on a thread of its own, each time
        none was added for quiet seconds (looking every look seconds): once
        a stage's first pass has compiled, while the GPU trains on."""
        if self.key is None:
            return
        self.stopping = threading.Event()
        self.watching = threading.Thread(target=self._watch, args=(quiet, look), name="wpt-compile-cache",
                                         daemon=True)
        self.watching.start()

    def _watch(self, quiet, look):
        seen, since = set(), time.monotonic()
        while not self.stopping.wait(look):
            try:
                new = set(_files(self.folders)) - self.sent
            except OSError:  # a folder changing under the walk: looked at again next time
                continue
            if new != seen:
                seen, since = new, time.monotonic()
            elif new and time.monotonic() - since >= quiet:
                self._send()
                seen = set()

    def send(self):
        """When the job ends: the watch stopped, then what it has not sent.
        A quiet send still running after SHUTDOWN is not waited for: the
        files stay on this machine, and the job's end goes on."""
        if self.watching is not None:
            self.stopping.set()
            self.watching.join(SHUTDOWN)
            slow = self.watching.is_alive()
            if slow:
                self.log(f"compile cache: a send is still running after {SHUTDOWN:.0f} s; the job ends without "
                         "waiting for it", WARNING)
            self._send(wait=0 if slow else SHUTDOWN)
            return
        self._send()

    def _send(self, wait=None):
        """The files added and not sent yet, or every file when the manager
        asked for the whole cache and it holds at most GATHER_FILES and
        GATHER_BYTES, to the manager; a failure is a warning, and they are
        sent again at the next try. wait: seconds to wait for a send already
        running (None: forever, 0: not at all); False when none was waited
        for."""
        from .job import call, upload

        if self.key is None:
            return
        if wait is None:
            self.sending.acquire()
        elif not self.sending.acquire(timeout=wait):
            return False
        try:
            target = self.folder / ".outgoing.tar"
            try:
                files = _files(self.folders)
                added = {name: path for name, path in files.items() if name not in self.sent}
                if not added:
                    self.whole = False
                    return
                gather = self.whole and _gatherable(files)
                if self.whole and not gather:
                    self.log(f"compile cache: {len(files):,} files are too many to gather into one archive; the "
                             "files added are sent instead")
                    self.whole = False
                sent = files if gather else added
                pack(sent, target)
                call(self.link, "compile.keep", key=self.key, whole=gather, upload=upload(self.link, target))
                self.log(f"compile cache: {len(added):,} new files sent to the dock's {self.key}"
                         + (f", with the {len(sent) - len(added):,} it held, as one archive" if gather else ""))
                self.sent |= set(sent)
                if gather:
                    self.whole = False
            except Exception as error:
                self.log(f"compile cache: what this run compiled was not kept yet ({type(error).__name__}: "
                         f"{error})", WARNING)
            finally:
                target.unlink(missing_ok=True)
        finally:
            self.sending.release()
