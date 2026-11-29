"""The caches torch.compile and Triton write on a gpu worker, kept on the
manager's dock from one run to the next (docs/machines.md, "The compile
cache").

A training job points Triton's cache (TRITON_CACHE_DIR: its compiled
kernels and its autotuner's choices) and inductor's (TORCHINDUCTOR_CACHE_DIR:
torch.compile's graphs, kernels and tuned configs) at the folders triton/
and inductor/ of the worker's own compile-cache/ folder, whatever its
environment held. Before its first kernel, the job's first process
on the machine asks the manager for what the dock keeps under the key of
this machine (compile.fetch) and adds every file it lacks; when the job
ends, it sends the files it added (compile.keep), as one tar archive. The
worker never reaches the dock itself.

    describe(device)   what a cache made on device depends on: the GPU and its compute capability, the
                       versions of torch, its CUDA or ROCm, Triton and Python, the system and the processor
    key(about)         the name of the dock's folder for a description: the GPU's name and a hash of it all
    Cache.start()      the job's side, before the first kernel: the folders set, the dock's files added
    Cache.send()       when the job ends: the files it added, to the manager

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
from pathlib import Path

from wic_utils.lines import WARNING

TRITON, INDUCTOR = "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"
FOLDERS = {"triton": TRITON, "inductor": INDUCTOR}  # an archive's first folder: the setting naming it here
FOLDER = "compile-cache"  # under the worker's folder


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


def unpack(archive_path: Path, folders: dict[str, Path]) -> int:
    """The files of an archive that the folders lack, each written whole
    before it takes its name; a file already there stays as it is. How
    many were added. Members outside the folders, or not plain files, are
    left out. tarfile.TarError or OSError when the archive is damaged:
    the files written before stay, each whole."""
    added = 0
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
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
            source = archive.extractfile(member)
            with open(partial, "wb") as out:
                shutil.copyfileobj(source, out)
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
        self.key, self.whole, self.before = None, False, set()

    @classmethod
    def start(cls, link, folder: Path, device, log) -> "Cache":
        """The folders set for every process of the job, and the files the
        dock keeps for this machine added; a failure is a warning, and the
        job compiles what it lacks."""
        from .job import call, download

        cache = cls(link, folder, log)
        try:
            about = describe(device)
            if about is None:
                return cache
            header, _ = call(link, "compile.fetch", about=about)
            cache.key, cache.whole = header["key"], header["whole"]
            incoming = cache.folder / ".incoming"
            added = 0
            for offer in header["archives"]:
                path = incoming / f"{offer['sha256']}.tar"
                try:
                    download(link, offer, path)
                    added += unpack(path, cache.folders)
                except Exception as error:  # a damaged archive: the files it could not give are compiled
                    log(f"compile cache: an archive of {cache.key} could not be read ({type(error).__name__}: "
                        f"{error}); what it lacks is compiled", WARNING)
                finally:
                    path.unlink(missing_ok=True)
            shutil.rmtree(incoming, ignore_errors=True)
            if header["archives"]:
                log(f"compile cache: {added:,} files from the dock's {cache.key} ({len(header['archives'])} "
                    "archives)")
            else:
                log(f"compile cache: the dock holds nothing for {cache.key} yet; every kernel compiles here")
        except Exception as error:
            log(f"compile cache: none from the dock ({type(error).__name__}: {error}); every kernel compiles here",
                WARNING)
        cache.before = set(_files(cache.folders))
        return cache

    def send(self):
        """The files the job added since start(), or every file when the
        manager asked for the whole cache, to the manager; a failure is a
        warning."""
        from .job import call, upload

        if self.key is None:
            return
        target = self.folder / ".outgoing.tar"
        try:
            files = _files(self.folders)
            added = {name: path for name, path in files.items() if name not in self.before}
            if not added:
                return
            sent = files if self.whole else added
            pack(sent, target)
            call(self.link, "compile.keep", key=self.key, whole=self.whole, upload=upload(self.link, target))
            self.log(f"compile cache: {len(added):,} new files sent to the dock's {self.key}"
                     + (f", with the {len(sent) - len(added):,} it held, as one archive" if self.whole else ""))
        except Exception as error:
            self.log(f"compile cache: what this run compiled was not kept ({type(error).__name__}: {error})",
                     WARNING)
        finally:
            target.unlink(missing_ok=True)
