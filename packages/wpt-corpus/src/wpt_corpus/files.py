"""Where training reads a corpus's files from. Two readers give them alike:
DockFiles, the dock named by its URL, on the machine whose settings reach
it (the wpt manager), and wpt_worker.job.LinkDock, the link to the wpt
manager, on a gpu worker. wpt_corpus.shards and the environments of
wpt_training take either.

    path(reference)       the file as a local file of the reader's own folder, checked against its sha256,
                          kept until release(reference); path(reference, keep=True) (DockFiles) takes it
                          from, or keeps it in, the machine's FileCache when it has one
    keep(reference, path) (DockFiles) a local file that holds the reference's bytes, taken as its local copy
    get_bytes(reference)  the file's bytes, checked against its sha256
    release(reference)    the local file path() made removed (the file stays where it was)
    scratch               a local folder for files made from them, such as token files

A reference is what a record names a file by: {"key", "sha256"}.
"""

import os
import shutil
import tempfile
from pathlib import Path

from wpt_services import dock as api
from wpt_utils.files import sha256_file


def cache_folder(environ=None) -> Path:
    """Where FileCache keeps its files on this machine: wpt/files under
    LOCALAPPDATA on Windows, under XDG_CACHE_HOME elsewhere, or under
    ~/.cache without either."""
    environ = os.environ if environ is None else environ
    base = environ.get("LOCALAPPDATA") if os.name == "nt" else environ.get("XDG_CACHE_HOME")
    return Path(base or Path.home() / ".cache") / "wpt" / "files"


class FileCache:
    """Files of docks kept on this machine from one run to the next, named
    by their sha256 in folder, at most `limit` bytes together. A file is
    given again only while it still matches its sha256 (one read through);
    one that does not is removed and fetched again. Each file given or kept
    is marked used, and once a file is kept the least recently used go
    until the rest fit the limit; a file larger than the limit is not kept.
    The folder can be deleted at any time."""

    def __init__(self, folder, limit: int):
        self.folder, self.limit = Path(folder), limit

    def __repr__(self):
        return f"the file cache {self.folder} (at most {self.limit:,} bytes)"

    def _kept(self, sha) -> Path:
        return self.folder / sha[:2] / sha

    def get(self, reference, target: Path) -> bool:
        """Whether the kept copy of the reference, checked against its
        sha256, is now at target too (a hard link where the disk allows
        one, else a copy); False when there is none or it fails the check."""
        kept = self._kept(reference["sha256"])
        try:
            if sha256_file(kept) != reference["sha256"]:
                kept.unlink(missing_ok=True)
                return False
            _place(kept, target)
            os.utime(kept)
        except FileNotFoundError:  # none, or removed meanwhile by another run's trim
            return False
        return True

    def put(self, reference, path: Path):
        """The file at path, which holds the reference's bytes, kept as its
        copy; then the least recently used files go down to the limit."""
        if path.stat().st_size > self.limit:
            return
        kept = self._kept(reference["sha256"])
        kept.parent.mkdir(parents=True, exist_ok=True)
        fd, partial = tempfile.mkstemp(dir=kept.parent, prefix=".partial-")
        os.close(fd)
        os.unlink(partial)
        try:
            _place(path, Path(partial))
            try:
                os.replace(partial, kept)
            except PermissionError:  # Windows: another run reads the copy there, which has the same bytes
                pass
        finally:
            Path(partial).unlink(missing_ok=True)
        self._trim(kept)

    def _trim(self, newest: Path):
        found = []
        for file in self.folder.glob("*/*"):
            if file.name.startswith(".partial-"):
                continue
            try:
                state = file.stat()
            except FileNotFoundError:
                continue
            found.append((file == newest, state.st_mtime_ns, state.st_size, file))
        total = sum(size for _, _, size, _ in found)
        for _, _, size, file in sorted(found):  # the oldest first, the one just kept last
            if total <= self.limit:
                break
            try:
                file.unlink()
            except (FileNotFoundError, PermissionError):  # gone already, or another run reads it now
                continue
            total -= size


def _place(source: Path, target: Path):
    """target, a new name for source's bytes: a hard link, or a copy where links cannot go."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


class DockFiles:
    """The files of the dock named by its URL (wpt_services.dock), local copies in
    folder/files and files made from them in folder/scratch: folder is the
    caller's own, and removing it removes every copy. cache, a FileCache:
    path(reference, keep=True) takes the file from it, or keeps it there
    once fetched."""

    def __init__(self, dock: str, folder, cache: FileCache | None = None):
        self.dock, self.folder, self.cache = dock, Path(folder), cache
        self.copies, self.scratch = self.folder / "files", self.folder / "scratch"

    def __repr__(self):
        return f"the dock {self.dock}"

    def _local(self, reference) -> Path:
        return self.copies / reference["sha256"][:2] / reference["sha256"]

    def path(self, reference, keep: bool = False) -> Path:
        local = self._local(reference)
        if not local.is_file():
            cache = self.cache if keep else None
            if cache is None or not cache.get(reference, local):
                api.fetch_into(self.dock, reference["key"], local, reference["sha256"])
                if cache is not None:
                    cache.put(reference, local)
        return local

    def keep(self, reference, path):
        """path, a local file of the caller's whose sha256 is the
        reference's, moved in as the reference's local copy: path() then
        gives it without fetching it, until release()."""
        local = self._local(reference)
        local.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, local)

    def get_bytes(self, reference) -> bytes:
        return api.fetch(self.dock, reference["key"], reference["sha256"])

    def release(self, reference):
        self._local(reference).unlink(missing_ok=True)
