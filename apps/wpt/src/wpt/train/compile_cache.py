"""The manager's side of the compile cache (wpt_worker.compile_cache): the caches of torch.compile and
Triton that the gpu workers' jobs wrote, kept on the dock under
cache/compile/<key>/, the key the job's description of its machine names
(wpt_worker.compile_cache.key).

    compile.fetch   the archives the dock keeps for the job's key, offered to the job; and whether the job
                    sends its whole cache back at its end, as one archive that replaces them
    compile.keep    an archive the job sent, kept as <its sha256>.tar

Each key's folder holds its archives and about.json (the description, the
last time a run read it). Bounds: a key's archives are gathered into one
once they number MOST; a key whose archives take more than CAP bytes on the
dock is emptied by the next run that reads it, which compiles everything
and keeps what it made; a key no run read for STALE seconds is removed by
the next run that reads any key. A dock that fails is a warning, and the
job compiles what it lacks.
"""

import threading
import time
from pathlib import Path

from dock import api as dock_api
from wic_utils.files import sha256_file
from wic_utils.lines import WARNING
from wpt_worker.compile_cache import key as cache_key

PREFIX = "cache/compile/"
ABOUT = "about.json"
SUFFIX = ".tar"
# archives under one key, then the next run sends its whole cache as one; a run sends one at each quiet moment,
# about one per stage. The gathering sends the whole cache between the end of the training and its save: with a
# large cache (about 170,000 files) that took 19 minutes, and it grows with the cache
MOST = 32
CAP = 2 << 30  # bytes the archives of one key may take on the dock, then the key starts over
STALE = 30 * 24 * 3600  # seconds a key may go unread, then it is removed


class CompileCaches:
    """The answers to compile.fetch and compile.keep for one run; files:
    the run's wpt_worker.manager.Files, folder: where the archives fetched
    from the dock are kept until the run ends, log: how a line is printed."""

    def __init__(self, dock, files, folder: Path, log):
        self.dock, self.files, self.folder, self.log = dock, files, Path(folder), log
        self.read = {}  # key: the archives fetch offered, which a whole archive replaces
        self.lock = threading.Lock()  # each worker's link is served on a thread of its own
        self.cleaned = False

    def handlers(self) -> dict:
        return {"compile.fetch": self._fetch, "compile.keep": self._keep}

    def _fetch(self, header, body):
        key = cache_key(header["about"])
        prefix = f"{PREFIX}{key}/"
        offers, archives = [], []
        try:
            with self.lock:
                self._clean(key)
                found = [one for one in dock_api.find(self.dock, prefix) if one["key"].endswith(SUFFIX)]
                if sum(one["bytes"] for one in found) > CAP:
                    for one in found:
                        dock_api.delete(self.dock, one["key"])
                    self.log(f"compile cache: {key} took more than {CAP >> 30} GiB on the dock and starts over; "
                             "this run compiles every kernel and keeps what it makes")
                    found = []
                dock_api.put_json(self.dock, prefix + ABOUT, {"about": header["about"], "read": time.time()})
                for one in found:
                    sha = one["key"][len(prefix):-len(SUFFIX)]
                    path = self.folder / f"{sha}{SUFFIX}"
                    try:
                        if not path.is_file():
                            dock_api.fetch_into(self.dock, one["key"], path, sha)
                    except dock_api.CorruptFile:
                        dock_api.delete(self.dock, one["key"])  # nothing in it can be trusted: compiled again
                        self.log(f"compile cache: {one['key']} on the dock was damaged and is removed", WARNING)
                        continue
                    except dock_api.MissingFile:  # another run gathered it into one archive meanwhile
                        continue
                    offers.append(self.files.offer(path, sha))
                    archives.append(one["key"])
                self.read[key] = archives
        except dock_api.DockError as error:
            self.log(f"compile cache: the dock did not give {key} ({type(error).__name__}: {error}); the gpu worker "
                     "compiles every kernel", WARNING)
            return {"key": key, "archives": [], "whole": False}, b""
        return {"key": key, "archives": offers, "whole": len(archives) >= MOST}, b""

    def _keep(self, header, body):
        key, path = header["key"], self.files.received(header["upload"])
        prefix = f"{PREFIX}{key}/"
        try:
            if key not in self.read:
                raise ValueError(f"{key} is not a key this run's gpu workers asked for")
            sha = sha256_file(path)
            stored = f"{prefix}{sha}{SUFFIX}"
            dock_api.put_from(self.dock, stored, path)
            if header.get("whole"):
                with self.lock:
                    replaced = [one for one in self.read.get(key, []) if one != stored]
                    self.read[key] = [stored]
                for one in replaced:
                    dock_api.delete(self.dock, one)
        except (dock_api.DockError, ValueError) as error:
            self.log(f"compile cache: what the gpu worker compiled was not kept in {key} "
                     f"({type(error).__name__}: {error})", WARNING)
        finally:
            path.unlink(missing_ok=True)

    def _clean(self, key):
        """Every other key no run read for STALE seconds removed, once per run."""
        if self.cleaned:
            return
        self.cleaned = True
        try:
            for other in dock_api.folders(self.dock, PREFIX):
                if other == key:
                    continue
                about = dock_api.get_json(self.dock, f"{PREFIX}{other}/{ABOUT}")
                if about is None or time.time() - about.get("read", 0) <= STALE:
                    continue  # a key whose description is not written yet is being made
                for one in dock_api.find(self.dock, f"{PREFIX}{other}/"):
                    dock_api.delete(self.dock, one["key"])
                self.log(f"compile cache: {other} was not read for {STALE // 86400} days and is removed")
        except dock_api.DockError as error:  # the other keys wait for another run
            self.log(f"compile cache: the unread keys were not removed ({type(error).__name__}: {error})", WARNING)
