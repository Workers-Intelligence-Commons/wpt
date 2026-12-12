"""The commits a purity keeps whole: of each file of a repository's last
state, the commit that changed it last, by the commit's date (the greater
key between two of the same date). Every other patch of the repository's
history goes; every commit's message stays.

A repository's pieces lie in different slices, so the groups job gathers
what each piece says (purity.history) as rows of 64-bit numbers, in
partitions by the repository (Spill), and decides a partition at a time:
the memory follows a partition's rows, never the depot's. A repository is
named by its text's id, a commit by its sha and a file by its path, each
hashed with its repository's (key): two names of the depot meet on the same
key with a chance near 2**-64 per pair.

    key(text, name)        the 64-bit key of a name (a sha or a path) of the repository text
    Rows                   what the history lines of every input say, as rows in the job's store
    kept(rows)             the keys of the commits kept, sorted, and the characters of their patches and of all
"""

import hashlib

import numpy as np

from ..duplicates.groups import Spill

PARTITION_ROWS = 1 << 24  # about the rows of one kind a partition holds


def key(text: str, name: str) -> int:
    """The key of a name (a commit's sha, a file's path) of the repository the text is."""
    return int.from_bytes(hashlib.blake2b(f"{text}\0{name}".encode("utf-8"), digest_size=8).digest(), "little")


def _repository(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


class Rows:
    """The rows the history lines say, put in the job's store (put, get) by partition of their repository: files
    [file key], dates [commit key, date + 2**62], touched [commit key, file key], patches [commit key, characters].
    expected: about how many history lines will come, which sizes the partitions."""

    def __init__(self, put, get, expected: int):
        bits = max(0, int(np.ceil(np.log2(max(expected * 64 / PARTITION_ROWS, 1)))))
        self.bits = bits
        self.partitions = 1 << bits
        self.files = Spill(put, get, "commits.files", self.partitions, 1)
        self.dates = Spill(put, get, "commits.dates", self.partitions, 2)
        self.touched = Spill(put, get, "commits.touched", self.partitions, 2)
        self.patches = Spill(put, get, "commits.patches", self.partitions, 2)
        self._held = {"files": [], "dates": [], "touched": [], "patches": []}
        self._parts = {"files": [], "dates": [], "touched": [], "patches": []}

    def _partition(self, text: str) -> int:
        return _repository(text) >> (64 - self.bits) if self.bits else 0

    def add(self, line: dict):
        """What one history line says (purity.history.facts, with the entry's id)."""
        text = line["id"]
        part = self._partition(text)
        for path in line["files"]:
            self._held["files"].append([key(text, path)])
            self._parts["files"].append(part)
        for sha, date, touched, start, end in line["commits"]:
            commit = key(text, sha)
            if date is not None:
                self._held["dates"].append([commit, date + (1 << 62)])
                self._parts["dates"].append(part)
            for path in touched:
                self._held["touched"].append([commit, key(text, path)])
                self._parts["touched"].append(part)
            if start is not None:
                self._held["patches"].append([commit, end - start])
                self._parts["patches"].append(part)
        if len(self._parts["touched"]) + len(self._parts["files"]) > 1 << 20:
            self._move()

    def _move(self):
        for name, spill in (("files", self.files), ("dates", self.dates), ("touched", self.touched),
                            ("patches", self.patches)):
            if self._held[name]:
                spill.add(np.array(self._parts[name], dtype=np.int64), np.array(self._held[name], dtype=np.uint64))
                self._held[name], self._parts[name] = [], []

    def flush(self):
        self._move()
        for spill in (self.files, self.dates, self.touched, self.patches):
            spill.flush()

    def reset(self):
        for spill in (self.files, self.dates, self.touched, self.patches):
            spill.reset()


def _kept_in(files: np.ndarray, dates: np.ndarray, touched: np.ndarray) -> np.ndarray:
    """The keys of the commits kept among the rows of one partition (Rows' shapes), sorted and distinct."""
    finals = np.unique(files[:, 0]) if len(files) else np.zeros(0, dtype=np.uint64)
    if not len(finals) or not len(touched):
        return np.zeros(0, dtype=np.uint64)
    touched = touched[np.isin(touched[:, 1], finals)]
    if not len(touched):
        return np.zeros(0, dtype=np.uint64)
    if len(dates):
        order = np.lexsort((dates[:, 1], dates[:, 0]))
        dates = dates[order]
        last = np.concatenate([dates[1:, 0] != dates[:-1, 0], [True]])
        commits, when = dates[last, 0], dates[last, 1]  # each commit's latest date said
        place = np.minimum(np.searchsorted(commits, touched[:, 0]), len(commits) - 1)
        date = np.where(commits[place] == touched[:, 0], when[place], 0)
    else:
        date = np.zeros(len(touched), dtype=np.uint64)
    order = np.lexsort((touched[:, 0], date, touched[:, 1]))  # by file, then date, then commit key
    by_file = touched[order]
    last = np.concatenate([by_file[1:, 1] != by_file[:-1, 1], [True]])
    return np.unique(by_file[last, 0])


def kept(rows: Rows, told=None) -> tuple[np.ndarray, int, int]:
    """(the keys of the commits kept, sorted; the characters of their patches; the characters of every patch)."""
    found, kept_characters, every = [], 0, 0
    for at in range(rows.partitions):
        chosen = _kept_in(rows.files.read(at), rows.dates.read(at), rows.touched.read(at))
        found.append(chosen)
        patches = rows.patches.read(at)
        if len(patches):
            every += int(patches[:, 1].sum())
            kept_characters += int(patches[np.isin(patches[:, 0], chosen), 1].sum())
        if told is not None:
            told.add()
    return (np.unique(np.concatenate(found)) if found else np.zeros(0, dtype=np.uint64)), kept_characters, every
