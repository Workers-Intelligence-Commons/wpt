"""The patches a purity keeps: of each file of a repository's last state,
the block of the commit that changed it last, by the commit's date (the
greater key between two of the same date). A commit is kept when it is
the last to change a file of the last state: its header, message and
diffstat stay with those files' blocks, and its blocks of other files go
as `history`, as does the whole patch of every other commit. Every
commit's message stays.

A repository's pieces lie in different slices, so the groups job gathers
what each piece says (purity.history) as rows of 64-bit numbers, in
partitions by the repository (Spill), and decides a partition at a time:
the memory follows a partition's rows, never the depot's. A repository is
named by its text's id, a commit by its sha and a file by its path, each
hashed with its repository's (key): two names of the depot meet on the same
key with a chance near 2**-64 per pair.

    key(text, name)        the 64-bit key of a name (a sha or a path) of the repository text
    pair(commit, file)     the 64-bit key of a commit's block of a file, from their keys (numbers or arrays)
    Rows                   what the history lines of every input say, as rows in the job's store
    kept(rows)             the keys of the commits kept and of their blocks kept, sorted, and the characters of the
                           patches kept and of all
"""

import hashlib

import numpy as np

from ..duplicates.groups import Spill

PARTITION_ROWS = 1 << 24  # about the rows of one kind a partition holds


def key(text: str, name: str) -> int:
    """The key of a name (a commit's sha, a file's path) of the repository the text is."""
    return int.from_bytes(hashlib.blake2b(f"{text}\0{name}".encode("utf-8"), digest_size=8).digest(), "little")


_MIX = 0x9E3779B97F4A7C15  # odd: a block's key is the commit's times this plus the file's, modulo 2**64


def pair(commit, file):
    if isinstance(commit, np.ndarray):
        with np.errstate(over="ignore"):
            return commit * np.uint64(_MIX) + file
    return (int(commit) * _MIX + int(file)) & ((1 << 64) - 1)


def _repository(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


class Rows:
    """The rows the history lines say, put in the job's store (put, get) by partition of their repository: files
    [file key], dates [commit key, date + 2**62], touched [commit key, file key], patches [commit key, characters],
    blocks [commit key, block key (pair), characters].
    expected: about how many history lines will come, which sizes the partitions."""

    def __init__(self, put, get, expected: int):
        bits = max(0, int(np.ceil(np.log2(max(expected * 64 / PARTITION_ROWS, 1)))))
        self.bits = bits
        self.partitions = 1 << bits
        self.files = Spill(put, get, "commits.files", self.partitions, 1)
        self.dates = Spill(put, get, "commits.dates", self.partitions, 2)
        self.touched = Spill(put, get, "commits.touched", self.partitions, 2)
        self.patches = Spill(put, get, "commits.patches", self.partitions, 2)
        self.blocks = Spill(put, get, "commits.blocks", self.partitions, 3)
        self._held = {"files": [], "dates": [], "touched": [], "patches": [], "blocks": []}
        self._parts = {"files": [], "dates": [], "touched": [], "patches": [], "blocks": []}

    def _partition(self, text: str) -> int:
        return _repository(text) >> (64 - self.bits) if self.bits else 0

    def add(self, line: dict):
        """What one history line says (purity.history.facts, with the entry's id)."""
        text = line["id"]
        part = self._partition(text)
        for path in line["files"]:
            self._held["files"].append([key(text, path)])
            self._parts["files"].append(part)
        for sha, date, touched, start, end, blocks in line["commits"]:
            commit = key(text, sha)
            for path, low, high in blocks:
                self._held["blocks"].append([commit, pair(commit, key(text, path)), high - low])
                self._parts["blocks"].append(part)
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
                            ("patches", self.patches), ("blocks", self.blocks)):
            if self._held[name]:
                spill.add(np.array(self._parts[name], dtype=np.int64), np.array(self._held[name], dtype=np.uint64))
                self._held[name], self._parts[name] = [], []

    def flush(self):
        self._move()
        for spill in (self.files, self.dates, self.touched, self.patches, self.blocks):
            spill.flush()

    def reset(self):
        for spill in (self.files, self.dates, self.touched, self.patches, self.blocks):
            spill.reset()


def _kept_in(files: np.ndarray, dates: np.ndarray, touched: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the keys of the commits kept, of their blocks kept) among the rows of one partition (Rows' shapes), each
    sorted and distinct."""
    none = np.zeros(0, dtype=np.uint64)
    finals = np.unique(files[:, 0]) if len(files) else none
    if not len(finals) or not len(touched):
        return none, none
    touched = touched[np.isin(touched[:, 1], finals)]
    if not len(touched):
        return none, none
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
    chosen = by_file[last]
    return np.unique(chosen[:, 0]), np.unique(pair(chosen[:, 0], chosen[:, 1]))


def kept(rows: Rows, told=None) -> tuple[np.ndarray, np.ndarray, int, int]:
    """(the keys of the commits kept, sorted; of their blocks kept, sorted; the characters of the patches kept: of
    the commits kept, without their blocks that go; the characters of every patch)."""
    commits, blocks, kept_characters, every = [], [], 0, 0
    for at in range(rows.partitions):
        chosen, chosen_blocks = _kept_in(rows.files.read(at), rows.dates.read(at), rows.touched.read(at))
        commits.append(chosen)
        blocks.append(chosen_blocks)
        patches = rows.patches.read(at)
        if len(patches):
            every += int(patches[:, 1].sum())
            kept_characters += int(patches[np.isin(patches[:, 0], chosen), 1].sum())
        held = rows.blocks.read(at)
        if len(held):
            gone = np.isin(held[:, 0], chosen) & ~np.isin(held[:, 1], chosen_blocks)
            kept_characters -= int(held[gone, 2].sum())
        if told is not None:
            told.add()
    none = np.zeros(0, dtype=np.uint64)
    return (np.unique(np.concatenate(commits)) if commits else none,
            np.unique(np.concatenate(blocks)) if blocks else none, kept_characters, every)
