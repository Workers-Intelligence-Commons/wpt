"""From the signatures of every kept paragraph to groups of near-duplicates:
the buckets of equal keys (runs), the pairs a bucket makes to check
(bucket_pairs), the groups the checked pairs join (components), and rows
kept on disk while they wait to be sorted (Spill).

Every paragraph is known by its number among all those read (its index),
so the arrays here hold numbers alone, and none holds a paragraph's text.

    runs(keys)                   where each run of two or more equal keys begins and ends, the keys sorted
    bucket_pairs(members, runs)  the pairs of paragraphs a bucket makes to check
    components(first, second)    the paragraphs the pairs join, and each one's group: the least index in it
    Spill(put, get, name, partitions, width)   rows of 64-bit values kept by partition in the job's store
"""

import numpy as np

ALL_PAIRS = 16  # the most paragraphs of a bucket whose every pair is checked; a bigger one checks each to its first
SPILL_BYTES = 64 << 20  # the bytes a Spill holds in memory before it puts them in the store
_U = np.uint64


def runs(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(where each run of two or more equal rows of keys begins, where it ends, excluded), keys sorted: a 1-D array,
    or a 2-D one whose rows are compared whole."""
    if len(keys) < 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    differs = keys[1:] != keys[:-1]
    if differs.ndim == 2:
        differs = differs.any(axis=1)
    edges = np.concatenate([[0], np.flatnonzero(differs) + 1, [len(keys)]])
    long = np.flatnonzero(np.diff(edges) >= 2)
    return edges[long], edges[long + 1]


def bucket_pairs(members: np.ndarray, begins: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(first, second) of the pairs to check, first < second: within each bucket members[begin:end] (sorted
    ascending, distinct), every pair when it holds ALL_PAIRS at most, else each member with the bucket's first."""
    found_first, found_second = [], []
    lengths = ends - begins
    for length in np.unique(lengths[lengths <= ALL_PAIRS]):
        starts = begins[lengths == length]
        left, right = np.triu_indices(int(length), 1)
        found_first.append(members[(starts[:, None] + left[None, :]).ravel()])
        found_second.append(members[(starts[:, None] + right[None, :]).ravel()])
    big = lengths > ALL_PAIRS
    if big.any():
        starts, sizes = begins[big], lengths[big]
        places = np.repeat(starts, sizes - 1) + np.arange(int((sizes - 1).sum())) - np.repeat(
            np.cumsum(sizes - 1) - (sizes - 1), sizes - 1) + 1
        found_first.append(members[np.repeat(starts, sizes - 1)])
        found_second.append(members[places])
    if not found_first:
        return np.zeros(0, dtype=_U), np.zeros(0, dtype=_U)
    return np.concatenate(found_first), np.concatenate(found_second)


def components(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the paragraphs the pairs (first[n], second[n]) name, sorted, the group of each: the least paragraph of the
    pairs' connected part it lies in)."""
    nodes = np.unique(np.concatenate([first, second]))
    left, right = np.searchsorted(nodes, first), np.searchsorted(nodes, second)
    label = np.arange(len(nodes))
    while True:
        least = np.minimum(label[left], label[right])
        moved = label.copy()
        np.minimum.at(moved, left, least)
        np.minimum.at(moved, right, least)
        while True:  # each label to its label's label, until none moves: a path of any length in few rounds
            jumped = moved[moved]
            if np.array_equal(jumped, moved):
                break
            moved = jumped
        if np.array_equal(moved, label):
            return nodes, nodes[label]
        label = moved


class Spill:
    """Rows of width 64-bit values, each in one of partitions partitions, held in memory up to SPILL_BYTES then put
    in the job's store (put(name, data=bytes), get(name) -> bytes) under name.partition.number. read(partition)
    gives the rows of a partition back, in the order they were added; reset() empties it, its names used again."""

    def __init__(self, put, get, name: str, partitions: int, width: int):
        self._put, self._get, self.name, self.width = put, get, name, width
        self.partitions = partitions
        self.reset()

    def reset(self):
        self._held = [[] for _ in range(self.partitions)]
        self._chunks = [0] * self.partitions
        self._bytes = 0

    def add(self, partition: np.ndarray, rows: np.ndarray):
        """Add rows (rows x width), rows[n] to partition[n]."""
        order = np.argsort(partition, kind="stable")
        partition, rows = partition[order], rows[order]
        edges = np.searchsorted(partition, np.arange(self.partitions + 1))
        for at in np.flatnonzero(np.diff(edges)):
            self._held[at].append(rows[edges[at]:edges[at + 1]])
        self._bytes += rows.nbytes
        if self._bytes > SPILL_BYTES:
            self.flush()

    def flush(self):
        """Put every row held in the store."""
        for at, held in enumerate(self._held):
            if held:
                self._put(f"{self.name}.{at}.{self._chunks[at]}", data=np.concatenate(held).astype("<u8").tobytes())
                self._chunks[at] += 1
                held.clear()
        self._bytes = 0

    def read(self, partition: int) -> np.ndarray:
        """The rows of the partition, put and held."""
        parts = [np.frombuffer(self._get(f"{self.name}.{partition}.{number}"), dtype="<u8").reshape(-1, self.width)
                 for number in range(self._chunks[partition])]
        parts += self._held[partition]
        if not parts:
            return np.zeros((0, self.width), dtype=_U)
        return np.concatenate(parts).astype(_U)
