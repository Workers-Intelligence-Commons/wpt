"""From the signatures of every kept paragraph to groups of near-duplicates:
the buckets of equal keys (runs), the pairs a bucket makes to check
(bucket_pairs), the groups made around a centre from the checked pairs
(centred), and rows
kept on disk while they wait to be sorted (Spill).

Every paragraph is known by its number among all those read (its index),
so the arrays here hold numbers alone, and none holds a paragraph's text.

    runs(keys)                   where each run of two or more equal keys begins and ends, the keys sorted
    bucket_pairs(members, runs)  the pairs of paragraphs a bucket makes to check
    centred(first, second, similarity, copy, head)   the groups around a centre, every member near its centre
    Spill(put, get, name, partitions, width)   rows of 64-bit values kept by partition in the job's store
"""

import heapq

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


def centred(first: np.ndarray, second: np.ndarray, similarity: np.ndarray, copy: np.ndarray, head: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Groups around a centre, from the near pairs (first[n], second[n], similarity[n]) and the exact copies
    (copy[n] has the same words as head[n]; only heads are in near pairs): (the paragraphs in a group, sorted, the
    centre of each, which names its group, each one's similarity with its centre, the paragraphs of a near pair left
    in no group, sorted).

    Greedy, the same on every run: a head's weight is its exact copies and its partners not yet in a group; the
    head of most weight, the least index among equal ones, becomes a centre, and takes every partner not yet in a
    group, with its copies; then again among those left. So every member is at its pair's similarity or more with
    its centre, and a head whose partners all went to other groups, with no copy, is left alone."""
    owners, copies = np.unique(head, return_counts=True)
    nodes = np.unique(np.concatenate([first, second, owners]))
    weights = np.zeros(len(nodes), dtype=np.int64)
    weights[np.searchsorted(nodes, owners)] = copies
    left, right = np.searchsorted(nodes, first), np.searchsorted(nodes, second)
    source, target = np.concatenate([left, right]), np.concatenate([right, left])
    order = np.lexsort((target, source))
    target, measured = target[order], np.concatenate([similarity, similarity])[order]
    offsets = np.concatenate([[0], np.cumsum(np.bincount(source, minlength=len(nodes)))])
    free = np.diff(offsets)  # each head's partners not yet in a group
    centre = np.full(len(nodes), -1, dtype=np.int64)
    to_centre = np.zeros(len(nodes))
    queue = [(-int(weight), at) for at, weight in enumerate((weights + free).tolist())]
    heapq.heapify(queue)
    while queue:
        weight, at = heapq.heappop(queue)
        if centre[at] >= 0:
            continue
        now = int(weights[at] + free[at])
        if now != -weight:  # partners went to other groups since: back in line at its weight now
            heapq.heappush(queue, (-now, at))
            continue
        if now == 0:
            continue  # left alone
        partners = target[offsets[at]:offsets[at + 1]]
        open_ = centre[partners] < 0
        taken = partners[open_]
        centre[at], to_centre[at] = at, 1.0
        centre[taken], to_centre[taken] = at, measured[offsets[at]:offsets[at + 1]][open_]
        for one in [at, *taken.tolist()]:
            np.subtract.at(free, target[offsets[one]:offsets[one + 1]], 1)
    grouped = centre >= 0
    alone = nodes[~grouped]
    heads, centres, similarities = nodes[grouped], nodes[centre[grouped]], to_centre[grouped]
    if len(copy):
        place = np.searchsorted(nodes, head)
        heads = np.concatenate([heads, copy])
        centres = np.concatenate([centres, nodes[centre[place]]])
        similarities = np.concatenate([similarities, to_centre[place]])
    order = np.argsort(heads, kind="stable")
    return heads[order], centres[order], similarities[order], alone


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
