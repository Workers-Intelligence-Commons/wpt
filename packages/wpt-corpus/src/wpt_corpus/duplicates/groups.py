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
    its centre, and a head whose partners all went to other groups, with no copy, is left alone.

    The heads are taken in the order of their first weight, one sorted array; a head whose weight fell since waits
    in a heap at its weight now, a number (weight and place in one) and not a Python tuple, so the memory follows
    the arrays: a few 32-bit values per head and per pair."""
    owners, copies = np.unique(head, return_counts=True)
    nodes = np.unique(np.concatenate([first, second, owners]))
    count = len(nodes)
    small = np.int32 if count < 2 ** 31 - 1 else np.int64  # a head's place among nodes
    weights = np.zeros(count, dtype=np.int64)
    weights[np.searchsorted(nodes, owners)] = copies
    del owners, copies
    left = np.searchsorted(nodes, first).astype(small)
    right = np.searchsorted(nodes, second).astype(small)
    source = np.concatenate([left, right])
    del left
    order = np.argsort(source, kind="stable")  # by source; a centre takes its partners all at once, in any order
    target = np.concatenate([right, source[:len(right)]])[order]
    del right
    pair = (order % max(len(first), 1)).astype(small if len(first) < 2 ** 31 - 1 else np.int64)
    offsets = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(np.bincount(source, minlength=count), out=offsets[1:])
    del source, order
    free = np.diff(offsets).astype(np.int64)  # each head's partners not yet in a group
    centre = np.full(count, -1, dtype=small)
    taken_by = np.zeros(count, dtype=small if len(first) < 2 ** 31 - 1 else np.int64)  # the pair joining a member
    weight = weights + free
    first_order = np.lexsort((np.arange(count), -weight)).astype(small)  # most weight first, then least place
    first_weight = weight[first_order]
    del weight
    shift = int(count).bit_length()
    waiting = []  # (most weight - weight) << shift | place: the heap of heads whose weight fell
    most = int(first_weight[0]) if count else 0
    at_order = 0

    def now(place: int) -> int:
        return int(weights[place] + free[place])

    while True:
        while at_order < count:  # the next head in first order, still free and at its first weight
            place = int(first_order[at_order])
            if centre[place] >= 0:
                at_order += 1
                continue
            weight_now = now(place)
            if weight_now != first_weight[at_order]:
                heapq.heappush(waiting, ((most - weight_now) << shift) | place)
                at_order += 1
                continue
            break
        while waiting:  # the heap's best, still free and at the weight it waits with
            key = waiting[0]
            place = key & ((1 << shift) - 1)
            if centre[place] >= 0:
                heapq.heappop(waiting)
                continue
            weight_now = now(place)
            if most - (key >> shift) != weight_now:
                heapq.heapreplace(waiting, ((most - weight_now) << shift) | place)
                continue
            break
        from_order = at_order < count
        if not from_order and not waiting:
            break
        if from_order and waiting:
            ordered = (most - int(first_weight[at_order])) << shift | int(first_order[at_order])
            from_order = ordered < waiting[0]
        if from_order:
            place, weight_now = int(first_order[at_order]), int(first_weight[at_order])
            at_order += 1
        else:
            key = heapq.heappop(waiting)
            place, weight_now = key & ((1 << shift) - 1), most - (key >> shift)
        if weight_now == 0:
            continue  # left alone
        low, high = offsets[place], offsets[place + 1]
        partners = target[low:high]
        open_ = centre[partners] < 0
        taken = partners[open_]
        centre[place] = place
        taken_by[place] = -1
        centre[taken] = place
        taken_by[taken] = pair[low:high][open_]
        for one in [place, *taken.tolist()]:
            np.subtract.at(free, target[offsets[one]:offsets[one + 1]], 1)
    del target, pair, offsets, free, first_order, first_weight
    grouped = centre >= 0
    alone = nodes[~grouped]
    to_centre = np.where(taken_by >= 0, similarity[np.maximum(taken_by, 0)], 1.0)  # each head's, if grouped
    del taken_by
    heads, centres, similarities = nodes[grouped], nodes[centre[grouped]], to_centre[grouped]
    if not len(copy):
        return heads, centres, similarities, alone
    # the copies, sorted, merged into the heads (sorted, and never equal to a copy) straight into their places
    order = np.argsort(copy, kind="stable")
    copies = copy[order]
    place = np.searchsorted(nodes, head[order])  # each copy's head among nodes: grouped, as it has a copy
    del order
    at_heads = np.arange(len(heads)) + np.searchsorted(copies, heads)
    at_copies = np.arange(len(copies)) + np.searchsorted(heads, copies)
    size = len(heads) + len(copies)
    members, centres_of, near = np.empty(size, dtype=nodes.dtype), np.empty(size, dtype=nodes.dtype), np.empty(size)
    members[at_heads], members[at_copies] = heads, copies
    del heads, copies
    centres_of[at_heads], centres_of[at_copies] = centres, nodes[centre[place]]
    del centres
    near[at_heads], near[at_copies] = similarities, to_centre[place]
    return members, centres_of, near, alone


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
