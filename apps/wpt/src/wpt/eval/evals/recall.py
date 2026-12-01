"""Recall: whether the model takes up a rare token it already read in the
same text, copying measured on real text (the held-out reading,
wpt.eval.held_out).

A rare token is one outside the COMMON commonest token ids of the measured
tokens. For each rare token read at least twice in one window, the gain is
its loss at its first occurrence less its loss at its second, in nats: 0
for a model that does not look back, the more the better. The pairs are
grouped by the distance between the two occurrences, in tokens: 1-64,
65-512, 513-4,096 and past 4,096, so the figure says how far back the
model still finds what it read, as diagnostics. Each pair is counted in
the chunk of its second occurrence. The chunks are read in the order
every test of the held-out text shares (wpt.eval.held_out.read_held_out),
until the gain, a difference of losses whose seed spread is taken as the
validation loss's, is reliable.
"""

import numpy as np

from wpt.eval import Result
from wpt.eval.held_out import read_held_out
from wpt.eval.scores import from_items
from wpt.eval.sequential import described, published_spread

BY_SPLIT = True
COMMON = 1000
DISTANCES = ((1, 64), (65, 512), (513, 4_096), (4_097, None))


def pairs(read) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(gain, distance, chunk of the second occurrence) of every first and second occurrence of a rare token in
    one window."""
    ids, counts = np.unique(read.token, return_counts=True)
    common = set(ids[np.argsort(-counts, kind="stable")[:COMMON]].tolist())
    gains, distances, chunks = [], [], []
    seen = {}
    last_window = None
    for index in range(len(read.token)):
        window = int(read.window[index])
        if window != last_window:
            seen, last_window = {}, window
        token = int(read.token[index])
        if token in common:
            continue
        found = seen.get(token)
        if found is None:
            seen[token] = index
        elif found >= 0:
            gains.append(read.loss[found] - read.loss[index])
            distances.append(int(read.position[index] - read.position[found]))
            chunks.append(int(read.chunk[index]))
            seen[token] = -1  # only the second occurrence counts
    return np.array(gains, dtype=np.float64), np.array(distances, dtype=np.int64), np.array(chunks, dtype=np.int64)


def figures(read) -> list:
    gain, distance, chunk = pairs(read)
    scores = []

    def items(mask):
        found = {}
        for value, number in zip(gain[mask], chunk[mask]):
            one = found.setdefault(f"chunk:{number}", [0.0, 0.0])
            one[0] += float(value)
            one[1] += 1.0
        return found

    everything = np.ones(len(gain), bool)
    scores.append(from_items("recall.gain", items(everything), unit="nats", better="higher", chance=0.0,
                             spread=published_spread("nats", "loss"), about="loss of a rare token at its first occurrence less at its second, same window"))
    for low, high in DISTANCES:
        mask = (distance >= low) & ((distance <= high) if high else True)
        scores.append(from_items(f"recall.gain.{low}-{high or 'up'}", items(mask), unit="nats", better="higher",
                                 chance=0.0, diagnostic=True, about=f"the same, the occurrences {low} to {high or 'more'} tokens apart"))
    return scores


def run(context) -> Result:
    scores, read, summary = read_held_out(context, figures)
    lines = [f"A token outside the {COMMON} commonest, read again in the same window: its loss the first time less "
             "its loss the second time, in nats (0: the model does not take it up), by the distance between the "
             "two. " + described(summary), "", "| distance | gain | error |", "| --- | --- | --- |"]
    lines += [f"| {one.name.split('recall.gain')[1].lstrip('.') or 'all'} | {one.value:.3f} | {one.error or 0:.3f} |"
              for one in scores if one.value is not None]
    return Result({"split": read.split, "reading": summary, "figures": {one.name: one.value for one in scores}}, "\n".join(lines),
                  tuple(scores))
