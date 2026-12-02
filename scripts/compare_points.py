"""Compare post-training methods at equal FLOPs, from the points wpt train
--points-every kept and wpt eval's assistant_replies measured.

Usage, from the repository folder:
    uv run scripts/compare_points.py [--start FOLDER] [--budgets N] METHOD=FOLDER[,FOLDER...] ...

Each METHOD names its runs' model folders, one per seed, in the same order
for every method (the n-th folder of each method has the same seed: the
same order of the conversations); a run of another seed is the method's
order trained with wpt train --seed N. A run's curve is its points
(FOLDER/points/*/evals/assistant_replies.json, the FLOPs in each point's
provenance.json); --start adds the start model as the point at 0 FLOPs of
every run. At each budget (by default N evenly spaced FLOPs up to the end of
the shortest run), each conversation's summed loss is interpolated linearly
between the two points around it, so every method is read at the same FLOPs.
For each method: nats per token averaged over its seeds, the seeds' spread,
and the gap to the first method, paired conversation by conversation on the
seeds' mean (its error from the conversations) and seed by seed (its error
from the seeds).
"""

import argparse
import json
import math
import statistics
from pathlib import Path

from wic_utils.lines import say
from wpt.eval.scores import paired

SCORE = "assistant_replies.nats_per_token"


def items_of(folder: Path) -> dict:
    record = json.loads((folder / "evals" / "assistant_replies.json").read_text(encoding="utf-8"))
    return next(one for one in record["scores"] if one["name"] == SCORE)["items"]


def curve(folder: Path, start: Path | None) -> list:
    """[(FLOPs, items)] of a run's points, by FLOPs."""
    found = [(0, items_of(start))] if start is not None else []
    for point in sorted((folder / "points").iterdir()):
        about = json.loads((point / "provenance.json").read_text(encoding="utf-8"))["point"]
        if about["flops"] is None:
            raise SystemExit(f"{point}: its step counted no FLOPs")
        found.append((about["flops"], items_of(point)))
    return sorted(found, key=lambda one: one[0])


def at(points: list, flops: float) -> dict:
    """Each conversation's [nats, tokens] at flops, linear between the points around it."""
    for (low, below), (high, above) in zip(points, points[1:]):
        if low <= flops <= high:
            share = 0.0 if high == low else (flops - low) / (high - low)
            return {key: [below[key][0] + share * (above[key][0] - below[key][0]), below[key][1]] for key in below}
    raise ValueError(f"{flops:.4g} FLOPs: outside the run's points ({points[0][0]:.4g} to {points[-1][0]:.4g})")


def value(items: dict) -> float:
    return sum(a for a, _ in items.values()) / sum(b for _, b in items.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("methods", nargs="+", metavar="METHOD=FOLDER[,FOLDER...]")
    parser.add_argument("--start", type=Path, help="the start model's folder, evaluated: the point at 0 FLOPs")
    parser.add_argument("--budgets", type=int, default=8, help="how many budgets of FLOPs (default 8)")
    args = parser.parse_args()
    runs = {}
    for given in args.methods:
        name, folders = given.split("=", 1)
        runs[name] = [curve(Path(folder), args.start) for folder in folders.split(",")]
    first = next(iter(runs))
    shortest = min(points[-1][0] for every in runs.values() for points in every)
    lowest = max(points[0][0] for every in runs.values() for points in every)
    budgets = [lowest + (shortest - lowest) * (n + 1) / args.budgets for n in range(args.budgets)]
    table = [f"| FLOPs | method | nats per token (mean of seeds) | seeds' spread | gap to {first} | error (conversations)"
             " | error (seeds) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for flops in budgets:
        read = {name: [at(points, flops) for points in every] for name, every in runs.items()}
        mean = {name: {key: [statistics.fmean(one[key][0] for one in found), found[0][key][1]] for key in found[0]}
                for name, found in read.items()}
        for name, found in read.items():
            values = [value(one) for one in found]
            spread = statistics.stdev(values) if len(values) > 1 else float("nan")
            line = f"| {flops:.3e} | {name} | {statistics.fmean(values):.4f} | {spread:.4f} |"
            if name == first:
                table.append(line + " | | |")
                continue
            gap = paired(mean[name], mean[first])
            per_seed = [value(one) - value(other) for one, other in zip(found, read[first])]
            seeds = statistics.stdev(per_seed) / math.sqrt(len(per_seed)) if len(per_seed) > 1 else float("nan")
            table.append(line + f" {gap['gap']:+.4f} | {gap['error']:.4f} | {seeds:.4f} |")
    say("\n".join(table))


if __name__ == "__main__":
    main()
