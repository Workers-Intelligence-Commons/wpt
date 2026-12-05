"""Judge a pretraining trial against the reference's curve, from figures given by hand (skill
pretraining-research, "Each measure has its own decision").

Usage, from the repository folder:
    uv run scripts/verdict.py --reference SIZE:BPB:FOOTPRINT:FLOPS ... --trial SIZE:BPB:FOOTPRINT:FLOPS ...

Each figure is one run: its size's name, its bits per byte on the hand-written fixed texts, its usage
footprint and its training FLOPs (as the cost-adjusted score reads them). Several runs of one size at the
same footprint and FLOPs are seeds.

The references draw the curve bits per byte = a + b log2(footprint) + c log2(FLOPs), fitted by least
squares on the mean of each distinct (footprint, FLOPs). It needs references at two sizes or more and,
at one footprint, at two lengths of training, so that the compute's slope is measured apart from the
size's; otherwise the script refuses. A trial's gain at a size is how far its mean falls under the curve
at its own footprint and FLOPs: growing the model or training it longer moves along the curve and gains
nothing. The gain is also given as a share of a size step, the curve's fall between neighbouring
reference sizes trained at full length, and with its error from the spread between seeds (the trial's
seeds and the references' at the same point, pooled). One size only sorts, one seed only sorts; a trend
needs two sizes.
"""

import argparse
import math
import statistics
from collections import defaultdict

import numpy as np

from wic_utils.lines import say

TENTH = 0.1  # a gain under a tenth of a size step is a tweak


def runs(texts):
    """{(size, footprint, flops): [bits per byte, ...]} from SIZE:BPB:FOOTPRINT:FLOPS texts."""
    found = defaultdict(list)
    for text in texts:
        size, bpb, footprint, flops = text.split(":")
        found[(size, float(footprint), float(flops))].append(float(bpb))
    return found


def spread(groups):
    """The pooled standard deviation of one run over the groups holding two seeds or more; None without any."""
    pairs = [(len(v) - 1, statistics.variance(v)) for v in groups.values() if len(v) > 1]
    if not pairs:
        return None
    return math.sqrt(sum(d * s for d, s in pairs) / sum(d for d, _ in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", nargs="+", required=True)
    parser.add_argument("--trial", nargs="+", required=True)
    args = parser.parse_args()
    references, trial = runs(args.reference), runs(args.trial)

    points = sorted(references)
    footprints = {f for _, f, _ in points}
    lengths = defaultdict(set)
    for _, f, c in points:
        lengths[f].add(c)
    if len(footprints) < 2:
        raise SystemExit("refused: the references hold one size; the curve needs two or more")
    if max(len(c) for c in lengths.values()) < 2:
        raise SystemExit("refused: no reference size is trained at two lengths, so the compute's slope is unknown")

    design = np.array([[1, math.log2(f), math.log2(c)] for _, f, c in points])
    target = np.array([statistics.fmean(references[p]) for p in points])
    (a, b, c), *_ = np.linalg.lstsq(design, target, rcond=None)
    curve = lambda footprint, flops: a + b * math.log2(footprint) + c * math.log2(flops)
    say(f"curve: bits per byte = {a:.4f} {b:+.4f} log2(footprint) {c:+.4f} log2(FLOPs), over {len(points)} points")

    full = {}  # each reference size at its longest training: the size steps
    for size, f, flops in points:
        if flops >= full.get(size, (0, 0))[1]:
            full[size] = (f, flops)
    ladder = sorted(full.values())
    steps = [curve(*low) - curve(*high) for low, high in zip(ladder, ladder[1:])]
    step = statistics.fmean(steps)
    say(f"size step on the curve: {step:.4f} bits per byte ({', '.join(f'{s:.4f}' for s in steps)})")

    noise = spread({**references, **{("trial",) + k: v for k, v in trial.items()}})
    gains = []
    for size, f, flops in sorted(trial, key=lambda k: k[1]):
        seeds = trial[(size, f, flops)]
        gain = curve(f, flops) - statistics.fmean(seeds)
        error = noise / math.sqrt(len(seeds)) if noise is not None else None
        gains.append((size, gain / step, error / step if error is not None else None, len(seeds)))
        shown = f" ± {error:.4f} ({abs(gain) / error:.1f} errors)" if error else ", error unknown"
        say(f"{size}: {len(seeds)} seed(s), gain under the curve {gain:+.4f}{shown}, {gain / step:+.2f} of a size step")

    if len(gains) == 1:
        size, share, _, seeds = gains[0]
        verdict = "worth more seeds and a second size" if share >= TENTH else "a tweak at best: write it down and leave it"
        say(f"verdict: one size, sorts only: {verdict}")
        return
    first, last = gains[0], gains[-1]
    error = math.hypot(first[2] or 0, last[2] or 0)
    trend = "grows" if last[1] - first[1] > error else "shrinks" if first[1] - last[1] > error else "holds"
    say(f"verdict: from {first[0]} to {last[0]} the gain {trend}, {first[1]:+.2f} to {last[1]:+.2f} of a size step"
        + ("" if error else "; errors unknown, run more seeds"))


if __name__ == "__main__":
    main()
