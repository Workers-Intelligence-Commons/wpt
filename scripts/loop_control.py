"""The loop's positive control: whether WPT's loop gives back depth on a task
where depth is known to help, so that a loop losing on text can be read as
a property of text at that size rather than a fault of the loop's code.

The task is p-hop induction (as in *Reasoning with Latent Thoughts: On the
Power of Looped Transformers*, 2025, arXiv 2502.17416): a sequence of random
symbols, and at each position the answer of p hops, one hop going from a
position to the one right after the last earlier occurrence of its symbol;
the target is the symbol reached. A hop needs about one layer of attention
past the first, so more layers or more passes should answer more hops.

Each arm is a WPT model (wpt_model) of width 32 with the cobaye family's
settings (experts, hash routing on the first 3 layers, TTT, Attention
Residuals), trained with AdamW on fresh random sequences; the arms read the
same sequences. Arms:

    half      the 6 layers of 32-t100-half, run once
    loop      the same 6 layers, the first 3 run 3 times (loops 2, loop_layers 3)
    decay     loop, each pass after the first starting from h0 + 0.25 (out - h0)
    deep      the 11 layers of 32-t100, run once
    plain     loop with one residual group and no routed experts in any layer

Each arm runs at three learning rates and two seeds; the best rate per arm,
by its mean over seeds, is reported. The measure is the accuracy over the
positions past the first quarter whose hops exist, on held-out sequences,
against a chance of 1 / SYMBOLS.

The number of hops is set by running only the two arms whose difference is
known, half and deep, and keeping the number where they part clearly; the arms
under test are read after.

Usage: uv run python scripts/loop_control.py OUT.json [--hops P] [--rates a,b,c] [--steps N] [--arms a,b] [--threads N]
"""

import argparse
import itertools
import json
import time

import torch
import torch.nn.functional as F

from wpt_model import WPT, ModelConfig

SYMBOLS = 8  # ids 0-7 are the symbols; the rest of the table unused (256 ends a document)
VOCAB = 300
T, BATCH = 64, 32
HOPS = 3

BASE = dict(vocab_size=VOCAB, block_size=T, sparse_groups=1, d_model=32, attention_heads=1, attention_head_dim=128,
            n_experts=32, top_k=4, expert_width=16, latent_width=16, shared_width=32, expert_groups=1,
            hash_layers=3, ttt=True, engram_layers=[], engram_heads=8, engram_dim=16, engram_order=3,
            engram_table_size=50021, tied_tables=True)
ARMS = {
    "half": dict(window_layers=1, sparse_layers=2, residual_groups=12),
    "loop": dict(window_layers=1, sparse_layers=2, residual_groups=12, loops=2, loop_layers=3),
    "decay": dict(window_layers=1, sparse_layers=2, residual_groups=12, loops=2, loop_layers=3, loop_decay=0.25),
    "deep": dict(window_layers=2, sparse_layers=5, residual_groups=22),
    "plain": dict(window_layers=1, sparse_layers=2, residual_groups=1, loops=2, loop_layers=3, hash_layers=6),
}
RATES = (1e-3, 3e-3, 1e-2)


def batch(generator, n=BATCH, hops=None):
    """(inputs, targets): random symbols, and at each position the symbol
    reached by hops hops (-100 where a hop has no earlier occurrence)."""
    hops = HOPS if hops is None else hops
    x = torch.randint(SYMBOLS, (n, T), generator=generator)
    after = torch.full((n, T), -1, dtype=torch.long)  # a hop: the position after the last earlier occurrence
    last = torch.full((n, SYMBOLS), -1, dtype=torch.long)
    rows = torch.arange(n)
    for t in range(T):
        found = last[rows, x[:, t]]
        after[:, t] = torch.where(found >= 0, found + 1, -1)
        last[rows, x[:, t]] = t
    place = torch.arange(T).expand(n, T).clone()
    for _ in range(hops):
        place = torch.where(place >= 0, after.gather(1, place.clamp(min=0)), -1)
    y = torch.where(place >= 0, x.gather(1, place.clamp(min=0)), -100)
    return x, y


BUCKETS = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64))  # positions, for the accuracy by length


def accuracy(model, held):
    """The accuracy over the positions past the first quarter whose hops
    exist, and by BUCKETS of positions."""
    model.eval()
    with torch.no_grad():
        right = sum(((model(x).argmax(-1) == y) & (y >= 0)).float().sum(0) for x, y in held)
        counted = sum((y >= 0).float().sum(0) for x, y in held).clamp(min=1)
    model.train()
    whole = (right[T // 4:].sum() / counted[T // 4:].sum()).item()
    return whole, [round((right[a:b].sum() / counted[a:b].sum()).item(), 4) for a, b in BUCKETS]


def run(arm, rate, seed, steps):
    torch.manual_seed(seed)
    model = WPT(ModelConfig(**{**BASE, **ARMS[arm]}))
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.0)
    data = torch.Generator().manual_seed(1000 + seed)  # the same sequences for every arm at a seed
    held = [batch(torch.Generator().manual_seed(7 + i), 64) for i in range(4)]
    curve = []
    for step in range(1, steps + 1):
        x, y = batch(data)
        lr = rate * min(1.0, step / 100) * (0.1 if step > 0.8 * steps else 1.0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss = F.cross_entropy(model(x).flatten(0, 1).float(), y.flatten(), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % (steps // 4) == 0:
            last, by_length = accuracy(model, held)
            curve.append(round(last, 4))
    return {"arm": arm, "rate": rate, "seed": seed, "curve": curve, "accuracy": curve[-1], "by_length": by_length,
            "parameters": sum(p.numel() for p in model.parameters())}


def main():
    global HOPS, RATES
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--hops", type=int, default=HOPS)
    parser.add_argument("--rates", default=",".join(map(str, RATES)))
    args = parser.parse_args()
    HOPS, RATES = args.hops, tuple(map(float, args.rates.split(",")))
    torch.set_num_threads(args.threads)
    results = []
    for arm in args.arms.split(","):
        for rate in RATES:
            for seed in (0, 1):
                began = time.time()
                results.append(run(arm, rate, seed, args.steps))
                print(json.dumps({**results[-1], "seconds": round(time.time() - began)}), flush=True)
                with open(args.out, "w", encoding="utf-8", newline="\n") as f:
                    json.dump(results, f, indent=1)
    best = {}
    for arm in args.arms.split(","):
        means = {r: sum(x["accuracy"] for x in results if x["arm"] == arm and x["rate"] == r) / 2 for r in RATES}
        rate = max(means, key=means.get)
        best[arm] = {"rate": rate, "accuracy": round(means[rate], 4),
                     "seeds": [x["accuracy"] for x in results if x["arm"] == arm and x["rate"] == rate]}
    print(json.dumps(best, indent=1), flush=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"runs": results, "best": best}, f, indent=1)


if __name__ == "__main__":
    main()
