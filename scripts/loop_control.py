"""The loop's positive control: whether WPT's loop gives back depth on a task
where depth is known to help, so that a loop losing on text can be read as
a property of text at that size rather than a fault of the loop's code.

The task is state tracking over the 6 permutations of 3 elements: each input
token is a permutation, and the target at every position is the composition
of all the permutations so far. A transformer composes T steps only through
depth (one layer composes a bounded number of steps), so more layers or more
passes should raise the accuracy at the last positions, where most steps
have been composed.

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
last quarter of the positions, on held-out sequences.

Usage: uv run python scripts/loop_control.py OUT.json [--steps N] [--arms a,b] [--threads N]
"""

import argparse
import itertools
import json
import time

import torch
import torch.nn.functional as F

from wpt_model import WPT, ModelConfig

PERMS = list(itertools.permutations(range(3)))
COMPOSE = [[PERMS.index(tuple(a[b[i]] for i in range(3))) for b in PERMS] for a in PERMS]  # COMPOSE[a][b]: b then a
VOCAB = 300  # ids 0-5 are the permutations as inputs, 10-15 as states; the rest unused (256 ends a document)
T, BATCH = 64, 32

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


def batch(generator, n=BATCH):
    """(inputs, states): random permutations and the composition so far."""
    steps = torch.randint(6, (n, T), generator=generator)
    states = torch.empty_like(steps)
    state = torch.zeros(n, dtype=torch.long)  # the identity is PERMS[0]
    table = torch.tensor(COMPOSE)
    for t in range(T):
        state = table[steps[:, t], state]
        states[:, t] = state
    return steps, states + 10


def accuracy(model, held):
    model.eval()
    with torch.no_grad():
        right = sum((model(x)[:, -T // 4:].argmax(-1) == y[:, -T // 4:]).float().mean().item() for x, y in held)
    model.train()
    return right / len(held)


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
        loss = F.cross_entropy(model(x).flatten(0, 1).float(), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % (steps // 4) == 0:
            curve.append(round(accuracy(model, held), 4))
    return {"arm": arm, "rate": rate, "seed": seed, "curve": curve, "accuracy": curve[-1],
            "parameters": sum(p.numel() for p in model.parameters())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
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
