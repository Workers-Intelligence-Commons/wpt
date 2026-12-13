"""The coordinate check of a parametrization (Tensor Programs V, arXiv
2203.03466, section D.1): whether the size of the model's activations stays
the same as the width or the depth grows, at the start and over the first
updates. Under a parametrization whose best settings carry across a size,
every activation keeps its size; one that grows or shrinks with it shows
the part whose start, multiplier or rate is scaled wrong.

The models are WPT models (wpt_model) of the cobaye family's shape: 32
experts of which 4 are chosen, hash routing in the first 3 layers, TTT,
Attention Residuals with every sublayer a source, tied tables; the experts
and the latent half as wide as the model, the shared experts as wide, one
attention head of 128 per 64 of width. Across width (--axis width), 11
layers (2 window layers, an exact layer, 2 window layers, an exact layer,
5 sparse layers) at each width; across depth (--axis depth), width
--width and 1 window layer on each side of the first exact layer, then
the second exact layer and S sparse layers, n_layer = 4 + S. Each model
trains with NorMuonAdamW at one rate on the same sequences of a fixed
Markov chain of VOCAB tokens (each token's next drawn from a Zipf law over
its own order of the others), on the CPU, once per seed.

After each update, the same held-out batch is read once, and the mean |x|
of the coordinates is kept for each kind of place: the embedding, the
outputs of the attention sublayers and of the experts sublayers (before
they join Attention Residuals; averaged over the layers, and the last
layer's alone), the stream the output head's norm reads, the head's
input and the scores. For each kind and update, the slope of log mean|x|
(averaged over the seeds in log) against log size is fitted; a kind
passes when every slope is within ±TOLERANCE. The slope of the change
since the start, mean|x_t - x_0|, is printed too and kept.

Usage: uv run python scripts/coordinate_check.py OUT.json [--parametrization standard|complete]
           [--axis width|depth] [--sizes 64,128,256,512] [--width 256] [--depth-scale none|branch]
           [--steps 10] [--rate 0.032] [--seeds 1] [--threads 8]
"""

import argparse
import json
import math
import time

import torch

from wpt_model import WPT, ModelConfig, NorMuonAdamW
from wpt_model import residuals

VOCAB, T, BATCH = 1024, 64, 8
TOLERANCE = 0.1


def config(width, layers, parametrization, depth_scale):
    """The model of `width` with 11 layers (layers None) or `layers` layers (at least 5) of the depth axis."""
    window, sparse = (2, 5) if layers is None else (1, layers - 4)
    n = 2 * window + 2 + sparse
    complete = {} if parametrization == "standard" else {"depth_scale": depth_scale}
    return ModelConfig(vocab_size=VOCAB, block_size=T, window_layers=window, sparse_groups=1, sparse_layers=sparse,
                       d_model=width, attention_heads=max(1, width // 64), attention_head_dim=128, n_experts=32,
                       top_k=4, expert_width=width // 2, latent_width=width // 2, shared_width=width,
                       expert_groups=1, hash_layers=3, ttt=True, engram_layers=[], engram_heads=8, engram_dim=16,
                       engram_order=3, engram_table_size=50021, tied_tables=True, residual_groups=2 * n,
                       parametrization=parametrization, **complete)


def chain():
    """The Markov chain's transition probabilities (VOCAB, VOCAB): each row a Zipf law over a permutation."""
    g = torch.Generator().manual_seed(11)
    zipf = 1 / torch.arange(1, VOCAB + 1, dtype=torch.float64)
    rows = torch.stack([zipf[torch.randperm(VOCAB, generator=g)] for _ in range(VOCAB)])
    return rows / rows.sum(1, keepdim=True)


def sequences(transitions, generator, n):
    """n sequences of T + 1 tokens drawn from the chain."""
    tokens = [torch.randint(0, VOCAB, (n,), generator=generator)]
    for _ in range(T):
        tokens.append(torch.multinomial(transitions[tokens[-1]], 1, generator=generator).squeeze(1))
    return torch.stack(tokens, 1)


_output = residuals.Sources.output
_recorder = None  # the Recorder of the model being read


def _recorded_output(sources, j, out):
    """Sources.output, each sublayer's output kept by the current Recorder first."""
    if _recorder is not None:
        _recorder.keep(f"{'attention' if j % 2 == 0 else 'experts'} {j // 2 + 1:03}", out)
    return _output(sources, j, out)


residuals.Sources.output = _recorded_output


class Recorder:
    """Each place's values during one recorded pass."""

    def __init__(self, model):
        global _recorder
        _recorder = self
        self.on, self.found = False, {}
        model.embedding.register_forward_hook(lambda m, i, out: self.keep("embedding", out))
        model.final_norm.register_forward_hook(self.head_norm)

    def head_norm(self, module, given, out):
        """The forward hook of the output head's norm: what it reads and what it gives."""
        self.keep("stream end", given[0])
        self.keep("head input", out)

    def keep(self, place, value):
        if self.on:
            self.found[place] = value.detach().float()

    def record(self, model, x):
        """{kind: (B, T, D) values or a list of them, one per layer}."""
        self.on, self.found = True, {}
        with torch.no_grad():
            scores = model(x)
        self.on = False
        found = {key: self.found[key] for key in ("embedding", "stream end", "head input")}
        for kind in ("attention", "experts"):
            layers = [self.found[key] for key in sorted(self.found) if key.startswith(kind)]
            found[kind], found[f"last {kind}"] = layers, layers[-1]
        found["scores"] = scores.float()
        return found


def size(value, first=None):
    """mean |x| of value, or of its change since first; a list of layers' values: their average."""
    if isinstance(value, list):
        return sum(size(v, None if first is None else f) for v, f in zip(value, first or value)) / len(value)
    return (value if first is None else value - first).abs().mean().item()


def run(width, layers, parametrization, depth_scale, steps, rate, seed, transitions):
    torch.manual_seed(seed)
    model = WPT(config(width, layers, parametrization, depth_scale))
    recorder = Recorder(model)
    optimizer = NorMuonAdamW(model.optimizer_roles(), rate, 0.1, table_lr_factor=5.0,
                             scales=model.optimizer_scales())
    data = torch.Generator().manual_seed(1 + 1000 * seed)
    held = sequences(transitions, torch.Generator().manual_seed(2), BATCH)[:, :-1]
    first = recorder.record(model, held)
    sizes = [{place: size(value) for place, value in first.items()}]
    changes = [{place: 0.0 for place in first}]
    for _ in range(steps):
        batch = sequences(transitions, data, BATCH)
        out = model(batch[:, :-1], targets=(batch[:, 1:],))
        loss = (out[0] if isinstance(out, tuple) else out) / batch[:, 1:].numel()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        now = recorder.record(model, held)
        sizes.append({place: size(value) for place, value in now.items()})
        changes.append({place: size(value, first[place]) for place, value in now.items()})
    return {"width": width, "layers": model.config.n_layer, "seed": seed, "loss": loss.item(), "sizes": sizes,
            "changes": changes}


def slope(sizes, values):
    """The least-squares slope of log value against log size."""
    xs, ys = [math.log(w) for w in sizes], [math.log(max(v, 1e-30)) for v in values]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def logged(runs, key, t, place):
    """The mean over the seeds' runs of log value."""
    return math.exp(sum(math.log(max(r[key][t][place], 1e-30)) for r in runs) / len(runs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--parametrization", default="complete")
    parser.add_argument("--axis", default="width", choices=("width", "depth"))
    parser.add_argument("--sizes", default=None, help="widths (axis width) or numbers of layers (axis depth)")
    parser.add_argument("--width", type=int, default=256, help="the width of the depth axis")
    parser.add_argument("--depth-scale", default="none", choices=("branch", "none"))
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--rate", type=float, default=0.032)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sizes = [int(w) for w in (args.sizes or ("64,128,256,512" if args.axis == "width" else "5,9,17")).split(",")]
    transitions = chain()
    by_size = []
    for value in sizes:
        runs = []
        for seed in range(args.seeds):
            began = time.time()
            width, layers = (value, None) if args.axis == "width" else (args.width, value)
            runs.append(run(width, layers, args.parametrization, args.depth_scale, args.steps, args.rate, seed,
                            transitions))
            print(f"{args.axis} {value}, seed {seed}: {runs[-1]['layers']} layers, loss {runs[-1]['loss']:.3f}, "
                  f"{time.time() - began:.0f} s", flush=True)
        by_size.append(runs)
    places = list(by_size[0][0]["sizes"][0])
    slopes = {place: [slope(sizes, [logged(runs, "sizes", t, place) for runs in by_size])
                      for t in range(args.steps + 1)] for place in places}
    change_slopes = {place: [slope(sizes, [logged(runs, "changes", t, place) for runs in by_size])
                             for t in range(1, args.steps + 1)] for place in places}
    failed = [place for place in places if any(abs(s) > TOLERANCE for s in slopes[place])]
    name = args.parametrization + (f", depth_scale {args.depth_scale}" if args.parametrization != "standard" else "")
    print(f"\n{name}: slope of log mean|x| against log {args.axis}, at the start then after each update")
    for place in places:
        mark = "FAIL" if place in failed else "ok  "
        print(f"  {mark} {place:15} " + " ".join(f"{s:+.2f}" for s in slopes[place])
              + "   change: " + " ".join(f"{s:+.2f}" for s in change_slopes[place]))
    print(f"\n{len(places) - len(failed)} of {len(places)} kinds within ±{TOLERANCE}")
    with open(args.out, "w") as f:
        json.dump({**vars(args), "sizes": sizes, "tolerance": TOLERANCE, "slopes": slopes,
                   "change_slopes": change_slopes, "failed": failed, "runs": by_size}, f, indent=1)


if __name__ == "__main__":
    main()
