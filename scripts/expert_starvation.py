"""Whether a trained model's shallow routed experts starve: for each layer, the size of its routed experts'
weights, how the texts given use them, and how far back its attention reads.

usage: uv run scripts/expert_starvation.py MODEL [--text FILE ...] [--tokens 1024] [--json OUT]

Poisson-Kernel Attention Initialization (arXiv 2612.12933) finds that in a sparse mixture of experts whose
rotary attention starts without biases, the deeper layers learn to read the nearby tokens first, the early
attention layers stay idle and pass each token alone to their experts, and those experts stop learning and
shrink. This reads the three signs of it in a model folder that wpt train wrote, before any longer training:

- weights: each routed expert's norm (its three matrices together), over the norm it started at
  (wpt_model.experts draws them uniform; the parametrization's start, transfer.rule, multiplies that draw):
  the least, the median and the most of the layer's experts. Experts that shrink fall below 1;
- usage: the share of the routed choices each expert received over the texts, read through the routes the
  model records (wpt_model.Routes): the experts never chosen, the largest share over the even share k / n,
  and the effective number of experts exp(entropy) over n. Layers whose experts are chosen by a hash of the
  token id record no routes, and say so; a choice of a null expert counts apart;
- attention: each layer's mean distance, in tokens, between a query and the keys it reads, weighed by its
  attention, averaged over the heads and the queries; the sink's share of the weight is left out and given
  apart. A layer that reads only its own token has distance 0. Window layers read their last 128 tokens with
  their rotary biases, if any; exact layers every token before; sparse layers their exact layer's chosen
  tokens and their last 128. Gated DeltaNet layers have no attention weights and are left out. The weights
  are computed again from each attention's input, as its formula gives them (attention.py), without the
  vocabulary rows a model with token_matching adds to queries and keys.

The texts are the files given, else a few short paragraphs below; each is cut to --tokens tokens and read
alone, in one pass, on the GPU when there is one. Prints a table; --json OUT also writes every number.
"""

import argparse
import json
from pathlib import Path

import torch

from wic_utils.lines import say

TEXTS = [
    "The river rose through the night, and by morning the lower fields were under water. The farmers moved "
    "their animals to the hill behind the church, where the ground stayed dry, and waited for the rain to stop. "
    "When it did, three days later, the mud reached the windows of the mill.",
    "To compute the area of a circle, square its radius and multiply by pi. A circle of radius 3 has an area "
    "of about 28.27; doubling the radius multiplies the area by four, since the area grows with the square of "
    "the radius.",
    "def mean(values):\n    total = 0\n    for value in values:\n        total += value\n    return total / "
    "len(values)\n\nprint(mean([1, 2, 3, 4]))\n",
    "She opened the letter slowly. It was from her brother, who had left for the city ten years before and had "
    "not written since. He said he was well, that he had married, and that he would come home in the spring.",
]


def expert_norms(model):
    """{layer number: (each routed expert's norm over its start's (n,), or None when its experts are a pool's
    already reported)}."""
    from wpt_model import transfer

    found, seen = {}, set()
    for number, layer in enumerate(model.layers, 1):
        w_gate, w_up, w_down = layer.experts.weights()
        if id(w_gate) in seen:
            found[number] = None
            continue
        seen.add(id(w_gate))
        E, S = w_gate.shape[-2:]
        # a uniform draw in (-a, a) has mean square a^2 / 3: w_gate and w_up E S entries of a = S^-1/2, w_down
        # S E of a = E^-1/2, each times its parametrization's start
        started = sum(entries / 3 * bound ** 2 * transfer.rule(model.config, "matrix", None, shape).start ** 2
                      for entries, bound, shape in ((E * S, S ** -0.5, (E, S)), (E * S, S ** -0.5, (E, S)),
                                                    (S * E, E ** -0.5, (S, E))))
        norms = torch.stack([w.detach().float().flatten(1).square().sum(1) for w in (w_gate, w_up, w_down)]).sum(0)
        found[number] = (norms / started).sqrt().cpu()
    return found


class Distances:
    """Each attention layer's weighed distance to the keys it reads, summed over the heads and the queries of
    the texts, and its sink's weight, from the attention's input that forward pre-hooks catch."""

    def __init__(self, model):
        from wpt_model.attention import ExactAttention, SparseAttention, WindowAttention

        self.kinds = (WindowAttention, ExactAttention, SparseAttention)
        self.sums = {}  # layer number -> [weighed distance, weight of the keys, weight of the sink, queries x heads]
        self.hooks = [layer.attention.register_forward_pre_hook(self._hook(number))
                      for number, layer in enumerate(model.layers, 1)
                      if isinstance(layer.attention, self.kinds)]

    def remove(self):
        for hook in self.hooks:
            hook.remove()

    def _hook(self, number):
        def caught(module, args):
            with torch.no_grad():
                found = self._weights(module, args)
            if found is None:
                return
            p, distance, sink = found  # p (H, T, N) without the sink's share, distance (T, N), sink (H, T) or None
            sums = self.sums.setdefault(number, [0.0, 0.0, None if sink is None else 0.0, 0])
            sums[0] += float((p * distance).sum())
            sums[1] += float(p.sum())
            if sink is not None:
                sums[2] += float(sink.sum())
            sums[3] += p.shape[0] * p.shape[1]
        return caught

    def _weights(self, module, args):
        """(the attention's weights (H, T, N) of each head, query and key, the distances (T, N), the sink's
        weights (H, T), None for a layer without sink) of the one text args holds, or None for a pass this cannot read."""
        from wpt_model.attention import WINDOW, ExactAttention, SparseAttention

        x = args[0]
        if x.shape[0] != 1:
            return None
        T = x.shape[1]
        H, c = module.heads, module.head_dim
        positions = torch.arange(T, device=x.device)
        distance = (positions[:, None] - positions[None, :]).float()
        if isinstance(module, ExactAttention):
            source = args[1]
            q = module.q_norm(module.q(x).view(1, T, H, c))[0]
            k = module.k_norm(module.k(source))[0]
            visible = distance >= 0
            sink = None
        elif isinstance(module, SparseAttention):
            keys, _, chosen, *_ = args[1]
            q = module.q_norm(module.q(x).view(1, T, H, c))[0]
            k = keys[0, :T]
            visible = (distance >= 0) & (distance < WINDOW)
            rows = chosen[0].long()
            picked = torch.zeros(visible.shape, dtype=torch.int32, device=x.device)
            picked.scatter_add_(1, rows.clamp(min=0), (rows >= 0).int())  # -1: no row
            visible = visible | (picked > 0)
            sink = module.sink
        else:
            q = module.queries(x, positions)[0]
            k = module.entries(x, positions)[0, :, :c]
            visible = (distance >= 0) & (distance < WINDOW)
            sink = module.sink
        z = torch.einsum("thc,nc->htn", q.float(), k.float()) * c ** -0.5
        z = z.masked_fill(~visible, float("-inf"))
        total = torch.logsumexp(z, -1)
        if sink is not None:
            total = torch.logaddexp(total, sink.float()[:, None])
        p = (z - total[..., None]).exp()
        return p, distance, None if sink is None else 1 - p.sum(-1)

    def report(self):
        """{layer number: (mean distance in tokens, mean share of the sink, None without one)}."""
        return {number: (s[0] / s[1], None if s[2] is None else s[2] / s[3]) for number, s in sorted(self.sums.items())}


def usage(model, routes):
    """{layer number: each expert's share of the routed choices (n,), and the nulls' share}, None for a layer
    routed by hash, from the routes (wpt_model.Routes) of every text."""
    found = {}
    for number, layer in enumerate(model.layers, 1):
        experts = layer.experts
        if experts.hashed:
            found[number] = None
            continue
        counts, nulls, total = torch.zeros(experts.n), 0, 0
        for recorded in routes:
            for (module, _), chosen in recorded.chosen.items():
                if module is not experts:
                    continue
                g, j = chosen // experts.slots, chosen % experts.slots
                real = j < experts.per
                counts += torch.bincount((g * experts.per + j)[real].cpu(), minlength=experts.n).float()
                nulls += int((~real).sum())
                total += chosen.numel()
        found[number] = (counts / max(total, 1), nulls / max(total, 1))
    return found


def measure(model, texts):
    """Every number the script reports, of model (in eval mode) reading texts, each a list of token ids."""
    from wpt_model import Routes

    device = next(model.parameters()).device
    distances, routes = Distances(model), []
    try:
        with torch.no_grad():
            for ids in texts:
                routes.append(Routes())
                model(torch.tensor([ids], device=device), record=routes[-1])
    finally:
        distances.remove()
    norms, shares, reads = expert_norms(model), usage(model, routes), distances.report()
    layers = []
    for number, layer in enumerate(model.layers, 1):
        row = {"layer": number, "kind": layer.kind, "hashed": layer.experts.hashed}
        if norms[number] is not None:
            n = norms[number]
            row["norm_over_start"] = {"least": float(n.min()), "median": float(n.median()), "most": float(n.max())}
        if shares[number] is not None:
            share, nulls = shares[number]
            n, used = len(share), share[share > 0]
            p = used / used.sum() if len(used) else used
            row["usage"] = {"never_chosen": int((share == 0).sum()), "experts": n,
                            "largest_over_even": float(share.max() * n),  # each expert's even share is 1 / n
                            "effective_over_n": float(torch.exp(-(p * p.log()).sum()) / n) if len(used) else 0.0,
                            "null_share": nulls}
        if number in reads:
            row["attention"] = {"mean_distance": reads[number][0], "sink_share": reads[number][1]}
        layers.append(row)
    return layers


def table(layers):
    """The lines of the report, one per layer."""
    lines = ["layer kind    | expert norm / start: least median most | never chosen, largest share / even, "
             "effective / n | attention: mean distance, sink"]
    for row in layers:
        norm = row.get("norm_over_start")
        norm = f"{norm['least']:.2f} {norm['median']:.2f} {norm['most']:.2f}" if norm else "(pool, above)"
        use = row.get("usage")
        use = ("hash-routed" if row["hashed"] else
               f"{use['never_chosen']}/{use['experts']}, {use['largest_over_even']:.2f}, {use['effective_over_n']:.2f}"
               + (f", nulls {use['null_share']:.2f}" if use["null_share"] else ""))
        read = row.get("attention")
        sink = "no sink" if read is None or read["sink_share"] is None else f"{read['sink_share']:.2f}"
        read = f"{read['mean_distance']:.1f} tokens, {sink}" if read else "-"
        lines.append(f"{row['layer']:>5} {row['kind']:<7} | {norm:>38} | {use:>45} | {read}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path, help="a model folder that wpt train wrote")
    parser.add_argument("--text", type=Path, action="append", help="a UTF-8 text to read; again for more")
    parser.add_argument("--tokens", type=int, default=1024, help="the tokens read of each text, at most")
    parser.add_argument("--json", type=Path, help="also write every number here")
    args = parser.parse_args()
    from wpt_model import load_model, load_tokenizer
    from wpt_tokenizer import Tokenizer
    from wpt_utils.device import select_device

    tokenizer = Tokenizer.from_bytes(load_tokenizer(args.model))
    model = load_model(args.model, select_device()).eval()
    texts = [path.read_bytes() for path in args.text] if args.text else [text.encode() for text in TEXTS]
    ids = [tokenizer.encode(text)[:args.tokens] for text in texts]
    layers = measure(model, [i for i in ids if i])
    say("\n".join([f"{args.model}: {len(ids)} texts, {sum(map(len, ids))} tokens"] + table(layers)))
    if args.json:
        args.json.write_text(json.dumps({"model": str(args.model), "tokens": [len(i) for i in ids], "layers": layers},
                                        indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
