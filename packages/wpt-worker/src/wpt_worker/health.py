"""What a model's parts do while it reads text, for wpt eval's health test:
a diagnostic read off the
weights, never a measure of what the model predicts.

    health(model, windows)   for windows of token ids, each read from its first token in one pass of
                             at most READ tokens: the routed experts' load and the router's entropy
                             of each layer, the attention's entropy of each head of each layer, and
                             the size of what each Engram adds beside the hidden state it is added to

The figures are read while the model's own forward pass runs: the router
of each routed layer through its route() (its scores recomputed from the
same input), each layer's attention through the function it calls
(wpt_model.attention's dense_attention, exact_attention or
sparse_attention), whose scores are worked out again here in full from
the same queries and keys. On a window of at most READ tokens every layer
of attention reads, for each query, every earlier token it may see (a
window layer its last WINDOW, an exact or sparse layer all of them, since
WINDOW + TOP_K is more than READ), so the full scores are the ones the
layer uses. A call whose shapes are not those of a whole window read from
its start (a loop KV pass, keys not one per query) is counted as skipped,
and so is a call that weighs its rows by Softpick, whose weights are no
softmax's.
Nothing of the model changes: each patch is undone when the call ends.
"""

import math
from contextlib import contextmanager

import torch

from wpt_model import attention

READ = 1024  # tokens of a window read at most


class _Tally:
    def __init__(self, model):
        self.layer = None
        self.attention = {}  # layer number: {kind, heads: [entropy sum, normalized sum, sink sum, queries], skipped}
        self.experts = {}  # layer number: {hashed, load (n,), tokens, entropy sum, scored}
        self.engram = {}  # layer number: [ratio sum, tokens]
        self.kinds = {number: layer.kind for number, layer in enumerate(model.layers, start=1)}

    def heads(self, H):
        found = self.attention.setdefault(self.layer, {"kind": self.kinds.get(self.layer), "heads": None,
                                                       "skipped": 0})
        if found["heads"] is None:
            found["heads"] = [[0.0, 0.0, 0.0, 0] for _ in range(H)]
        return found

    def attend(self, q, k, visible, sink):
        """Adds the entropy of each head's attention over the keys visible
        shows each query (B, Q, K or Q, K), with the sink's share when sink
        is given: q (B, Q, H, c), k (B, K, c)."""
        if self.layer is None:
            return
        B, Q, H, c = q.shape
        z = torch.einsum("bqhc,bkc->bhqk", q.float(), k.float()) * c ** -0.5
        mask = visible if visible.ndim == 3 else visible.expand(B, *visible.shape)
        z = z.masked_fill(~mask[:, None], float("-inf"))
        if sink is not None:
            lse = torch.logaddexp(torch.logsumexp(z, -1), sink.float()[None, :, None])
            sink_share = (sink.float()[None, :, None] - lse).exp()
        else:
            lse = torch.logsumexp(z, -1)
            sink_share = torch.zeros_like(lse)
        p = (z - lse[..., None]).exp()
        logs = torch.where(p > 0, (z - lse[..., None]), torch.zeros_like(z))
        entropy = -(p * logs).sum(-1) - torch.where(sink_share > 0, sink_share * sink_share.log(),
                                                     torch.zeros_like(sink_share))
        seen = mask.sum(-1).float()[:, None].expand_as(entropy) + (0 if sink is None else 1)
        normalized = torch.where(seen > 1, entropy / seen.clamp(min=2).log(), torch.zeros_like(entropy))
        found = self.heads(H)
        for head in range(H):
            row = found["heads"][head]
            row[0] += float(entropy[:, head].sum())
            row[1] += float(normalized[:, head].sum())
            row[2] += float(sink_share[:, head].sum())
            row[3] += B * Q

    def skip(self):
        if self.layer is not None:
            found = self.attention.setdefault(self.layer, {"kind": self.kinds.get(self.layer), "heads": None,
                                                           "skipped": 0})
            found["skipped"] += 1

    def routed(self, number, n, hashed, chosen, scores):
        found = self.experts.setdefault(number, {"hashed": hashed, "load": torch.zeros(n, dtype=torch.float64),
                                                 "tokens": 0, "entropy": 0.0, "scored": 0})
        found["load"] += torch.bincount(chosen.reshape(-1).cpu(), minlength=n).double()
        found["tokens"] += chosen.shape[0]
        if scores is not None:
            share = scores / scores.sum(-1, keepdim=True)
            found["entropy"] += float(-(share * share.clamp(min=1e-30).log()).sum())
            found["scored"] += scores.shape[0]

    def result(self) -> dict:
        attention_rows = []
        for number in sorted(self.attention):
            one = self.attention[number]
            heads = [{"entropy": row[0] / row[3], "normalized": row[1] / row[3], "sink": row[2] / row[3],
                      "queries": row[3]} for row in (one["heads"] or []) if row[3]]
            attention_rows.append({"layer": number, "kind": one["kind"], "heads": heads, "skipped": one["skipped"]})
        experts_rows = []
        for number in sorted(self.experts):
            one = self.experts[number]
            n = len(one["load"])
            experts_rows.append({"layer": number, "hashed": one["hashed"], "experts": n, "tokens": one["tokens"],
                                 "load": [float(x) for x in one["load"]],
                                 "router_entropy": one["entropy"] / one["scored"] if one["scored"] else None,
                                 "router_entropy_max": math.log(n)})
        engram_rows = [{"layer": number, "ratio": total / tokens} for number, (total, tokens)
                       in sorted(self.engram.items()) if tokens]
        return {"attention": attention_rows, "experts": experts_rows, "engram": engram_rows}


@contextmanager
def _watched(model, tally):
    undo = []
    originals = {name: getattr(attention, name) for name in ("dense_attention", "exact_attention",
                                                               "sparse_attention")}

    def dense(q, k, v, sink, visible, scale, own=None, *more, **options):
        if options.get("softpick"):
            tally.skip()
        elif own is None and q.ndim == 4:
            tally.attend(q, k, visible, sink)
        elif own is None and q.ndim == 5:  # window_attention's blocks: (B, n, R, H, c) over (B, n, 2W, c)
            B, n, R, H, c = q.shape
            K = k.shape[2]
            blocks = visible.expand(B * n, R, K) if visible.ndim == 2 else visible.expand(B, n, R, K).reshape(
                B * n, R, K)
            tally.attend(q.reshape(B * n, R, H, c), k.reshape(B * n, K, c), blocks, sink)
        else:
            tally.skip()
        return originals["dense_attention"](q, k, v, sink, visible, scale, own, *more, **options)

    def causal(T, N, window, device):
        distance = torch.arange(T, device=device)[:, None] - torch.arange(N, device=device)[None, :]
        visible = distance >= 0
        return visible & (distance < window) if window else visible

    def exact(q, k, v, positions, scale, top_k, window, own=None, *more, **options):
        if own is None and not options.get("softpick") and q.shape[1] == k.shape[1] and q.shape[1] <= READ:
            tally.attend(q, k, causal(q.shape[1], k.shape[1], 0, q.device), None)
        else:
            tally.skip()
        return originals["exact_attention"](q, k, v, positions, scale, top_k, window, own, *more, **options)

    def sparse(q, k, v, sink, idx, positions, scale, window, own=None, *more, **options):
        if own is None and not options.get("softpick") and q.shape[1] == k.shape[1] and q.shape[1] <= READ:
            reach = window if idx.shape[-1] == 0 else 0  # a window layer, else every earlier token
            tally.attend(q, k, causal(q.shape[1], k.shape[1], reach, q.device), sink)
        else:
            tally.skip()
        return originals["sparse_attention"](q, k, v, sink, idx, positions, scale, window, own, *more, **options)

    for name, patched in (("dense_attention", dense), ("exact_attention", exact), ("sparse_attention", sparse)):
        setattr(attention, name, patched)
        undo.append(lambda name=name: setattr(attention, name, originals[name]))
    for number, layer in enumerate(model.layers, start=1):
        def at(module, inputs, number=number):
            tally.layer = number
        undo.append(layer.attention.register_forward_pre_hook(at).remove)
        experts = layer.experts
        route = experts.route

        def watched_route(x, ids, *args, route=route, experts=experts, number=number, **kwargs):
            chosen, weights = route(x, ids, *args, **kwargs)
            scores = None if experts.hashed else torch.sigmoid(experts.router(x.float())).detach()
            tally.routed(number, experts.n, experts.hashed, chosen, scores)
            return chosen, weights
        experts.route = watched_route
        undo.append(lambda experts=experts: delattr(experts, "route"))
        if layer.engram is not None:
            def added(module, inputs, output, number=number):
                hidden = inputs[0]
                ratio = (output.float().norm(dim=-1) / hidden.float().norm(dim=-1).clamp(min=1e-12))
                total = tally.engram.setdefault(number, [0.0, 0])
                total[0] += float(ratio.sum())
                total[1] += ratio.numel()
            undo.append(layer.engram.register_forward_hook(added).remove)
    try:
        yield
    finally:
        for one in reversed(undo):
            one()


@torch.no_grad()
def health(model, windows: list[list[int]]) -> dict:
    """The figures of the module's docstring over windows, each cut to its first READ tokens and read in one
    forward pass of its own."""
    tally = _Tally(model)
    device = next(model.parameters()).device
    with _watched(model, tally):
        for window in windows:
            ids = torch.tensor([window[:READ]], dtype=torch.long, device=device)
            tally.layer = None
            model(ids)
    return tally.result()
