"""The loop, pass by pass (the model's taps pass_in and pass_out, once per
pass, and its loop gates' kept and taken, once per call):

    passes        per pass, in order: norm, the RMS of what it gives (a list, one per stream, when
                  it hands streams on); change, RMS(output - input) / RMS(input), what the pass
                  changes of what it starts from; step, from the second pass on, RMS(output -
                  the pass before's output) / RMS(the pass before's output), what it adds to
                  the pass before (None for the first). A model that does not loop has one pass.
    gates         per gate of the loop, its calls in pass order from the second pass, each the
                  mean over the tokens of kept and taken (each token's mean over its channels)
                  and their spread across the tokens. Gates that differ only by a trailing
                  number (one per pass) are one entry, their calls joined in that order.

The RMS are over everything of a stream: its tokens and channels. A
norm that grows pass after pass is FERN's clock, which tells a pass
which it is.
"""

import re

TAPS = ("pass_in", "pass_out", "*.kept", "*.taken")


def _rms(x, streamed):
    """The RMS of x over all but its streams' dimension when streamed."""
    x = x.float()
    return x.square().mean(dim=(1, 2, 3)).sqrt() if streamed else x.square().mean().sqrt()


def _one(value):
    return value.tolist() if value.dim() else value.item()


def summary(heard, reading) -> dict:
    ins, outs = heard.get("pass_in", []), heard.get("pass_out", [])
    passes = []
    for k, (start, out) in enumerate(zip(ins, outs)):
        streamed = out.dim() == 4
        step = None
        if k:
            before = outs[k - 1]
            step = _one(_rms(out - before, streamed) / _rms(before, streamed))
        passes.append({"norm": _one(_rms(out, streamed)),
                       "change": _one(_rms(out - start, streamed) / _rms(start, streamed)), "step": step})
    gates = {}
    for full, values in heard.items():
        path, _, name = full.rpartition(".")
        if name not in ("kept", "taken"):
            continue
        calls = gates.setdefault(re.sub(r"\.\d+$", "", path), {}).setdefault(name, [])
        for value in values:
            per_token = value.float().mean(-1).reshape(-1)
            calls.append({"mean": per_token.mean(), "spread": per_token.std(correction=0)})
    found = {"passes": passes}
    if gates:
        found["gates"] = {path: [{"kept": kept, "taken": taken}
                                 for kept, taken in zip(names["kept"], names["taken"])]
                          for path, names in gates.items()}
    return found
