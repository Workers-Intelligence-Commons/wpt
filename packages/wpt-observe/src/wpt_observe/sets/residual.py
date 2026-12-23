"""The size of the residual stream: per layer, its input's L2 norm per
token, the mean and the largest, and the same of what the output head
reads (output)."""

from ..reading import by_module

TAPS = ("*hidden",)


def summary(heard, reading) -> dict:
    found = {}
    for path, hidden in by_module(heard, "hidden").items():
        norms = hidden.float().norm(dim=-1)
        found[path or "output"] = {"mean": norms.mean(), "max": norms.max()}
    return found
