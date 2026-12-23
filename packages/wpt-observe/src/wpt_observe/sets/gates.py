"""Whether gates computed from the input vary with it: per gate tap (a
multi-gate residual's gate, its beta per stream; a forget gate, its f per
head), for each channel, the mean over the tokens, the standard deviation
across them, and their ratio (variation). A variation near 0 says the
gate is a constant in practice, whatever its input."""

from ..reading import by_module

TAPS = ("*.gate",)


def summary(heard, reading) -> dict:
    found = {}
    for path, values in by_module(heard, "gate").items():
        values = values.reshape(-1, values.shape[-1]).float()
        mean, spread = values.mean(0), values.std(0, correction=0)
        found[path] = {"tokens": values.shape[0], "mean": mean, "spread": spread, "variation": spread / mean}
    return found
