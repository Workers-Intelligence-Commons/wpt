"""What each Engram adds: the mean over the tokens of the norm of what it
adds over the norm of the hidden state it is added to."""

from ..reading import by_module

TAPS = ("*.ratio",)


def summary(heard, reading) -> dict:
    return {path: ratio.float().mean() for path, ratio in by_module(heard, "ratio").items()}
