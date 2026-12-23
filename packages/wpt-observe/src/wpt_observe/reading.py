"""What every observation set reads: the taps heard in one pass, grouped
by module (by_module), and the rest of the pass (Reading)."""

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class Reading:
    """What a set may read besides the taps: targets (B, T), the token each
    place predicts, -100 for none; scores(hidden), the next-token scores
    the output head gives hidden states (..., D) through the final norm."""
    targets: torch.Tensor
    scores: Callable


def by_module(heard, name) -> dict:
    """{module name: its tap name's values joined along their first
    dimension} for every module that offered that tap, in the order they
    first did; a module run several times in the pass adds each run's."""
    found = {}
    for full, values in heard.items():
        path, _, tap = full.rpartition(".")
        if tap == name:
            found[path] = torch.cat(values, 0)
    return found
