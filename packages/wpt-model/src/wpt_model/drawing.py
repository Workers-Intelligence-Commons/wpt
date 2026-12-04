"""Starting weights drawn by name: drawn_as(*name) makes the random draws
inside it come from the seed in force and that name alone. The model
builds each of its parts under its own name, nested (a layer, then its
attention or its experts, then their pieces), so a part keeps the same
start whatever other part is added, removed or reshaped: two models of
one seed differ at the start only in the parts that differ, which is what
lets a trial be compared with its reference from the same start.
"""

import hashlib
from contextlib import contextmanager

import torch


@contextmanager
def drawn_as(*name):
    """Inside, the random draws come from the seed in force and name alone, and after it the process's draws go on
    as if none had been made. Each part of the model draws its starting weights under its own name, so a part keeps
    the same start whatever other part is added, removed or reshaped: two models of one seed then differ at the
    start only in the parts that differ."""
    seed = int.from_bytes(hashlib.sha256(repr((torch.initial_seed(), name)).encode()).digest()[:8], "little")
    # a model built on a GPU draws there: its generator is put back too
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_initialized() else []):
        torch.manual_seed(seed & (2**63 - 1))
        yield
