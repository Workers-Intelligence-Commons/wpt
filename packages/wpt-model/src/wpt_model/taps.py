"""Named values a layer offers while it computes, which a caller hears by
listening to the model during a pass:

    listening(model, *patterns)   while open, the taps of model's modules whose full name
                                  matches one of the patterns (fnmatch; none: every tap) keep
                                  their values, and it gives the Heard that holds them
    tap(module, name, value)      offers value under module's name in the model and name:
                                  layers.3.attention and entropy make layers.3.attention.entropy
    wanted(module, *names)        whether any of those taps would be kept: a layer computes a
                                  value only for its taps that are
    unheard()                     while open, no tap is kept: what a layer computes for a tap's
                                  sake alone offers no taps of its own

Each layer's contract names its taps and what each value holds. A tap
never changes what the layer computes, and a value computed only for a
tap is computed only when it is wanted.

Taps are declared in the layers rather than hooked from outside: values such
as attention weights and gates live inside kernels and compiled passes that a
hook cannot reach, and a recomputation from outside drifts from what the
layer does.

Outside listening, tap and wanted read one module-level flag, None for the
whole pass, and do nothing: torch.compile drops them from a compiled pass
with a guard on that flag, so a training pass pays nothing for them. One
listening is open at a time in a process. A pass that runs while it is
open takes the code paths it would take without it.
"""

from contextlib import contextmanager
from fnmatch import fnmatchcase

_open = None  # the Heard of the listening open, or None: the flag a compiled pass is guarded on


class Heard(dict):
    """{a tap's full name: each value it was offered, in order, detached}:
    a layer that runs several times in a pass (loops, latent steps) offers
    one value each time."""

    def __init__(self, model, patterns):
        super().__init__()
        self._paths = {}
        for path, module in model.named_modules():
            self._paths.setdefault(id(module), path)
        self._patterns, self._chosen = tuple(patterns), {}

    def _name(self, module, name):
        """The tap's full name when it is kept, else None."""
        key = (id(module), name)
        if key not in self._chosen:
            path = self._paths.get(id(module))
            full = None if path is None else f"{path}.{name}" if path else name
            kept = full is not None and (not self._patterns
                                         or any(fnmatchcase(full, pattern) for pattern in self._patterns))
            self._chosen[key] = full if kept else None
        return self._chosen[key]


def tap(module, name, value):
    """Keeps value (a tensor) under module's tap name when it is listened to."""
    if _open is not None:
        full = _open._name(module, name)
        if full is not None:
            _open.setdefault(full, []).append(value.detach())


def wanted(module, *names) -> bool:
    """Whether a listening open keeps any of module's taps names."""
    return _open is not None and any(_open._name(module, name) is not None for name in names)


@contextmanager
def listening(model, *patterns):
    """Opens the taps of model's modules that match patterns, for the
    passes run inside: yields the Heard that fills as they run. RuntimeError
    when a listening is open already."""
    global _open
    if _open is not None:
        raise RuntimeError("a listening is open already: one at a time")
    _open = Heard(model, patterns)
    try:
        yield _open
    finally:
        _open = None


@contextmanager
def unheard():
    """Keeps no tap while open; the listening open before, if any, hears
    again after."""
    global _open
    was, _open = _open, None
    try:
        yield
    finally:
        _open = was
