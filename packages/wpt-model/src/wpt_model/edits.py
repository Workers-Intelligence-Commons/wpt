"""One layer skipped or run twice in the passes run while an edit is
open, to measure what the layer does (wpt_observe's layer_effect):

    layer_names(model)               the names of model's layers in the model (layers.0, ...), in
                                     the order a pass runs them
    editing(model, name, how,        while open, the layer of model named name is skipped
            opening=1.0)             (SKIP) or run twice in a row (TWICE) in every pass that runs
                                     it, a loop's passes each, its second run taken at opening;
                                     gives the Edit that counts those runs
    edit_of(layer)                   the open Edit when it changes layer, None when it does not

What an edit does to a layer, in model.py's _pass, the same for a looping
model's prelude, loop and coda layers (a loop layer is edited in every
pass of the loop):

    SKIP    the layer's two sublayers run as usual, but their outputs join
            nothing. Attention Residuals (residuals.Sources.skip): no output
            joins a group's sum, and a group of the layer's sublayers alone
            becomes no source, so the sublayers after read one source fewer
            per such group. Multi-Gate Residuals (multigate.Streams.skip):
            a gated sublayer leaves the streams as they were; a sublayer
            that fills a stream fills it with its own input, so that the
            streams still reach n. The loop's block sums (loop_reads.Passes)
            take zero. What the layer hands on besides its output (an exact
            layer's keys and values and its choice of tokens, for its sparse
            layers) is still handed on.
    TWICE   after the layer's two sublayers ran and their outputs joined,
            both run again, each from its input read again from what
            follows, through the same query, pool and gate of that layer,
            and their new outputs join too, so that a layer whose outputs
            are zero changes nothing. Attention Residuals
            (residuals.Sources.again): each joins the group held open, else
            the last complete source, in place; no source is added. Loop
            block sums (loop_reads.Passes.again): the same. Multi-Gate
            Residuals (multigate.Streams.again): one more update through
            the same gate; a filling sublayer's second output is added to
            the stream it made. The features, the second half's bridge and
            the first layer's values (value_residual) are the first run's.
            At an opening g below 1, what the second run changes is taken
            g times, as a gate that learned g would take it: each output is
            scaled by g before it joins, and a Multi-Gate Residuals gate
            lerps toward it by g times its beta. g = 0 changes nothing, and
            the second run's handoff (an exact layer's keys and values, for
            its sparse layers) is taken at g = 1 alone, the first run's
            staying below it; g = 1 is the full second run.

An edit is for passes without gradients: a pass with gradients refuses it
(RuntimeError). Outside an edit, edit_of reads one module-level flag, None,
and a pass takes the code paths it takes without this module. One edit is
open at a time in a process.
"""

from contextlib import contextmanager
from dataclasses import dataclass

SKIP, TWICE = "skip", "twice"

_open = None  # the Edit open, or None


@dataclass
class Edit:
    """The open edit: layer, the module edited; how, SKIP or TWICE;
    opening, the share of TWICE's second run taken (1.0 for SKIP); runs,
    how many times a pass has run it edited so far."""
    layer: object
    how: str
    opening: float = 1.0
    runs: int = 0


def layer_names(model) -> list[str]:
    """The names in model (named_modules) of its layers, in the order a
    pass runs them: self.layers', then each branch's."""
    paths = {id(module): path for path, module in model.named_modules()}
    return [paths[id(layer)] for layer in model.every_layer()]


@contextmanager
def editing(model, name, how, opening=1.0):
    """Edits model's layer named name (layer_names) as how says, for the
    passes run inside, TWICE's second run taken at opening (0 to 1):
    yields the Edit, whose runs count the layer's edited runs. ValueError
    for a name that is not a layer's, a how that is not SKIP or TWICE, an
    opening outside 0 to 1 or one below 1 with SKIP; RuntimeError when an
    edit is open already."""
    global _open
    if how not in (SKIP, TWICE):
        raise ValueError(f"an edit skips ({SKIP}) or runs twice ({TWICE}), not {how!r}")
    if not 0.0 <= opening <= 1.0 or (how == SKIP and opening != 1.0):
        raise ValueError(f"an opening is from 0 to 1, and 1 for a skip: not {opening!r}")
    if name not in layer_names(model):
        raise ValueError(f"no layer {name!r}: one of {', '.join(layer_names(model))}")
    if _open is not None:
        raise RuntimeError("an edit is open already: one at a time")
    _open = Edit(model.get_submodule(name), how, float(opening))
    try:
        yield _open
    finally:
        _open = None


def edit_of(layer):
    """The open Edit when it changes layer, else None; counts the run."""
    if _open is None or _open.layer is not layer:
        return None
    _open.runs += 1
    return _open
