"""Observation of the model's inside, the same in training, evaluation and
inference:

    observe(model, windows, sets)   runs one pass without gradients over windows of token ids,
                                    with the taps the sets read open (wpt_model.taps), and gives
                                    each set's summary, small and ready for JSON
    SETS                            the sets by name (sets/): attention, gates, residual, experts,
                                    engram, lens, loops,
                                    pass_lens
    layer_effect(model, windows)    the loss with each layer skipped, run twice and its second run
                                    taken at partial openings (layer_effect.py), beside the model's
                                    own: 1 + 4 x layers passes by default, so no set

It reaches the model through its taps, its edits (wpt_model.edits), its
forward pass and what reads its output head (final_norm, scores) alone:
it never knows a layer's kind.
The caller decides where a summary goes.
"""

import math

import torch

from wpt_model.taps import listening

from .layer_effect import layer_effect
from .reading import Reading
from .sets import SETS

IGNORED = -100  # the target of a window's last token, which has none


def observe(model, windows, sets=tuple(SETS)) -> dict:
    """{set name: its summary} of model reading windows ((B, T) token ids,
    a tensor or lists of one length) in one pass in eval mode without
    gradients, then back in the mode it was in. ValueError for a set not
    in SETS."""
    unknown = [name for name in sets if name not in SETS]
    if unknown:
        raise ValueError(f"no observation set {', '.join(unknown)}: one of {', '.join(SETS)}")
    chosen = {name: SETS[name] for name in sets}
    device = next(model.parameters()).device
    ids = torch.as_tensor(windows, dtype=torch.long).to(device)
    targets = torch.cat([ids[:, 1:], torch.full_like(ids[:, :1], IGNORED)], 1)

    def scores(hidden):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
            return model.scores(model.final_norm(hidden))

    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            with listening(model, *(pattern for one in chosen.values() for pattern in one.TAPS)) as heard:
                model(ids)
            reading = Reading(targets, scores)
            return {name: _plain(one.summary(heard, reading)) for name, one in chosen.items()}
    finally:
        model.train(was)


def _plain(value):
    """value with every tensor turned into numbers and lists, and every
    number that is not finite into None: what JSON holds."""
    if isinstance(value, dict):
        return {key: _plain(one) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(one) for one in value]
    if isinstance(value, torch.Tensor):
        return _plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
