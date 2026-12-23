"""What a model's parts do while it reads text, for wpt eval's health test:
a diagnostic read off the
weights, never a measure of what the model predicts.

    health(model, windows)   for windows of token ids of one length, each cut to its first READ
                             tokens and all read in one pass: the routed experts' load and the
                             router's entropy of each layer, the attention's entropy of each head
                             of each layer, and the size of what each Engram adds beside the
                             hidden state it is added to

The figures are wpt_observe's attention, experts and engram sets, of the
model's layers (model.layers, numbered from 1), in the shape wpt eval
reads them.
"""

import math

from wpt_observe import observe

READ = 1024  # tokens of a window read at most


def health(model, windows: list[list[int]]) -> dict:
    """The figures of the module's docstring over windows."""
    found = observe(model, [window[:READ] for window in windows], ("attention", "experts", "engram"))
    numbers = {f"layers.{number - 1}": number for number in range(1, len(model.layers) + 1)}

    def layer(path):
        """(the layer's number, the layer) of a module's name in the model, or None outside model.layers."""
        number = numbers.get(path.rpartition(".")[0])
        return None if number is None else (number, model.layers[number - 1])

    attention_rows, experts_rows, engram_rows = [], [], []
    for path, one in found["attention"].items():
        if (place := layer(path)) is not None:
            heads = [{"entropy": entropy, "normalized": normalized, "sink": sink, "queries": one["queries"]}
                     for entropy, normalized, sink in zip(one["entropy"], one["normalized"], one["sink"])]
            attention_rows.append({"layer": place[0], "kind": place[1].kind, "heads": heads})
    for path, one in found["experts"].items():
        if (place := layer(path)) is not None:
            experts_rows.append({"layer": place[0], "hashed": place[1].experts.hashed, "experts": len(one["load"]),
                                 "tokens": one["tokens"], "load": one["load"],
                                 "router_entropy": one.get("router_entropy"),
                                 "router_entropy_max": one.get("router_entropy_max", math.log(len(one["load"])))})
    for path, ratio in found["engram"].items():
        if (place := layer(path)) is not None:
            engram_rows.append({"layer": place[0], "ratio": ratio})
    return {"attention": attention_rows, "experts": experts_rows, "engram": engram_rows}
