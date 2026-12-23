"""A logit lens: what each layer's input would predict if the output head
read it, through the final norm and the head, as its mean cross-entropy
(nats) against the next tokens, layer by layer, and the same of what the
head does read (output). The loss falls from layer to layer where the
layers build the prediction step by step."""

import torch
import torch.nn.functional as F

from ..reading import by_module

TAPS = ("*hidden",)
CHUNK = 4096  # tokens whose scores are held at once


def summary(heard, reading) -> dict:
    found = {}
    for path, hidden in by_module(heard, "hidden").items():
        runs = hidden.shape[0] // reading.targets.shape[0]  # a layer run several times reads the windows each time
        hidden = hidden.reshape(-1, hidden.shape[-1])
        targets = reading.targets.repeat(runs, 1).reshape(-1).to(hidden.device)
        total = torch.zeros((), dtype=torch.float64, device=hidden.device)
        for start in range(0, len(targets), CHUNK):
            scores = reading.scores(hidden[start:start + CHUNK]).float()
            total += F.cross_entropy(scores, targets[start:start + CHUNK], ignore_index=-100, reduction="sum")
        found[path or "output"] = total / (targets != -100).sum()
    return found
