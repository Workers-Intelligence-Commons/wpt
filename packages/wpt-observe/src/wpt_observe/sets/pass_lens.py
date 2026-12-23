"""A logit lens of the loop's passes: per pass, in order, what the output
head would predict after it (the model's tap pass_read: the coda run on
the pass's output), as its mean cross-entropy (nats) against the next
tokens and its accuracy, the share of them it ranks first. The last
pass's is the model's own. A model that does not loop has one pass."""

import torch
import torch.nn.functional as F

TAPS = ("pass_read",)
CHUNK = 4096  # tokens whose scores are held at once


def summary(heard, reading) -> dict:
    passes = []
    for read in heard.get("pass_read", []):
        read = read.reshape(-1, read.shape[-1])
        targets = reading.targets.reshape(-1).to(read.device)
        total = torch.zeros((), dtype=torch.float64, device=read.device)
        right = torch.zeros((), dtype=torch.long, device=read.device)
        for start in range(0, len(targets), CHUNK):
            scores, aimed = reading.scores(read[start:start + CHUNK]).float(), targets[start:start + CHUNK]
            total += F.cross_entropy(scores, aimed, ignore_index=-100, reduction="sum")
            right += (scores.argmax(-1) == aimed).sum()
        counted = (targets != -100).sum()
        passes.append({"loss": total / counted, "accuracy": right / counted})
    return {"passes": passes}
