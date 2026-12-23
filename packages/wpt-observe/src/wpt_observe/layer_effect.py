"""What each layer is worth to the prediction, as Transformer Layers as
Painters (Sun et al., 2024, https://arxiv.org/abs/2407.09298) measures it:
the loss and the accuracy of the model with one layer skipped, and with it
run twice in a row (wpt_model.edits says exactly what each does), beside
those of the model unchanged. A layer whose skip costs little adds little;
one whose doubling costs little works on a representation it shares with
its neighbours, where a loop or shared weights could go.

Beside the full second run, the second run taken at partial openings g
(edits.editing's opening): what a loop's gate, which learns how much of a
second run to take, could do at least at that place, with one g for every
token where a learned gate can choose one per token. The best g, 0 (the
model unchanged) included, says whether repeating the layer, partly,
moves the predictions closer.

The second runs can rule a place out, not rule it in or keep it out for good:
a model never trained to repeat is read, and a learned gate takes a share per
token. A layer no opening helps is still untested for a trained gate, and the
test of a place is to train a gated loop there.

It runs 1 + (1 + openings) x layers passes, one per opening below 1 (g =
1 is the full second run's pass), where a set (sets/) reduces one: it is
no set, and runs only when a caller asks for it.
"""

import torch
import torch.nn.functional as F

from wpt_model.edits import SKIP, TWICE, editing, layer_names
from wpt_model.taps import listening

IGNORED = -100  # a place with no target
CHUNK = 4096  # targets whose scores are held at once
OPENINGS = (0.25, 0.5, 1.0)  # the shares of a second run read by default


def layer_effect(model, windows, targets=None, groups=None, openings=OPENINGS) -> dict:
    """model reading windows ((B, T) token ids, a tensor or lists of one
    length) in eval mode without gradients, then back in the mode it was
    in: {"unchanged": its result, "layers": {layer name: {"runs": the
    layer's edited runs in one pass (a loop layer's are its passes),
    "skipped": the result with it skipped, "twice": with it run twice,
    "opened": {str(g): the result with its second run taken at g, for g
    in openings (from 0 to 1; g = 1 is "twice")}, "best": {"opening": the
    g of the lowest loss among 0 (unchanged) and openings, "loss": that
    loss}}}},
    the layers in the order a pass runs them (edits.layer_names). A result
    is {"loss": the mean cross-entropy (nats) of the targets, "accuracy":
    the share of them the model ranks first}, and with groups "by_group":
    {group: the same over its targets}. targets: (B, T) the token each
    place is read against, -100 for none; the next tokens by default.
    groups: (B, T) integers, each counted place's group, such as how many
    hops its question asks."""
    device = next(model.parameters()).device
    ids = torch.as_tensor(windows, dtype=torch.long).to(device)
    if targets is None:
        targets = torch.cat([ids[:, 1:], torch.full_like(ids[:, :1], IGNORED)], 1)
    targets = torch.as_tensor(targets, dtype=torch.long).to(device)
    counted = targets != IGNORED
    aimed = targets[counted]
    group = None if groups is None else torch.as_tensor(groups).to(device)[counted]

    def result():
        with listening(model, "hidden") as heard:
            model(ids)
        hidden = heard["hidden"][-1][counted]
        losses, hits = [], []
        for start in range(0, len(aimed), CHUNK):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
                scores = model.scores(model.final_norm(hidden[start:start + CHUNK])).float()
            losses.append(F.cross_entropy(scores, aimed[start:start + CHUNK], reduction="none").double())
            hits.append((scores.argmax(-1) == aimed[start:start + CHUNK]).double())
        return _means(torch.cat(losses), torch.cat(hits), group)

    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            found = {"unchanged": result(), "layers": {}}
            for name in layer_names(model):
                with editing(model, name, SKIP) as edit:
                    skipped = result()
                with editing(model, name, TWICE):
                    twice = result()
                opened = {}
                for g in openings:
                    if g == 1.0:
                        opened[str(float(g))] = twice
                        continue
                    with editing(model, name, TWICE, g):
                        opened[str(float(g))] = result()
                best = min([(0.0, found["unchanged"]["loss"])]
                           + [(float(g), opened[str(float(g))]["loss"]) for g in openings], key=lambda one: one[1])
                found["layers"][name] = {"runs": edit.runs, "skipped": skipped, "twice": twice, "opened": opened,
                                         "best": {"opening": best[0], "loss": best[1]}}
            return found
    finally:
        model.train(was)


def _means(losses, hits, group):
    """{"loss", "accuracy"} of each target's loss and hit, and by group when
    there are groups."""
    found = {"loss": losses.mean().item(), "accuracy": hits.mean().item()}
    if group is not None:
        found["by_group"] = {str(one): {"loss": losses[group == one].mean().item(),
                                        "accuracy": hits[group == one].mean().item()}
                             for one in group.unique().tolist()}
    return found
