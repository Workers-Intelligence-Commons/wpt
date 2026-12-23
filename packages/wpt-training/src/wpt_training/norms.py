"""Each part's gradient norm and update norm (wpt_model.PARTS), read around
the optimizer's step (Options.observe_every):

    PartNorms(model)   the parts with a parameter that trains, as the step froze them
    .before()          before the step: each part's gradient norm, and a copy of its weights
    .after()           after it: (2, parts), the gradient norms, then the norm of what the step
                       changed in each part, on the device, for the host to read once
    .values(found)     the record's values of what after() gave, read on the host

A part the update's passes did not reach has a gradient norm of 0. The
copy costs the memory of the trained weights for the time of the step, which
the rule that chooses a stage's pass (memory.py) does not count.
"""

import torch


class PartNorms:
    def __init__(self, model):
        trained = {part: [p for p in parameters if p.requires_grad] for part, parameters in model.parts().items()}
        self.parts = [part for part, parameters in trained.items() if parameters]
        self.groups = [trained[part] for part in self.parts]
        self.kept = None

    @staticmethod
    def _norm(tensors, like):
        return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(tensors))) if tensors else like.new_zeros(())

    @torch.no_grad()
    def before(self):
        gradients = [self._norm([p.grad for p in group if p.grad is not None], group[0]).float()
                     for group in self.groups]
        self.kept = (torch.stack(gradients), [[p.detach().clone() for p in group] for group in self.groups])

    @torch.no_grad()
    def after(self) -> torch.Tensor:
        gradients, copies = self.kept
        self.kept = None
        updates = [self._norm(torch._foreach_sub(copy, group), group[0]).float()
                   for copy, group in zip(copies, self.groups)]
        return torch.stack([gradients, torch.stack(updates)])

    def values(self, found) -> dict:
        gradients, updates = found.tolist()
        return {**{f"gradient_norm_{part}": value for part, value in zip(self.parts, gradients)},
                **{f"update_norm_{part}": value for part, value in zip(self.parts, updates)}}
