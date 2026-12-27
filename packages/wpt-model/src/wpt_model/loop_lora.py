"""Loop Matrix LoRA (arXiv 2610.40325): pass-specific low-rank adapters for
looped linear projections,

    W^(l) = W + sum_{j=1}^L M_{l, j} B_j A_j

where L = most_passes, rank q = ModelConfig.loop_lora, M in R^{L x L} starts
at identity I_L, A_j in R^{q x in_features} starts at N(0, 1 / sqrt(in_features)),
and B_j in R^{out_features x q} starts at 0 so W^(l) == W at initialization.

Attached as an optional ModuleDict `loop_lora` on looped attention and shared
feed-forward modules; when loop_lora is 0, nothing is attached and existing
weight names and math are unchanged.
"""

import torch
import torch.nn as nn


class LoopLoRA(nn.Module):
    """One linear projection's Loop Matrix LoRA across `passes` passes."""

    def __init__(self, in_features: int, out_features: int, passes: int, rank: int):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.passes, self.rank = passes, rank
        self.A = nn.Parameter(torch.empty(passes, rank, in_features).normal_(0.0, in_features ** -0.5))
        self.B = nn.Parameter(torch.zeros(passes, out_features, rank))
        self.mix = nn.Parameter(torch.eye(passes))

    def delta(self, x: torch.Tensor, loop: int) -> torch.Tensor:
        """Low-rank delta output for pass `loop` (0-indexed)."""
        m = self.mix[loop].to(x.dtype)
        h = torch.einsum("...i,jqi->...jq", x, self.A.to(x.dtype))
        h = h * m.view(*((1,) * (h.ndim - 2)), self.passes, 1)
        return torch.einsum("...jq,joq->...o", h, self.B.to(x.dtype))


def make_adapters(shapes: dict[str, tuple[int, int]], passes: int, rank: int) -> nn.ModuleDict | None:
    """ModuleDict of LoopLoRA adapters for {name: (in_features, out_features)},
    or None when rank == 0."""
    if not rank:
        return None
    return nn.ModuleDict({name: LoopLoRA(in_f, out_f, passes, rank) for name, (in_f, out_f) in shapes.items()})


def lora_apply(module: nn.Module, name: str, x: torch.Tensor, loop: int) -> torch.Tensor:
    """Applies getattr(module, name)(x) plus its LoopLoRA delta if present."""
    y = getattr(module, name)(x)
    adapters = getattr(module, "loop_lora", None)
    if adapters is None or name not in adapters:
        return y
    return y + adapters[name].delta(x, loop)
