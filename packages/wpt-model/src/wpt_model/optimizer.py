"""The update rule of WPT's weights: NorMuon
for matrix weights, AdamW for the rest, Adam for Engram's tables, with
cautious weight decay. The model and its drafter each name their
parameters' roles (optimizer_roles, by the one rule of roles()); training
wraps NorMuonAdamW with a schedule, its stopping and the average of its
last states (wpt_training's `by-part` optimizer, wpt_inference.drafting).

NorMuon (arXiv 2510.05491, Algorithm 1) as IMU-1 (arXiv 2602.02522) uses
it: the Nesterov momentum of each matrix is orthogonalized by DeepSeek-V4's
hybrid Newton-Schulz steps (8 that bring the singular values near 1, then 2
that settle them at 1) into O; each row of O (an output neuron) is divided
by the root of a running mean of its squares, v = b v + (1 - b) mean(O^2)
over the row's columns, b = NEURON_BETA; the result is scaled to an RMS of
UPDATE_RMS, DeepSeek-V4's 0.18, so AdamW's learning rates carry over. Query
and gate projections are orthogonalized and normalized head by head and
routed experts one by one. No QK-Clip: every attention layer normalizes its
queries and keys, which keeps their scores bounded.

Weight decay is cautious (arXiv 2510.12402; IMU-1's Eq. 7): with the update
u (W -= lr u), an entry decays only where u and W have the same sign,
W -= lr (u + wd [u W > 0] W). It applies to every role with a weight decay:
the matrices' NorMuon updates and the vectors' AdamW updates.

MuonGS (arXiv 2610.37647, Eq. 12 and Algorithm 1), radial "remove": the
part of each matrix's update along the matrix, its radial part, is taken
out by one Gram-Schmidt step, U <- U - (<W, U>_F / |W|_F^2) W, so the
update is tangent to the sphere through W; it is not scaled back up, and
the matrices do not decay (radial_decay false, as the paper), so their norm
grows at most as the root of the updates while the rate they accumulate,
the sum of lr / |W|_F, grows as that root too and not as a logarithm, as
plain Muon's does. The paper writes it for one weight matrix after Muon's
orthogonalization; here a matrix is each one NorMuon orthogonalizes on its
own (a head of the query and gate projections, a routed expert), and the
step comes after the row normalization and the scaling to UPDATE_RMS, last
before the decay, so the update applied is the one tangent to W: done
before the row normalization, which scales each row on its own, it would
not stay tangent. These two placements are WPT's own; the paper has no row
normalization and no per-head matrices. A matrix at 0 is left as it is.
radial_decay true keeps the matrices' decay as well, after the step.

accumulate true keeps, for each such matrix, the rate it accumulated,
C = sum over the updates of |u|_F / |W|_F, with |u|_F = lr UPDATE_RMS
sqrt(rows columns) the norm of its update before the radial step and the
decay and W the matrix before the update (the paper's Eq. 6, with the
shape's constant its footnote 1 names inside the step's size, so that C
reads alike for every shape: the sum of lr UPDATE_RMS / RMS(W)); a matrix at
0 adds nothing. It changes no weight; accumulated() reads it.

Open to review: NorMuon's paper gives no Nesterov momentum, no epsilon and an
RMS of 0.2; this keeps the momentum and the RMS of DeepSeek-V4's Muon, which
the learning rates were fitted with, and NEURON_EPS is WPT's own. IMU-1
orthogonalizes with 7 Polar Express steps; this keeps DeepSeek-V4's 10.

The whole update runs as PyTorch's foreach operations (one call over every
tensor of a group) and one batch per shape of matrix (the same rows and
columns) for the orthogonalization, on every device: no value comes back
to the host. A batch is a temporary FP32 copy of its matrices' updates and
weights. The state is the same on every device, so a run resumes on another.
"""

import math

import torch
import torch.nn as nn

from .attention import ExactAttention, SparseAttention, WindowAttention
from .delta_loop import DeltaLoop
from .depth_memory import DepthMemory
from .engram import Engram
from .helix_loop import HelixLocal
from .key_memory import KeyMemory
from .layers import Multipliers
from .loop_lora import LoopLoRA
from .loop_ops import FernAnchor
from .spelling import Spelling
from .window_memory import Scorer

NEWTON_SCHULZ = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2  # DeepSeek-V4's hybrid steps
UPDATE_RMS = 0.18  # DeepSeek-V4's gamma: the RMS of a matrix's update
NEURON_BETA = 0.95  # NorMuon's beta2: the running mean of each row's squares
NEURON_EPS = 1e-8  # added to that mean's root; open to review (NorMuon gives none)
RADIAL = ("keep", "remove", "sphere")  # a matrix update's part along its matrix: kept (Muon), removed (MuonGS), or projected onto the initial Frobenius sphere (MuonH)


def orthogonalize(G):
    """(matrices, A, B) -> each matrix's nearest semi-orthogonal matrix, approximately."""
    X = G.float()
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = X.transpose(-1, -2)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in NEWTON_SCHULZ:
        A = X @ X.transpose(-1, -2)
        # X = a X + (b A + c A A) X, each sum taken by the matrix product that makes it
        X = torch.baddbmm(X, torch.baddbmm(A, A, A, beta=b, alpha=c), X, beta=a)
    return X.transpose(-1, -2).contiguous() if tall else X  # laid out as G, so each matrix's rows view as its own


def roles(module: nn.Module, vectors=()):
    """(name, parameter, role, view) for every parameter of module. Role
    "matrix" (NorMuon): view is the (matrices, rows, columns) shape it is
    orthogonalized as, one matrix per head for the attention's query, gate
    and Parallax probe projections, one per routed expert, one elsewhere (the one
    key-value head's projections among them). Role "vector" (AdamW): the
    parameters given in vectors, those of fewer than 2 dimensions (norms,
    biases, sinks, gating factors, the queries of Attention Residuals), the
    convolutions, the multipliers of matrices (layers.Multipliers, one
    per routed expert in a stack), and the window memory's keys per slot
    and its scorer's embeddings of places and roles. Role "table": Engram's tables. view is None for the
    last two."""
    heads, chosen, tables = {}, {id(p) for p in vectors}, set()
    for part in module.modules():
        if isinstance(part, (WindowAttention, ExactAttention, SparseAttention)):
            heads[id(part.q.weight)] = part.heads
            if getattr(part, "probe", None) is not None:  # Parallax's W_R, grouped by heads as the queries are
                heads[id(part.probe.weight_r.weight)] = part.heads
            if hasattr(part, "gate"):  # the heads its output reads: pairs of them in differential attention
                heads[id(part.gate.weight)] = part.gate.weight.shape[0] // part.head_dim
            if getattr(part, "slot_keys", None) is not None:  # a window memory's key per slot: a few rows read each
                chosen.add(id(part.slot_keys))
        elif isinstance(part, Scorer):  # its embeddings of places and roles: rows added, as a table's
            chosen.update((id(part.places), id(part.roles)))
        elif isinstance(part, nn.Conv1d):
            chosen.add(id(part.weight))
        elif isinstance(part, Multipliers):
            chosen.update(id(p) for p in part.parameters())
        elif isinstance(part, DepthMemory):  # skinny addressing projections and per-group gains/logits: AdamW
            chosen.update(id(p) for p in part.parameters())
        elif isinstance(part, (DeltaLoop, LoopLoRA, FernAnchor)):  # low-rank write controllers, loop LoRA and FERN anchor: AdamW
            chosen.update(id(p) for p in part.parameters())
        elif isinstance(part, HelixLocal):  # skinny 64-dim / rank-68 transition projections: AdamW; full-width: NorMuon
            chosen.update(id(p) for p in part.skinny_parameters())
        elif isinstance(part, Engram):
            tables.update(id(table.weight) for table in part.tables)
        elif isinstance(part, Spelling):  # its table, read a few rows per token as Engram's are
            tables.add(id(part.table.weight))
        elif isinstance(part, KeyMemory):  # its values, and its half-keys, which each token reads only in part
            tables.update((id(part.values), id(part.keys)))
    for name, p in module.named_parameters():
        if id(p) in tables:
            yield name, p, "table", None
        elif id(p) in chosen or p.ndim < 2:
            yield name, p, "vector", None
        elif p.ndim == 3:
            yield name, p, "matrix", tuple(p.shape)
        else:
            n = heads.get(id(p), 1)
            yield name, p, "matrix", (n, p.shape[0] // n, p.shape[1])


class NorMuonAdamW(torch.optim.Optimizer):
    """NorMuon over the "matrix" parameters of roles, each in its view,
    AdamW at vector_lr_factor times lr over the "vector" ones, both with cautious weight decay, and Adam
    at table_lr_factor times lr, with no weight decay, over the "table"
    ones; a parameter that does not require a gradient (a locked part, one
    the loss never reaches) is left out, and so is a role with no
    parameter. Each group's "lr" is lr times its "lr_factor": a schedule
    sets it before each step. scales, {id(parameter): (rate, weight decay,
    epsilon)}, multiplies those three settings parameter by parameter (a
    parametrization's, transfer.scales): the parameters of one role that
    share them form a group, in the order the roles first give them.
    radial "remove": MuonGS's step on every matrix update, the matrices
    without decay unless radial_decay; accumulate: each matrix keeps the
    rate it accumulated (the module's docstring)."""

    def __init__(self, roles, lr, weight_decay, momentum=0.95, betas=(0.9, 0.95), eps=1e-8, table_lr_factor=1.0,
                 vector_lr_factor=1.0, neurons=True, cautious=True, scales=None, radial="keep",
                 radial_decay=False, accumulate=False):
        if radial not in RADIAL:
            raise ValueError(f"radial {radial!r}: one of {', '.join(RADIAL)}")
        if radial_decay and radial == "keep":
            raise ValueError("radial_decay: only with radial \"remove\" or \"sphere\", whose matrices otherwise do not decay")
        found = {"matrix": {}, "vector": {}, "table": {}}  # each role's parameters and views, by their scales
        for _, parameter, role, view in roles:
            if parameter.requires_grad:
                scale = (1.0, 1.0, 1.0) if scales is None else scales[id(parameter)]
                params, views = found[role].setdefault(scale, ([], []))
                params.append(parameter)
                views.append(view)
        # MuonGS's matrices hold their norm by the radial step alone, without decay (Algorithm 1)
        matrix_decay = weight_decay if radial == "keep" or radial_decay else 0.0
        settings = {"matrix": (1.0, matrix_decay), "vector": (vector_lr_factor, weight_decay),
                    "table": (table_lr_factor, 0.0)}
        groups = []
        for role, by_scale in found.items():
            factor, decay = settings[role]
            for (rate, decay_scale, eps_scale), (params, views) in by_scale.items():
                group = {"params": params, "muon": role == "matrix", "lr_factor": factor * rate,
                         "weight_decay": decay * decay_scale}
                if role == "matrix":
                    group["views"] = views
                else:
                    group["eps"] = eps * eps_scale
                groups.append(group)
        self.counts = {role: sum(len(params) for params, _ in by_scale.values()) for role, by_scale in found.items()}
        # neurons=False: Muon's update, each matrix to UPDATE_RMS without its rows normalized one by one;
        # cautious=False: the weight decay everywhere, as AdamW's and Muon's
        self.neurons, self.cautious = neurons, cautious
        self.radial, self.accumulate = radial, accumulate
        super().__init__([{**g, "lr": lr * g["lr_factor"]} for g in groups],
                         {"lr": lr, "momentum": momentum, "betas": betas, "eps": eps})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group["muon"]:
                self._normuon(group)
            else:
                self._adamw(group)

    def _normuon(self, group):
        lr, wd, mu = group["lr"], group["weight_decay"], group["momentum"]
        trained = [(p, view) for p, view in zip(group["params"], group["views"]) if p.grad is not None]
        if not trained:
            return
        for p, view in trained:
            state = self.state[p]
            if "momentum" not in state:
                state["momentum"] = torch.zeros_like(p, dtype=torch.float32)
                state["neurons"] = torch.zeros(view[:-1], dtype=torch.float32, device=p.device)  # one per row
                if self.radial == "sphere":
                    state["radius"] = p.detach().float().view(view).norm(dim=(-2, -1), keepdim=True).clone()
                if self.accumulate:
                    state["accumulated"] = torch.zeros(view[0], dtype=torch.float32, device=p.device)
        params = [p for p, _ in trained]
        momenta = [self.state[p]["momentum"] for p in params]
        grads = [p.grad.float() for p in params]
        torch._foreach_mul_(momenta, mu)
        torch._foreach_add_(momenta, grads)
        shapes = {}  # matrices of the same rows and columns go through in one batch, one shape at a time
        for number, (_, view) in enumerate(trained):
            shapes.setdefault(view[-2:], []).append(number)
        changes = [None] * len(params)
        projected = [None] * len(params) if self.radial == "sphere" else None
        for (rows, columns), numbers in shapes.items():
            views = [trained[i][1] for i in numbers]
            counts = [view[0] for view in views]
            nesterov = torch._foreach_add([grads[i] for i in numbers], [momenta[i] for i in numbers], alpha=mu)
            O = orthogonalize(torch.cat([m.view(view) for m, view in zip(nesterov, views)]))
            del nesterov
            states = [self.state[params[i]]["neurons"] for i in numbers]
            neurons = torch.cat(states).lerp_(O.square().mean(-1), 1 - NEURON_BETA)
            torch._foreach_copy_(states, list(neurons.split(counts)))
            if self.neurons:
                O.div_(neurons.sqrt_().add_(NEURON_EPS)[..., None])
            # each matrix's RMS to UPDATE_RMS; a matrix whose gradient is 0 stays 0
            O_norm = O.norm(dim=(-2, -1), keepdim=True)
            O_std = O * (UPDATE_RMS * math.sqrt(rows * columns) / O_norm.clamp_min(1e-30))
            W = None
            if wd or self.radial != "keep" or self.accumulate:
                W = torch.cat([params[i].detach().float().view(view) for i, view in zip(numbers, views)])
            if self.radial == "sphere":  # MuonH (arXiv 2603.28743, Eq. 2): W+ = c_W (W - lr G_hat) / ||W - lr G_hat||_F
                radii = torch.cat([self.state[params[i]]["radius"] for i in numbers])
                nonzero = radii > 0
                G_hat = torch.where(nonzero, radii * O / O_norm.clamp_min(1e-30), O_std)
                if self.accumulate:
                    norms = W.norm(dim=(-2, -1))
                    step_norms = torch.where(nonzero.squeeze(-1).squeeze(-1),
                                             torch.where(O_norm.squeeze(-1).squeeze(-1) > 0, lr * radii.squeeze(-1).squeeze(-1), 0.0),
                                             lr * UPDATE_RMS * math.sqrt(rows * columns))
                    added = torch.where(norms > 0, step_norms / norms.clamp_min(1e-30), 0.0)
                    states = [self.state[params[i]]["accumulated"] for i in numbers]
                    torch._foreach_add_(states, list(added.split(counts)))
                if wd:
                    decay([G_hat], [W], wd, self.cautious)
                W_tilde = W - lr * G_hat
                W_next = torch.where(nonzero, radii * W_tilde / W_tilde.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30),
                                     W_tilde)
                for i, value in zip(numbers, W_next.split(counts)):
                    projected[i] = value.view(params[i].shape)
                continue
            O = O_std
            if self.accumulate:  # C += |u|_F / |W|_F, before the update; a matrix at 0 adds nothing
                norms = W.norm(dim=(-2, -1))
                added = torch.where(norms > 0, lr * UPDATE_RMS * math.sqrt(rows * columns) / norms.clamp_min(1e-30),
                                    0.0)
                states = [self.state[params[i]]["accumulated"] for i in numbers]
                torch._foreach_add_(states, list(added.split(counts)))
            if self.radial == "remove":  # MuonGS: U - (<W, U> / |W|^2) W, each matrix on its own; W = 0 stays
                square = W.square().sum(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
                O.sub_((W * O).sum(dim=(-2, -1), keepdim=True) / square * W)
            if wd:
                decay([O], [W], wd, self.cautious)
            for i, change in zip(numbers, O.split(counts)):
                changes[i] = change.view(params[i].shape)
        if projected is not None:
            if any(p.dtype != torch.float32 for p in params):
                projected = [v.to(p.dtype) for p, v in zip(params, projected)]
            torch._foreach_copy_(params, projected)
        else:
            _add(params, changes, -lr)

    @torch.no_grad()
    def accumulated(self):
        """What the matrices accumulated, read on the host (accumulate true, else None): the mean, the least and
        the most of each matrix's accumulated rate C, and the RMS of every matrix weight together (the norm
        MuonGS lets grow), or None before the first update."""
        if not self.accumulate:
            return None
        rates = [self.state[p]["accumulated"] for g in self.param_groups if g["muon"] for p in g["params"]
                 if "accumulated" in self.state[p]]
        if not rates:
            return None
        weights = [p for g in self.param_groups if g["muon"] for p in g["params"]]
        found = torch.cat(rates)
        square = sum(p.detach().float().square().sum() for p in weights)
        size = sum(p.numel() for p in weights)
        mean, least, most, rms = torch.stack([found.mean(), found.min(), found.max(),
                                              (square / size).sqrt().to(found.device)]).tolist()
        return {"mean": mean, "min": least, "max": most, "weight_rms": rms}

    def _adamw(self, group):
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        beta1, beta2 = group["betas"]
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        for p in params:
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0  # a number, never a tensor: no value comes back from the device
                state["mean"] = torch.zeros_like(p, dtype=torch.float32)
                state["square"] = torch.zeros_like(p, dtype=torch.float32)
            state["step"] += 1
        steps = [self.state[p]["step"] for p in params]
        grads = [p.grad.float() for p in params]
        means, squares = [self.state[p]["mean"] for p in params], [self.state[p]["square"] for p in params]
        torch._foreach_lerp_(means, grads, 1 - beta1)
        torch._foreach_mul_(squares, beta2)
        torch._foreach_addcmul_(squares, grads, grads, value=1 - beta2)
        roots = torch._foreach_div(squares, [1 - beta2 ** s for s in steps])
        torch._foreach_sqrt_(roots)
        torch._foreach_add_(roots, eps)
        changes = torch._foreach_div(means, roots)
        torch._foreach_div_(changes, [1 - beta1 ** s for s in steps])
        if wd:
            decay(changes, [p.detach().float() for p in params], wd, self.cautious)
        _add(params, changes, -lr)


def decay(updates, weights, wd, only_agreeing=True):
    """The weight decay of updates subtracted from the weights, in place: cautious (only where an update and its
    weight agree in sign) or, only_agreeing=False, everywhere (updates += wd * weights)."""
    if only_agreeing:
        cautious(updates, weights, wd)
    else:
        torch._foreach_add_(updates, weights, alpha=wd)


def cautious(updates, weights, wd):
    """updates += wd * weights where an update and its weight have the same
    sign (u W > 0), in place: the cautious weight decay of an update that
    is subtracted from the weights."""
    signs = torch._foreach_sign(updates)
    decay = torch._foreach_mul(signs, weights)
    torch._foreach_clamp_min_(decay, 0.0)  # |W| where the signs agree, else 0
    torch._foreach_mul_(decay, signs)
    torch._foreach_add_(updates, decay, alpha=wd)


def _add(params, changes, alpha):
    """params += alpha * changes (FP32), each in its parameter's dtype."""
    if any(p.dtype != torch.float32 for p in params):
        changes = [c.to(p.dtype) for p, c in zip(params, changes)]
    torch._foreach_add_(params, changes, alpha=alpha)
