"""How a model's starting weights, multipliers and update rates scale with
its width and depth (ModelConfig.parametrization), so that the training
settings found on a base model carry to wider and deeper ones.

"standard" changes nothing: every weight starts as its module draws it,
every rate is the order's. "complete" follows CompleteP (arXiv 2505.01618,
alpha = 1) for depth, as Attention Residuals change it, and the spectral
rule of Muon-type optimizers for width, with m_N = d_model / base_width and
m_L = n_layer / base_depth:

- a hidden matrix (NorMuon's "matrix" role) starts at a standard deviation
  of (1/sqrt(3 fan_in)) min(1, sqrt(fan_out / fan_in)), its spectral norm
  then about sqrt(fan_out / fan_in) (arXiv 2310.17813); its rate is the
  order's times m_N^-1/2, since NorMuon sets each update's RMS whatever the
  width, and its weight decay times m_N;
- Parallax's W_R (attention.Probe) is such a matrix, read head by head as
  the queries' projection is; its norm's gain is a vector, as every
  norm's;
- no factor of depth on the sublayers' outputs (depth_scale "none"):
  Attention Residuals give each sublayer a softmax-weighted average of
  its sources, near 1/L each at the start, which is CompleteP's 1/L built
  in; a second 1/L (depth_scale "branch", CompleteP's branch multiplier)
  lets the embedding dominate the stream. A coordinate check across 5, 9
  and 17 layers found "none" the nearer to flat (scripts/coordinate_check.py,
  width 256, 3 seeds);
- the output head reads its input times 1/m_N (muP's output multiplier);
- the vocabulary's tables (the embedding and the output head, one table
  when tied, the rows of its bands among it (bands.py), whose
  projections are hidden matrices; the sentinels' rows of the embedding, ModelConfig.sentinels,
  as an untied embedding's, tied or not) and the tables Engram, spelling and key memory read a few
  rows of take m_N^table_rate_exponent times the order's rate: 0, a
  constant rate, as muP and CompleteP with the output multiplier below;
  -0.5 as Muon's spectral rule and u-muP. A tied table's rows start at
  1 / sqrt(3 base_width) and become the embedding times sqrt(3 base_width),
  so the input side's multiplier does not depend on the width and the
  width lives in the output multiplier alone (Cerebras' muP guide; Tensor
  Programs V with tied tables);
- the queries of Attention Residuals, the routers (the experts' and the
  latent steps' halting router, latent.Router) and the window memory
  scorer's head read a sum over the width, as a readout does: rate times
  1/m_N, and a router or that head starts at 1/sqrt(m_N) times its usual
  draw, so its scores keep their size (the scorer is half the model's
  width, so it scales with m_N too: its matrices are hidden matrices, its
  embeddings of places and roles and the window layers' keys per slot
  vectors); a log-linear layer's projections to its few numbers per head
  (each level's weight, the origin branch's write and the branches' mix,
  loglinear.py) are routers of that kind, starting at zero; so is a
  forget gate's projection to its one number per head (attention.Forget),
  drawn as nn.Linear's, its bias a vector;
- the queries and gate vectors of Multi-Gate Residuals (multigate.py),
  and the queries of the loop's readers (loop_reads.Reader)
  read a sum over the width too, but divided by sqrt(d_model) already
  (the paper's 1/sqrt(d)): rate times m_N^-1/2, so that an update moves
  their scores as much at any width; their biases are vectors as any;
- AdamW's epsilon times 1/m_N, so it stays below the gradients' size;
- with branches (ModelConfig.branches), m_L counts the layers a token
  goes through, a branch's once, and the fusion's parts take the rules
  above as any other's: its projection W_F (K d_model -> d_model) the
  hidden matrix's, so it starts at 1/sqrt(K) of its draw, and its norms a
  vector's;
- latent feedback's W^U and W^G (feedback.py) are hidden matrices, d_model
  to d_model, under the hidden matrix's rule above: each reads a state of
  RMS near 1 at every width (the top state before the output multiplier,
  the embedding through a norm), and the fused input goes through a norm
  before the layers read it, so its size does not follow the width
  either; its two norms' weights are vectors, as every norm's;
- the rotary query-key biases of attention_start "poisson"
  (attention.poisson_start) take no weight decay under either
  parametrization, as the paper trains them, and keep their start, whose
  size follows the head's width alone;
- the multipliers of matrices (ModelConfig.multipliers, layers.Multipliers)
  start at 1 and keep their rate whatever the width, as the norms' weights
  do: each entry is a gain, AdamW moves it by about the rate per update
  whatever its count, and the matrix it scales carries the width's rule
  itself. Their rate is multiplier_rate times the vectors' and their
  weight decay multiplier_decay times the order's, under either
  parametrization, the one rule "standard" gives a parameter.

The training heads (the multi-token prediction block, Future Summary
Prediction's head) take the same rules as the rest: their matrices are
hidden matrices, their norms and the summary's bias per token vectors,
and their scores read the output head's table through a norm with its
multiplier.

The rules for width 256 and the depth of the reference are hypotheses of
this work until a coordinate check and a sweep of rates at two widths
confirm them (docs/knowledge/settings-that-transfer.md). All of them live
in rule(), which both the starting weights (start) and the optimizer
(scales) read.
"""

import math
from dataclasses import dataclass

import torch

from .attention import Forget, WindowAttention
from .delta_loop import DeltaLoop
from .depth_memory import ReadCell, WriteCell
from .experts import Experts
from .layers import Multipliers
from .loop_lora import LoopLoRA
from .loop_reads import Reader
from .multigate import Gate, Pool
from .latent import Router
from .loglinear import LogLinearDeltaNet
from .residuals import Mix
from .window_memory import Scorer

STANDARD, COMPLETE = "standard", "complete"
PARAMETRIZATIONS = (STANDARD, COMPLETE)


@dataclass(frozen=True)
class Rule:
    """What a parametrization does to one parameter: its start multiplied
    by start, its rate by rate, its weight decay by decay, AdamW's epsilon
    by eps."""
    start: float = 1.0
    rate: float = 1.0
    decay: float = 1.0
    eps: float = 1.0


def width_ratio(config):
    """m_N: the width over the base width (1 under "standard")."""
    return config.d_model / config.base_width if config.parametrization == COMPLETE else 1.0


def depth_ratio(config):
    """m_L: the depth over the base depth (1 under "standard")."""
    return config.n_layer / config.base_depth if config.parametrization == COMPLETE else 1.0


def branch(config):
    """The multiplier of each sublayer's output: 1 with depth_scale "none", 1/m_L with "branch"."""
    return 1.0 / depth_ratio(config) if config.depth_scale == "branch" else 1.0


def embedding_width(config):
    """The width whose sqrt(3 width) multiplies a tied table's rows into the
    embedding (model.TiedEmbedding): the base width under "complete", so
    that the input side's multiplier does not depend on the width; None,
    the model's own width, under "standard"."""
    return config.base_width if config.parametrization == COMPLETE else None


def output(config):
    """The multiplier of the output head's input: 1/m_N."""
    return 1.0 / width_ratio(config)


def rule(config, role, kind, shape):
    """The Rule of one parameter: role as optimizer.roles names it
    ("matrix", "vector", "table"), kind "router", "mix" (a query of
    Attention Residuals), "gate" (a query or gate vector of Multi-Gate
    Residuals), "vocabulary" (the embedding's or the output head's
    table), "tied" (the one table of both), "multiplier" (a matrix's
    learned scale) or None, shape the parameter's shape (a matrix's
    rows are its outputs, its columns its inputs; a stack of matrices
    reads its last two)."""
    m = width_ratio(config)
    if kind == "multiplier":  # under "standard" too: its own rate and decay (ModelConfig.multiplier_rate)
        return Rule(rate=config.multiplier_rate, decay=config.multiplier_decay, eps=1 / m)
    if kind in ("rotary bias", "no decay"):  # no weight decay, under either parametrization
        return Rule(decay=0.0, eps=1.0 if config.parametrization == STANDARD else 1 / width_ratio(config))
    if config.parametrization == STANDARD:
        return Rule()
    if kind == "router":
        return Rule(start=m ** -0.5, rate=1 / m, eps=1 / m)
    if kind == "mix":
        return Rule(rate=1 / m, eps=1 / m)
    if kind == "gate":  # its score is divided by sqrt(d_model) already: an Adam update moves it by rate x sqrt(d)
        return Rule(rate=m ** -0.5, eps=1 / m)
    if kind == "tied":  # its rows start at 1 / sqrt(3 base_width), what embedding_width's multiplier needs
        return Rule(start=m ** 0.5, rate=m ** config.table_rate_exponent, eps=1 / m)
    if kind == "vocabulary" or role == "table":
        return Rule(rate=m ** config.table_rate_exponent, eps=1 / m)
    if role == "matrix":
        fan_out, fan_in = shape[-2], shape[-1]
        return Rule(start=min(1.0, math.sqrt(fan_out / fan_in)), rate=m ** -0.5, decay=m)
    return Rule(eps=1 / m)


def kinds(model):
    """{id(parameter): kind} of the parameters rule() treats apart: the
    routers' weights (a log-linear layer's projections to its few numbers
    per head among them, and the forget gates') and the window memory scorer's head, the queries
    of Attention Residuals, the queries and gate vectors of Multi-Gate
    Residuals and the queries of the loop's readers, the vocabulary's tables, the multipliers of matrices and the
    window layers' rotary query-key biases."""
    head = model.head
    head = head.parametrizations.weight.original if hasattr(head, "parametrizations") else head.weight
    found = {id(head): "tied" if model.config.tied_tables else "vocabulary"}
    found.update((id(rows), "tied") for rows in model.band_rows())  # rows of the one table, narrower (bands.py)
    if isinstance(model.embedding, torch.nn.Embedding):
        found[id(model.embedding.weight)] = "vocabulary"
    if getattr(model, "sentinels", None) is not None:  # rows of the embedding beyond the vocabulary: an untied
        found[id(model.sentinels.weight)] = "vocabulary"  # embedding's rule, whose rows start at 1 as theirs do
    for module in model.modules():
        if isinstance(module, Multipliers):
            found.update((id(p), "multiplier") for p in module.parameters())
        elif isinstance(module, DeltaLoop):
            found[id(module.scale)] = "no decay"
        elif isinstance(module, LoopLoRA):
            found[id(module.mix)] = "no decay"
        elif isinstance(module, Mix):
            found[id(module.query)] = "mix"
        elif isinstance(module, ReadCell):
            found[id(module.down.weight)] = "router"
            found[id(module.gain)] = "no decay"
            found[id(module.gate.bias)] = "no decay"
        elif isinstance(module, WriteCell):
            found[id(module.down.weight)] = "router"
            if module.weight_gate is not None:
                found[id(module.weight_gate.bias)] = "no decay"
            if module.forget_logit is not None:
                found[id(module.forget_logit)] = "no decay"
        elif isinstance(module, (Pool, Gate)):
            found[id(module.query if isinstance(module, Pool) else module.weight)] = "gate"
        elif isinstance(module, Reader) and module.query is not None:  # its score is divided by sqrt(d_model)
            found[id(module.query)] = "gate"
        elif isinstance(module, WindowAttention) and module.q_bias is not None:
            found.update({id(module.q_bias): "rotary bias", id(module.k_bias): "rotary bias"})
        elif isinstance(module, Scorer):  # its head reads a sum over its width, as a router does
            found[id(module.head.weight)] = "router"
        elif isinstance(module, Experts):  # its router (or per-pass routers), the depth router,
            #                                  and the weights of the activations its tokens mix, a few scores each
            for router in (getattr(module, "router", None), *getattr(module, "routers", ()),
                           getattr(module, "depth", None), module.activation_gates):
                if router is not None:
                    found[id(router.weight)] = "router"
        elif isinstance(module, Router):  # the latent steps' halting router
            found[id(module.linear.weight)] = "router"
        elif isinstance(module, Forget):  # a forget gate's few numbers per head, read of a sum over the width
            found[id(module.gate.weight)] = "router"
        elif isinstance(module, LogLinearDeltaNet):
            for name in ("level", "origin_level", "write", "route"):
                if hasattr(module, name):
                    found[id(getattr(module, name).weight)] = "router"
    return found


def rules(model, config, roles):
    """{id(parameter): Rule} for every parameter of roles (optimizer.roles' tuples)."""
    found = kinds(model)
    return {id(p): rule(config, role, found.get(id(p)), tuple(p.shape)) for _, p, role, _ in roles}


@torch.no_grad()
def start(model, config, roles):
    """Multiplies each parameter's starting draw by its Rule's start, in
    place. A draw of zero stays zero, so a part that starts as nothing
    still does."""
    roles = list(roles)
    found = rules(model, config, roles)
    for _, p, _, _ in roles:
        if found[id(p)].start != 1.0:
            p.mul_(found[id(p)].start)


def scales(model, config, roles):
    """{id(parameter): (rate, decay, eps)} for NorMuonAdamW, or None under
    "standard" without multipliers, where every parameter keeps the order's
    but the rotary query-key biases' weight decay."""
    if (config.parametrization == STANDARD and config.multipliers == "none" and config.attention_start != "poisson"
            and config.depth_memory == "none" and config.delta_loop == 0 and config.loop_lora == 0):
        return None
    return {key: (r.rate, r.decay, r.eps) for key, r in rules(model, config, roles).items()}
