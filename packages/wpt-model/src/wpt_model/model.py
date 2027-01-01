"""The WPT model: token ids -> next-token scores, and the
scores of the token after next from the multi-token prediction block.

The model only maps token ids to scores. Loss belongs to training, sampling
belongs to inference. On a GPU it computes in BF16, keeping FP32 where it matters (the attention's scores and softmax, the scores of
Attention Residuals, routing scores).

Each layer is two sublayers, its attention and its experts, linked by
Attention Residuals (residuals.py): each sublayer reads a weighted sum of
the embedding and the earlier groups of sublayer outputs, and the output
head reads one more. The sums run between the sublayers, outside them.
With config.residual_streams, Multi-Gate Residuals (multigate.py) links
them instead, under the same names and through the same calls: each
sublayer reads a pool of n streams, and its output goes into every
stream through a gate.

The layers follow HySparse2's layout (config.layer_kinds; attention.py):
the first half is window layers around one exact layer, the second half
groups of one exact layer and the sparse layers that read its keys and
values and its choice of tokens. The second half's exact layers make their
keys and values from the first half's output, the input Attention
Residuals gives the second half's first sublayer. Which input that output
is, among those Attention Residuals can give, is open to review.

In-Place TTT (ttt.py) changes the shared experts' down projection of every
sixth layer, from the first, while the text is read.

Loops (Ouro, arXiv 2510.25741): with config.loops
= n, the text passes n more times through every layer with the same
weights. Each pass after the first takes the pass before's output (the
output head's input) as its first source, where the first pass takes the
embedding, and its sums of Attention Residuals cover its own sources only.
The output head, the multi-token prediction block and the features read
the last pass. In-Place TTT's targets are the token embeddings in every
pass. At 0 the model is one pass: no weight and no work of the loop.
With config.loop_decay (Loopback's decay-only rule, arXiv 2611.07226, its
Eq. 13), a pass after the first starts from h0 + loop_decay (out - h0)
instead of out, h0 the embedding; with config.decay_last_pass, the last
pass's output is decayed the same way before the head reads it. With
config.loop_losses (Mixture-of-Loops' loop forcing, arXiv 2611.34923, its
Eq. 8), the next-token loss is the weighted sum of each weighed pass's,
each read through the output head; the scores are the last pass's. With
config.loop_layers, the loop runs the first loop_layers layers, through
sums of Attention Residuals of their own that end with the loop's output,
and the other layers (the coda) run once after the last pass, through
their own sums (coda_residuals) whose first source is what follows that
pass; once more for each other pass the loss weighs. With
config.loop_from (Loopback, arXiv 2611.07226), the first loop_from layers
run once before the loop through sums of their own (prelude_residuals)
that end with their output, which is the loop's first source and h0 of
loop_decay. With config.loop_own_mix, each pass after the first reads
its own sums (pass_residuals), which start, as the first pass's do, at a
plain average; the layers' weights stay shared. A sparse layer of the
loop or the coda whose exact layer runs in the prelude reads that exact
layer's handoff, made once, on every pass; one whose exact layer is in
the loop reads that pass's (ModelConfig's loop rules).
With config.loop_message (Inkling 2 Mini, Thinking Machines, 2026), each
pass after the first starts from h0 again and takes the pass before's
output as a message through a per-token gate of its own (LoopGate),
closed at the start; the message is that output itself, or with
config.loop_blocks a learned mix of the pass before's block sums, as
Inkling's is, and with config.loop_normed RMS-normalized. With
config.loop_reads, from the second pass on, every looped sublayer's input
reads the pass before the same way through a reader and a gate of its own,
shared by every pass; with config.loop_history they read every earlier
pass's block sums side by side, not the pass before's alone (InfiLoop).
With config.loop_anchor (FERN), every pass starts
from h0 RMS-normalized, and the loop's gate is one for every pass. With
config.loop_draw, each update of training runs a number of passes drawn
for it, with config.loop_schedule a number the schedule gives it,
evaluation and generation loops + 1. loop_reads.py holds the readers, the
gates, the anchor, the draw and the schedule.
With config.loop_streams and Multi-Gate Residuals, the prelude, each pass
and the coda hand their n streams whole to the next part instead of one
pool: h0 and what each pass gives the next are streams (n, B, T, D), and
the rules above that act on them (the decay, the message's gate, the
anchor) act on every stream alike; the coda's pool is what the output
head reads.
With config.loop_halt (loop_halt.py; Adaptive Computation Time, PonderNet,
Mixture-of-Recursions), a router (loop_router) gives each token, after
each pass, the probability of going on to another; the layers after the
loop read the mixture of the passes' outputs those probabilities weigh,
and the training loss adds PonderNet's KL to a prior. Every pass runs for
every token. Its tap, pass_halt, is offered once per pass but the last.

Latent steps (latent.py; Pretraining with Token-Level Adaptive Latent
CoT, arXiv 2602.08220): with config.latent_steps = l, every layer runs
l + 1 times, each step from the step before's output, its attention
layers reading every earlier step of the tokens so far; the output head
and the multi-token prediction block read a mixture of the steps that a
router weighs (latent_router), and the training loss adds the router's
halting penalty. Generation runs every step of each token read.

Branches (the Multi-Branch Transformer, arXiv 2611.19800): with
config.branches = K above 1, the config.branch_layers layers after the
first config.branch_from run as K branches side by side, each with
weights of its own (the first branch's are self.layers', the others'
self.branches'), from the same input, the prelude's output. Each part
reads its own sums of Attention Residuals, whose first source is its
input: the prelude's (prelude_residuals) the embedding, each branch's
(residuals, then branch_residuals) the prelude's output, the coda's
(coda_residuals) the branches' outputs fused into one (Fusion), with no
other link from before it, as the paper's coda reads the fusion's output
with no separate residual. The branches run one after the other on the
device: the same work as side by side, not its time.

Loop KV (Mixture-of-Loops' MoLT-KV, arXiv 2611.34923, its Eqs. 2 to 5): with config.loop_kv, every pass starts from the
embedding, and in each pass after the first the window and exact layers
read the earlier tokens through the keys and values their Memory makes of
z, the pass before's output through the final norm, and their own at the
token itself (attention.py). Generation then reads each token with one
pass (_traverse), whose output the Memories turn into what the later
tokens read: token t gets what at least t + 1 loops give (the paper's
Appendix B), and the cache holds one pass's values. Its passes are not
recorded as CUDA graphs, in training or in generation.

With recompute set, training keeps only the input of each window layer's
attention and of each experts sublayer, and runs the sublayer again during
the backward pass, instead of keeping everything it computed: the same
result with much less memory, for more time. The exact and sparse layers'
attention runs once: its kernels keep little for their backward pass, and
a second run would repeat the costliest kernels of the pass. The second
run records no statistics (expert balancing), so a step counts every token
once.

compile_training runs each sublayer (Layer.attend, Layer.feed) and the
multi-token prediction block through torch.compile in training passes over
whole windows, one window shape at a time, and the math of the sums of
Attention Residuals between them too (residuals.py). Each module keeps its name, so the weights and
checkpoints are the same in either mode. The exact and sparse attention
(kernels.py), the routing and the routed experts stay out of the compiled
graphs (torch.compiler.disable on kernels.py's entry points and on
experts.Experts._routed). On a CUDA device, such a pass to the summed
losses, forward and backward, then replays CUDA graphs recorded once per
window shape (graphs.py; not with recompute, nor with routes recorded or
replayed, a window memory or Parallax's probe). A pass over part of a window, without gradients
or in evaluation runs uncompiled: a part's place changes from pass to
pass, and every new place would compile again.

Bags of tokens (forward): the layers may read each place as the mean of
several tokens' embeddings, and the loss score each place against several
tokens, which Token-Superposition Training does early in training; the
model's weights and generation are the same.

record and replay (experts.Routes) keep the experts the routers chose for
one sequence and route a later pass the same way (R3).

Latent feedback (the Full-bandwidth transformer, arXiv 2608.08888;
feedback.py): with config.feedback, a forward pass may run feedback_passes
= k passes of the whole model (the paper's Eqs. 9 to 11). The first reads
the embeddings; each later one reads at every token the fused input of the
token's embedding and the top state the pass before gave the token before
it, so after k passes a state reaches k - 1 tokens further, every pass
parallel over the tokens. The gradients go through every pass (the paper
detaches none). The next-token loss is the first pass's plus the mean of
the later passes' (the paper's Eq. 12, lambda = 1); the multi-token
prediction block reads the last pass. Training passes jitter (uniform noise
on the top state before it is fused, the paper's Eq. 13) and prefixes (per
row, how many leading tokens read their plain embedding, the paper's
prefix mixin); with neither, the first token alone reads its plain
embedding. Generation (extend's feedback) reads each token with one pass:
"token", each new token reads the top state the cache keeps of the token
before it, one token at a time; "prompt", the call's tokens read first
with plain embeddings, then once more in parallel with each reading the
first reading's top state of the token before it (the paper's fused
prefill), which alone the cache keeps. Without feedback the cache still
keeps each token's top state, so a prompt read plain (the paper's soft
prefill) is followed by tokens read with feedback.

Every layer says once what it passes on to later tokens (carry.py), and a
pass may follow earlier tokens (sequence.py): a segment on one GPU,
carrying what earlier segments passed on (carried), or one process's slice
of a window split across processes, or of one part of a window run as
parts split across processes (split). Each gives exactly the whole
window's result.

Generation reads tokens through a cache (cache.py) that keeps the same
description: new_cache, then extend with each call's new tokens, undo to
take back the last tokens of an undoable extend, and extend_mtp for the
multi-token prediction block. extend is forward's own pass through the
cache's place, so the same scores within rounding, and it has no length
limit.

With config.future_summary = tau (Future Summary Prediction, bag of words,
arXiv 2510.14751), a head of its own (FutureSummary) reads the final
hidden state in training and predicts which tokens come 2 to tau places
later (bag.py): its loss joins the summed cross-entropies. It is a
training signal alone: generation never runs it, and the cache holds
nothing of it.

The model's own taps (taps.py), besides its layers' (each layer's module
says them): hidden (B, T, D), what the final norm and the output head
read, the last pass's; and once per pass of the loop, in order (a model
that does not loop runs one pass): pass_in, what the pass starts from,
pass_out, what it gives (both (n, B, T, D) with loop_streams' streams
handed on, else (B, T, D)), and pass_read (B, T, D), what the output
head would read after it: the coda run on its output, in a pass that
listens to pass_read alone, its own taps unheard (taps.unheard). The
main path only: a model with loop_kv, latent steps or branches offers
none of them.

An edit (edits.py) skips one layer or runs it twice each time _pass
runs it: in a loop's prelude, each of its passes and its coda, a branch,
a pass of loop_kv or a latent step alike.
"""

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize
from torch.utils.checkpoint import checkpoint

from .attention import WINDOW, ExactAttention, SparseAttention, WindowAttention
from .cache import Cache, Recorder, reading_precision
from .carry import Fold, Tail
from .config import EXACT, SPARSE, ModelConfig
from .drawing import drawn_as
from .edits import SKIP, TWICE, edit_of
from .engram import Engram, MemoryHead
from .feedback import Feedback
from .store import Store
from . import rebalance, table_parts, transfer
from .bands import Banded
from .bag import bag_loss
from .delta import GatedDeltaNet
from .loglinear import LogLinearDeltaNet
from .key_memory import KeyMemory
from .latent import Router, Stepped, Thoughts, exits, mixture
from .loop_halt import Pondering, penalty
from .loop_ops import CrossLoopResidual, FernAnchor, LoopConnection, ShiftResidualParallel
from .loop_reads import LoopGate, LoopRead, Passes, Reader, anchored, draw, joined, scheduled
from .spelling import Spelled, Spelling
from .experts import SHARED_EXPERTS, ExpertPool, Experts, Routes
from .graphs import WindowGraphs
from .helix_loop import HelixLocal
from .layers import EPS, FeedForward, ShortConv, compute_dtype
from .optimizer import roles
from .read_graphs import ReadGraphs
from .multigate import MultiGate
from .depth_memory import DepthMemory
from .residuals import Residuals, Sources, group_ends
from .sequence import WHOLE, Carried, Split
from .taps import tap, unheard, wanted
from .ttt import changes
from .window_memory import HARD, Scorer, retain

CHUNK = 4096  # tokens whose scores a summed loss holds at once: the 32,768 scores of each take most of a pass's memory
# tokens a mixed loss (forward's mix) holds the scores of at once: its chunks keep their scores, their
# log-softmax and their gradient, where the fused kernel keeps none, and the memory measures foresee a pass
# through that kernel, so a quarter of CHUNK keeps what they did not foresee small
MIX_CHUNK = CHUNK // 4
IGNORED = -100  # a target, or a bag's entry, that counts for nothing (F.cross_entropy's ignore_index)


def _ids(idx):
    """The ids the parts that read a token's id read (hash routing, Engram, In-Place TTT's document ends, the
    memory head): idx's own, or for bags (B, T, s) each bag's last token, the nearest to what it predicts.
    Token-Superposition Training says nothing of such parts; WPT's choice, open to review."""
    return idx[..., -1] if idx.dim() == 3 else idx


COMPILED_FORMS = 256  # torch.compile's forms of one piece of code: kinds of layer, times window lengths, times steps

# the model's parts, by the names a training step locks them by: every parameter
# belongs to exactly one, and BALANCING is the routers' balancing biases, which change after each update.
# MULTI_TOKEN_PREDICTION holds every head that reads beyond the next token and only training runs: the multi-token
# prediction block, and Future Summary Prediction's head
EMBEDDING, ATTENTION, ROUTERS, BALANCING = "embedding", "attention", "routers", "balancing"
EXPERTS, ENGRAM, RESIDUALS, FINAL_NORM = "experts", "engram", "residuals", "final-norm"
OUTPUT_HEAD, MULTI_TOKEN_PREDICTION = "output-head", "multi-token-prediction"
FEEDBACK = "feedback"
PARTS = (EMBEDDING, ATTENTION, ROUTERS, BALANCING, EXPERTS, ENGRAM, RESIDUALS, FINAL_NORM, OUTPUT_HEAD,
         MULTI_TOKEN_PREDICTION, FEEDBACK)
# the first module names of a parameter's name, in order of precedence, and the part they make it
_PART_OF = ((("mtp",), MULTI_TOKEN_PREDICTION), (("future",), MULTI_TOKEN_PREDICTION), (("embedding",), EMBEDDING), (("sentinels",), EMBEDDING), (("head",), OUTPUT_HEAD),
            (("final_norm",), FINAL_NORM),
            (("attention",), ATTENTION), (("attention_norm",), ATTENTION), (("memory_scorer",), ATTENTION),
            (("attention_canon",), ATTENTION), (("experts", "router"), ROUTERS), (("experts", "routers"), ROUTERS),
            (("experts", "depth"), ROUTERS), (("latent_router",), ROUTERS), (("loop_router",), ROUTERS), (("pools",), EXPERTS),
            (("experts",), EXPERTS), (("experts_norm",), EXPERTS), (("experts_canon",), EXPERTS), (("engram",), ENGRAM), (("memory_head",), ENGRAM), (("key_memory",), ENGRAM), (("spelling",), ENGRAM),
            (("residuals",), RESIDUALS), (("coda_residuals",), RESIDUALS), (("prelude_residuals",), RESIDUALS),
            (("pass_residuals",), RESIDUALS), (("group_residuals",), RESIDUALS), (("loop_gates",), RESIDUALS),
            (("loop_readers",), RESIDUALS), (("loop_reads",), RESIDUALS), (("loop_transitions",), RESIDUALS),
            (("loop_clr",), RESIDUALS), (("loop_fern",), RESIDUALS), (("loop_srp",), RESIDUALS),
            (("loop_connection",), RESIDUALS),
            (("branch_residuals",), RESIDUALS), (("fusion",), RESIDUALS), (("feedback",), FEEDBACK))


def part_of(name: str) -> str:
    """The part (PARTS) a parameter belongs to, by its name in the model
    (WPT.named_parameters): a layer's are read after `layers.<n>.`, a
    branch's layer's after `branches.<k>.<n>.`."""
    words = name.split(".")
    if words[0] == "layers":
        words = words[2:]
    elif words[0] == "branches":
        words = words[3:]
    for prefix, part in _PART_OF:
        if tuple(words[:len(prefix)]) == prefix:
            return part
    raise ValueError(f"{name}: a parameter of no part")


class Layer(nn.Module):
    """Two sublayers: attention of the layer's kind (with Engram before it
    in the layers the order names), then experts (with In-Place TTT in
    every sixth layer, ttt.py). Attention Residuals gives each its input
    (residuals.py). pool: the ExpertPool its experts route among, if any.

    Taps (taps.py): hidden (B, T, D), the input its attention sublayer is
    given, before Engram adds to it; and with Engram, its engram's ratio
    (B, T), the norm of what Engram adds over that input's norm."""

    def __init__(self, config, number, pool=None, looped=False):
        super().__init__()
        D = config.d_model
        self.kind = config.kinds[number - 1]
        with drawn_as("attention"):
            mixes = config.value_residual and number > 1 and number not in config.delta_layers
            if self.kind == EXACT:  # its choice of tokens is made only for the sparse layers that follow it
                self.attention = ExactAttention(config, chooses=config.kinds[number:number + 1] == (SPARSE,),
                                                mixes=mixes, number=number, looped=looped)
            elif self.kind == SPARSE:  # it reads the exact layer's values, mixed there
                self.attention = SparseAttention(config, number=number, looped=looped)
            elif number in config.delta_layers:  # a recurrent layer in the window layer's place
                self.attention = (LogLinearDeltaNet if number in config.loglinear_layers else GatedDeltaNet)(
                    config, looped=looped)
            else:
                self.attention = WindowAttention(config, mixes=mixes, number=number, looped=looped)
        with drawn_as("experts"):
            self.experts = Experts(config, hashed=number <= config.hash_layers, ttt=config.ttt and changes(number),
                                   pool=pool, looped=looped)
        with drawn_as("engram"):
            self.engram = Engram(config) if number in config.engram_layers else None
        with drawn_as("key-memory"):
            self.key_memory = KeyMemory(config) if number in config.key_memory_layers else None
        self.attention_norm, self.experts_norm = nn.RMSNorm(D, eps=EPS), nn.RMSNorm(D, eps=EPS)
        self.attention_canon = self.experts_canon = None
        if config.canon_layers:
            with drawn_as("canon"):
                self.attention_canon, self.experts_canon = ShortConv(D), ShortConv(D)
            for canon in (self.attention_canon, self.experts_canon):
                nn.init.zeros_(canon.conv.weight)  # each starts as nothing

    @staticmethod
    def _canon(canon, x, sequence):
        """x plus the Canon convolution canon of x and the inputs before it,
        or x without Canon layers (canon None)."""
        return x if canon is None else x + canon(x, sequence.before(canon, "inputs", x))

    def attend(self, h, canonical, sequence=WHOLE, bridge=None, handoff=None, memory=None, first=None, rows=None,
               retained=None, loop=0, delta_prev=None, return_delta=False):
        """The attention sublayer: its input h -> (its output, what an exact
        layer hands the sparse layers after it, None from another kind); with
        return_delta=True on a DeltaLoop layer, returns a 3-tuple appending
        the next-pass cache tensor."""
        tap(self, "hidden", h)
        added = None
        if self.engram is not None:
            added = self.engram(h, canonical, sequence)
            if wanted(self.engram, "ratio"):
                tap(self.engram, "ratio", added.float().norm(dim=-1) / h.float().norm(dim=-1).clamp(min=1e-12))
            h = h + added
        x = self._canon(self.attention_canon, self.attention_norm(h), sequence)
        given = next_p = None
        if self.kind == EXACT:
            res = self.attention(x, x if bridge is None else self.attention_norm(bridge), sequence, memory,
                                 first, rows, loop=loop, delta_prev=delta_prev, return_delta=return_delta)
            out, given = res[0], res[1]
            if return_delta:
                next_p = res[2]
        elif self.kind == SPARSE:
            res = self.attention(x, handoff, sequence, rows, loop=loop, delta_prev=delta_prev,
                                 return_delta=return_delta)
            out, next_p = (res[0], res[1]) if return_delta else (res, None)
        elif isinstance(self.attention, WindowAttention):
            res = self.attention(x, sequence, memory, first, rows, retained, loop=loop, delta_prev=delta_prev,
                                 return_delta=return_delta)
            out, next_p = (res[0], res[1]) if return_delta else (res, None)
        else:
            out = self.attention(x, sequence, memory, first, loop=loop)
        final = out if added is None else out + added
        return (final, given, next_p) if return_delta else (final, given)

    def feed(self, h, ids, embedding, sequence=WHOLE, collect=True, record=None, replay=None, loop=0):
        """The experts sublayer: its input h -> its output. embedding: the
        tokens' embeddings, In-Place TTT's targets; sequence: where these
        tokens sit. collect: record training statistics (False when the
        sublayer runs again for the backward pass). record, replay: the
        routed experts' choices (R3), kept apart for each pass, loop, of a
        looping model."""
        x = self._canon(self.experts_canon, self.experts_norm(h), sequence)
        out = self.experts(x, ids, collect, record, replay, loop, embedding, sequence)
        return out if self.key_memory is None else out + self.key_memory(x)


def _counts(ids, counts):
    """counts (B,) as a tensor on ids' device: every one of ids' n tokens when None."""
    B, n = ids.shape
    if counts is None:
        return torch.full((B,), n, dtype=torch.long, device=ids.device)
    return torch.as_tensor(counts, dtype=torch.long, device=ids.device)


_fused = None
_fused_error = None  # why _fused is False


def _fused_loss():
    """The fused head and loss (head_loss.py, a Triton kernel), or False
    when it does not import here; imported once."""
    global _fused, _fused_error
    if _fused is None:
        try:
            from .head_loss import head_loss
            _fused = head_loss
        except Exception as error:  # an ImportError, or an error of Triton's own while it starts
            _fused, _fused_error = False, error
    return _fused


def _fused_mixture():
    """The fused loss of a mixture of softmaxes (head_loss.py), imported
    where the fused head and loss imports."""
    from .head_loss import mixture_loss
    return mixture_loss


def fused_loss_failure():
    """None when the fused head and loss imports here; else why it does
    not."""
    if _fused_loss():
        return None
    return f"{type(_fused_error).__name__}: {_fused_error}"


def compile_failure(device):
    """None when compile_training can work on device; else why not, a
    phrase: torch.compile writes Triton kernels for a CUDA device (an
    NVIDIA or AMD GPU) and builds its host code with a C++ compiler (on
    Windows, cl from the Visual Studio build tools' shell)."""
    if device.type != "cuda":
        return f"the passes compile on a CUDA device only, and this process runs on {device.type}"
    from torch.utils._triton import has_triton
    if not has_triton():
        return "torch.compile writes Triton kernels, and Triton does not import here"
    try:
        from torch._inductor.cpp_builder import get_cpp_compiler
        get_cpp_compiler()
    except Exception as error:  # none found, or one that does not run
        said = (str(error).strip().splitlines() or [""])[0]
        return f"torch.compile needs a C++ compiler, and none works here ({type(error).__name__}: {said})"
    return None


class Head(nn.Linear):
    """The output head: hidden states (..., d_model) -> scores (..., vocab).
    With a cap above 0 (ModelConfig.logit_cap), each score z becomes
    cap·tanh(z/cap), so that no score passes ±cap (Gemma 2's soft cap).
    With sigsoftmax (ModelConfig.sigsoftmax), each score z, capped first
    when there is a cap, becomes z + log σ(z), so the softmax of the
    scores gives each token exp(z)·σ(z) before normalizing: a score far
    below zero is pushed further down, which lifts the rank the
    log-probabilities can reach above the width (arXiv 1805.10829).
    With facets above 1 (ModelConfig.head_facets), a mixture of softmaxes
    (arXiv 1711.03953): each facet k reads tanh(P_k h) through the one
    table of rows, and the next token's probabilities are the facets'
    softmaxes weighted by a softmax of U h; the scores returned are those
    log-probabilities, whose rank is no longer bounded by the width.
    Either way the scores are computed and returned in FP32."""

    def __init__(self, d_model, vocab_size, cap=0.0, sigsoftmax=False, facets=1):
        super().__init__(d_model, vocab_size, bias=False)
        self.cap = cap
        self.sigsoftmax = sigsoftmax
        self.n_facets = facets
        if facets > 1:
            self.facets = nn.Linear(d_model, facets * d_model)  # P_k, side by side
            self.prior = nn.Linear(d_model, facets, bias=False)  # U

    def shaped(self, scores):
        """scores as the head gives them: soft-capped, through sigsoftmax,
        or as they are."""
        if self.cap:
            scores = self.cap * torch.tanh(scores.float() / self.cap)
        if self.sigsoftmax:
            scores = scores.float() + F.logsigmoid(scores.float())
        return scores

    def mixed(self, x):
        """(the facets (..., K, d_model), their log-weights (..., K)) of x."""
        facets = torch.tanh(self.facets(x)).unflatten(-1, (self.n_facets, x.shape[-1]))
        return facets, F.log_softmax(self.prior(x).float(), -1)

    def forward(self, x):
        if self.n_facets == 1:
            return self.shaped(super().forward(x))
        facets, prior = self.mixed(x)
        scores = F.log_softmax(self.shaped(F.linear(facets, self.weight)).float(), -1)
        return torch.logsumexp(scores + prior[..., None], -2)


def _chunk_loss(head, hidden, targets, memory=None, code=None, weights=None, shares=None):
    """The chunk's summed cross-entropy; with weights and shares (each
    (n,)), each token's ce mixed first: -log((1 - w) e^-ce + w s)."""
    scores = head(hidden).float()
    scores = scores if memory is None else scores + memory.scores(code)
    if weights is None:
        return F.cross_entropy(scores, targets, reduction="sum")
    ce = F.cross_entropy(scores, targets, reduction="none")
    return -torch.logaddexp(torch.log1p(-weights) - ce, torch.log(weights) + torch.log(shares)).sum()


def _mixture_chunk_loss(head, targets, memory, code, weights, shares, *hiddens):
    """Sequential probability mixture NLL (Polyphase Eq. 5, arXiv 2612.39608):
    -log((1/K) sum_k p_k(y)) summed over valid (non-IGNORED) targets."""
    mem = None if memory is None else memory.scores(code)
    neg_ces = []
    for h in hiddens:
        scores = head(h).float()
        if mem is not None:
            scores = scores + mem
        neg_ces.append(-F.cross_entropy(scores, targets, reduction="none"))
    nll = -torch.logsumexp(torch.stack(neg_ces, 0), 0) + math.log(len(hiddens))
    if weights is not None:
        nll = -torch.logaddexp(torch.log1p(-weights) - nll, torch.log(weights) + torch.log(shares))
    valid = targets != IGNORED
    return (nll * valid).sum()


def _join(sources, passes, j, h, out, how, run, opening=1.0):
    """Sublayer j's output out, from its input h, joins the pass's sources
    (residuals.Sources or multigate.Streams) and the loop's block sums
    (passes, None outside the loop): as usual (how None), joining nothing
    (edits.SKIP), or once more in its second run (run 1 of edits.TWICE),
    taken at opening. The loop's block sums take a skipped output as zero,
    and a second run's, scaled by opening, into the block they hold open,
    else the last they closed."""
    if how == SKIP:
        sources.skip(j, h)
        out = torch.zeros_like(out)
    elif run:
        sources.again(j, out, opening)
        if opening != 1.0:
            out = out * opening
    else:
        sources.output(j, out)
    if passes is not None:
        (passes.again if run else passes.output)(j, out)


def _first_run_collects(feed, sequence, record, replay, loop):
    """The experts sublayer as a function whose first call records
    statistics (when the place collects them) and whose later call, the
    run again for the backward pass, does not."""
    runs = []

    def run(h, ids, embedding):
        runs.append(None)
        return feed(h, ids, embedding, sequence, collect=len(runs) == 1 and sequence.collect, record=record,
                    replay=replay, loop=loop)
    return run


def _kept(model, parameter, grad):
    """A parameter's gradient as the backward pass hands it over: a copy
    when the pass replayed recorded CUDA graphs and the parameter holds
    none yet, which it would otherwise keep as it is. The gradient is then
    an output of a recorded graph, whose memory the graph's next replay
    writes over, while the parameter adds the later windows' gradients of
    the update to it. Any other pass's gradient is the parameter's own. A
    parameter the pass did not reach, such as an expert no token chose,
    may be handed none."""
    return grad.clone() if grad is not None and model.replayed and parameter.grad is None else grad


class OutputNorm(nn.RMSNorm):
    """The RMSNorm before the output head, its output times a fixed
    multiplier (transfer.output): what the head reads."""

    def __init__(self, width, multiplier):
        super().__init__(width, eps=EPS)
        self.multiplier = multiplier

    def forward(self, x):
        return super().forward(x) * self.multiplier


def output_norm(config):
    """The norm before the output head: a plain RMSNorm when its multiplier is 1."""
    multiplier = transfer.output(config)
    return nn.RMSNorm(config.d_model, eps=EPS) if multiplier == 1.0 else OutputNorm(config.d_model, multiplier)


class MultiTokenPrediction(nn.Module):
    """DeepSeek-V3's MTP module: joins the final hidden state and the next
    token's embedding, then one layer. WPT's layer: a window layer's
    attention over the last 128 tokens (as MiMo-V2-Flash's MTP blocks) and
    a dense SiTU-GLU as wide as the shared experts together, on one
    stream."""

    def __init__(self, config):
        super().__init__()
        D = config.d_model
        self.hidden_norm, self.embedding_norm = nn.RMSNorm(D, eps=EPS), nn.RMSNorm(D, eps=EPS)
        self.join = nn.Linear(2 * D, D, bias=False)
        self.attention_norm, self.attention = nn.RMSNorm(D, eps=EPS), WindowAttention(config, memory=False, number=config.n_layer + 1,
                                                                             matches=False, retains=False)
        self.feed_forward_norm = nn.RMSNorm(D, eps=EPS)
        self.feed_forward = FeedForward(D, SHARED_EXPERTS * config.shared_width, config.multiplier("shared"),
                                        config.rebalance)
        self.final_norm = output_norm(config)

    def forward(self, hidden, next_embedding, sequence=WHOLE):
        h = self.join(torch.cat([self.hidden_norm(hidden), self.embedding_norm(next_embedding)], -1))
        h = h + self.attention(self.attention_norm(h), sequence)
        h = h + self.feed_forward(self.feed_forward_norm(h))
        return self.final_norm(h)


class FutureSummary(nn.Module):
    """Future Summary Prediction's head, bag of words (arXiv 2510.14751,
    FSP-BoW; ModelConfig.future_summary = tau): from the final hidden
    state, one layer of its own, a window attention over the last 128
    tokens and a dense SiTU-GLU as wide as the shared experts together, on
    one stream, as the multi-token prediction block's, then the output
    head's norm. Its scores of the vocabulary are those hidden states
    through the output head's table, plus a bias of its own per token; each
    is the logit that its token is among the tokens 2 to tau places later
    (bag.bag_loss).

    The paper attaches one auxiliary head to the trunk, "consistent with
    the multi-token prediction architecture" of Gloeckle et al. (one
    transformer layer per head, the unembedding shared), and does not say
    more of its shape: the layer here, the shared table and the bias are
    this work's choice. The bias lets the head learn how common each token
    is without moving the table the next-token scores read; it starts at
    the logit of a bag of tau - 1 tokens drawn evenly from the vocabulary,
    log((tau - 1) / (V - tau + 1)), so that the first loss is near what
    predicting that rate gives, not the V log 2 of scores of zero."""

    def __init__(self, config):
        super().__init__()
        D, V, tau = config.d_model, config.vocab_size, config.future_summary
        self.attention_norm, self.attention = nn.RMSNorm(D, eps=EPS), WindowAttention(config, memory=False, number=config.n_layer + 1,
                                                                             matches=False)
        self.feed_forward_norm = nn.RMSNorm(D, eps=EPS)
        self.feed_forward = FeedForward(D, SHARED_EXPERTS * config.shared_width, config.multiplier("shared"),
                                        config.rebalance)
        self.final_norm = output_norm(config)
        rate = min((tau - 1) / V, 0.5)
        self.bias = nn.Parameter(torch.full((V,), math.log(rate / (1 - rate))))

    def forward(self, hidden, sequence=WHOLE):
        """The hidden states (..., d_model) its scores read (scores)."""
        h = hidden + self.attention(self.attention_norm(hidden), sequence)
        h = h + self.feed_forward(self.feed_forward_norm(h))
        return self.final_norm(h)


def _bag_chunk(head, bias, hidden, bag, weights):
    """A chunk's summed bag loss: hidden (n, d_model) through the output
    head's table, plus the summary's bias, against bag (n, k)."""
    return bag_loss(F.linear(hidden, head.weight).float() + bias.float(), bag, weights)


class TiedEmbedding(nn.Module):
    """The embedding of a model with one vocabulary table
    (ModelConfig.tied_tables): the output head's row of each token, times a
    fixed scale. The head starts as an untied one does, each number of
    standard deviation 1 / sqrt(3 * d_model); the scale, sqrt(3 * d_model),
    gives the layers an input of standard deviation 1, as nn.Embedding's.
    It holds no parameter of its own: the table is the head's, in the
    output head's part. With width, the scale is sqrt(3 * width) instead
    (transfer.embedding_width: the base width, so that the input side's
    multiplier does not grow with the model's own width, and the table
    starts at 1 / sqrt(3 * width), transfer.rule)."""

    def __init__(self, head: nn.Linear, width=None):
        super().__init__()
        object.__setattr__(self, "head", head)  # read, not owned: the table has one name, head.weight
        self.scale = (3 * (width or head.in_features)) ** 0.5

    @property
    def weight(self):
        """The table the rows come from, for its device and its type; its rows are not the embeddings."""
        return self.head.weight

    def forward(self, ids):
        return F.embedding(ids, self.head.weight) * self.scale


class Fusion(nn.Module):
    """The branches' outputs Z_1 .. Z_K (each (B, T, D)) made one
    (ModelConfig.branch_fusion), the coda's input. Each goes through an
    RMSNorm of its own (the paper's N_i). "concat": the normed outputs side
    by side, then one projection W_F back to the width, with no bias (the
    paper's Eq. 4). "sum": the normed outputs summed and divided by
    sqrt(K), with no projection (the paper's projection-free control,
    (h_1 + h_2) / sqrt(2)). W_F starts as WPT's other matrices do, from
    nn.Linear's draw, where the paper draws N(0, 0.02 / sqrt(32)): the
    paper's draw is fixed for its own widths, and a parametrization's rule
    rescales this one (transfer.py)."""

    def __init__(self, width, branches, kind):
        super().__init__()
        self.norms = nn.ModuleList(nn.RMSNorm(width, eps=EPS) for _ in range(branches))
        self.project = nn.Linear(branches * width, width, bias=False) if kind == "concat" else None

    def forward(self, outputs):
        normed = [norm(z) for norm, z in zip(self.norms, outputs)]
        if self.project is None:
            return sum(normed) / len(normed) ** 0.5
        return self.project(torch.cat(normed, -1))


class WPT(nn.Module):
    PART = WINDOW  # a segment or a slice of a window holds a multiple of this many tokens

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        P, pools = config.expert_pool, {}
        if P > 1:  # the router-balanced layers, P after P, share a pool of their routed experts
            pooled = []
            for first in range(config.hash_layers + 1, config.n_layer + 1, P):
                with drawn_as("pool", first):
                    pooled.append(ExpertPool(config, P))
                pools.update((number, pooled[-1]) for number in range(first, first + P))
            self.pools = nn.ModuleList(pooled)
        layers = []
        for number in range(1, config.n_layer + 1):
            with drawn_as("layer", number):
                layers.append(Layer(config, number, pools.get(number), looped=config.is_looped(number)))
        self.layers = nn.ModuleList(layers)
        if config.branches > 1:  # the branches after the first, each its own layers (drawn under names of their own)
            numbers = range(config.branch_from + 1, config.branch_from + config.branch_layers + 1)
            branches = []
            for k in range(2, config.branches + 1):
                own = []
                for number in numbers:
                    with drawn_as("branch", k, "layer", number):
                        own.append(Layer(config, number))
                branches.append(nn.ModuleList(own))
            self.branches = nn.ModuleList(branches)
        L, K, P = config.n_layer, config.looped_layers, config.loop_from
        branch = transfer.branch(config)
        with drawn_as("residuals"):
            if config.depth_memory != "none":  # Linear Depth Memory instead, under the same names
                self._depth_memory(config, branch)
            elif config.residual_streams:  # Multi-Gate Residuals instead, each run of the layers with streams of its own
                self._multigate(config)
            elif config.branches > 1:
                self._branch_residuals(config, branch)
            elif config.loop_groups > 1:
                ends = group_ends(2 * L, config.residual_groups)
                S, B = config.loop_groups, K // config.loop_groups
                group_ends_list = [ends[2 * (P + g * B):2 * (P + (g + 1) * B) - 1] + (True,) for g in range(S)]
                self.residuals = Residuals(config.d_model, 2 * B, ends=group_ends_list[0], branch=branch)
                self.group_residuals = nn.ModuleList(
                    Residuals(config.d_model, 2 * B, ends=e, branch=branch) for e in group_ends_list[1:])
                if P + K < L:
                    with drawn_as("coda"):
                        self.coda_residuals = Residuals(config.d_model, 2 * (L - P - K), ends=ends[2 * (P + K):],
                                                        branch=branch)
                if P:
                    with drawn_as("prelude"):
                        self.prelude_residuals = Residuals(config.d_model, 2 * P, ends=ends[:2 * P - 1] + (True,),
                                                           branch=branch)
                if config.loop_own_mix:
                    with drawn_as("passes"):
                        self.pass_residuals = nn.ModuleList(
                            Residuals(config.d_model, 2 * B, ends=group_ends_list[g], branch=branch)
                            for g in range(S) for _ in range(config.most_passes - 1))
            elif K == L:
                self.residuals = Residuals(config.d_model, 2 * L, config.residual_groups, branch=branch)
            else:  # the prelude's and the loop's sums end with their output's, the coda's with the head's; the
                # groups cut where each part ends
                ends = group_ends(2 * L, config.residual_groups)
                self.residuals = Residuals(config.d_model, 2 * K, ends=config.loop_ends, branch=branch)
                with drawn_as("coda"):
                    self.coda_residuals = Residuals(config.d_model, 2 * (L - P - K), ends=ends[2 * (P + K):], branch=branch)
                if P:
                    with drawn_as("prelude"):
                        self.prelude_residuals = Residuals(config.d_model, 2 * P, ends=ends[:2 * P - 1] + (True,), branch=branch)
            if config.loop_own_mix and not config.residual_streams and config.depth_memory == "none" and config.loop_groups == 1:  # the sums of the passes after the first, each pass its own
                with drawn_as("passes"):
                    self.pass_residuals = nn.ModuleList(
                        Residuals(config.d_model, 2 * K, ends=self.residuals.ends, branch=branch)
                        for _ in range(config.most_passes - 1))
        if config.branches > 1:
            with drawn_as("fusion"):
                self.fusion = Fusion(config.d_model, config.branches, config.branch_fusion)
        if config.loop_message:  # the gate of each pass after the first, its own; with loop_anchor one for all
            gates = 1 if config.loop_anchor else config.most_passes - 1
            with drawn_as("loop-gates"):
                self.loop_gates = nn.ModuleList(LoopGate(config.d_model, config.loop_message) for _ in range(gates))
            if config.loop_blocks or config.loop_normed:  # what each gate reads of the pass before (loop_reads.py)
                with drawn_as("loop-readers"):
                    self.loop_readers = nn.ModuleList(Reader(config.d_model, config.loop_blocks, config.loop_normed)
                                                      for _ in range(gates))
        if config.loop_reads:  # each looped sublayer's read of the pass before, shared by every pass
            with drawn_as("loop-reads"):
                self.loop_reads = nn.ModuleList(
                    LoopRead(config.d_model, config.loop_reads, config.loop_blocks, config.loop_normed)
                    for _ in range(2 * K))
        if config.loop_transition == "local":  # HelixLoop Local pass-exit transition block per pass
            with drawn_as("loop-transitions"):
                self.loop_transitions = nn.ModuleList(HelixLocal(config.d_model) for _ in range(config.most_passes))
        self.loop_clr = None
        if config.loop_clr:  # OmegaLoop Cross-Loop Residual: shared pre-core RMSNorm
            with drawn_as("loop-clr"):
                self.loop_clr = CrossLoopResidual(config.d_model)
        self.loop_fern = None
        if config.loop_fern_anchor:  # FERN Zero-Homogeneous State Anchor
            with drawn_as("loop-fern"):
                self.loop_fern = FernAnchor(config.d_model)
        self.loop_srp = None
        if config.loop_srp:  # OmegaLoop Shift-Residual Parallel: shared input RMSNorm + Tail(1)
            with drawn_as("loop-srp"):
                self.loop_srp = ShiftResidualParallel(config.d_model, config.most_passes)
        self.loop_connection = None
        if config.loop_connection:  # Loop Connections (LT-LC): learned signed per-layer scalar alpha_j^(t)
            with drawn_as("loop-connection"):
                self.loop_connection = LoopConnection(K, config.most_passes)
        if config.loop_draw is not None or config.loop_schedule is not None:  # training's updates so far, whose
            # number gives each one's passes
            self.register_buffer("loop_updates", torch.zeros((), dtype=torch.long))
        if config.loop_halt:  # whether each token goes on to another pass; its bias starts at the prior's
            with drawn_as("loop-router"):
                self.loop_router = Router(config.d_model)
            nn.init.constant_(self.loop_router.linear.bias, math.log((1 - config.loop_halt_prior) / config.loop_halt_prior))
        if config.latent_steps:  # whether each token goes on to its next latent step
            with drawn_as("latent-router"):
                self.latent_router = Router(config.d_model)
        self.final_norm = output_norm(config)
        with drawn_as("head"):
            self.head = Head(config.d_model, config.vocab_size, config.logit_cap, config.sigsoftmax,
                             config.head_facets)
        if config.table_bands:  # the rarer tokens' rows narrower: head.weight the table made of the bands (bands.py)
            with drawn_as("table-bands"):
                torch.nn.utils.parametrize.register_parametrization(self.head, "weight", Banded(config))
        with drawn_as("memory-head"):
            self.memory_head = MemoryHead(config) if config.memory_head else None
        self.store = Store(config) if config.store_orders else None  # buffers only, filled when it loads
        with drawn_as("embedding"):
            self.embedding = (TiedEmbedding(self.head, transfer.embedding_width(config)) if config.tied_tables
                              else nn.Embedding(config.vocab_size, config.d_model))
        with drawn_as("sentinels"):  # the rows of the ids beyond the vocabulary, drawn as nn.Embedding's are
            self.sentinels = nn.Embedding(config.sentinels, config.d_model) if config.sentinels else None
        with drawn_as("spelling"):
            self.spelling = Spelling(config) if config.spelling else None
        if config.spelling == "both":  # the vocabulary table itself is spelled: with tied tables, the head's rows too
            torch.nn.utils.parametrize.register_parametrization(self.head, "weight", Spelled(self.spelling))
        # the spelling added to what the layers read, unless the one shared table already carries it
        self.spells_input = config.spelling == "input" or (config.spelling == "both" and not config.tied_tables)
        with drawn_as("mtp"):
            self.mtp = MultiTokenPrediction(config)
        if config.future_summary:
            with drawn_as("future"):
                self.future = FutureSummary(config)
            if config.future_summary_idf:  # each token's weight in its loss, 1 until training sets them once
                self.register_buffer("summary_weights", torch.ones(config.vocab_size))  # (set_summary_weights)
                self.register_buffer("summary_weighed", torch.tensor(False))  # whether it has
        self.memory_scorer = None  # the window memory's scorer (window_memory.py), with ModelConfig.window_memory
        if config.window_memory:
            with drawn_as("memory-scorer"):
                self.memory_scorer = Scorer(config)
        # how a training pass reads the window memory (window_memory.Phase), set by the training method
        self.memory_phase = HARD
        # Engram's canonical id of each token id, from the vocabulary (engram.canonical_ids); saved with the weights
        self.register_buffer("canonical", torch.arange(config.vocab_size))
        self.recompute = False  # how training uses memory, not part of the model: see the module's docstring
        self.compiled = {}  # each module compile_training compiled: a plain dict, so no name of the weights changes
        self._graph_hooks = []  # compile_training's hooks on the parameters' gradients (_kept)
        self.graphs = None  # compile_training's recorded passes over whole windows (graphs.py)
        self.replayed = False  # whether the last forward pass replayed the recorded graphs (_kept)
        self.grown = config.grow_from is None  # a model with grow_from runs shallow_layers until it grows (grow)
        self.read_graphs = ReadGraphs()  # extend's readings recorded as CUDA graphs (read_graphs.py); None: none
        self.merges = None  # the vocabulary's merges, for its rows made from their parts (set_merges, table_parts.py)
        self.tied_rows = None  # table_parts.Parts while the rows from some id on are made from the rows before it
        with drawn_as("feedback"):
            self.feedback = Feedback(config.d_model, config.feedback_mode) if config.feedback else None
        transfer.start(self, config, self.optimizer_roles())  # the starts as the parametrization scales them
        if config.rebalance:  # the factors pinned before training, as after every update (rebalance.py)
            rebalance.rebalance(self)

    def _depth_memory(self, config, branch):
        """Linear Depth Memory (ModelConfig.depth_memory, depth_memory.py) where
        Attention Residuals would be, under the same attribute names."""
        def make(sublayers):
            return DepthMemory(config.d_model, sublayers, config.depth_memory, config.depth_memory_groups,
                               config.depth_memory_key_dim, config.depth_memory_hidden, config.depth_memory_forget,
                               config.depth_memory_weight, branch=branch)

        L, K, P, S = config.n_layer, config.looped_layers, config.loop_from, config.loop_groups
        if config.branches > 1:
            BP, B = config.branch_from, config.branch_layers
            self.residuals = make(2 * B)
            self.branch_residuals = nn.ModuleList(make(2 * B) for _ in range(config.branches - 1))
            if BP:
                with drawn_as("prelude"):
                    self.prelude_residuals = make(2 * BP)
            if BP + B < L:
                with drawn_as("coda"):
                    self.coda_residuals = make(2 * (L - BP - B))
            return
        B = K // S
        self.residuals = make(2 * B)
        if S > 1:
            self.group_residuals = nn.ModuleList(make(2 * B) for _ in range(S - 1))
        if P + K < L:
            with drawn_as("coda"):
                self.coda_residuals = make(2 * (L - P - K))
        if P:
            with drawn_as("prelude"):
                self.prelude_residuals = make(2 * P)
        if config.loop_own_mix:
            with drawn_as("passes"):
                self.pass_residuals = nn.ModuleList(make(2 * B) for _ in range(S * (config.most_passes - 1)))

    def _multigate(self, config):
        """Multi-Gate Residuals (ModelConfig.residual_streams, multigate.py) where Attention Residuals would be,
        under the same names: the loop's (every layer, without loop_layers), the coda's and the prelude's, and
        with loop_own_mix each later pass's own. With loop_streams, the prelude and the loop hand their streams
        on, and the loop and the coda start from them."""
        D, n, L, K, P, S = (config.d_model, config.residual_streams, config.n_layer, config.looped_layers,
                            config.loop_from, config.loop_groups)
        handed, B = config.loop_streams, K // S
        self.residuals = MultiGate(D, 2 * B, n, given=handed, hands=handed)
        if S > 1:
            self.group_residuals = nn.ModuleList(MultiGate(D, 2 * B, n) for _ in range(S - 1))
        if P + K < L:
            with drawn_as("coda"):
                self.coda_residuals = MultiGate(D, 2 * (L - P - K), n, given=handed)
        if P:
            with drawn_as("prelude"):
                self.prelude_residuals = MultiGate(D, 2 * P, n, hands=handed)
        if config.loop_own_mix:
            with drawn_as("passes"):
                self.pass_residuals = nn.ModuleList(MultiGate(D, 2 * B, n, given=handed, hands=handed)
                                                    for _ in range(S * (config.most_passes - 1)))

    def _branch_residuals(self, config, branch):
        """The sums of Attention Residuals of a model with branches: the
        prelude's (prelude_residuals) and each branch's (residuals for the
        first, branch_residuals for the others) end with their output's,
        the coda's (coda_residuals) with the head's; the groups cut where
        each part ends, every branch cut as the first."""
        D, L, P, B = config.d_model, config.n_layer, config.branch_from, config.branch_layers
        ends = group_ends(2 * L, config.residual_groups)
        own = ends[2 * P:2 * (P + B) - 1] + (True,)
        self.residuals = Residuals(D, 2 * B, ends=own, branch=branch)
        self.branch_residuals = nn.ModuleList(Residuals(D, 2 * B, ends=own, branch=branch)
                                              for _ in range(config.branches - 1))
        if P:
            with drawn_as("prelude"):
                self.prelude_residuals = Residuals(D, 2 * P, ends=ends[:2 * P - 1] + (True,), branch=branch)
        if P + B < L:
            with drawn_as("coda"):
                self.coda_residuals = Residuals(D, 2 * (L - P - B), ends=ends[2 * (P + B):], branch=branch)

    def every_layer(self):
        """Every Layer of the model: self.layers in order, then the layers
        of each branch after the first (ModelConfig.branches)."""
        yield from self.layers
        for layers in getattr(self, "branches", ()):
            yield from layers

    def train(self, mode=True):
        """nn.Module's; going back to training drops extend's recordings
        and the memory they hold, which training then has."""
        if mode and self.read_graphs is not None and self.read_graphs.plans:
            self.read_graphs = ReadGraphs()
        return super().train(mode)

    def compile_training(self, on=True):
        """Whether training passes over whole windows run through
        torch.compile from here on (see the module's docstring)."""
        self.compiled, self.graphs = {}, None
        for hook in self._graph_hooks:
            hook.remove()
        self._graph_hooks = []
        if on:
            torch._dynamo.config.recompile_limit = COMPILED_FORMS
            self._graph_hooks = [p.register_hook(partial(_kept, self, p)) for p in self.parameters()
                                 if p.requires_grad]
            self.compiled = {self.mtp: torch.compile(self.mtp, dynamic=False)}
            if self.config.future_summary:
                self.compiled[self.future] = torch.compile(self.future, dynamic=False)
            for layer in self.every_layer():  # a window layer with a window memory decides as it reads: run as it comes
                remembers = getattr(layer.attention, "slot_keys", None) is not None
                self.compiled[layer] = (layer.attend if remembers else torch.compile(layer.attend, dynamic=False),
                                        torch.compile(layer.feed, dynamic=False))
            # a window memory decides as it reads, and Parallax's probe runs in a PyTorch form that waits for the
            # GPU: neither can be recorded; the forget gate runs that form too with the TileLang kernels, and its
            # recording through the Triton kernels was never checked
            # the loop's reads and anchor were never recorded either, and a drawn number of passes changes the pass
            reads = any(getattr(self.config, name) for name in ("loop_reads", "loop_blocks", "loop_normed",
                                                                "loop_anchor")) or self.config.loop_draw is not None \
                or self.config.loop_schedule is not None
            self.graphs = (None if self.config.window_memory or self.config.parallax or self.config.forget_gate
                           or self.config.depth_memory != "none" or self.config.loop_groups > 1
                           or self.config.loop_lora or self.config.delta_loop or self.config.loop_tbptt
                           or self.config.loop_transition != "none" or self.config.loop_mixture >= 2
                           or self.config.loop_mixture_coda != "each" or self.config.loop_own_router
                           or self.config.loop_clr or self.config.loop_fern_anchor or self.config.loop_srp
                           or self.config.loop_connection
                           or self.config.feedback_mode != "single" or self.config.feedback_loss != "all"
                           or reads else WindowGraphs(self))

    def _whole(self, sequence):
        """Whether this pass is a training pass over whole windows, which runs compiled."""
        return sequence is WHOLE and self.training and torch.is_grad_enabled()

    def _running(self, module, sequence):
        """module as this pass runs it: compiled for a training pass over whole windows."""
        return self.compiled.get(module, module) if self._whole(sequence) else module

    def _sublayers(self, layer, sequence):
        """(attend, feed) of layer as this pass runs them."""
        return self.compiled.get(layer, (layer.attend, layer.feed)) if self._whole(sequence) else (layer.attend,
                                                                                                   layer.feed)

    def _embed(self, ids):
        """What the layers read of each token: its embedding, with its spelling when the model adds one there.
        Bags of tokens (B, T, s) give each bag the mean of its tokens' (forward's bags), summed in FP32 as
        Token-Superposition Training's code does; an entry of -100 counts for nothing in it. A sentinel, an id
        from vocab_size on (ModelConfig.sentinels), reads its own row instead."""
        if ids.dim() == 3:
            present = ids != IGNORED
            kept = ids.clamp(min=0)
            each = self._embed(kept.flatten(1)).unflatten(1, kept.shape[1:])
            summed = (each.float() * present[..., None]).sum(-2)
            return (summed / present.sum(-1, keepdim=True).clamp(min=1)).to(each.dtype)
        if self.sentinels is not None:
            vocab = self.config.vocab_size
            beyond = ids >= vocab
            embedding = self.embedding(ids.masked_fill(beyond, 0))
            rows = self.sentinels((ids - vocab).clamp(min=0)).to(embedding.dtype)
            return torch.where(beyond[..., None], rows, embedding)  # no spelling: the config refuses it with sentinels
        embedding = self.embedding(ids)
        return embedding + self.spelling(ids).to(embedding.dtype) if self.spells_input else embedding

    def _canonical(self, ids):
        """Engram's canonical id of each token id; a sentinel's is 0, which
        nothing reads (the config refuses Engram and the memory head with
        sentinels)."""
        if self.sentinels is not None:
            ids = ids.masked_fill(ids >= self.config.vocab_size, 0)
        return self.canonical[ids]

    def set_spelling(self, grams: torch.Tensor):
        """Each token's hashed byte n-grams (spelling.spelling_grams), from the vocabulary."""
        self.spelling.grams.copy_(grams)

    def set_summary_weights(self, weights: torch.Tensor):
        """Each token's weight (vocab_size,) in Future Summary Prediction's
        loss (ModelConfig.future_summary_idf), saved with the weights, as
        is that they are set (summary_weighed)."""
        self.summary_weights.copy_(weights)
        self.summary_weighed.fill_(True)

    def set_canonical_ids(self, ids: torch.Tensor, starts: torch.Tensor | None = None):
        """Engram's canonical id of each token id, and with engram_word whether each starts a word
        (engram.canonical_ids, engram.word_starts)."""
        self.canonical.copy_(ids)
        for grams in [layer.engram for layer in self.every_layer()] + [self.memory_head]:
            if grams is not None and grams.word:
                if starts is None:
                    raise ValueError("engram_word needs the vocabulary's word starts (engram.word_starts)")
                grams.starts.copy_(starts)

    def set_merges(self, merges):
        """The vocabulary's merges, (left, right) pairs, merge i making token
        513 + i: what start_table_from_parts and tie_table read."""
        self.merges = [tuple(int(part) for part in merge) for merge in merges]

    def _head_table(self) -> torch.nn.Parameter:
        """The output head's own parameter: its weight, or what a
        parametrization (the spelling, the bands) makes its weight from."""
        parametrized = torch.nn.utils.parametrize.is_parametrized(self.head, "weight")
        return self.head.parametrizations.weight.original if parametrized else self.head.weight

    def band_rows(self) -> list[torch.nn.Parameter]:
        """The rows of the table's bands after the first (bands.py), none without table_bands."""
        return list(self.head.parametrizations.weight[0].rows) if self.config.table_bands else []

    def tables(self) -> list[torch.nn.Parameter]:
        """The vocabulary's tables, each (vocab_size, d_model): the output
        head's and the embedding's, once when they are tied."""
        if self.config.table_bands:
            raise ValueError("table_bands: the rarer rows are narrower than the table, and the rows made from their "
                             "parts (table_parts) need every row of the table's width")
        head = self._head_table()
        return [head] if self.config.tied_tables else [head, self.embedding.weight]

    def _merges(self):
        if self.merges is None:
            raise ValueError("the vocabulary's rows made from their parts need its merges (set_merges)")
        return self.merges

    def start_table_from_parts(self):
        """Each learned row of the tables turned toward its parts' rows
        (table_parts.start_from_parts)."""
        for table in self.tables():
            table_parts.start_from_parts(table, self._merges())

    def tie_table(self, free: int):
        """The rows from free on made from the first free (table_parts.Parts)
        until free_table: made at once, and again after every update."""
        self.tied_rows = table_parts.Parts(self.tables(), self._merges(), free)

    def free_table(self):
        """Every row of the tables free again, each as it stands."""
        self.tied_rows = None

    def before_update(self):
        """Before each optimizer step: the gradients of the rows made from
        their parts given to the rows they are made from (tie_table)."""
        if self.tied_rows is not None:
            self.tied_rows.fold()

    def forward(self, idx, next_tokens=None, *, record: Routes | None = None, replay: Routes | None = None,
                sequence=None, features=(), targets=None, by_pass=False, head_input=False, mix=None,
                feedback_passes=1, jitter=0.0, prefixes=None, pass_targets=None):
        """(B, T) token ids -> (B, T, vocab_size) next-token scores. With
        next_tokens, the (B, T) tokens that follow idx, also returns the
        multi-token prediction block's scores for the token after each next
        token. Returns the scores alone, or the tuple (scores, [mtp scores],
        [features]) of what was asked. With targets, a pair (tokens, tokens
        after next) of (B, t) token ids, which needs next_tokens, no scores
        come back: the tuple starts instead with two cross-entropies summed
        over the tokens (the next-token scores against the first, the
        multi-token prediction scores of the first t positions against the
        second), computed CHUNK tokens at a time so that the scores of all
        the tokens are never held at once (a fused kernel, or the backward
        pass computing each chunk's scores again; see _summed). targets may
        also be (tokens,) alone, with or without next_tokens: the tuple then
        starts with the next-token cross-entropy alone, and the multi-token
        prediction block does not run. With a model that has
        Future Summary Prediction's head (config.future_summary), targets may
        hold a third tensor, (B, t, k) bags of token ids (bag.py), each
        place's tokens 2 to tau places later: the tuple then holds after the
        two cross-entropies that head's bag loss, summed over the places
        whose bag holds a token (_bag_summed). With targets, mix may be a pair
        (weights, shares) of (B, t) FP32 tensors: each next-token cross-
        entropy ce is then read as -log((1 - w) e^-ce + w s), the model's
        probability of its target mixed with another distribution's
        probability s of it at weight w (a counted store's, the training
        method's), through the plain chunks of _summed rather than the
        fused kernel; w = 0 gives ce. The multi-token prediction loss stays
        the model's own. With record
        or replay (B = 1), the routed layers record their choices into it,
        or route as it holds. sequence: where idx sits in a longer window
        (carried, split), the whole window when None. features: layer
        numbers (from 1) whose hidden states come back side by side, (B, T,
        len(features) * d_model), what a drafter reads (drafter.py): a
        layer's hidden state is the input Attention Residuals gives the next
        layer's attention, and the last layer's is the output head's
        input.

        The next-token cross-entropy of a model whose loop_losses weigh
        several passes (ModelConfig.pass_weights; Mixture-of-Loops' loop
        forcing) is the weighted sum of each such pass's, each read through
        the output head; the multi-token prediction block reads the last
        pass alone. With by_pass and targets, the tuple ends with each
        weighted pass's own summed next-token cross-entropy, (passes,), in
        order, detached. pass_targets, with targets: (n, B, t) token ids, one
        target for each of the n exits of the next-token cross-entropy (the
        weighted passes, in order; one for a model with a single exit), read
        in place of the first of targets for each exit alone: pass i is
        scored against pass_targets[i]. -100 counts for nothing. The
        multi-token prediction, the layers' and the bags' losses keep
        theirs.

        With head_input and no targets, the hidden states the output head
        reads (B, T, d_model) come back in place of the next-token scores:
        scores() gives their scores, the same as forward's, so that a loss
        may score only some of them, a few at a time.

        Bags (Token-Superposition Training, arXiv 2605.06546): idx may be
        (B, T, s), T bags of s tokens each, which the layers read as T
        places, each the mean of its tokens' embeddings, so a window of T
        bags runs as T tokens do (their positions are the bags'); next_tokens
        then holds bags too, and targets bags (B, t, s), each place's
        cross-entropy the mean over its bag's tokens (_summed). A -100 in a
        bag of next_tokens or of targets counts for nothing. The parts that
        read a token's id read each bag's last token's (_ids).

        With feedback_passes = k above 1, a model with latent feedback runs
        k passes (the module's docstring, _fed): the scores, features and
        multi-token prediction are the last pass's, and with targets the
        next-token cross-entropy is the first pass's plus the mean of the
        later passes'; by_pass then gives each pass's own. jitter: above 0,
        uniform noise in [-jitter, jitter] on each top state before it is
        fused, drawn from torch's generator of the device. prefixes: (k -
        1, B) integers, the leading tokens of each row that read their plain
        embedding in each later pass (at least 1); None: the first token
        alone. A window whole only (no sequence, or a carried place at its
        start with nothing carried), without routes."""
        sequence = WHOLE if sequence is None else sequence
        if feedback_passes != 1:
            self._check_feedback(feedback_passes, sequence, record, replay, prefixes)
        if targets is not None and next_tokens is None and len(targets) > 1:
            raise ValueError("targets after next need next_tokens")
        if pass_targets is not None and targets is None:
            raise ValueError("pass_targets are the exits' targets: they need targets")
        self.replayed = (targets is not None and len(targets) > 1 and self.graphs is not None and idx.is_cuda
                         and self._whole(sequence) and record is None and replay is None and not features
                         and not self.recompute and not self.config.loop_kv and mix is None
                         and not self.config.latent_steps and feedback_passes == 1 and pass_targets is None)
        if self.replayed:
            return self.graphs.losses(idx, next_tokens, targets, by_pass)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=idx.is_cuda):
            layered = self._layered(targets)
            hidden, found, exited = self._fed(idx, record, replay, sequence, tuple(features) + layered,
                                              targets is not None, feedback_passes, jitter, prefixes)
            found, states = self._apart(found, features, layered)
            tap(self, "hidden", hidden)
            if targets is None:
                read = self.final_norm(hidden)
                if head_input and self.memory_head is not None:
                    raise ValueError("head_input: a model with a memory head scores through its ids too (memory_head)")
                if head_input and self.store is not None:
                    raise ValueError("head_input: a model with a store scores through its ids too (store.py)")
                ids = _ids(idx)
                if head_input:
                    outputs = [read]
                elif self.config.loop_mixture >= 2 and exited is not None and len(exited) >= 2:
                    outputs = [self._stored(self._mixture_scores(exited, ids, sequence), ids, sequence)]
                else:
                    outputs = [self._stored(self.head(read).float() + self._memory(ids, sequence), ids, sequence)]
                if next_tokens is not None:
                    mtp = self._running(self.mtp, sequence)
                    outputs.append(self.head(mtp(hidden, self._embed(next_tokens), sequence)).float())
            else:
                outputs = list(self._sums(hidden, next_tokens, targets, sequence, exited, by_pass,
                                          self._code(_ids(idx), sequence), states, mix, pass_targets))
            if features:
                outputs.append(found)
            return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def scores(self, hidden):
        """The next-token scores (..., vocab_size), in FP32, of hidden states
        the output head reads (forward's head_input), in forward's
        autocast."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
            return self.head(hidden).float()

    def losses(self, idx, next_tokens, targets, record=None, replay=None, sequence=WHOLE, by_pass=False):
        """forward's summed cross-entropies, computed as they are (no
        recorded graph): what a recorded pass records (graphs.py)."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=idx.is_cuda):
            layered = self._layered(targets)
            hidden, found, exited = self._hidden(idx, record, replay, sequence, layered, True)
            _, states = self._apart(found, (), layered)
            return self._sums(hidden, next_tokens, targets, sequence, exited, by_pass,
                              self._code(_ids(idx), sequence), states)

    def _layered(self, targets):
        """The layers before the last whose hidden states the training loss
        reads too (ModelConfig.layer_losses): every one of them when a
        training loss is asked (targets with the tokens after next), none
        otherwise, so that a validation loss is the last layer's alone."""
        if self.config.layer_losses and targets is not None and len(targets) > 1:
            return tuple(range(1, len(self.layers)))
        return ()

    def _apart(self, found, features, layered):
        """(the features' hidden states side by side, or None; the layered
        layers' hidden states, one (B, T, d_model) each): _hidden's found,
        which holds the features' then the layered layers'."""
        if not layered:
            return found, ()
        D = self.config.d_model
        asked = found[..., :len(features) * D] if features else None
        return asked, found[..., len(features) * D:].split(D, -1)

    def _code(self, idx, sequence):
        """The memory head's code of idx at its place (engram.MemoryHead), or None without a memory head."""
        return None if self.memory_head is None else self.memory_head.code(self._canonical(idx), sequence)

    def _memory(self, idx, sequence):
        """The scores the memory head adds for idx at its place, or 0 without a memory head."""
        return 0 if self.memory_head is None else self.memory_head.scores(self._code(idx, sequence))

    def _sums(self, hidden, next_tokens, targets, sequence, exited, by_pass, code=None, states=(), mix=None,
              pass_targets=None):
        """The summed cross-entropies from the final hidden states and the
        exits (_hidden), inside forward's autocast: the next-token one, then
        the multi-token prediction one unless targets is (tokens,), then
        with by_pass each weighted pass's next-token one. code: the memory
        head's (_code), which the next-token scores add. states: the hidden
        states of the layers before the last (_layered), whose next-token
        cross-entropies the next-token one adds at the weight
        ModelConfig.layer_losses. With bags in targets (forward's), Future
        Summary Prediction's loss after the multi-token prediction one. mix: forward's, applied to each pass's
        next-token cross-entropy, not to the layers' nor the multi-token
        prediction one. pass_targets: forward's, each exit's own target in
        place of targets[0]."""
        if pass_targets is not None:
            if isinstance(exited, Pondering):
                raise ValueError("pass_targets: a halting loop's passes are mixed into one output")
            if isinstance(exited, Thoughts):
                raise ValueError("pass_targets: a latent model's steps are not passes with a loss each")
            if len(pass_targets) != (1 if exited is None else len(exited)):
                raise ValueError(f"pass_targets gives one target per exit of the next-token loss: "
                                 f"{1 if exited is None else len(exited)}, not {len(pass_targets)}")
        if len(targets) > 1:
            ahead = self._running(self.mtp, sequence)(hidden, self._embed(next_tokens), sequence)
        if exited is None or isinstance(exited, (Thoughts, Pondering)):
            each = [self._summed(self.final_norm(hidden), targets[0] if pass_targets is None else pass_targets[0],
                                 code, mix)]
            found = [each[0]]
            if isinstance(exited, Thoughts) and len(targets) > 1:  # the training loss: the halting penalty too
                found[0] = found[0] + self._halting(exited, targets[0])
            if isinstance(exited, Pondering) and (len(targets) > 1 or self.training):  # the training loss alone
                found[0] = found[0] + penalty(exited.gates, self.config.loop_halt_prior, self.config.loop_halt_weight)
        elif self.config.loop_mixture >= 2:
            normed = [self.final_norm(h) for h in exited]
            found = [self._mixture_summed(normed, targets[0], code, mix)]
            if by_pass:
                with torch.no_grad():
                    each = [self._summed(h, targets[0], code, mix) for h in normed]
            else:
                each = []
        else:  # a loop KV model's exits come through the final norm already, as its passes read them (_recalled)
            weights = self._exit_weights(len(exited))
            each = []
            for i, (weight, exit) in enumerate(zip(weights, exited)):
                tgt = targets[0] if pass_targets is None else pass_targets[i]
                inp = exit if self.config.loop_kv else self.final_norm(exit)
                if weight == 0.0:
                    if by_pass:
                        with torch.no_grad():
                            each.append(self._summed(inp, tgt, code, mix))
                    else:
                        each.append(hidden.new_zeros(()))
                else:
                    each.append(self._summed(inp, tgt, code, mix))
            found = [sum(weight * one for weight, one in zip(weights, each) if weight > 0)]
        if states:
            found[0] = found[0] + self.config.layer_losses * sum(
                self._summed(self.final_norm(state.to(hidden.dtype)), targets[0], code) for state in states)
        if len(targets) > 1:
            found.append(self._summed(ahead[:, :targets[1].shape[1]], targets[1]))
        if len(targets) > 2:
            summary = self._running(self.future, sequence)(hidden, sequence)
            found.append(self._bag_summed(summary[:, :targets[2].shape[1]], targets[2]))
        if by_pass:
            found.append(torch.stack([torch.as_tensor(one).detach().float() for one in each]))
        return tuple(found)

    def _bag_summed(self, hidden, bags):
        """Future Summary Prediction's loss: the summary head's hidden states
        (B, t, d_model) through the output head's table plus its bias,
        against bags (B, t, k), summed (bag.bag_loss, each token weighed by
        summary_weights under future_summary_idf), MIX_CHUNK places at a
        time: with gradients each chunk is a checkpoint, which keeps only
        its hidden states and computes its scores again in the backward
        pass, so that the scores of every place are never held at once."""
        if not hasattr(self, "future"):
            raise ValueError("bags of coming tokens need Future Summary Prediction's head (config.future_summary)")
        hidden, bags = hidden.reshape(-1, hidden.shape[-1]), bags.reshape(-1, bags.shape[-1])
        weights = getattr(self, "summary_weights", None)
        grads, total = torch.is_grad_enabled(), 0
        for a in range(0, len(bags), MIX_CHUNK):
            args = (self.head, self.future.bias, hidden[a:a + MIX_CHUNK], bags[a:a + MIX_CHUNK], weights)
            total = total + (checkpoint(_bag_chunk, *args, use_reentrant=False) if grads else _bag_chunk(*args))
        return total

    def _halting(self, thoughts, targets):
        """The correctness-aware halting penalty of the latent steps
        (latent.py; the paper's Eq. 10), summed over the tokens:
        latent_weight x sum_k g^(k) sg(p^(k))^latent_power over every step
        but the last, p^(k) the probability the head gives the target from
        that step's output alone (without the memory head or a store)."""
        config = self.config
        total = 0
        for h, g in zip(thoughts.states, thoughts.gates):
            with torch.no_grad():
                p = self._target_probability(self.final_norm(h), targets)
            total = total + (g * p.pow(config.latent_power)).sum()
        return config.latent_weight * total

    def _target_probability(self, hidden, targets):
        """The head's probability of each target (B, t), FP32, CHUNK tokens at a time, without gradients."""
        flat, wanted = hidden.reshape(-1, hidden.shape[-1]), targets.reshape(-1)
        found = [torch.exp(-F.cross_entropy(self.head(flat[a:a + CHUNK]).float(), wanted[a:a + CHUNK],
                                            reduction="none")) for a in range(0, len(wanted), CHUNK)]
        return torch.cat(found).view(targets.shape)

    def _exit_weights(self, n):
        """The weight of each of n exits in the next-token cross-entropy:
        those of the passes ModelConfig.pass_weights weighs; with latent
        feedback, 1 for the first pass and 1 / (n - 1) for each later one
        (or 0 for pass 1 and 1 / (n - 1) for passes k >= 2 under
        feedback_loss == 'later')."""
        if self.config.feedback:
            if self.config.feedback_loss == "later" and n > 1:
                return (0.0,) + (1 / (n - 1),) * (n - 1)
            return (1.0,) + (1 / (n - 1),) * (n - 1)
        return [weight for weight in self.config.pass_weights if weight > 0]

    def _mixture_scores(self, exited, ids, sequence):
        """Log-probabilities of the uniform probability mixture over exited
        hidden states (Polyphase Eq. 5, arXiv 2612.39608)."""
        mem = self._memory(ids, sequence)
        log_probs = [F.log_softmax(self.head(self.final_norm(h)).float() + mem, -1) for h in exited]
        return torch.logsumexp(torch.stack(log_probs, 0), 0) - math.log(len(log_probs))

    def _mixture_summed(self, hiddens, targets, code=None, mix=None):
        """Chunked sequential probability mixture NLL over trailing passes'
        normed hidden states (Polyphase Eq. 5)."""
        if targets.dim() == 3:
            if mix is not None:
                raise ValueError("mix: a next-token loss of tokens, not of bags")
            s = targets.shape[-1]
            return sum(self._mixture_summed(hiddens, targets[..., i], code) for i in range(s)) / s
        flats = [h.reshape(-1, h.shape[-1]) for h in hiddens]
        targets = targets.reshape(-1)
        weights = shares = None
        if mix is not None:
            weights, shares = (one.reshape(-1).float() for one in mix)
        code = None if code is None else code[:, :len(targets) // code.shape[0]].reshape(len(targets), -1)
        grads, total = torch.is_grad_enabled(), 0
        if grads and flats[0].is_cuda and self.head.n_facets == 1 and code is None and mix is None and (fused := _fused_mixture()):
            # reuse head_loss.mixture_loss with uniform log-prior -log(K): exact Polyphase Eq. 5
            # in one fused Triton pass per chunk with zero checkpoint recomputation
            facets = torch.stack(flats, dim=1)
            prior = flats[0].new_full((len(targets), len(flats)), -math.log(len(flats)), dtype=torch.float32)
            dtype = compute_dtype(flats[0])
            with torch.autocast("cuda", enabled=False):
                return fused(facets.to(dtype), prior, targets, self.head.weight,
                             max(1, CHUNK // len(flats)), self.head.cap, self.head.sigsoftmax)
        for a in range(0, len(targets), MIX_CHUNK):
            b = a + MIX_CHUNK
            args = (self.head, targets[a:b],
                    self.memory_head if code is not None else None,
                    code[a:b] if code is not None else None,
                    weights[a:b] if weights is not None else None,
                    shares[a:b] if shares is not None else None,
                    *(f[a:b] for f in flats))
            total = total + (checkpoint(_mixture_chunk_loss, *args, use_reentrant=False) if grads
                             else _mixture_chunk_loss(*args))
        return total

    def _summed(self, hidden, targets, code=None, mix=None):
        """The cross-entropy of the head's scores for hidden (B, t, d_model)
        against targets (B, t), summed, CHUNK tokens at a time. With
        gradients on a GPU where Triton imports, the fused head and loss
        (head_loss.py) does it, one call over every chunk: the gradients come
        out of its forward pass, and the head weight is cast once to the
        autocast dtype (the hidden states' without autocast), so that each
        chunk's gradient is one product in that dtype and the chunks' add up
        in one FP32 sum, the FP32 parameter's gradient. Otherwise, with
        gradients, each chunk is a checkpoint: it keeps only its hidden
        states, and the backward pass computes its
        scores again, in the same autocast, through the one head weight,
        whose gradient adds up over the chunks. A chunk holds only the head
        and the loss: no routing, statistic or random draw runs twice.
        mix (forward's) takes the plain chunks, each chunk's cross-entropies
        mixed before they are summed (_chunk_loss). targets (B, t, s), bags
        (forward's), give the mean over the bag's s places of each place's
        summed cross-entropy, its -100 entries counting for nothing: Token-
        Superposition Training's multi-hot cross-entropy, uniform weights, the
        log s it drops left out (arXiv 2605.06546, Eq. 3)."""
        if targets.dim() == 3:
            if mix is not None:
                raise ValueError("mix: a next-token loss of tokens, not of bags")
            s = targets.shape[-1]
            return sum(self._summed(hidden, targets[..., i], code) for i in range(s)) / s
        hidden, targets = hidden.reshape(-1, hidden.shape[-1]), targets.reshape(-1)
        if mix is not None:
            weights, shares = (one.reshape(-1).float() for one in mix)
        code = None if code is None else code[:, :len(targets) // code.shape[0]].reshape(len(targets), -1)
        grads = torch.is_grad_enabled()
        total = 0
        if mix is not None:
            for a in range(0, len(targets), MIX_CHUNK):
                b = a + MIX_CHUNK
                args = (self.head, hidden[a:b], targets[a:b],
                        *((self.memory_head, code[a:b]) if code is not None else (None, None)),
                        weights[a:b], shares[a:b])
                total = total + (checkpoint(_chunk_loss, *args, use_reentrant=False) if grads else _chunk_loss(*args))
            return total
        if grads and hidden.is_cuda and self.head.n_facets > 1 and code is None and (fused := _fused_loss()):
            # the mixture's facets and log-weights by autograd, their loss and its gradients fused, a chunk
            # holding CHUNK rows of scores
            facets, prior = self.head.mixed(hidden)
            dtype = compute_dtype(hidden)
            with torch.autocast("cuda", enabled=False):
                return _fused_mixture()(facets.to(dtype), prior, targets, self.head.weight,
                                        max(1, CHUNK // self.head.n_facets), self.head.cap, self.head.sigsoftmax)
        plain = self.head.n_facets == 1 and not self.head.cap and not self.head.sigsoftmax
        if grads and hidden.is_cuda and plain and code is not None and (fused := _fused_loss()):
            # the memory head's scores add to the head's: one product of the hidden state and the code side by
            # side with the two tables side by side, through the fused head and loss
            dtype = compute_dtype(hidden)
            together = torch.cat([hidden.to(dtype), code.to(dtype)], -1)
            weight = torch.cat([self.head.weight, self.memory_head.out.weight.to(self.head.weight.dtype)], 1)
            with torch.autocast("cuda", enabled=False):
                return fused(together, targets, weight, CHUNK, 0.0, False)
        if grads and hidden.is_cuda and self.head.n_facets == 1 and code is None and (fused := _fused_loss()):
            # the fused head and loss, which computes the gradients inside its forward pass: only with
            # gradients, and outside autocast so that its matrix products keep the dtypes given here. A chunk's
            # weight gradient is one product in the autocast dtype, as autocast gives any weight's; one product
            # over every chunk in FP32 would be several times slower
            dtype = compute_dtype(hidden)
            with torch.autocast("cuda", enabled=False):
                return fused(hidden.to(dtype), targets, self.head.weight, CHUNK, self.head.cap, self.head.sigsoftmax)
        for a in range(0, len(targets), CHUNK):
            args = (self.head, hidden[a:a + CHUNK], targets[a:a + CHUNK])
            if code is not None:
                args += (self.memory_head, code[a:a + CHUNK])
            total = total + (checkpoint(_chunk_loss, *args, use_reentrant=False) if grads else _chunk_loss(*args))
        return total

    def _hidden(self, idx, record, replay, sequence, features, exits=False, source=None):
        """(the final hidden states, the features' hidden states side by
        side or None, the exits) of idx at its place, inside forward's
        autocast: every pass of the loop in turn, each from the one before's
        output. The exits, with exits when more than the last pass has a
        weight in the next-token loss (ModelConfig.pass_weights): what the
        output head would read after each pass that has one, in order, the
        last pass's the final hidden states; None otherwise. source: what
        the layers read in place of the embeddings (B, T, d_model), latent
        feedback's fused inputs; the embeddings stay In-Place TTT's targets
        and the rows token matching reads."""
        if self.config.loop_kv:
            return self._recalled(idx, record, replay, sequence, features, exits)
        if self.config.latent_steps:
            return self._thought(idx, record, replay, sequence, features, exits)
        if self.config.branches > 1:
            return self._branched(idx, record, replay, sequence, features)
        embedding = self._embed(idx)
        idx = _ids(idx)
        canonical = self._canonical(idx)
        retained = self._retain(idx, sequence)
        kept = {} if retained is None else {"retained": retained}  # a model without a window memory: none
        weights = self.config.pass_weights
        first, last, given, before = embedding if source is None else source, self._passes() - 1, None, {}
        mix_k = min(self.config.loop_mixture, last + 1) if self.config.loop_mixture >= 2 else 0
        mix_from = last + 1 - mix_k if mix_k else last + 1
        exited = [] if (mix_k >= 2 or (exits and sum(weight > 0 for weight in weights) > 1)) else None
        coda = self.config.loop_from + self.config.looped_layers < len(self.layers)
        halting, states, gates = self.config.loop_halt, [], []  # a halting loop's passes' outputs and gates
        made = None  # the prelude's handoff, which every pass starts with
        if self.config.loop_from:  # the prelude, once, whose output is the loop's first source, h0
            first, before, given, made = self._pass(embedding, idx, canonical, embedding, record, replay,
                                                    sequence.at(0), 0, features, prelude=True, **kept)
        if self.config.loop_anchor:  # every pass from h0 normalized (FERN)
            first = anchored(first)
        start, passes = first, self._reading()
        if passes is not None:
            kept["passes"] = passes
        tbptt = self.config.loop_tbptt if self.training and torch.is_grad_enabled() else 0
        grad_from = max(0, last + 1 - tbptt) if tbptt else 0

        def _detach_tree(obj):
            if torch.is_tensor(obj):
                return obj.detach()
            if isinstance(obj, tuple):
                return tuple(_detach_tree(x) for x in obj)
            if isinstance(obj, list):
                return [_detach_tree(x) for x in obj]
            if isinstance(obj, dict):
                return {k: _detach_tree(v) for k, v in obj.items()}
            return obj

        if self.config.loop_groups > 1:
            found = dict(before)
            bridge, handoff = given, made
            for g, numbers in enumerate(self.config.loop_group_ranges):
                start_g = first
                delta_cache = {} if self.config.delta_loop else None
                for loop in range(last + 1):
                    place = sequence.shared(loop == last) if self.config.loop_last_kv else sequence.at(loop)
                    res = self._group_residuals(g, loop)
                    no_grad_pass = loop < grad_from
                    if loop == grad_from and grad_from > 0:
                        first, start_g = _detach_tree(first), _detach_tree(start_g)
                        bridge, handoff = _detach_tree(bridge), _detach_tree(handoff)
                        delta_cache = _detach_tree(delta_cache)
                    with torch.set_grad_enabled(not no_grad_pass and torch.is_grad_enabled()):
                        out, found_g, next_bridge, next_handoff = self._pass(
                            first, idx, canonical, embedding, record, replay, place, loop,
                            features if loop == last else (), bridge, handoff=handoff,
                            part=(res, self._numbered(numbers)), delta_cache=delta_cache, **kept)
                        follows = self._decayed(out, start_g) if loop < last or self.config.decay_last_pass else out
                    if loop == last:
                        found.update(found_g)
                        bridge, handoff = next_bridge, next_handoff
                        first = follows if self.config.decay_last_pass else out
                    else:
                        first = follows
            hidden = first
            if coda:
                hidden, after, _, _ = self._pass(hidden, idx, canonical, embedding, record, replay,
                                                 sequence.shared(True) if self.config.loop_last_kv else sequence.at(last),
                                                 last, features, bridge, coda=True,
                                                 handoff=handoff, **kept)
                found.update(after)
            if len(self.layers) in features:
                found[len(self.layers)] = hidden.float()
            return hidden, torch.cat([found[number] for number in features], -1) if features else None, None
        delta_cache = {} if self.config.delta_loop else None
        lc_cache = {} if self.config.loop_connection else None
        s_prev = start if self.config.loop_transition == "local" else None
        clr_state = first if self.config.loop_clr else None
        clr_in = None
        srp_state = start if self.config.loop_srp else None
        for loop in range(last + 1):
            place = (sequence if not self.config.loops else
                     (sequence.shared(loop == last) if self.config.loop_last_kv else sequence.at(loop)))
            no_grad_pass = loop < grad_from
            if loop == grad_from and grad_from > 0:
                first, start = _detach_tree(first), _detach_tree(start)
                given, made = _detach_tree(given), _detach_tree(made)
                delta_cache = _detach_tree(delta_cache)
                lc_cache = _detach_tree(lc_cache)
                s_prev = _detach_tree(s_prev)
                clr_state = _detach_tree(clr_state)
                clr_in = None
                srp_state = _detach_tree(srp_state)
                if passes is not None:
                    passes.before = _detach_tree(passes.before)
                    passes.earlier = _detach_tree(passes.earlier)
            with torch.set_grad_enabled(not no_grad_pass and torch.is_grad_enabled()):
                if self.config.loop_clr:
                    core_in = self.loop_clr.norm(clr_state) if clr_in is None else clr_in
                elif self.config.loop_srp:
                    if loop == 0:
                        core_in = self.loop_srp.fuse(start)
                    else:
                        b_prev, has_prev = self.loop_srp.shift(sequence, loop - 1, srp_state)
                        core_in = self.loop_srp.fuse(start, b_prev, has_prev)
                else:
                    core_in = first
                tap(self, "pass_in", core_in)
                out, found, bridge, handoff = self._pass(core_in, idx, canonical, embedding, record, replay, place, loop,
                                                         features if loop == last else (), given, handoff=made,
                                                         delta_cache=delta_cache, lc_cache=lc_cache,
                                                         record_lc=(lc_cache is not None and loop < last), **kept)
                if self.config.loop_clr:
                    if loop < last and self.config.loop_transition == "none":
                        clr_state, clr_in = self.loop_clr.add_and_norm(clr_state, out)
                    else:
                        clr_state = (clr_state.float() + out.float()).to(out.dtype)
                        clr_in = None
                    out = clr_state
                elif self.config.loop_srp:
                    srp_state = (srp_state.float() + out.float()).to(out.dtype)
                    out = srp_state
                if self.config.loop_transition == "local":
                    out, g_r, u_r = self.loop_transitions[loop](s_prev, out - s_prev)
                    s_prev = out
                    if self.config.loop_clr:
                        clr_state = out
                    elif self.config.loop_srp:
                        srp_state = out
                    if passes is not None:
                        passes.revise(g_r, u_r)
                tap(self, "pass_out", out)
                sources = None if passes is None else passes.turn(out)
                found.update(before)
                follows = self._decayed(out, start) if loop < last or self.config.decay_last_pass else out
                hidden = follows if self.config.decay_last_pass else out  # what follows this pass
                weighed = exited is not None and (loop >= mix_from if mix_k >= 2 else weights[loop] > 0)
                if halting:  # each token's exit after this pass: the layers after the loop read the passes' mixture
                    states.append(hidden)
                    if loop < last:
                        gates.append(self.loop_router(out if out.dim() == 3 else out.mean(0)))
                        tap(self, "pass_halt", gates[-1])
                    else:
                        hidden = mixture(states, gates)
                run_coda = coda and (loop == last or (weighed and self.config.loop_mixture_coda == "each"))
                if run_coda:  # the layers after the loop, on the final pass (and earlier weighed passes under "each")
                    hidden, after, _, _ = self._pass(hidden, idx, canonical, embedding, record, replay, place, loop,
                                                     features if loop == last else (), bridge, coda=True,
                                                     handoff=handoff, **kept)
                    found.update(after)
                    read = hidden
                elif coda and wanted(self, "pass_read"):  # the coda again, for the tap alone
                    with unheard():
                        read = self._pass(hidden, idx, canonical, embedding, None, None, place, loop, (), bridge,
                                          coda=True, handoff=handoff, **kept)[0]
                else:
                    read = hidden
                tap(self, "pass_read", read)
                if weighed:
                    exited.append(hidden)
                if loop < last:
                    if self.config.loop_fern_anchor:
                        first = self.loop_fern(start, out)
                    elif self.config.loop_clr or self.config.loop_srp:
                        pass
                    elif self.config.loop_message:  # each pass after the first from h0 through a gate
                        first = self._message(loop, start, out, sources)
                    elif self.config.loop_anchor:  # the pass before reaches the next through the loop's reads alone
                        first = start
                    else:
                        first = follows
        if len(self.layers) in features:
            found[len(self.layers)] = hidden.float()
        if exited is not None and not isinstance(exited, (Thoughts, Pondering)):
            for number in features:
                if number < 0:
                    found[number] = exited[number - 1].float()
        if halting and exits:
            exited = Pondering(gates)
        return hidden, torch.cat([found[number] for number in features], -1) if features else None, exited

    def _passes(self):
        """How many passes the loop runs in this forward pass: in training
        with loop_draw, the number drawn for the update (loop_reads.draw),
        with loop_schedule the number it gives (loop_reads.scheduled), else
        loops + 1."""
        if self.training and self.config.loop_draw is not None:
            return draw(self.config.loop_draw, self.loop_updates.item())
        if self.training and self.config.loop_schedule is not None:
            return scheduled(self.config.loop_schedule, self.loop_updates.item())
        return self.config.loops + 1

    def _reading(self):
        """The reads across the passes of one forward pass (loop_reads.Passes),
        or None when nothing reads the pass before but its output."""
        if not (self.config.loop_reads or self.config.loop_blocks or self.config.loop_normed):
            return None
        reads = self.loop_reads if self.config.loop_reads else None
        return Passes(reads, self.config.loop_ends, self.config.loop_blocks, self.config.loop_history)

    def _message(self, loop, start, out, sources):
        """What the pass after pass `loop` starts from with loop_message: h0,
        start, through the pass's gate, which reads out or, with loop_blocks
        or loop_normed, its reader's message from the pass's sources."""
        k = 0 if self.config.loop_anchor else loop
        read = self.config.loop_blocks or self.config.loop_normed
        m = joined(self.loop_readers[k](sources), start, self.config.loop_normed) if read else out
        # with loop_streams, start holds n streams, and a message made of block sums reaches each of them alike
        return self.loop_gates[k](start, torch.broadcast_to(m, start.shape))

    def _check_feedback(self, passes, sequence, record, replay, prefixes):
        """ValueError when forward cannot run `passes` passes of latent feedback as asked."""
        if self.feedback is None:
            raise ValueError("feedback_passes: the model has no latent feedback (ModelConfig.feedback)")
        if passes < 1:
            raise ValueError(f"feedback_passes {passes}: at least 1")
        if not (sequence is WHOLE or (type(sequence) is Carried and sequence.start == 0 and not sequence.carried)):
            # a window whole, or a segment that starts it with nothing carried (a measure of memory's probe)
            raise ValueError("feedback passes run over whole windows: each pass reads the pass before at every "
                             "token, which a window in parts or split across processes does not hold")
        if record is not None or replay is not None:
            raise ValueError("feedback passes route each token once per pass: no routes recorded or replayed")
        if prefixes is not None and len(prefixes) != passes - 1:
            raise ValueError(f"prefixes gives each pass after the first its rows' plain tokens: {passes - 1} rows")

    def _top(self, hidden):
        """The top state latent feedback reads (B, T, D) of final hidden
        states: the final norm's output before its multiplier, an RMS near
        1 at every width (feedback.py)."""
        return nn.RMSNorm.forward(self.final_norm, hidden)

    def _fed(self, idx, record, replay, sequence, features, exits, passes, jitter, prefixes):
        """_hidden through `passes` passes of latent feedback (forward's
        feedback_passes, the module's docstring): the last pass's hidden
        states and features, and with exits every pass's hidden states in
        order; _hidden itself for one pass."""
        if passes == 1:
            plain_src = (self.feedback.plain_source(self._embed(idx))
                         if self.feedback is not None and self.config.feedback_mode == "asymmetric" else None)
            return self._hidden(idx, record, replay, sequence, features, exits, source=plain_src)
        embedding = self._embed(idx)
        positions = torch.arange(idx.shape[1], device=idx.device)
        hidden, found, _ = self._hidden(idx, None, None, sequence, (), source=self.feedback.plain_source(embedding))
        each = [hidden]
        for k in range(1, passes):
            top = self._top(hidden)
            if jitter:  # the paper's Eq. 13, its Listing 3: on the carried state before it is fused
                top = top + torch.empty_like(top).uniform_(-jitter, jitter)
            before = F.pad(top, (0, 0, 1, 0))[:, :-1]  # each token reads the token before's; the first, none
            plain = positions < 1 if prefixes is None else (
                positions < torch.as_tensor(prefixes[k - 1], device=idx.device).clamp(min=1)[:, None])
            hidden, found, _ = self._hidden(idx, None, None, sequence, features if k == passes - 1 else (),
                                            source=self.feedback(before, embedding, plain))
            each.append(hidden)
        return hidden, found, each if exits else None

    def _retain(self, idx, sequence):
        """The decisions of the window memory over idx at its place
        (window_memory.retain), or None without one: made once for every
        layer and every pass of the loop."""
        if self.memory_scorer is None:
            return None
        # a segment that starts the window with nothing carried is the whole window (a measure of memory's probe)
        whole = sequence is WHOLE or (type(sequence) is Carried and sequence.start == 0 and not sequence.carried)
        if isinstance(sequence, (Carried, Split)) and not whole:
            raise ValueError("window_memory trains on whole windows: no segments (--segment) and no split across "
                             "processes")
        grads = self.training and torch.is_grad_enabled()
        # the scorer reads each token's own row: its chunks of ids (E, chunks, CHUNK) are no bags (_embed)
        return retain(self.memory_scorer, idx, sequence,
                      lambda ids: self._embed(ids.flatten(1)).unflatten(1, ids.shape[1:]).detach(),
                      self.memory_phase if self.training else None, whole, grads)

    def _recalled(self, idx, record, replay, sequence, features, exits):
        """_hidden, for a loop KV model: every
        pass starts from the embedding, and each pass after the first reads
        the earlier tokens through the keys and values its window and exact
        layers make of z, the pass before's output through the final norm
        (what the output head reads). The exits are z of each weighed pass,
        through the final norm already: each is computed once, for the head
        and for the next pass; the last pass's z feeds no pass."""
        embedding = self._embed(idx)
        idx = _ids(idx)
        canonical = self._canonical(idx)
        weights, last = self.config.pass_weights, self.config.loops
        exited = [] if exits and sum(weight > 0 for weight in weights) > 1 else None
        memory = None
        for loop in range(last + 1):
            hidden, found, _, _ = self._pass(embedding, idx, canonical, embedding, record, replay,
                                             sequence.at(loop), loop, features if loop == last else (), memory=memory)
            weighed = exited is not None and weights[loop] > 0
            if loop < last or weighed:
                memory = self.final_norm(hidden)
            if weighed:
                exited.append(memory)
        if len(self.layers) in features:
            found[len(self.layers)] = hidden.float()
        return hidden, torch.cat([found[number] for number in features], -1) if features else None, exited

    def _thought(self, idx, record, replay, sequence, features, exits):
        """_hidden, for a model with latent steps (latent.py): each step a
        pass of every layer from the step before's output (the first from
        the embedding), at its own place (latent.Stepped), its routes kept
        under its number as a loop's passes are. The final hidden states
        are the mixture of the steps' outputs the router weighs; the
        features, the last step's layers' (the last layer's, that mixture).
        The exits, with exits: the steps' outputs and gates (latent.Thoughts)
        the halting penalty reads; None otherwise."""
        embedding = self._embed(idx)
        idx = _ids(idx)
        canonical = self._canonical(idx)
        last, tables = self.config.latent_steps, {}
        first, states, gates = embedding, [], []
        for step in range(last + 1):
            out, found, _, _ = self._pass(first, idx, canonical, embedding, record, replay,
                                          Stepped(sequence, step, tables), step, features if step == last else ())
            states.append(out)
            if step < last:
                gates.append(self.latent_router(out))
            first = out
        hidden = mixture(states, gates)
        if len(self.layers) in features:
            found[len(self.layers)] = hidden.float()
        found = torch.cat([found[number] for number in features], -1) if features else None
        return hidden, found, Thoughts(states, gates) if exits else None

    def latent_exits(self, idx, sequence=None):
        """Each token's probability of stopping after each latent step
        (K, B, T), FP32 (latent.exits): what the router decides, to read how
        many steps tokens take. None without latent steps."""
        if not self.config.latent_steps:
            return None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=idx.is_cuda):
            _, _, thoughts = self._thought(idx, None, None, WHOLE if sequence is None else sequence, (), True)
        return exits(thoughts.gates)

    def _branched(self, idx, record, replay, sequence, features):
        """_hidden, for a model with branches (ModelConfig.branches): the
        prelude once, from the embedding; each branch from the prelude's
        output; their outputs fused (Fusion); the coda once, from that. The
        features may name no layer inside the branches, whose hidden state
        is one per branch. No exits: one pass."""
        P, B, L = self.config.branch_from, self.config.branch_layers, len(self.layers)
        inside = [number for number in features if P < number < P + B]
        if inside:
            raise ValueError(f"features: the hidden states of layers {inside} are one per branch")
        embedding = self._embed(idx)
        idx = _ids(idx)
        canonical = self._canonical(idx)
        place = sequence.at(0)
        run = partial(self._pass, idx=idx, canonical=canonical, embedding=embedding, record=record, replay=replay,
                      sequence=place, loop=0, features=features)
        start, found, bridge = embedding, {}, None
        if P:
            start, found, bridge, _ = run(embedding, part=(self.prelude_residuals, self._numbered(range(1, P + 1))))
        outputs = []
        for k, part in enumerate(self._branch_parts()):
            out, mine, given, _ = run(start, bridge=bridge, part=part)
            if k == 0:  # the branches' input, the one hidden state they share, is the same in each
                found.update(mine)
                first_bridge = given
            outputs.append(out)
        hidden = self.fusion(outputs)
        if P + B < L:  # the bridge, made before the branches or at their input, is the same in each (ModelConfig)
            hidden, after, _, _ = run(hidden, bridge=first_bridge,
                                      part=(self.coda_residuals, self._numbered(range(P + B + 1, L + 1))))
            found.update(after)
        if L in features:
            found[L] = hidden.float()
        return hidden, torch.cat([found[number] for number in features], -1) if features else None, None

    def _numbered(self, numbers):
        """[(number, layer)] of self.layers for numbers (from 1)."""
        return [(number, self.layers[number - 1]) for number in numbers]

    def _branch_parts(self):
        """(sums of Attention Residuals, [(number, layer)]) of each branch, in order."""
        P, B = self.config.branch_from, self.config.branch_layers
        numbers = range(P + 1, P + B + 1)
        parts = [(self.residuals, self._numbered(numbers))]
        for residuals, layers in zip(self.branch_residuals, self.branches):
            parts.append((residuals, list(zip(numbers, layers))))
        return parts

    def _traverse(self, ids, place, features):
        """One pass of a loop KV model over ids at place, as generation reads
        each token: from the embedding, its layers
        reading the earlier tokens through the keys and values the cache
        holds and their own at each token; then what each layer's Memory
        makes of the pass's output goes into the cache for the later tokens.
        Returns (the final hidden states, them through the final norm, the
        features' hidden states side by side or None)."""
        canonical, embedding = self._canonical(ids), self._embed(ids)
        # these tokens' own rows of the keys and values made of the pass before are never read: zeros stand for them
        # until the pass's own output is remembered in their place
        hidden, found, _, _ = self._pass(embedding, ids, canonical, embedding, None, None, place, place.loop,
                                         features, memory=torch.zeros_like(embedding))
        z = self.final_norm(hidden)
        self._remember(z, place)
        if len(self.layers) in features:
            found[len(self.layers)] = hidden.float()
        return hidden, z, torch.cat([found[number] for number in features], -1) if features else None

    def _remember(self, z, place):
        """Puts what each window and exact layer's Memory makes of z (B, n,
        D), a pass's output through the final norm, into place, at its
        tokens: what the later tokens read of them."""
        positions = place.positions(z.shape[1], z.device)
        for layer in self.layers:
            if layer.kind == EXACT:
                place.everything(layer.attention, "memory", layer.attention.memory(z))
            elif layer.kind != SPARSE:
                place.before(layer.attention, "memory", layer.attention.memory(z, positions))

    def _decayed(self, out, start):
        """What follows a pass whose output is out, start the first pass's
        first source: out, or with loop_decay (Loopback's decay-only rule,
        its Eq. 13), start + loop_decay x (out - start), in FP32."""
        decay = self.config.loop_decay
        return out if decay is None else torch.lerp(start.float(), out.float(), decay).to(out.dtype)

    def _group_residuals(self, group: int, loop: int):
        """Residuals module for BRT group `group` (0-indexed) on pass `loop`."""
        if loop and self.config.loop_own_mix:
            return self.pass_residuals[group * (self.config.most_passes - 1) + loop - 1]
        return self.residuals if group == 0 else self.group_residuals[group - 1]

    def _pass(self, first, idx, canonical, embedding, record, replay, sequence, loop, features, bridge=None,
              coda=False, memory=None, prelude=False, part=None, retained=None, passes=None, handoff=None,
              delta_cache=None, lc_cache=None, record_lc=False):
        """One pass through the layers the loop runs (every layer, without
        loop_layers), with prelude through the loop_from layers before them,
        or with coda through the layers after them, from its
        first source: (its output, {layer number: its hidden state} for the
        features among its layers, the first half's output as the second
        half's exact layers read it, or the bridge given while the first
        half is not done, the handoff of its last exact layer, or the
        handoff given when it runs none). handoff: what the last exact layer
        before this part handed on, which the sparse layers ahead of the
        part's first exact layer read (ModelConfig's loop rules). memory:
        what a pass after the first of a loop KV model reads the earlier
        tokens through (Layer.attend). part: (the
        sums of Attention Residuals, [(number, layer)]) to run instead, a
        part of a model with branches (_branched). retained: the chunks the
        window memory keeps, which the window layers read. passes: the
        reads across the loop's passes (loop_reads.Passes), through which
        each sublayer of the loop reads the pass before and adds to this
        pass's block sums; the prelude and the coda take no part."""
        K, P = self.config.looped_layers, self.config.loop_from
        if coda:
            residuals, numbers = self.coda_residuals, range(P + K + 1, len(self.layers) + 1)
        elif prelude:
            residuals, numbers = self.prelude_residuals, range(1, P + 1)
        else:  # the loop: with loop_own_mix, each pass after the first through its own sums
            own = loop and self.config.loop_own_mix and not coda
            residuals, numbers = self.pass_residuals[loop - 1] if own else self.residuals, range(P + 1, P + K + 1)
        if not self.grown:  # before growing, its shallow layers alone, through their own sums (_Shallow)
            residuals, numbers = self._shallow_view(), self.config.shallow_layers
        layers = [(number, self.layers[number - 1]) for number in numbers] if part is None else part[1]
        residuals = residuals if part is None else part[0]
        sources = residuals.start(first, compiled=bool(self.compiled) and self._whole(sequence))
        recompute = self.recompute and self.training and torch.is_grad_enabled()
        found = {}
        if coda or prelude:
            passes = None
        first = None  # the first layer's values, which the layers after it mix in (ModelConfig.value_residual)
        for place, (number, layer) in enumerate(layers):
            attend, feed = self._sublayers(layer, sequence)
            j = 2 * place
            edit = edit_of(layer)  # None but while an edit is open (edits.py)
            how, opening = (None, 1.0) if edit is None else (edit.how, edit.opening)
            if how is not None and torch.is_grad_enabled():
                raise RuntimeError("an edited layer (edits.py) runs in passes without gradients alone")
            for run in range(2 if how == TWICE else 1):  # TWICE: the layer's sublayers run again on what follows
                h = sources.input(j)
                if number - 1 in features and not run:
                    found[number - 1] = h.float()
                if passes is not None:
                    h = passes.read(j, h)
                lc_shift = None
                if lc_cache is not None and loop > 0 and number in lc_cache:
                    h, lc_shift = self.loop_connection.apply(h, lc_cache[number], loop, place)
                if number == self.config.first_half + 1 and not run:
                    bridge = h  # the first half's output, as Attention Residuals gives it to the second half
                if self.config.value_residual and number == 1 and not run:  # its attention's values: one product
                    first = layer.attention.v(layer.attention_norm(h))
                args = (h, canonical, sequence, bridge, handoff)
                layer_first = None if number in self.config.delta_layers else first
                args += () if memory is None and layer_first is None else (memory,)
                args += () if layer_first is None or number == 1 else (layer_first,)
                if self.config.token_matching:  # the tokens' rows, read by the queries and keys too
                    args = (h, canonical, sequence, bridge, handoff, memory, None if number == 1 else layer_first,
                            embedding)
                kept = {} if retained is None or layer.kind in (EXACT, SPARSE) else {"retained": retained}
                uses_delta = delta_cache is not None and getattr(layer.attention, "delta_loop", None) is not None
                if uses_delta:
                    kept["loop"] = loop
                    kept["delta_prev"] = delta_cache.get(number)
                    kept["return_delta"] = True
                elif self.config.loop_lora and not coda and not prelude:
                    kept["loop"] = loop
                if recompute and layer.kind not in (EXACT, SPARSE):
                    res = checkpoint(attend, *args, use_reentrant=False, **kept)
                else:  # an exact or sparse layer's kernels keep little for their backward pass: it runs once
                    res = attend(*args, **kept)
                if uses_delta:
                    out, given, next_p = res
                    if not run or opening == 1.0:
                        delta_cache[number] = next_p
                else:
                    out, given = res
                if given is not None and (not run or opening == 1.0):  # a partial second run keeps the first's
                    handoff = given
                attn_out = out
                attn_join = (attn_out.float() + lc_shift.float()).to(attn_out.dtype) if lc_shift is not None else attn_out
                _join(sources, passes, j, h, attn_join, how, run, opening)
                h = sources.input(j + 1)
                if passes is not None:
                    h = passes.read(j + 1, h)
                if recompute:
                    out = checkpoint(_first_run_collects(feed, sequence, record, replay, loop), h, idx, embedding,
                                     use_reentrant=False)
                else:
                    out = feed(h, idx, embedding, sequence, collect=sequence.collect, record=record, replay=replay,
                               loop=loop)
                _join(sources, passes, j + 1, h, out, how, run, opening)
                if record_lc and (not run or opening == 1.0):
                    lc_cache[number] = self.loop_connection.layer_delta(attn_out, out)
        return sources.end(), found, bridge, handoff

    @staticmethod
    def carried(offset, carried, collect=True):
        """The place of a segment starting at token offset of its window, given
        what the segment before passed on (sequence.Carried)."""
        return Carried(offset, carried, collect)

    @staticmethod
    def split(rank, world, length, start=0, carried=None, collect=True):
        """The place of process rank's slice, of length tokens, of a window
        split across world processes, or of the part of it that starts at
        token start, given what the part before passed on (sequence.Split)."""
        return Split(rank, world, length, start, carried, collect)

    def new_cache(self, rows, routes=False) -> Cache:
        """An empty cache of `rows` rows (cache.py); with routes, it records
        each row's routed experts (R3) as its tokens are read, which a loop
        KV model refuses: training's passes would replay routes of a pass
        per token that training never runs."""
        if routes and self.config.loop_kv:
            raise ValueError("a loop KV model writes one pass per token, which no training pass runs: its routes "
                             "cannot be replayed in training (R3)")
        return Cache(self, rows, routes)

    @torch.no_grad()
    def grow(self):
        """A model with grow_from, trained on its shallow_layers so far,
        becomes the whole model: every layer it did not run takes the
        weights and buffers of the layer it grows from (grown_from), and
        each of that layer's Attention Residuals sums the query and norm of
        its source's; then set_grown. The optimizer keeps its state of the
        layers that ran, and the layers grown start with none, as fresh
        weights do. A weight the layer grown from lacks keeps its own (such
        as a router where the source chose its experts by hash)."""
        if self.grown:
            raise ValueError("grow: the model is grown already, or never had grow_from")
        for number, source in self.config.grown_from.items():
            theirs = self.layers[source - 1].state_dict()
            for name, value in self.layers[number - 1].state_dict().items():
                if name in theirs and theirs[name].shape == value.shape:
                    value.copy_(theirs[name])
            for j in (0, 1):  # the attention's sum, then the experts'; sublayer 0 reads the embedding, with no sum
                mine, given = 2 * (number - 1) + j, 2 * (source - 1) + j
                if mine and given:
                    target, origin = self.residuals.mixes[mine - 1], self.residuals.mixes[given - 1]
                    target.query.copy_(origin.query)
                    target.norm_weight.copy_(origin.norm_weight)
        self.set_grown()

    def set_grown(self):
        """The model runs every layer from here on, its config without
        grow_from, as a model that never grew: what a resumed training past
        the growth, and the saved model, read. Recorded graphs of the
        shallow pass are dropped."""
        self.grown = True
        self.config = self.config.grown()
        self._shallow_residuals = None
        if self.graphs is not None:
            self.graphs.drop()

    def running_numbers(self) -> dict:
        """The numbers of the model as it runs now (ModelConfig.numbers): before it grows, its shallow layout's
        (shallow_numbers), which is what each pass computes (wpt_orders.counts)."""
        return self.config.numbers() if self.grown else self.config.shallow_numbers()

    def _shallow_view(self):
        """The Attention Residuals the shallow pass reads (_Shallow), made once."""
        if getattr(self, "_shallow_residuals", None) is None:
            self._shallow_residuals = _Shallow(self.residuals, self.config)
        return self._shallow_residuals

    @torch.no_grad()
    def extend(self, ids, cache, counts=None, undoable=False, features=(), every_pass=False, feedback=None,
               feedback_passes=2):
        """Reads ids (B, n), the next tokens of the cache's B rows: the
        first counts[b] of row b (all n by default), the rest padding.
        Returns (B, n, vocab_size) next-token scores, the same as forward's
        over each row's whole text within rounding (padding's are
        meaningless), and the (B, n, D) final hidden states, which
        extend_mtp reads; with features (layer numbers), also those layers'
        hidden states as forward gives them. With undoable, undo can then
        take back the last tokens of this call.

        A loop KV model reads each token with one pass, in order, its
        layers reading the earlier tokens through the keys and values made
        of each one's pass: token t gets what
        forward gives it with at least t + 1 loops, in any number of calls.
        With every_pass, on an empty cache, it reads ids instead with every
        pass of its loop at once, as forward does, and keeps what the last
        pass leaves: the later tokens then read the prompt as the trained
        passes made it (Mixture-of-Loops' MoL-Hybrid decoding).

        A model with latent feedback keeps the top state of every token
        read. feedback None reads ids with their plain embeddings; "token"
        reads them one at a time, each from the top state of the token
        before it (the paper's decoding); "prompt" reads them first plain,
        then again at once, each from that first reading's top state of the
        token before it, and keeps only the second reading (the paper's
        fused prefill)."""
        if not self.grown:
            raise ValueError("extend: a model with grow_from reads through a cache once it has grown (grow)")
        counts = _counts(ids, counts)
        if feedback is not None:
            if self.feedback is None:
                raise ValueError("extend's feedback: the model has no latent feedback (ModelConfig.feedback)")
            if cache.routes is not None:
                raise ValueError("extend's feedback reads tokens in a way no training pass replays: no routes")
            if feedback == "token":
                return self._read_one_by_one(ids, cache, counts, undoable, tuple(features), self._fed_token)
            if feedback == "prompt":
                return self._read_prompt_fed(ids, cache, counts, undoable, tuple(features))
            if feedback == "parallel":
                return self._read_parallel_fed(ids, cache, counts, undoable, tuple(features), feedback_passes)
            raise ValueError(f"extend's feedback {feedback!r}: None, \"token\", \"prompt\" or \"parallel\"")
        if every_pass:
            return self._read_every_pass(ids, cache, counts, features)
        if self.config.loop_kv:
            return self._read_one_by_one(ids, cache, counts, undoable, tuple(features))
        if self.read_graphs is not None and self.read_graphs.takes(self, ids, cache):
            return self.read_graphs.extend(self, ids, cache, counts, undoable, tuple(features))
        reading = cache.text.reading(counts, undoable)
        record = Recorder(cache.routes, counts.tolist()) if cache.routes is not None else None
        found = self._read(ids, reading, record, features)
        reading.finish()
        return found

    def _read_parallel_fed(self, ids, cache, counts, undoable, features, passes):
        """extend's feedback 'parallel' (Recurloop, arXiv 2612.03907): keeps K
        independent KV cache streams under reading.at(0..K-1) so chunked or
        token-by-token extend matches forward(ids, feedback_passes=K)."""
        if passes < 2:
            raise ValueError(f"extend feedback='parallel' needs feedback_passes >= 2, not {passes}")
        n = ids.shape[1]
        reading = cache.text.reading(counts, undoable)
        with reading_precision(ids):
            embedding = self._embed(ids)
            plain = reading.positions(n, ids.device) == 0
            place0 = reading.at(0)
            hidden, found, _ = self._hidden(ids, None, None, place0, (),
                                            source=self.feedback.plain_source(embedding))
            table = place0.joined(self.feedback, "top", self._top(hidden))
            for k in range(1, passes):
                before = Tail(1).whole(table, n)[:, :n]
                place_k = reading.at(k)
                hidden, found, _ = self._hidden(ids, None, None, place_k, features if k == passes - 1 else (),
                                                source=self.feedback(before, embedding, plain))
                table = place_k.joined(self.feedback, "top", self._top(hidden))
            scores = self._stored(self.head(self.final_norm(hidden)).float() + self._memory(ids, reading.at(passes - 1)),
                                  ids, reading.at(passes - 1))
        reading.finish()
        return (scores, hidden, found) if features else (scores, hidden)

    def _read(self, ids, reading, record, features):
        """extend's pass through reading (cache.Reading), before it records
        the tokens read."""
        with reading_precision(ids):
            plain_src = (self.feedback.plain_source(self._embed(ids))
                         if self.feedback is not None and self.config.feedback_mode == "asymmetric" else None)
            hidden, found, exited = self._hidden(ids, record, None, reading, features, source=plain_src)
            if self.config.loop_mixture >= 2 and exited is not None and len(exited) >= 2:
                scores = self._stored(self._mixture_scores(exited, ids, reading), ids, reading)
            else:
                scores = self._stored(self.head(self.final_norm(hidden)).float() + self._memory(ids, reading),
                                      ids, reading)
            if self.feedback is not None:  # the top state of each token, which the next token's feedback reads
                reading.joined(self.feedback, "top", self._top(hidden))
        return (scores, hidden, found) if features else (scores, hidden)

    def _fed_token(self, ids, reading, features):
        """extend's feedback "token" for one token per row (B, 1): its
        input fused from the top state the cache keeps of the token before
        it (the first token of a text reads its plain embedding), and its
        own top state kept. Returns (scores, hidden states, features or
        None)."""
        embedding = self._embed(ids)
        # the tail of the top states before this token, read before the pass; the pass's own replaces the
        # placeholder in the cache below
        before = reading.before(self.feedback, "top", torch.zeros_like(embedding))
        plain = reading.positions(1, ids.device) == 0
        hidden, found, _ = self._hidden(ids, None, None, reading, features,
                                        source=self.feedback(before, embedding, plain))
        scores = self._stored(self.head(self.final_norm(hidden)).float() + self._memory(ids, reading), ids, reading)
        reading.joined(self.feedback, "top", self._top(hidden))
        return scores, hidden, found

    def _read_prompt_fed(self, ids, cache, counts, undoable, features):
        """extend's feedback "prompt": a first reading with plain embeddings,
        taken back once its top states are known, then the reading the
        cache keeps, each token's input fused from the first reading's top
        state of the token before it (the first call's first token from
        none, a later call's from the cache's)."""
        n = ids.shape[1]
        first = cache.text.reading(counts, True)
        with reading_precision(ids):
            hidden, _, _ = self._hidden(ids, None, None, first, ())
            table = first.joined(self.feedback, "top", self._top(hidden))
            before = Tail(1).whole(table, n)[:, :n]
        first.finish()
        cache.text.undo(torch.zeros_like(counts))
        reading = cache.text.reading(counts, undoable)
        with reading_precision(ids):
            embedding = self._embed(ids)
            plain = reading.positions(n, ids.device) == 0
            hidden, found, _ = self._hidden(ids, None, None, reading, features,
                                            source=self.feedback(before, embedding, plain))
            scores = self._stored(self.head(self.final_norm(hidden)).float() + self._memory(ids, reading), ids, reading)
            reading.joined(self.feedback, "top", self._top(hidden))
        reading.finish()
        return (scores, hidden, found) if features else (scores, hidden)

    def _stored(self, scores, ids, sequence):
        """scores mixed with the store's distribution (store.Store.mix), or as they are without a store."""
        return scores if self.store is None else self.store.mix(scores, ids, sequence)

    def _read_one_by_one(self, ids, cache, counts, undoable, features, step=None):
        """extend for a loop KV model: each of the call's tokens in turn, one
        pass each (_traverse); with undoable, what undo needs to go back to
        any number of each row's tokens. step(ids (B, 1), reading,
        features) -> (scores, hidden states, features or None): another
        reading of one token per row, inside reading_precision (latent
        feedback's _fed_token)."""
        text, last = cache.text, self.config.loops
        began, kept, found = text.lengths, {}, []
        for i in range(ids.shape[1]):
            reading = text.reading((counts > i).long(), undoable)
            with reading_precision(ids):
                if step is not None:
                    found.append(step(ids[:, i:i + 1], reading, features))
                else:
                    hidden, z, features_found = self._traverse(ids[:, i:i + 1], reading.at(last), features)
                    found.append((self.head(z).float(), hidden, features_found))
            reading.finish()
            for key, (item, before, new) in (reading.saved or {}).items():  # this token's steps, after the earlier
                if isinstance(item, Fold):  # its change's token, counted from the call's first
                    new = torch.cat([new[..., :1] + i, new[..., 1:]], -1)
                if key in kept:
                    before, new = kept[key][1], torch.cat([kept[key][2], new], 1)
                kept[key] = (item, before, new)
        text.pending = (began, kept) if undoable else None
        scores, hidden, features_found = (torch.cat(each, 1) if each[0] is not None else None for each in zip(*found))
        return (scores, hidden, features_found) if features else (scores, hidden)

    def _read_every_pass(self, ids, cache, counts, features):
        """extend's every_pass: a loop KV model reads ids, on an empty cache,
        with every pass of its loop at once, then keeps of them only what
        its pass per token reads: what each layer's Memory makes of the last
        pass's output, and the last pass's own values of the layers that
        read the earlier tokens otherwise (Engram, In-Place TTT)."""
        if not self.config.loop_kv:
            raise ValueError("every_pass reads a prompt with every pass of a loop KV model: this model is not one")
        if bool((cache.lengths > 0).any()):
            raise ValueError("every_pass reads a prompt into an empty cache: this one holds tokens already")
        last = self.config.loops
        reading = cache.text.reading(counts, False)
        with reading_precision(ids):
            hidden, found, _ = self._hidden(ids, None, None, reading, features)
            z = self.final_norm(hidden)
            self._remember(z, reading.at(last))
            scores = self.head(z).float()
        reading.finish()
        cache.text.values = {key: value for key, value in cache.text.values.items() if key[2] == last}
        return (scores, hidden, found) if features else (scores, hidden)

    @torch.no_grad()
    def undo(self, cache, kept):
        """After an undoable extend: keeps only its first kept[b] tokens of
        row b, as if the others had never been read (the routes recorded
        for them too)."""
        cache.text.undo(torch.as_tensor(kept, dtype=torch.long, device=cache.lengths.device))
        if cache.routes is not None:
            for routes, length in zip(cache.routes, cache.lengths.tolist()):
                routes.keep(length)

    @torch.no_grad()
    def extend_mtp(self, hidden, next_ids, cache, counts=None, undoable=False):
        """The multi-token prediction block's scores (B, n, vocab_size) for
        the token after next, through its window in the cache: hidden, the
        final hidden states extend returned for n positions, and next_ids,
        the token that follows each. The block reads these pairs in order,
        apart from extend; undo_mtp takes back those of an undoable call."""
        reading = cache.mtp.reading(_counts(next_ids, counts), undoable)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=next_ids.is_cuda):
            scores = self.head(self.mtp(hidden, self._embed(next_ids), reading)).float()
        reading.finish()
        return scores

    @torch.no_grad()
    def undo_mtp(self, cache, kept):
        """undo, for the pairs of the last undoable extend_mtp."""
        cache.mtp.undo(torch.as_tensor(kept, dtype=torch.long, device=cache.lengths.device))

    def after_update(self, reduce, balance=True):
        """After each optimizer step: Quantile Balancing sets the routers'
        biases from the step's scores, summed over processes by reduce.
        Without balance (a step that locks BALANCING), the biases stay as
        they are and the step's scores are dropped. Rows made from their
        parts (tie_table) are made again."""
        for layer in self.every_layer():
            if balance:
                layer.experts.balance(reduce)
            else:
                layer.experts.drop()
        if self.tied_rows is not None:  # the rows made from their parts, made again from the updated rows
            self.tied_rows.project()
        if hasattr(self, "loop_updates"):  # the next update runs its own number of passes
            self.loop_updates += 1

    def parts(self) -> dict[str, list[torch.nn.Parameter]]:
        """{part: its parameters} for every name of PARTS, in the model's
        order (BALANCING has none: its biases are not trained by gradient);
        every parameter is in exactly one."""
        found = {part: [] for part in PARTS}
        for name, parameter in self.named_parameters():
            found[part_of(name)].append(parameter)
        return found

    def optimizer_roles(self):
        """(name, parameter, role, view) for every parameter, by the rule of
        optimizer.roles, with the embedding and the output head among the
        "vector" ones (AdamW), the rows of the table's bands with them."""
        head = self._head_table()
        embedding = head if self.config.tied_tables else self.embedding.weight
        sentinels = () if self.sentinels is None else (self.sentinels.weight,)  # rows of the embedding, as its own
        # the bands' rows are rows of the table; their projections are matrices
        return roles(self, (embedding, head, *sentinels, *self.band_rows()))

    def optimizer_scales(self, rebalance_rate=0.0, lr=None):
        """{id(parameter): (rate, weight decay, epsilon)}: what the
        parametrization multiplies the optimizer's settings by for each
        parameter of optimizer_roles, or None when it keeps them
        (transfer.scales); with rebalance, the pairs' factors' as
        rebalance.scales changes them, with rebalance_rate the paper's
        constant C (0: the order's rates) and lr the order's rate."""
        roles = list(self.optimizer_roles())
        found = transfer.scales(self, self.config, roles)
        if not self.config.rebalance:
            return found
        return rebalance.scales(self, roles, found, rebalance_rate, lr)

    def rebalance(self):
        """After an update, with ModelConfig.rebalance: each pair's factors
        pinned to their norm, the norms moved into the scales between them
        (rebalance.py). Training calls it (wpt_training's by-part)."""
        if self.config.rebalance:
            rebalance.rebalance(self)

    def merge_scales(self):
        """For inference: every scale of rebalance folded into its weights,
        the same function with plain weights and a config without
        rebalance (rebalance.merge)."""
        if self.config.rebalance:
            rebalance.merge(self)


class _Shallow:
    """The Attention Residuals of a model with grow_from before it grows,
    as residuals.Sources reads them: the sums of the shallow layers'
    sublayers, in order, then the output head's, each the whole model's own
    (its query and norm, so growing keeps them), cut into the shallow
    layout's groups (ModelConfig._shallow)."""

    def __init__(self, residuals, config):
        layers = config.shallow_layers
        sublayers = [2 * (number - 1) + j for number in layers for j in (0, 1)]
        self.ends = group_ends(len(sublayers), config._shallow().residual_groups)
        self.groups = sum(self.ends)
        self.mixes = [residuals.mixes[s - 1] for s in sublayers[1:]] + [residuals.mixes[-1]]
        self.branch = residuals.branch

    def start(self, embedding, compiled=False):
        """The sources of one shallow pass (Residuals.start)."""
        return Sources(self, embedding, compiled)
