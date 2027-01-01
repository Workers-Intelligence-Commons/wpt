"""The numbers that define a WPT model. Saved as config.json
next to the weights, so any saved model can be rebuilt without knowing how
it was trained. What is fixed for every size (the window of 128
tokens, the 1,024 tokens each sparse layer picks, the rotary dimensions,
hash routing in the first 3 layers, 2 shared experts, In-Place TTT's
layers and chunk) is in the code, not here."""

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from . import bands
from .attention import ROPE_DIMS
from .layers import MIXED_ACTIVATIONS
from .multigate import forget_bias
from .residuals import group_ends

WINDOW, EXACT, SPARSE = "window", "exact", "sparse"  # the kinds of layer
# the rules of how a loop's passes follow each other, each with its value when it is off: today's loop
LOOP_RULES = {"loop_decay": None, "decay_last_pass": False, "loop_losses": None, "loop_layers": None,
              "loop_kv": False, "loop_from": 0, "loop_own_mix": False, "loop_message": 0, "loop_reads": 0,
              "loop_blocks": False, "loop_normed": False, "loop_draw": None, "loop_anchor": False,
              "loop_streams": False, "loop_history": False, "loop_halt": False, "loop_halt_weight": 0.01,
              "loop_halt_prior": 0.3, "loop_schedule": None, "loop_groups": 1, "loop_lora": 0, "delta_loop": 0,
              "loop_tbptt": 0, "loop_last_kv": False, "loop_transition": "none", "loop_mixture": 0,
              "loop_mixture_coda": "each", "loop_own_router": False, "loop_clr": False,
              "loop_fern_anchor": False, "loop_srp": False, "loop_connection": False}
# how weights, multipliers and rates scale with width and depth (transfer.py), each with its value when it is off
TRANSFER = {"parametrization": "standard", "base_width": 256, "base_depth": 11, "table_rate_exponent": 0.0,
            "depth_scale": "none"}
# the learned scales of matrices (layers.Multipliers), each with its value when it is off
MULTIPLIERS = {"multipliers": "none", "multiplied": None, "multiplier_rate": 1.0, "multiplier_decay": 0.02}
MULTIPLIED = ("attention", "shared", "latent", "routed")  # the matrices multipliers can scale
# Future Summary Prediction's head (model.FutureSummary), each setting with its value when it is off
FUTURE_SUMMARY = {"future_summary": 0, "future_summary_weight": 1.0, "future_summary_idf": False}
# the latent steps each token runs before its scores (latent.py), each with its value when it is off
LATENT = {"latent_steps": 0, "latent_weight": 0.4, "latent_power": 10.0}
# the branches of a Multi-Branch Transformer (model.Fusion), each setting with its value when it is off: one stream
BRANCHES = {"branches": 1, "branch_from": 0, "branch_layers": 0, "branch_fusion": "concat"}
FUSIONS = ("concat", "sum")  # how the branches' outputs become one (model.Fusion)
# latent feedback (feedback.py), with its values when off
FEEDBACK = {"feedback": False, "feedback_mode": "single", "feedback_loss": "all"}
# the log-linear Gated DeltaNet's settings (loglinear.py), each with its value when it is off
LOGLINEAR = {"loglinear_layers": (), "loglinear_mode": "forward"}
# the narrower rows of the rarer tokens of the one vocabulary table (bands.py), each with its value when it is off
TABLE_BANDS = {"table_bands": (), "table_factor": 4}
# Linear Depth Memory (depth_memory.py, arXiv 2610.18809), each setting with its value when it is off
DEPTH_MEMORY = {"depth_memory": "none", "depth_memory_groups": 8, "depth_memory_key_dim": 8,
                "depth_memory_hidden": 32, "depth_memory_forget": False, "depth_memory_weight": False}


def layer_kinds(window_layers, sparse_groups, sparse_layers):
    """The kind of each layer, in order: the first half, window_layers
    window layers on each side of one exact layer, then the second half,
    sparse_groups groups of one exact layer followed by sparse_layers
    sparse layers."""
    first = (WINDOW,) * window_layers + (EXACT,) + (WINDOW,) * window_layers
    return first + ((EXACT,) + (SPARSE,) * sparse_layers) * sparse_groups


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int         # tokens per training window (the model itself has no length limit)
    window_layers: int      # window layers on each side of the first half's exact layer
    sparse_groups: int      # groups of the second half: one exact layer, then sparse_layers sparse layers
    sparse_layers: int      # sparse layers of each group
    d_model: int            # width of the hidden states
    attention_heads: int    # query heads of every attention layer and the MTP block
    attention_head_dim: int  # each query head and the one key-value head; a window layer rotates the last 64
    n_experts: int          # routed experts per layer
    top_k: int              # routed experts per token
    expert_width: int       # hidden width of a routed expert, in the latent space
    latent_width: int       # width of the space routed experts work in
    shared_width: int       # hidden width of each shared expert, at full width
    engram_layers: tuple    # layers (numbered from 1) that get Engram memory
    engram_order: int       # largest N-gram, N; orders 2 .. N are read
    engram_heads: int       # hash heads per order
    engram_dim: int         # width of one table row
    engram_table_size: int  # each table has a distinct prime size, the smallest at or above this
    residual_groups: int    # groups of sublayers whose outputs Attention Residuals sums into one source;
                            # 2 * n_layer (every attention and every experts sublayer its own) is the full form
    loops: int = 0          # extra passes of the text through every layer, with the same weights; 0: one pass
    tied_tables: bool = False  # one vocabulary table: the embedding reads the output head's rows (TiedEmbedding)
    logit_cap: float = 0.0  # above 0, each next-token score z is read as logit_cap·tanh(z/logit_cap) (model.Head)
    expert_groups: int = 1  # the routed experts' latent cut into this many slices, each with n_experts of its own
                            # and its own top_k choice (experts.py, Grouped MoE)
    null_experts: int = 0   # router choices that compute nothing, beside each group's n_experts: a token that picks
                            # some uses fewer experts, top_k * n / (n + null) on average under balancing (experts.py)
    mixed_activations: int = 1  # above 1, each token mixes the first this many of the 7 activations of
                                # layers.MIXED_ACTIVATIONS on the up branch of every shared and routed expert, with
                                # weights of its own (Mixture of Activations, experts.py); 1: SiTU-GLU's own alone
    context_routing: bool = False  # the routers read their input less the token's embedding (experts.Experts)
    layer_losses: float = 0.0  # in training, the next-token loss is also read at every layer before the last,
                               # through the final norm and the output head, each at this weight; 0: the last alone
    ttt: bool = True  # In-Place TTT in every sixth layer (ttt.py); False: in none
    store_orders: int = 0     # a store of counted N-grams read at use (store.py): its longest context in tokens,
                              # 0 without one; at least 2. Written by the build of a store, never by an order
    store_contexts: int = 0   # the store's contexts, and below its continuations: the shapes of its tensors
    store_entries: int = 0
    token_matching: bool = False  # each attention's queries and keys also read the token's own row of the
                                  # vocabulary table, through products that start at zero (attention.Matching)
    hash_layers: int = 3    # the first layers whose experts are chosen by a fixed hash of the token id, without a
                            # router (experts.py); 0: every layer routed; n_layer or more: none routed
    delta_layers: tuple = ()  # window layers (numbered from 1) whose attention is a Gated DeltaNet (delta.py)
    loglinear_layers: tuple = ()  # delta layers whose Gated DeltaNet keeps a matrix per level of a Fenwick tree,
                                  # read finely near the token and coarsely far from it (loglinear.py)
    loglinear_mode: str = "forward"  # "forward": that hierarchy alone (Log-Linear Attention); "bilateral": also a
                                     # second one anchored at the text's start (Bilateral Log-Linear Attention)
    key_memory_layers: tuple = ()  # layers (numbered from 1) whose experts sublayer reads a memory of product keys
    key_memory_rows: int = 0  # that memory's rows, a square (key_memory.KeyMemory)
    spelling: str = ""  # "input" or "both": each token's byte n-grams added to its row (spelling.Spelling)
    spelling_buckets: int = 0  # the rows of the spelling's table
    memory_head: int = 0  # above 0, the rank of a memory head whose scores add to the output head's (engram.MemoryHead)
    head_facets: int = 1  # above 1, the output head is a mixture of this many softmaxes (model.Head)
    engram_word: int = 0  # above 0, Engram also reads the word so far, at most this many tokens (engram.py)
    shared_capacity: float = 1.0  # below 1, in each router-balanced layer only this share of the tokens goes through
                                  # the shared experts, chosen by a router of its own (experts.py, Mixture-of-Depths)
    expert_pool: int = 1  # above 1, each run of this many router-balanced layers shares one pool of their routed
                          # experts, every layer choosing among all of them with its own router (experts.py, MoRE)
    differential: bool = False  # the attention heads go in pairs, each pair's output the difference of its two
                                # heads' (Differential Transformer, attention.py); attention_heads must be even
    parallax: tuple = ()  # the kinds of layer ("window", "exact", "sparse") whose attention weighs each pair by a
                          # learned probe's correction (Parallax, attention.Probe); (): none
    forget_gate: tuple = ()  # the kinds of layer ("window", "exact", "sparse") whose attention adds a forget gate's
                             # sum of log sigmoid(w . x + b) over the tokens between query and key to each logit
                             # (Forgetting Transformer, arXiv 2503.02130; attention.Forget); (): none
    sigsoftmax: bool = False  # each next-token score z, after the cap, is read as z + log σ(z) (model.Head)
    softpick: bool = False  # every attention weighs its rows by Softpick's rectified weights, which may sum to less
                            # than 1, in place of the softmax's (softpick.py, arXiv 2504.20966)
    canon_layers: bool = False  # each layer adds a causal convolution of its last 4 tokens, channel by channel, to
                                # the normed input of its attention and of its experts (Canon A and C, Allen-Zhu 2025)
    grow_from: tuple | None = None  # a model grown in depth in training (shallow_layers): the layout it trains
                                    # first, {"window_layers", "sparse_layers"}; None: no growth. Its training
                                    # grows it (WPT.grow), and the grown model's config leaves it out
    attention_start: str = "plain"  # "poisson": each window layer's queries and keys get learned biases before the
                                    # rotation, set so each head starts attending over its own lookback, 1 token to
                                    # wide, and each head's slice of the output projection is rescaled to match
                                    # (Poisson-Kernel Attention Initialization, attention.poisson_start); "plain": none
    value_residual: bool = False  # every window and exact layer after the first mixes the first layer's values into
                                  # its own with two learned weights (ResFormer, arXiv 2410.17897)
    rebalance: bool = False  # Weight Scale Rebalancing (rebalance.py): a diagonal of scales between each attention's
                             # values and output and inside each feed-forward block, which training's rebalancing
                             # fills with the scales it takes off the weights it pins to a fixed norm
    window_memory: int = 0  # above 0, every window layer also reads this many chunks of 16 tokens kept from before its
                            # window, chosen by a scorer of its own (State Space Attention, window_memory.py); 0: none
    # how the passes of the loop follow each other; each off at its value in LOOP_RULES
    loop_decay: float | None = None  # lambda: a pass after the first starts from h0 + lambda (out - h0), h0 the
                                     # first pass's first source, out the pass before's output; None: from out
    decay_last_pass: bool = False    # the last pass's output decayed the same way before the output head reads it
    loop_losses: tuple | None = None  # each pass's weight in the next-token loss, one per pass (pass_weights);
                                      # None: the last pass's alone
    loop_layers: int | None = None  # the leading layers the loop runs on every pass, the rest once after the
                                    # last (looped_layers); None or 0: every layer
    loop_kv: bool = False  # each pass after the first starts from the embedding, and its attention layers read the
                           # earlier tokens through keys and values made of the pass before's output (Loop KV)
    loop_from: int = 0  # the leading layers that run once before the loop, a prelude of their own: the loop then
                        # runs the loop_layers layers after them, and h0 is the prelude's output (Loopback)
    loop_own_mix: bool = False  # each pass of the loop reads its own Attention Residuals sums (their queries and
                                # norms), each starting as the shared ones do, at zero: a plain average (Loopback)
    loop_message: int = 0  # above 0: each pass after the first starts from h0 again and takes the pass before's
                           # output as a message through a per-token gate, closed at the start, whose bottleneck is
                           # this wide (Inkling 2 Mini's gated message); 0: the pass before's output is the start
    loop_reads: int = 0  # above 0: from the second pass on, the input of each looped sublayer (its attention's, which
                         # its queries, keys and values share, and its experts') reads the pass before through a
                         # reader and a gate of its own, closed at the start, with a bottleneck this wide, shared by
                         # every pass (Inkling 2 Mini's per-layer reads; loop_reads.LoopRead); 0: none
    loop_blocks: bool = False  # what the loop's readers (loop_reads', loop_message's) read of the pass before: its
                               # block sums, the loop's groups of residual_groups, mixed by a query of each reader
                               # that starts at zero (a plain average); False: its output alone
    loop_normed: bool = False  # what reaches a gate of the loop (loop_reads', loop_message's) RMS-normalized, with no
                               # learned scale: each block sum before it is mixed, or the output; False: as it is
    loop_draw: tuple | None = None  # in training, each update runs 1, 2, ... len(loop_draw) passes, drawn with these
                                    # weights, the same in every process; evaluation and generation run loops + 1;
                                    # None: every update runs loops + 1 (loop_reads.draw)
    loop_schedule: tuple | None = None  # in training, (passes, updates) pairs: the first updates run the first pair's
                                        # passes, the next ones the next pair's, and the updates after the last pair
                                        # the last one's; evaluation and generation run loops + 1; None: every update
                                        # runs loops + 1 (loop_reads.scheduled)
    loop_anchor: bool = False  # every pass starts from h0 RMS-normalized, with no learned scale, and nothing of the
                               # loop knows which pass it is in: loop_message's gate is one for every pass (FERN)
    loop_streams: bool = False  # with residual_streams and loop_from: the prelude, each pass and the coda hand their
                                # n streams whole to the next part, which starts from them full and gates from its
                                # first sublayer; False: each part hands on one pool of its streams
    loop_history: bool = False  # what the loop's readers (loop_reads', loop_message's) read: the block sums of every
                                # earlier pass, side by side, so their mix is attention over the whole history.
                                # It adds no parameter; pass p mixes p - 1 passes' sums, so the reading grows
                                # with the square of the passes and the memory held with the passes
                                # (InfiLoop, arXiv 2610.11570); False: those of the pass before alone
    loop_halt: bool = False  # after each pass, a router gives each token the probability of going on to another
                             # pass, and what follows the loop reads the mixture of the passes' outputs those
                             # probabilities weigh; every pass still runs for every token (Adaptive Computation Time,
                             # PonderNet, Mixture-of-Recursions; loop_halt.py)
    loop_halt_weight: float = 0.01  # the weight of PonderNet's KL to the prior in the training loss
    loop_halt_prior: float = 0.3  # the prior's probability of stopping after each pass (geometric, truncated)
    loop_groups: int = 1  # BRT (arXiv 2610.24998): splits looped_layers into this many contiguous blocks, each
                          # repeated loops + 1 times sequentially before the next block; 1: one looped block
    loop_lora: int = 0  # Loop Matrix LoRA (arXiv 2610.40325): rank q of per-pass mixed low-rank adapters on looped
                        # attention and shared feed-forward projections; 0: none
    delta_loop: int = 0  # DeltaLoop (arXiv 2612.22671): bottleneck rank r_g of the pre-W_O write controller in
                         # looped attention blocks (soft directional erasure + bounded gate); 0: none
    loop_tbptt: int = 0  # Looped CED (arXiv 2611.13378): backpropagate only through the last loop_tbptt passes
                         # of the loop (earlier passes run under no_grad and detach at the boundary); 0: full BPTT
    loop_last_kv: bool = False  # Looped CED (arXiv 2611.13378): during generation (extend), looped layers read
                                # past tokens from one shared KV slot and commit only on the final pass, keeping
                                # KV cache memory constant across loops
    loop_transition: str = "none"  # HelixLoop Local (arXiv 2612.24497): "local" adds a pass-exit token-local
                                   # boundary transition block revising pass blocks and trajectory summary; "none": off
    loop_mixture: int = 0  # Sequential probability mixture loss (Polyphase Eq. 5, arXiv 2612.39608): >= 2 decodes
                           # the last K passes through the output head and trains on -log((1/K) sum_k p_k(y)); 0: off
    loop_mixture_coda: str = "each"  # With loop_mixture >= 2 or loop_losses and a coda: "each" runs the coda on
                                     # every weighed pass (default); "last" runs the coda on the final pass only,
                                     # reading earlier weighed passes straight from the looped core
    loop_own_router: bool = False  # LOOM (arXiv 2610.01153): each pass of a looped routed-MoE layer has its own
                                   # router, Quantile Balancing biases and histograms; experts stay shared
    loop_clr: bool = False  # OmegaLoop Cross-Loop Residual (arXiv 2612.35519, Eqs. 3-4): pre-norm additive
                            # cross-loop residual s^(k) = s^(k-1) + F(N(s^(k-1))) with one shared RMSNorm N
    loop_fern_anchor: bool = False  # FERN Zero-Homogeneous State Anchor (Eq. 1): pass k >= 1 reads
                                    # x0 + sg(RMS(x0)) * W_h(h_prev / RMS(h_prev)) with detached RMS(x0)
    loop_srp: bool = False  # OmegaLoop Shift-Residual Parallel (arXiv 2612.35519, Eqs. 10-11): core pass k reads
                            # N_in(unit_rms(h_in_t) + [k>1,t>0] unit_rms(s_{t-1}^(k-1))) with same-position residual
    loop_connection: bool = False  # Loop Connections (LT-LC, arXiv 2612.48093, Eq. 9): each looped layer caches its
                                   # full residual update f_j from pass t and adds learned signed alpha_j^(t) * f_j
                                   # to its input on pass t + 1 before attention (initialized at 0)
    sentinels: int = 0  # rows the embedding reads beyond the vocabulary, ids vocab_size to vocab_size + sentinels
                        # - 1, which no score predicts: the sentinels of denoised windows (text-windows'
                        # denoising); 0: none, the embedding is the vocabulary's alone
    parametrization: str = "standard"  # how starts, multipliers and rates scale with width and depth (transfer.py):
                                       # "standard", none; "complete", CompleteP's and the spectral rule's
    base_width: int = 256  # the width at which "complete" changes nothing of the rates and multipliers
    base_depth: int = 11  # the number of layers at which "complete" changes nothing of the sublayers' outputs
    table_rate_exponent: float = 0.0  # "complete": the tables' rate times (d_model / base_width) to this power
    depth_scale: str = "none"  # "complete": "none", no factor of depth (Attention Residuals' softmax already
                               # weighs each source near 1/L; measured); "branch", each sublayer's output times
                               # base_depth / n_layer (CompleteP's)
    multipliers: str = "none"  # "scalar": each multiplied matrix W learns a scale s, s W; "vector": a scale per row
                               # and per column, r_i W_ij c_j (layers.Multipliers, arXiv 2601.04890); "none": no scale
    multiplied: tuple | None = None  # the matrices multipliers scales, among MULTIPLIED: "attention" (q, k, v, gate
                                     # and output of every window, exact and sparse layer and of the multi-token
                                     # prediction block; not a Gated DeltaNet's), "shared" (the shared experts' and
                                     # the multi-token prediction block's feed-forward), "latent" (the routed experts'
                                     # projections to and from the latent), "routed" (each routed expert's three);
                                     # None: every one of them
    multiplier_rate: float = 1.0  # the multipliers' rate: AdamW's rate of vectors times this
    multiplier_decay: float = 0.02  # their weight decay: the order's times this (the paper's 2e-3 against 0.1)
    residual_streams: int = 0  # above 0, Multi-Gate Residuals over this many streams links the sublayers instead of
                               # Attention Residuals (multigate.py), residual_groups then at the full form; 0: none
    # Future Summary Prediction, bag of words (arXiv 2510.14751, FSP-BoW; model.FutureSummary): each off at its value
    # in FUTURE_SUMMARY
    future_summary: int = 0  # tau: in training, a head of its own predicts which tokens come 2 to tau places after
                             # each token, a multi-hot target under binary cross-entropy; 0: no head
    future_summary_weight: float = 1.0  # that loss's weight beside the next-token loss (the paper's Eq. 7: 1)
    future_summary_idf: bool = False  # each token's term of that loss weighted by its inverse document frequency in
                                      # the training tokens (the paper's tf-idf), set once by training
    # the latent steps (latent.py); each off at its value in LATENT
    latent_steps: int = 0  # l_max: each token runs up to this many latent steps after its own pass, each step a
                           # pass of every layer from the step before's output, the head reading a mixture of the
                           # steps that a router weighs (Pretraining with Token-Level Adaptive Latent CoT); 0: none
    latent_weight: float = 0.4  # lambda: the weight of the halting penalty in the training loss
    latent_power: float = 10.0  # beta: the power of the target's probability that weighs each step's penalty
    # the Multi-Branch Transformer (arXiv 2611.19800): the branch_layers layers after the first branch_from run as
    # this many branches side by side, each with weights of its own, from the same input; their outputs, fused into
    # one, are what the layers after them read. n_layer stays the depth a token goes through, the layers of one
    # branch counted once; each off at its value in BRANCHES
    branches: int = 1  # the branches; 1: one stream, no branch
    branch_from: int = 0  # the layers shared before the branches (the paper's prelude)
    branch_layers: int = 0  # the layers of each branch; the layers after them (the coda) are shared again
    branch_fusion: str = "concat"  # "concat": each branch's output through an RMSNorm of its own, side by side, then
                                   # one projection back to d_model (the paper's Eq. 4); "sum": the normed outputs
                                   # summed over sqrt(branches), with no projection (its projection-free control)
    feedback: bool = False  # latent feedback (Full-bandwidth transformer, arXiv 2608.08888; feedback.py): a pass may
                            # read, at each token, the top state of the token before, gated by the token's embedding
    feedback_mode: str = "single"  # "single": multiplicative single-stream; "asymmetric": Recurloop (arXiv 2612.03907)
                                   # two-stream [e_t, e_t + 0.3 a_t] fed as two initial Attention Residuals sources
    feedback_loss: str = "all"  # "all": pass 1 + mean of later passes; "later": Recurloop Eq. 5, passes k >= 2 only
    # the rarer tokens' rows of the one vocabulary table made narrower (bands.py); each off at its value in TABLE_BANDS
    table_bands: tuple = ()  # the edges of the bands of ids, each a share of the vocabulary, rising: band k, from
                             # edge k on, has rows of d_model / table_factor^k projected to d_model; (): one band
    table_factor: int = 4  # how many times narrower each band's rows are than the band's before
    # Linear Depth Memory (depth_memory.py, arXiv 2610.18809); each off at its value in DEPTH_MEMORY
    depth_memory: str = "none"  # "none": Attention Residuals; "delta": depth delta rule; "rls": exact Sherman-Morrison
    depth_memory_groups: int = 8  # G: memory groups (D_v = d_model / G)
    depth_memory_key_dim: int = 8  # D_k: key/query dimension per group
    depth_memory_hidden: int = 32  # H: shared SiLU addressing bottleneck width
    depth_memory_forget: bool = False  # True: learnable per-group forgetting factor lambda; False: fixed 1
    depth_memory_weight: bool = False  # True: learnable per-group write weight omega; False: fixed 1

    def __post_init__(self):
        object.__setattr__(self, "engram_layers", tuple(self.engram_layers))
        object.__setattr__(self, "key_memory_layers", tuple(self.key_memory_layers))
        object.__setattr__(self, "delta_layers", tuple(self.delta_layers))
        object.__setattr__(self, "parallax", tuple(self.parallax))
        object.__setattr__(self, "forget_gate", tuple(self.forget_gate))
        object.__setattr__(self, "loglinear_layers", tuple(self.loglinear_layers))
        object.__setattr__(self, "table_bands", tuple(self.table_bands))
        if self.loop_losses is not None:
            object.__setattr__(self, "loop_losses", tuple(self.loop_losses) or None)
        if self.loop_draw is not None:
            object.__setattr__(self, "loop_draw", tuple(self.loop_draw) or None)
        if self.loop_schedule is not None:
            object.__setattr__(self, "loop_schedule", tuple(tuple(pair) for pair in self.loop_schedule))
        if self.multiplied is not None:
            object.__setattr__(self, "multiplied", tuple(self.multiplied))
        if self.loop_layers == 0:  # 0 stands for every layer where a table cannot write None
            object.__setattr__(self, "loop_layers", None)
        if self.loop_decay == 1:  # h0 + 1 (out - h0) is out: no decay, as when it is left out
            object.__setattr__(self, "loop_decay", None)
        if isinstance(self.grow_from, dict):  # a tuple of pairs, so the config stays hashable; {}: no growth, as
            #                                       None, where a family's table cannot write None
            object.__setattr__(self, "grow_from", tuple(sorted(self.grow_from.items())) or None)
        problems = [f"{f.name} must be at least 1" for f in fields(self)
                    if f.name not in ("engram_layers", "sparse_layers", "loops", "tied_tables", "value_residual", "canon_layers", "logit_cap", "sigsoftmax", "softpick", "null_experts", "differential", "attention_start", "shared_capacity", "engram_word", "head_facets", "memory_head", "context_routing", "hash_layers", "token_matching", "layer_losses", "ttt", "store_orders", "store_contexts", "store_entries", "key_memory_layers", "key_memory_rows", "spelling", "spelling_buckets", "delta_layers", "parallax", "forget_gate", "grow_from", "rebalance", "residual_streams", "sentinels", "window_memory", *LOOP_RULES, *TRANSFER, *MULTIPLIERS, *FUTURE_SUMMARY, *LATENT, *BRANCHES, *FEEDBACK, *LOGLINEAR, *TABLE_BANDS, *DEPTH_MEMORY)
                    and getattr(self, f.name) < 1]
        if self.sparse_layers < 0:
            problems.append("sparse_layers must be at least 0")
        if self.loops < 0:
            problems.append("loops must be at least 0")
        problems += self._loop_problems()
        problems += self._transfer_problems()
        problems += self._multiplier_problems()
        problems += self._stream_problems()
        problems += self._future_summary_problems()
        problems += self._latent_problems()
        problems += self._branch_problems()
        if self.value_residual and self.canon_layers:
            problems.append("value_residual remakes the first layer's values from its input without its Canon "
                            "convolution: leave one of them out")
        if self.value_residual and 1 in self.engram_layers:
            problems.append("value_residual remakes the first layer's values from its input without Engram's sum: "
                            "leave layer 1 out of engram_layers")
        if self.value_residual and self.loop_kv:
            problems.append("value_residual mixes the first layer's values of the pass, and loop_kv's passes read "
                            "the pass before's: leave one of them out")
        problems += self._rebalance_problems()
        if self.block_size < 2:
            problems.append("block_size must be at least 2: multi-token prediction reads the token after next")
        if not self.top_k < self.n_experts + self.null_experts:
            problems.append("top_k must be smaller than n_experts: Quantile Balancing reads the (k+1)-th score")
        if type(self.mixed_activations) is not int or not 1 <= self.mixed_activations <= len(MIXED_ACTIVATIONS):
            problems.append(f"mixed_activations must be a whole number from 1 to {len(MIXED_ACTIVATIONS)}")
        if not (self.attention_head_dim >= ROPE_DIMS and self.attention_head_dim % 2 == 0):
            problems.append(f"attention_head_dim must be even and at least the {ROPE_DIMS} rotary dimensions")
        if self.engram_order < 2:
            problems.append("engram_order must be at least 2")
        if not self.engram_table_size < 2**31:
            problems.append("engram_table_size must be below 2^31, so hashing stays inside 64-bit integers")
        if self.memory_head < 0:
            problems.append("memory_head must be 0 (none) or a rank above 0")
        if self.memory_head and self.loop_kv:
            problems.append("memory_head reads through the generation cache a pass at a time: leave it out with loop_kv")
        if self.head_facets < 1:
            problems.append("head_facets must be at least 1 (1: one softmax)")
        if self.engram_word == 1 or self.engram_word < 0:
            problems.append("engram_word must be 0 (no word) or at least 2")
        if not 0 < self.shared_capacity <= 1:
            problems.append("shared_capacity must be above 0 and at most 1")
        if self.store_orders == 1 or self.store_orders < 0:
            problems.append("store_orders is 0, without a store, or at least 2")
        if self.store_orders and self.vocab_size > 32767:
            problems.append("a store keeps its ids in 16 bits: a vocabulary of at most 32,767 ids")
        if min(self.store_contexts, self.store_entries) < 0:
            problems.append("store_contexts and store_entries must be at least 0")
        if self.layer_losses < 0:
            problems.append("layer_losses must be at least 0")
        if self.layer_losses and (self.loops or self.loop_kv):
            problems.append("layer_losses reads each layer of one pass, and a loop makes several")
        if self.hash_layers < 0:
            problems.append("hash_layers must be at least 0")
        if self.expert_pool > 1 and max(self.n_layer - self.hash_layers, 0) % self.expert_pool:
            problems.append("expert_pool must divide the router-balanced layers, all but the first hash_layers")
        if self.expert_pool > 1 and self.expert_groups > 1:
            problems.append("expert_pool and expert_groups cannot be set together")
        if self.attention_start not in ("plain", "poisson"):
            problems.append('attention_start must be "plain" or "poisson"')
        if self.attention_start == "poisson" and self.differential:
            problems.append("attention_start poisson rescales each head's output, and differential attention's "
                            "output reads pairs of heads through a norm: leave one of them out")
        if self.differential and self.attention_heads % 2:
            problems.append("differential attention pairs the heads: attention_heads must be even")
        if self.latent_width % self.expert_groups:
            problems.append(f"latent_width {self.latent_width} must split into expert_groups {self.expert_groups}")
        if not self.residual_groups <= 2 * self.n_layer:
            problems.append(f"residual_groups must be at most the {2 * self.n_layer} sublayers (2 per layer)")
        problems += [f"engram layer {n} is not between 1 and n_layer" for n in self.engram_layers
                     if not 1 <= n <= self.n_layer]
        problems += [f"key memory layer {n} is not between 1 and n_layer" for n in self.key_memory_layers
                     if not 1 <= n <= self.n_layer]
        problems += [f"delta layer {n} is not a window layer" for n in self.delta_layers
                     if not 1 <= n <= self.n_layer or self.kinds[n - 1] != WINDOW]
        if self.delta_layers and self.loop_kv:
            problems.append("delta_layers cannot be combined with loop_kv: a Gated DeltaNet has no "
                            "window layer's values or keys")
        if self.value_residual and 1 in self.delta_layers:
            problems.append("value_residual mixes the first layer's attention values into later attention layers, "
                            "and layer 1 is in delta_layers")
        problems += self._parallax_problems()
        problems += self._forget_problems()
        problems += [f"loglinear layer {n} is not one of delta_layers: a log-linear layer is a Gated DeltaNet's "
                     "form" for n in self.loglinear_layers if n not in self.delta_layers]
        if self.loglinear_mode not in ("forward", "bilateral"):
            problems.append(f"loglinear_mode {self.loglinear_mode!r}: forward or bilateral")
        elif self.loglinear_mode != "forward" and not self.loglinear_layers:
            problems.append("loglinear_mode shapes the loglinear_layers, and there are none")
        if self.spelling not in ("", "input", "both"):
            problems.append('spelling must be "", "input" or "both"')
        if self.spelling and self.spelling_buckets < 1:
            problems.append("spelling needs spelling_buckets of 1 or more")
        side = round(self.key_memory_rows ** 0.5)
        if self.key_memory_layers and (side * side != self.key_memory_rows or side < 16 or self.d_model % 2):
            problems.append("key_memory_rows must be the square of 16 or more, and d_model even, with key memory "
                            "layers")
        problems += self._sentinel_problems()
        problems += self._memory_problems()
        problems += self._grow_problems()
        problems += self._feedback_problems()
        problems += self._band_problems()
        problems += self._depth_memory_problems()
        if problems:
            raise ValueError("model config: " + "; ".join(problems))

    def _depth_memory_problems(self):
        """Why depth_memory (DEPTH_MEMORY, depth_memory.py) cannot go with the rest of the config."""
        if self.depth_memory not in ("none", "delta", "rls"):
            return [f"depth_memory {self.depth_memory!r}: none, delta or rls"]
        if self.depth_memory == "none":
            return [f"{key} is read only with depth_memory delta or rls" for key, off in DEPTH_MEMORY.items()
                    if key != "depth_memory" and getattr(self, key) != off]
        problems = []
        if self.depth_memory_groups < 1 or self.d_model % self.depth_memory_groups:
            problems.append(f"depth_memory_groups {self.depth_memory_groups} must be at least 1 and divide "
                            f"d_model {self.d_model}")
        if self.depth_memory_key_dim < 1 or self.depth_memory_hidden < 1:
            problems.append("depth_memory_key_dim and depth_memory_hidden must be at least 1")
        if type(self.depth_memory_forget) is not bool or type(self.depth_memory_weight) is not bool:
            problems.append("depth_memory_forget and depth_memory_weight must be true or false")
        if self.residual_streams:
            problems.append("depth_memory and residual_streams both replace Attention Residuals: leave one out")
        if self.grow_from is not None:
            problems.append("grow_from copies the sums of Attention Residuals into the grown layers: leave "
                            "depth_memory out")
        return problems

    def _future_summary_problems(self):
        """What is wrong in Future Summary Prediction's settings."""
        tau = self.future_summary
        if not tau:
            return [f"{key} is read only with future_summary above 0" for key, off in FUTURE_SUMMARY.items()
                    if key != "future_summary" and getattr(self, key) != off]
        problems = []
        if type(tau) is not int or not 2 <= tau <= self.block_size:
            problems.append(f"future_summary {tau!r}: 0 (off) or tau, the last place of the summary after a token, "
                            f"from 2 (its first is the token after next) to the window, {self.block_size}")
        if not self.future_summary_weight > 0:
            problems.append("future_summary_weight must be above 0 (future_summary 0 turns the head off)")
        if type(self.future_summary_idf) is not bool:
            problems.append("future_summary_idf must be true or false")
        return problems

    def _band_problems(self):
        """Why table_bands cannot go with the rest of the config."""
        if not self.table_bands:
            return [f"{key} is read only with table_bands" for key, off in TABLE_BANDS.items()
                    if key != "table_bands" and getattr(self, key) != off]
        problems = bands.problems(self.vocab_size, self.d_model, self.table_bands, self.table_factor)
        if not self.tied_tables:
            problems.append("table_bands narrows the rows of the one table the input and the output share: "
                            "tied_tables")
        return problems

    def _sentinel_problems(self):
        """Why sentinels cannot go with the rest of the config: the parts
        that read a token's id itself, beyond its embedding, have nothing
        for an id outside the vocabulary."""
        if self.sentinels < 0:
            return ["sentinels must be at least 0 (0: none)"]
        if not self.sentinels:
            return []
        readers = [name for name, on in (("engram_layers", self.engram_layers), ("memory_head", self.memory_head),
                                         ("spelling", self.spelling), ("store_orders", self.store_orders)) if on]
        return [f"sentinels are ids beyond the vocabulary, which {', '.join(readers)} read by their tokens' ids "
                "and have no row for: leave sentinels out, or these"] if readers else []

    def _parallax_problems(self):
        """Why parallax cannot go with the rest of the config, one sentence each."""
        if not self.parallax:
            return []
        problems = [f"parallax {kind!r} is not a kind of layer: window, exact or sparse" for kind in self.parallax
                    if kind not in (WINDOW, EXACT, SPARSE)]
        if len(set(self.parallax)) != len(self.parallax):
            problems.append("parallax names each kind of layer once")
        if self.loop_kv:
            problems.append("parallax corrects the weights of the table's rows, and loop_kv adds each query's own "
                            "key and value beside them, which its attention does not correct: leave one of them out")
        if self.latent_steps:
            problems.append("parallax corrects the attention of one pass, and the latent steps' attention reads "
                            "every step so far without its probe: leave one of them out")
        return problems

    def _forget_problems(self):
        """Why forget_gate cannot go with the rest of the config, one sentence each."""
        if not self.forget_gate:
            return []
        problems = [f"forget_gate {kind!r} is not a kind of layer: window, exact or sparse"
                    for kind in self.forget_gate if kind not in (WINDOW, EXACT, SPARSE)]
        if len(set(self.forget_gate)) != len(self.forget_gate):
            problems.append("forget_gate names each kind of layer once")
        if self.loop_kv:
            problems.append("forget_gate sums its gates over the tokens a layer reads, and loop_kv's later passes "
                            "read keys of the pass before: leave one of them out")
        if self.latent_steps:
            problems.append("forget_gate sums its gates over tokens, and the latent steps' attention reads several "
                            "steps of each token: leave one of them out")
        if WINDOW in self.forget_gate and self.window_memory:
            problems.append("window_memory's window layers read their chunks without the forget gate: leave "
                            "window out of forget_gate")
        return problems

    def _transfer_problems(self):
        """What is wrong in the parametrization's settings."""
        if self.parametrization not in ("standard", "complete"):
            return [f"parametrization {self.parametrization!r}: standard or complete"]
        if self.parametrization == "standard":
            return [f"{key} is read only under parametrization complete" for key, off in TRANSFER.items()
                    if key != "parametrization" and getattr(self, key) != off]
        problems = [f"{key} must be at least 1" for key in ("base_width", "base_depth") if getattr(self, key) < 1]
        if self.depth_scale not in ("branch", "none"):
            problems.append(f"depth_scale {self.depth_scale!r}: branch or none")
        return problems

    def _rebalance_problems(self):
        """Why rebalance cannot go with the rest of the config: the parts
        whose values a rebalancing could not rescale without changing what
        the model computes (rebalance.py)."""
        if not self.rebalance:
            return []
        reasons = {"differential": "differential attention normalizes each pair of heads, which undoes a scale of "
                                   "the values",
                   "value_residual": "value_residual mixes the first layer's values into the others'",
                   "loop_kv": "loop_kv's Memories make values that the layer's own scales would not follow"}
        return [f"rebalance rescales each attention's values into its output's scales, and {why}: leave one of "
                "them out" for name, why in reasons.items() if getattr(self, name)]

    def _multiplier_problems(self):
        """What is wrong in the multipliers' settings."""
        if self.multipliers not in ("none", "scalar", "vector"):
            return [f"multipliers {self.multipliers!r}: none, scalar or vector"]
        if self.multipliers == "none":
            return [f"{key} is read only with multipliers scalar or vector" for key, off in MULTIPLIERS.items()
                    if key != "multipliers" and getattr(self, key) != off]
        problems = []
        if self.multiplied is not None and (not self.multiplied or not set(self.multiplied) <= set(MULTIPLIED)):
            problems.append(f"multiplied names one or more of {', '.join(MULTIPLIED)}, or is left out for all")
        if self.multiplier_rate <= 0 or self.multiplier_decay < 0:
            problems.append("multiplier_rate must be above 0 and multiplier_decay at least 0")
        return problems

    def multiplier(self, matrices):
        """The kind of Multipliers ("scalar" or "vector") of the matrices of
        MULTIPLIED named matrices, or None when they have none."""
        if self.multipliers == "none" or (self.multiplied is not None and matrices not in self.multiplied):
            return None
        return self.multipliers

    def _stream_problems(self):
        """Why residual_streams (Multi-Gate Residuals, multigate.py) cannot go with the rest of the config."""
        n = self.residual_streams
        if n == 0:
            return []
        if n < 2:
            return ["residual_streams is 0, none, or at least 2 streams"]
        problems = []
        if self.residual_groups != 2 * self.n_layer:
            problems.append(f"residual_streams links the sublayers instead of Attention Residuals, and its streams "
                            f"fill from every early output as Attention Residuals' full form does: residual_groups "
                            f"{2 * self.n_layer}, the full form, which it does not read")
        if self.depth_scale != "none":
            problems.append("residual_streams scales with depth through its gates' starting biases (its Eq. 14): "
                            "depth_scale none")
        if self.grow_from is not None:
            problems.append("grow_from copies the sums of Attention Residuals into the grown layers: leave "
                            "residual_streams out")
        parts = self.residual_parts
        # with loop_streams, the loop and the coda start from the streams handed on, every sublayer gated
        handed = self.loop_streams and len(parts) == 3
        for sublayers, given in sorted(set(zip(parts, (False, True, True) if handed else (False,) * len(parts)))):
            try:
                forget_bias(sublayers, n, given)
            except ValueError as error:
                problems.append(f"{error} ({sublayers} sublayers in one run of the layers)")
        return problems

    @property
    def residual_parts(self) -> tuple:
        """The sublayers of each run of the layers that has sums or streams of its own: every sublayer, or with
        loop_layers / loop_groups the prelude's (with loop_from), each loop group's and the coda's."""
        L, K, P, S = self.n_layer, self.looped_layers, self.loop_from, self.loop_groups
        if not self.loops or (K == L and S == 1):
            return (2 * L,)
        B = K // S
        parts = [P] if P else []
        parts += [B] * S
        if P + K < L:
            parts.append(L - P - K)
        return tuple(2 * part for part in parts)

    def _latent_problems(self):
        """Why the latent steps (LATENT) cannot go with the rest of the config, one sentence each."""
        if self.latent_steps < 0:
            return ["latent_steps must be at least 0 (0: no latent step)"]
        if not self.latent_steps:
            return [f"{key} shapes the latent steps, and latent_steps is 0: none" for key, off in LATENT.items()
                    if key != "latent_steps" and getattr(self, key) != off]
        problems = []
        if self.latent_weight < 0 or not self.latent_power > 0:
            problems.append("latent_weight must be at least 0 and latent_power above 0")
        if self.loops:
            problems.append("latent_steps runs every layer again for each latent step, from the step before's "
                            "output, and a loop runs them again from the pass before's: leave one of them out")
        if self.layer_losses:
            problems.append("layer_losses reads each layer of one pass, and latent steps make several: leave one of "
                            "them out")
        return problems

    def _branch_problems(self):
        """Why the branches (BRANCHES) cannot go together with the rest of
        the config, one sentence each."""
        if self.branches < 1:
            return ["branches must be at least 1 (1: one stream, no branch)"]
        if self.branches == 1:
            return [f"{name} shapes the branches, and branches is 1: one stream" for name, off in BRANCHES.items()
                    if getattr(self, name) != off]
        P, B, L = self.branch_from, self.branch_layers, self.n_layer
        problems = []
        if self.branch_fusion not in FUSIONS:
            problems.append(f"branch_fusion {self.branch_fusion!r}: concat or sum")
        if P < 0 or B < 1 or P + B > L:
            return problems + [f"branch_from is at least 0 and branch_layers at least 1, together at most the "
                               f"{L} layers"]
        if self.kinds[P] == SPARSE:  # a sparse layer reads its exact layer's keys, values and choice of tokens
            exact = max(n for n in range(1, P + 1) if self.kinds[n - 1] == EXACT)
            problems.append(f"branch_from {P} would start the branches on sparse layer {P + 1}, whose exact layer "
                            f"{exact} runs once before them: start the branches on an exact layer or a window layer")
        if P + B < L and self.kinds[P + B] == SPARSE:
            problems.append(f"the branches would end before sparse layer {P + B + 1}, whose exact layer runs in "
                            "each branch: end the branches before an exact layer or a window layer")
        # the second half's exact layers make their keys and values from the first half's output, the input of
        # layer first_half + 1: inside the branches there is one per branch, and a layer after them has none
        bridge = self.first_half + 1
        if P + 1 < bridge <= P + B and EXACT in self.kinds[P + B:]:
            exact = P + B + 1 + self.kinds[P + B:].index(EXACT)
            problems.append(f"the input of layer {bridge}, which the second half's exact layers make their keys "
                            f"and values from, would be one per branch, and exact layer {exact} after the branches "
                            f"reads it: start the branches at layer {bridge} or later, or end them after the last "
                            "exact layer")
        if self.loops:
            problems.append("branches and loops each cut the layers into parts of their own: leave one of them out")
        if self.grow_from is not None:
            problems.append("grow_from copies the layers of the sequential layout: leave it out with branches")
        if self.layer_losses:
            problems.append("layer_losses reads every layer of one stream, and branches make several")
        if self.value_residual:
            problems.append("value_residual mixes the first layer's values into the layers of its own pass: leave "
                            "it out with branches")
        if self.expert_pool > 1:
            problems.append("expert_pool shares experts between layers that follow each other, and branches run "
                            "side by side: leave one of them out")
        if self.residual_streams:
            problems.append("residual_streams gives each run of the layers streams of its own, and the branches' "
                            "parts are not such runs yet: leave one of them out")
        if self.latent_steps:
            problems.append("latent_steps runs every layer again for each step, and the branches run some of them "
                            "side by side: leave one of them out")
        return problems

    def _loop_problems(self):
        """Why the rules of the loop (LOOP_RULES) cannot go together with
        the rest of the config, one sentence each."""
        problems = []
        if self.loops == 0:
            problems += [f"{name} shapes the passes of a loop, and loops is 0: one pass" for name, off in
                         LOOP_RULES.items() if getattr(self, name) != off]
        if self.loop_decay is not None and not 0 < self.loop_decay < 1:
            problems.append("loop_decay must be above 0 and at most 1 (1 or left out: no decay)")
        if self.decay_last_pass and self.loop_decay is None:
            problems.append("decay_last_pass decays by loop_decay, which is left out")
        weights = self.loop_losses
        if weights is not None and self.loops:
            if len(weights) != self.loops + 1:
                problems.append(f"loop_losses gives one weight per pass: {self.loops + 1}, not {len(weights)}")
            elif min(weights) < 0 or not weights[-1] > 0:
                problems.append("loop_losses are at least 0, and the last pass's above 0: it is the pass the "
                                "model's scores come from")
        looped = self.loop_layers
        if looped is not None and self.loops and not self.loop_from:
            if not 1 <= looped < self.n_layer:
                problems.append(f"loop_layers must be between 1 and {self.n_layer - 1}, the layers but the last "
                                "(leave it out to loop every layer)")
            elif self.kinds[looped] == SPARSE:
                exact = max(n for n in range(1, looped + 1) if self.kinds[n - 1] == EXACT)
                problems.append(f"loop_layers {looped} would run sparse layer {looped + 1} once after the loop, "
                                f"while exact layer {exact}, whose keys, values and choice of tokens it reads, "
                                "runs on every pass: end the loop before an exact layer or a window layer")
        if self.loop_from and self.loops:
            looped = self.loop_layers
            if self.loop_from < 0 or looped is None:
                problems.append("loop_from is the layers run once before a loop of loop_layers layers: at least 0, "
                                "with loop_layers")
            elif self.loop_from + looped >= self.n_layer:
                problems.append(f"loop_from {self.loop_from} and loop_layers {looped} leave no layer after the loop: "
                                f"together at most {self.n_layer - 1}")
            elif (self.kinds[self.loop_from + looped] == SPARSE
                  and EXACT in self.kinds[self.loop_from:self.loop_from + looped]):
                # a sparse layer whose exact layer runs in the prelude reads its handoff, made once, on every pass
                # and in the coda; one whose exact layer runs in the loop must run in the loop too
                exact = max(n for n in range(1, self.loop_from + looped + 1) if self.kinds[n - 1] == EXACT)
                problems.append(f"the loop would end before sparse layer {self.loop_from + looped + 1}, whose exact "
                                f"layer {exact} runs on every pass: end the loop before an exact layer or a window "
                                "layer")
            if self.value_residual:
                problems.append("value_residual mixes the first layer's values into every pass, and loop_from runs "
                                "the first layer once before the loop: leave one of them out")
        if self.loop_message and self.loops:
            if self.loop_message < 0:
                problems.append("loop_message is the gate's bottleneck width: at least 0, 0 for no message")
            if self.loop_decay is not None:
                problems.append("loop_message starts every pass from h0 and lets the gate choose how much of the "
                                "pass before to take, which a fixed decay would also set: leave loop_decay out")
            if self.loop_kv:
                problems.append("loop_kv starts every pass from the embedding and reads the pass before through "
                                "keys and values: leave loop_message out")
        if self.loop_kv and self.loops:
            if self.loop_from:
                problems.append("loop_kv loops every layer from the embedding: leave loop_from out")
            if self.loop_decay is not None:
                problems.append("loop_kv starts every pass from the embedding, so no pass starts from a decayed "
                                "change: leave loop_decay out")
            if self.loop_layers is not None:
                problems.append("loop_kv loops every layer: the layers after a loop of the first ones would read "
                                "their own pass of the earlier tokens, not Mixture-of-Loops' decoder")
        if self.loops:
            problems += self._reading_problems()
            problems += self._group_and_adapter_problems()
        problems += self._halt_problems()
        if self.loop_streams and self.loops:
            problems += self._handover_problems()
        return problems

    def _group_and_adapter_problems(self):
        """Validation for loop_groups (BRT), loop_lora (Loop Matrix LoRA), and delta_loop (DeltaLoop)."""
        problems = []
        if type(self.loop_groups) is not int or self.loop_groups < 1:
            problems.append("loop_groups must be a whole number at least 1")
        elif self.loop_groups > 1:
            K, P, S = self.looped_layers, self.loop_from, self.loop_groups
            if K % S != 0:
                problems.append(f"loop_groups {S} must divide the {K} looped layers evenly")
            else:
                B = K // S
                for g in range(S - 1):
                    end = P + (g + 1) * B
                    if self.kinds[end] == SPARSE and EXACT in self.kinds[P + g * B:end]:
                        problems.append(f"loop_groups {S} cuts before sparse layer {end + 1}, whose exact layer "
                                        f"runs inside group {g + 1}: align group boundaries before window or exact")
            for name in ("loop_kv", "loop_message", "loop_reads", "loop_halt", "loop_losses", "loop_streams"):
                if getattr(self, name) != LOOP_RULES[name]:
                    problems.append(f"loop_groups > 1 cannot be combined with {name}: leave one out")
        if type(self.loop_lora) is not int or self.loop_lora < 0:
            problems.append("loop_lora must be 0 (off) or a rank above 0")
        elif self.loop_lora > 0 and self.loop_kv:
            problems.append("loop_lora adapts each loop pass, and loop_kv decodes one pass per token: leave one out")
        if type(self.delta_loop) is not int or self.delta_loop < 0:
            problems.append("delta_loop must be 0 (off) or a bottleneck rank above 0")
        elif self.delta_loop > 0 and self.loop_kv:
            problems.append("delta_loop caches the previous pass pre-W_O state, incompatible with loop_kv: leave one out")
        if type(self.loop_tbptt) is not int or self.loop_tbptt < 0:
            problems.append("loop_tbptt must be 0 (full BPTT) or the number of trailing passes with gradients")
        elif self.loop_tbptt > 0 and self.loop_kv:
            problems.append("loop_tbptt truncates standard loop passes, incompatible with loop_kv: leave one out")
        if type(self.loop_last_kv) is not bool:
            problems.append("loop_last_kv must be true or false")
        elif self.loop_last_kv and self.loop_kv:
            problems.append("loop_last_kv shares the final-pass KV cache across standard loop passes, incompatible "
                            "with loop_kv: leave one out")
        if self.loop_transition not in ("none", "local"):
            problems.append(f"loop_transition {self.loop_transition!r}: none or local")
        elif self.loop_transition == "local":
            if self.residual_streams or self.depth_memory != "none":
                problems.append("loop_transition local revises Attention Residuals pass boundaries: leave "
                                "residual_streams and depth_memory out")
            for name in ("loop_kv", "loop_streams"):
                if getattr(self, name):
                    problems.append(f"loop_transition local cannot be combined with {name}: leave one out")
            if self.loop_groups > 1:
                problems.append("loop_transition local applies to one shared loop core: leave loop_groups at 1")
        if type(self.loop_mixture) is not int or self.loop_mixture < 0 or self.loop_mixture == 1:
            problems.append("loop_mixture must be 0 (off) or at least 2 (number of trailing passes mixed)")
        elif self.loop_mixture >= 2:
            if self.loop_mixture > self.most_passes:
                problems.append(f"loop_mixture {self.loop_mixture} exceeds the {self.most_passes} passes of the loop")
            if self.loop_losses is not None:
                problems.append("loop_mixture mixes trailing passes' probabilities, and loop_losses averages their "
                                "cross-entropies: leave one out")
            if self.loop_halt or self.loop_kv or self.loop_groups > 1:
                problems.append("loop_mixture cannot be combined with loop_halt, loop_kv or loop_groups > 1")
        if self.loop_mixture_coda not in ("each", "last"):
            problems.append(f"loop_mixture_coda {self.loop_mixture_coda!r}: each or last")
        elif self.loop_mixture_coda == "last" and self.loop_mixture < 2 and self.loop_losses is None:
            problems.append("loop_mixture_coda last applies only with loop_mixture >= 2 or loop_losses")
        if type(self.loop_own_router) is not bool:
            problems.append("loop_own_router must be true or false")
        elif self.loop_own_router and self.loop_kv:
            problems.append("loop_own_router gives each pass its own router, incompatible with loop_kv: leave one out")
        for flag in ("loop_clr", "loop_fern_anchor", "loop_srp"):
            if type(getattr(self, flag)) is not bool:
                problems.append(f"{flag} must be true or false")
        active_transitions = [f for f in ("loop_clr", "loop_fern_anchor", "loop_srp") if getattr(self, f)]
        if len(active_transitions) > 1:
            problems.append(f"{', '.join(active_transitions)} each define the cross-loop state update: pick at most one")
        for flag in active_transitions:
            for other in ("loop_kv", "loop_anchor", "loop_streams"):
                if getattr(self, other):
                    problems.append(f"{flag} cannot be combined with {other}: leave one out")
            if self.loop_message:
                problems.append(f"{flag} cannot be combined with loop_message: leave one out")
            if self.loop_decay is not None:
                problems.append(f"{flag} cannot be combined with loop_decay: leave one out")
            if self.loop_groups > 1:
                problems.append(f"{flag} applies to one shared loop core: leave loop_groups at 1")
        if self.loop_srp:
            if self.delta_loop > 0:
                problems.append("loop_srp shifts cross-loop states by one token, incompatible with delta_loop "
                                "(same-position pre-W_O cache): leave one out")
            if self.loop_reads > 0:
                problems.append("loop_srp shifts cross-loop states by one token, incompatible with loop_reads: "
                                "leave one out")
        if type(self.loop_connection) is not bool:
            problems.append("loop_connection must be true or false")
        elif self.loop_connection:
            if self.loop_kv:
                problems.append("loop_connection reuses each layer's previous-pass update, incompatible with "
                                "loop_kv: leave one out")
            if self.loop_srp:
                problems.append("loop_connection reuses same-position previous-pass updates, incompatible with "
                                "loop_srp: leave one out")
            if self.loop_groups > 1:
                problems.append("loop_connection applies to one shared loop core: leave loop_groups at 1")
        return problems

    def _halt_problems(self):
        """Why the loop's halting (loop_halt) cannot go with the rest of the config, one sentence each."""
        if not self.loop_halt:
            return [f"{name} shapes the loop's halting, and loop_halt is off: leave it out" for name in
                    ("loop_halt_weight", "loop_halt_prior") if getattr(self, name) != LOOP_RULES[name]]
        problems = []
        if self.loop_halt_weight < 0 or not 0 < self.loop_halt_prior < 1:
            problems.append("loop_halt_weight must be at least 0, and loop_halt_prior between 0 and 1")
        if self.loop_kv:
            problems.append("loop_kv reads one pass a token in generation, with no pass whose output a router "
                            "could weigh: leave one of them out")
        if self.loop_draw is not None:
            problems.append("loop_draw changes the number of passes from update to update, and the halting's prior "
                            "and the router's exits are over a fixed number: leave one of them out")
        if self.loop_losses is not None:
            problems.append("loop_losses scores several passes through the head, and halting mixes them into one "
                            "output: leave one of them out")
        return problems

    def _handover_problems(self):
        """Why loop_streams cannot go with the rest of the config, one
        sentence each, for a config that loops."""
        problems = []
        if not self.residual_streams:
            problems.append("loop_streams hands the streams of Multi-Gate Residuals from one part of the loop to the "
                            "next, and residual_streams is 0: there are none")
        if not self.loop_from:
            problems.append("loop_streams starts the loop from the prelude's streams, and without loop_from the first "
                            "pass would start from the embedding alone and fill its streams while the later passes "
                            "start full, one set of pools and gates for two layouts: set loop_from")
        if self.loop_kv:
            problems.append("loop_streams hands each pass's streams to the next, and loop_kv starts every pass from "
                            "the embedding and reads the pass before through keys and values: leave one of them out")
        if self.branches > 1:
            problems.append("loop_streams hands the streams along the loop's parts, and branches cut the layers into "
                            "parts of their own with no streams handed between them: leave one of them out")
        if self.loop_reads and not self.loop_blocks:
            problems.append("loop_reads reads the pass before's output, and with loop_streams a pass hands on n "
                            "streams and no one output: set loop_blocks, so the reads take its block sums")
        return problems

    def _reading_problems(self):
        """Why the loop's reads, draw, schedule and anchor (loop_reads, loop_blocks,
        loop_normed, loop_draw, loop_schedule, loop_anchor) cannot go with the rest of the
        config, one sentence each, for a config that loops."""
        problems = []
        new = [name for name in ("loop_reads", "loop_blocks", "loop_normed", "loop_draw", "loop_anchor",
                                   "loop_schedule", "loop_history")
               if getattr(self, name) != LOOP_RULES[name]]
        if self.loop_kv and new:
            problems.append(f"{', '.join(new)}: loop_kv reads the pass before through keys and values, one pass a "
                            "token in generation, where the loop's reads, draw and anchor have no place: leave loop_kv "
                            "out")
        if self.loop_reads < 0:
            problems.append("loop_reads is the bottleneck width of each looped sublayer's gate: at least 0, 0 for none")
        reads = self.loop_reads > 0 or self.loop_message > 0
        if (self.loop_blocks or self.loop_normed) and not reads:
            problems.append("loop_blocks and loop_normed shape what the loop's gates read, and there is none: set "
                            "loop_reads or loop_message")
        if self.loop_history and not self.loop_blocks:
            problems.append("loop_history gives each reader the block sums of every earlier pass to mix by its query, "
                            "and a reader has a query with loop_blocks only (loop_reads or loop_normed alone read one "
                            "source): set loop_blocks, with loop_reads or loop_message")
        weights = self.loop_draw
        if weights is not None:
            if not weights or any(w < 0 for w in weights) or not sum(weights) > 0:
                problems.append("loop_draw weighs each number of passes from 1: at least 0 each, above 0 in all")
            if self.loop_losses is not None:
                problems.append("loop_losses weighs a fixed number of passes, and loop_draw changes it from update to "
                                "update: leave one of them out")
        if self.loop_schedule is not None:
            pairs = self.loop_schedule
            if not pairs or any(len(pair) != 2 or pair[0] < 1 or pair[1] < 1 for pair in pairs):
                problems.append("loop_schedule is (passes, updates) pairs, each at least 1")
            if self.loop_draw is not None:
                problems.append("loop_schedule and loop_draw each set the passes of an update: leave one of them out")
            if self.loop_losses is not None:
                problems.append("loop_losses weighs a fixed number of passes, and loop_schedule changes it from update "
                                "to update: leave one of them out")
        if self.loop_anchor:
            if not reads:
                problems.append("loop_anchor starts every pass from h0, so without loop_reads or loop_message no pass "
                                "would read the one before: set one of them")
            if self.loop_decay is not None:
                problems.append("loop_anchor starts every pass from h0 normalized, and loop_decay from a decayed "
                                "change: leave loop_decay out")
            if self.loop_own_mix:
                problems.append("loop_anchor lets no part of the loop know its pass, and loop_own_mix gives each pass "
                                "sums of its own: leave loop_own_mix out")
        return problems

    def _feedback_problems(self):
        """Why latent feedback cannot go with the rest of the config, one sentence each."""
        if not self.feedback:
            return [f"{key} is read only with feedback true" for key, off in FEEDBACK.items()
                    if key != "feedback" and getattr(self, key) != off]
        problems = []
        if type(self.feedback) is not bool:
            problems.append("feedback is true or false")
        if self.feedback_mode not in ("single", "asymmetric"):
            problems.append(f"feedback_mode {self.feedback_mode!r}: single or asymmetric")
        if self.feedback_loss not in ("all", "later"):
            problems.append(f"feedback_loss {self.feedback_loss!r}: all or later")
        if self.feedback_mode == "asymmetric":
            if self.residual_streams:
                problems.append("feedback_mode asymmetric feeds two initial sources into Attention Residuals: "
                                "leave residual_streams out")
            if self.depth_memory != "none":
                problems.append("feedback_mode asymmetric feeds two initial sources into Attention Residuals: "
                                "leave depth_memory out")
            if self.grow_from is not None:
                problems.append("feedback_mode asymmetric feeds two initial sources into Attention Residuals: "
                                "leave grow_from out")
        if self.loops or self.loop_kv:
            problems.append("feedback runs the whole stack again for each feedback pass, and a loop's passes would "
                            "run inside each of them: leave loops out")
        if self.layer_losses:
            problems.append("layer_losses reads each layer of one pass, and feedback makes several")
        if self.latent_steps:
            problems.append("latent_steps reads the token's embedding, not the state feedback sends it, so its "
                            "feedback passes would all give the same loss: leave one of them out")
        return problems

    def _memory_problems(self):
        """Why window_memory cannot go with the rest of the config, one sentence each."""
        if not self.window_memory:
            return []
        if self.window_memory < 0:
            return ["window_memory is the chunks each window layer keeps: at least 0, 0 for none"]
        problems = []
        if self.d_model % 8:
            problems.append("window_memory's scorer is half as wide as the model in 4 heads: d_model a multiple of 8")
        if self.vocab_size > 2 ** 24:
            problems.append("window_memory keeps its chunks' ids in a cache of FP32 values: a vocabulary of at most "
                            "2^24 ids")
        if self.loop_kv:
            problems.append("window_memory keeps a window layer's own keys and values, and loop_kv's later passes "
                            "read keys and values made of the pass before: leave one of them out")
        if self.latent_steps or self.branches > 1 or self.feedback:
            problems.append("window_memory decides once per pass over the layers which chunks they keep, and "
                            "latent_steps, branches and feedback run them in passes of their own: leave them out")
        if WINDOW in self.parallax:
            problems.append("window_memory's window layers read their chunks without parallax's probe: leave "
                            "window out of parallax")
        if self.softpick:
            problems.append("window_memory's window layers weigh their chunks by a softmax of their own: leave "
                            "softpick out")
        return problems

    def _grow_problems(self):
        """Why grow_from cannot go with the rest of the config, one sentence each."""
        if self.grow_from is None:
            return []
        given = dict(self.grow_from)
        if set(given) != {"window_layers", "sparse_layers"}:
            return ["grow_from gives the layout trained first: window_layers and sparse_layers, nothing else"]
        if not (1 <= given["window_layers"] <= self.window_layers and 1 <= given["sparse_layers"] <= self.sparse_layers):
            return ["grow_from's window_layers and sparse_layers are from 1 to the model's own"]
        problems = []
        if given["window_layers"] == self.window_layers and given["sparse_layers"] == self.sparse_layers:
            problems.append("grow_from is the model's own layout: nothing to grow")
        if self.loops or self.loop_kv or self.layer_losses:
            problems.append("grow_from runs a subset of the layers once each: no loop and no layer_losses")
        if self.delta_layers or self.key_memory_layers or self.engram_layers:
            problems.append("grow_from copies each layer from one of the same kind: leave out delta_layers, "
                            "key_memory_layers and engram_layers, which make layers of one kind differ")
        return problems

    def _shallow(self):
        """The config of the layout grown from: grow_from's values, Attention Residuals in its full form when the
        model's are, else in as many groups for each sublayer as near as it goes."""
        given = dict(self.grow_from)
        n = len(layer_kinds(given["window_layers"], self.sparse_groups, given["sparse_layers"]))
        groups = 2 * n if self.residual_groups == 2 * self.n_layer else max(1, round(self.residual_groups * n / self.n_layer))
        return replace(self, window_layers=given["window_layers"], sparse_layers=given["sparse_layers"],
                       residual_groups=groups, grow_from=None)

    @property
    def shallow_layers(self) -> tuple:
        """The layers (numbered from 1) a model with grow_from runs before it grows: as many of each kind as the
        layout grown from has, the first of that kind. Growing gives every other layer the weights of a layer it
        ran, of the same kind, in turn (grown_from): within each kind the layers ran repeat in order, as G_stack
        repeats a whole small model (Stacking Your Transformers, arXiv 2405.15319)."""
        wanted = {kind: self._shallow().kinds.count(kind) for kind in (WINDOW, EXACT, SPARSE)}
        seen = {kind: 0 for kind in wanted}
        found = []
        for number, kind in enumerate(self.kinds, 1):
            if seen[kind] < wanted[kind]:
                found.append(number)
            seen[kind] += 1
        return tuple(found)

    @property
    def grown_from(self) -> dict:
        """For each layer a model with grow_from does not run before it grows, the layer whose weights it takes:
        the k-th layer of a kind takes the (k mod m)-th of the m of that kind it ran."""
        ran = self.shallow_layers
        source = {}
        for kind in (WINDOW, EXACT, SPARSE):
            mine = [n for n, k in enumerate(self.kinds, 1) if k == kind]
            theirs = [n for n in mine if n in ran]
            for rank, number in enumerate(mine):
                if number not in ran:
                    source[number] = theirs[rank % len(theirs)]
        return source

    def shallow_numbers(self) -> dict:
        """numbers() of the layout grown from: what a model with grow_from computes before it grows
        (wpt_orders.counts)."""
        return self._shallow().numbers()

    def grown(self):
        """The config once grown: the same, grow_from left out."""
        return replace(self, grow_from=None)

    @property
    def looped_layers(self) -> int:
        """How many layers the loop runs on every pass, after the loop_from
        layers of its prelude: loop_layers, or every layer after them."""
        return self.n_layer - self.loop_from if self.loop_layers is None else self.loop_layers

    @property
    def most_passes(self) -> int:
        """The most passes the loop runs: loops + 1, or more when training
        draws more (loop_draw, loop_schedule)."""
        return max(self.loops + 1, len(self.loop_draw or ()), *(pair[0] for pair in self.loop_schedule or ()))

    def is_looped(self, number: int) -> bool:
        """Whether layer `number` (from 1) runs inside the loop."""
        return self.loops > 0 and self.loop_from < number <= self.loop_from + self.looped_layers

    @property
    def loop_group_ranges(self) -> tuple:
        """Tuple of 1-indexed range objects for each contiguous loop group (length loop_groups)."""
        P, K, S = self.loop_from, self.looped_layers, self.loop_groups
        B = K // S
        return tuple(range(P + g * B + 1, P + (g + 1) * B + 1) for g in range(S))

    @property
    def loop_ends(self) -> tuple:
        """For each sublayer of the loop (the looped layers'), whether it ends
        its group of residual_groups: the groups cut where the loop ends, as
        its sums of Attention Residuals are (WPT)."""
        L, K, P = self.n_layer, self.looped_layers, self.loop_from
        ends = group_ends(2 * L, self.residual_groups)
        return ends if K == L else ends[2 * P:2 * (P + K) - 1] + (True,)

    @property
    def pass_weights(self) -> tuple:
        """Each pass's weight in the next-token loss, summing to 1: the
        weights of loop_losses divided by their sum (Mixture-of-Loops'
        Eq. 8), or 1 for the last pass alone."""
        if self.loop_losses is None:
            return (0,) * self.loops + (1,)
        total = sum(self.loop_losses)
        return tuple(weight / total for weight in self.loop_losses)

    def numbers(self) -> dict:
        """The config as config.json holds it: every number, the rules of the
        loop (LOOP_RULES), of the parametrization (TRANSFER), of the
        multipliers (MULTIPLIERS), of Future Summary Prediction
        (FUTURE_SUMMARY), of the latent steps (LATENT), of the branches
        (BRANCHES), of latent feedback (FEEDBACK), of the log-linear
        layers (LOGLINEAR) and of the table's bands (TABLE_BANDS),
        rebalance, residual_streams, attention_start, sentinels, parallax,
        forget_gate, window_memory and softpick left out where they are off,
        so a model that uses none of them is described as before they
        existed."""
        off = {**LOOP_RULES, **TRANSFER, **MULTIPLIERS, **FUTURE_SUMMARY, **LATENT, **BRANCHES, **FEEDBACK, **LOGLINEAR,
               **TABLE_BANDS, **DEPTH_MEMORY}
        found = {key: value for key, value in asdict(self).items()
                 if (key not in off or value != off[key]) and not (key == "grow_from" and value is None)
                 and not (key == "rebalance" and not value) and not (key == "residual_streams" and value == 0)
                 and not (key == "attention_start" and value == "plain")
                 and not (key == "sentinels" and value == 0) and not (key == "parallax" and not value)
                 and not (key == "forget_gate" and not value)
                 and not (key == "window_memory" and value == 0)}
        if not found.get("softpick"):
            found.pop("softpick", None)
        if "multiplied" in found:
            found["multiplied"] = list(found["multiplied"])
        if "grow_from" in found:
            found["grow_from"] = dict(found["grow_from"])
        if found.get("mixed_activations") == 1:  # off: left out, as the options above
            del found["mixed_activations"]
        return found

    @property
    def kinds(self):
        """The kind of each layer, in order (layer_kinds)."""
        return layer_kinds(self.window_layers, self.sparse_groups, self.sparse_layers)

    @property
    def n_layer(self):
        return len(self.kinds)

    @property
    def first_half(self):
        """The layers of the first half, whose output the second half's
        exact layers make their keys and values from."""
        return 2 * self.window_layers + 1

    def save(self, path):
        Path(path).write_text(json.dumps(self.numbers(), indent=2) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
