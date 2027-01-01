"""What a model order's `model` numbers make: its layers, its parameters
and the training compute of one token.

Pure functions of the numbers, counted as wpt_model builds the model
(wpt-training's tests check the counts against the model itself):

    layer_kinds   the kind of each layer, in order
    parameters    without and with the vocabulary tables (the embedding
                  and the output head, or the one table of `tied_tables`,
                  its rows in bands with `table_bands`, and the
                  embedding's rows of `sentinels`)
    table_rows    the numbers the output head's rows hold, the one
                  table's with `tied_tables`, in bands with `table_bands`
    active_parameters
                  the parameters one token uses: without the vocabulary
                  tables, with only the top_k routed experts of each layer,
                  and without Engram's lookup tables
    compute_per_token
                  the FLOPs of training on one token: 6 x the active
                  parameters + 12 x layers x d_model x window (DeepSeek
                  LLM's attention term, twice in a layer of a kind
                  `parallax` names), plus In-Place TTT's work, for each
                  pass of the loop, plus 6 x vocabulary x d_model for each
                  time the output head reads a token (every pass the loss
                  weighs, the multi-token prediction block, and Future
                  Summary Prediction's head), plus the
                  layers after a loop that run again for each earlier pass
                  the loss weighs; a loop KV model's Memories run in the
                  passes after the first only; with latent_steps l,
                  every layer l + 1 times, the attention term of step k
                  k times (it reads k steps of every token), and the head
                  once more for each step but the last, forward only (the
                  halting penalty's target probabilities); with latent
                  feedback's passes, the layers, the final norm and the output head
                  again for each pass after the first, with the fusion's
                  W^U and W^G (feedback_parameters)
    layers_compute_per_token
                  the part of it the layers compute; with branches, the
                  layers of every branch, each once
    scored_pass_compute
                  the FLOPs of one pass over padded sequences whose
                  output head reads only some of their tokens, training or
                  forward only: what the methods that learn the tokens of
                  conversations spend
"""

import math

# what wpt_model fixes for every model
SHARED_EXPERTS = 2
HASH_LAYERS = 3                  # unless the order says (hash_layers): the first 3 layers' experts are hash-routed
CONV_KERNEL = 4                  # Engram's short convolution
KEY_MEMORY_HEADS = 4             # a memory of product keys' queries per token (wpt_model.key_memory)
KEY_MEMORY_TOP = 16              # the rows each of its heads reads
TTT_EVERY, TTT_KERNEL = 6, 5     # In-Place TTT in layers 1, 7, 13, ...; its target's convolution
FLOPS_PER_PARAMETER = 6          # a training token's forward and backward pass through each weight
DELTA_CHUNK = 64                # the smallest chunk of a Gated DeltaNet (wpt_model.delta.CHUNK)
DELTA_MAX_CHUNK = 64            # the largest chunk a pass may use (wpt_model.delta.MAX_CHUNK)
LOGLINEAR_LEVELS = 16           # levels of each hierarchy of a log-linear layer (wpt_model.loglinear.LEVELS)
ATTENTION_FLOPS = 12             # DeepSeek LLM's attention term: 12 x layers x width x window
# whatever the number and width of the query heads, so more of either is compute this count does not see
MTP_HEADS = 1                    # the multi-token prediction block's scores, read through the output head
ROPE_DIMS = 64                   # the rotary dimensions of a window layer's queries and keys (wpt_model.attention)
MEMORY_CHUNK = 16                # tokens per chunk of a window memory (wpt_model.window_memory.CHUNK)
MEMORY_WINDOW_CHUNKS = 8         # chunks of a window layer's window of 128 tokens (WINDOW_CHUNKS)
SCORER_BLOCKS = 2                # the window memory scorer's blocks (SCORER_BLOCKS)


def delta_chunk(block_size: int) -> int:
    """The chunk a Gated DeltaNet pass of block_size tokens uses: the same rule as wpt_model.delta.chunk_for."""
    limit = min(DELTA_MAX_CHUNK, max(DELTA_CHUNK, block_size // 4))
    chunk = 1 << (limit.bit_length() - 1)
    while chunk > DELTA_CHUNK and block_size % chunk:
        chunk //= 2
    return chunk if block_size % chunk == 0 else DELTA_CHUNK


def layer_kinds(model: dict) -> list[str]:
    """The kind of each layer of a model order's `model`, in order
    (wpt_model.config.layer_kinds): window_layers window layers on each
    side of an exact layer, then sparse_groups groups of an exact layer
    and sparse_layers sparse layers."""
    window, groups, sparse = model["window_layers"], model["sparse_groups"], model["sparse_layers"]
    return ["window"] * window + ["exact"] + ["window"] * window + (["exact"] + ["sparse"] * sparse) * groups


def layer_count(model: dict) -> int:
    """The layers of a model order's `model`."""
    return len(layer_kinds(model))


def built_layers(model: dict) -> list[int]:
    """The number (from 1) of every layer the model builds, in order: its
    layers, then with branches (`branches` above 1) the branch_layers
    layers after the first branch_from once more for each branch after the
    first, each a layer of its own with the number and kind of the one it
    stands beside."""
    numbers = list(range(1, layer_count(model) + 1))
    start, length = model.get("branch_from", 0), model.get("branch_layers", 0)
    return numbers + list(range(start + 1, start + length + 1)) * (model.get("branches", 1) - 1)


def fusion(model: dict) -> int:
    """The parameters of the fusion of the branches' outputs: an RMSNorm
    per branch, and with branch_fusion "concat" (the default) the
    projection of them side by side back to d_model; 0 without branches."""
    K, D = model.get("branches", 1), model["d_model"]
    if K == 1:
        return 0
    return K * D + (K * D * D if model.get("branch_fusion", "concat") == "concat" else 0)


def _primes_from(start: int, count: int) -> list[int]:
    """The count smallest primes at or above start (wpt_model.engram's table sizes)."""
    found, n = [], max(start, 2)
    while len(found) < count:
        if all(n % p for p in range(2, math.isqrt(n) + 1)):
            found.append(n)
        n += 1
    return found


def parameters(model: dict, vocab_size: int) -> tuple[int, int]:
    """(parameters without the vocabulary tables, every parameter) of the
    model wpt_model builds from these numbers (a model order's `model`):
    two tables, the embedding and the output head, or one with
    `tied_tables`, its rows in bands with `table_bands` (table_rows), the
    memory head's W₂ of memory_head rows, and Future Summary Prediction's
    bias, one per token (future_summary); then the embedding's `sentinels`
    rows beyond the vocabulary, among the tables. Latent feedback's
    matrices and norms (feedback_parameters) and the bands' projections
    (band_projections) count among the first."""
    count = _count(model, active=False)
    tables = ((0 if model.get("tied_tables") else model["d_model"]) + model.get("memory_head", 0)
              + (1 if model.get("future_summary") else 0))
    return count, (count + table_rows(model, vocab_size) + tables * vocab_size
                   + model.get("sentinels", 0) * model["d_model"])


def _bands(model: dict, vocab_size: int) -> list[tuple[int, int]]:
    """(ids, width) of each band of the one table's rows (wpt_model.bands): band k from the k-th edge of
    `table_bands`, share x vocab_size rounded, its rows d_model / table_factor^k wide; one band without them."""
    shares = list(model.get("table_bands") or ())
    edges = [0, *(round(share * vocab_size) for share in shares), vocab_size]
    factor = model.get("table_factor", 4)
    return [(b - a, model["d_model"] // factor ** k) for k, (a, b) in enumerate(zip(edges, edges[1:]))]


def table_rows(model: dict, vocab_size: int) -> int:
    """The numbers the output head's rows hold, the one table's with `tied_tables`: vocab_size x d_model, or
    with `table_bands` each band's ids times its rows' width. Every token's score reads them all."""
    return sum(ids * width for ids, width in _bands(model, vocab_size))


def band_projections(model: dict) -> int:
    """The parameters of the projections of the table's bands after the first (wpt_model.bands): d_model x
    each band's width; 0 without `table_bands`."""
    D, factor = model["d_model"], model.get("table_factor", 4)
    return sum(D * (D // factor ** k) for k in range(1, len(model.get("table_bands") or ()) + 1))


def active_parameters(model: dict) -> int:
    """The parameters one token uses, of the model wpt_model builds from
    these numbers: `parameters` without the vocabulary tables, with the
    top_k routed experts of each layer instead of all n_experts, and
    without Engram's lookup tables (the rows read by hash; its projections
    count)."""
    return _count(model, active=True)


def _count(model: dict, active: bool) -> int:
    layers, rest = _counts(model, active)
    return sum(layers) + rest


def _counts(model: dict, active: bool) -> tuple[list[int], int]:
    """(the parameters of each layer, in the order of built_layers, those
    of the rest: the final norm, the multi-token prediction block, the
    fusion of the branches), as _count counts them."""
    D = model["d_model"]
    H, c = model["attention_heads"], model["attention_head_dim"]
    streams = model.get("residual_streams", 0)
    dm_mode = model.get("depth_memory", "none")
    dm_step = depth_memory_step(model) if dm_mode != "none" else 0
    # a sum of Attention Residuals: its query and its norm's weight; with Multi-Gate Residuals, a pool: its query;
    # with Linear Depth Memory, one write and one read cell per sublayer (plus step 0 per instance in rest)
    norm, mix = D, dm_step if dm_step else (D if streams else 2 * D)
    stream_gate = D + streams + 1  # a gate of Multi-Gate Residuals: its vector, its streams' biases and its forget slot's
    queries, keys = D * H * c + c, D * c + c  # each with its norm, per head or for the one key-value head
    read = H // 2 if model.get("differential") else H  # the heads the output reads: pairs when differential
    paired = 5 * c if model.get("differential") else 0  # a differential layer's four lambda vectors and its norm
    gated = D * read * c + H  # a window or sparse layer's gate and sinks
    # a Gated DeltaNet: q, k, v, gate and output, the convolutions of q, k and v, b and a with a's two vectors,
    # and the norm of its heads
    delta = 5 * D * H * c + 3 * H * c * CONV_KERNEL + 2 * D * H + 2 * H + c
    # a log-linear one adds its levels' weights (a projection with its bias); a bilateral one the origin levels'
    # weights the same way, its write (D -> H) and its mix of the two branches (D -> 2 H), each with a bias
    levels = (D + 1) * H * LOGLINEAR_LEVELS
    loglinear = levels + (levels + (D + 1) * H + (D + 1) * 2 * H if model.get("loglinear_mode") == "bilateral" else 0)
    matching = (D * H * c, D * c) if model.get("token_matching") else (0, 0)  # the token's row, read by q and k
    biases = (H + 1) * ROPE_DIMS if model.get("attention_start") == "poisson" else 0  # rotary query-key biases
    probed = set(model.get("parallax", ()))  # the kinds whose layers hold a Parallax probe: W_R and its norm
    probe = {kind: D * H * c + c if kind in probed else 0 for kind in ("window", "exact", "sparse")}
    # the multipliers of q, k, v, the gate and the output
    q, k, v, gate, out = ((H * c, D), (c, D), (c, D), (read * c, D), (D, read * c))
    scales = {"window": multipliers(model, "attention", q, k, v, gate, out),
              "exact": multipliers(model, "attention", q, k, v, out),
              "sparse": multipliers(model, "attention", q, gate, out), "delta": 0}
    attention = {"window": queries + keys + D * c + gated + read * c * D + paired + sum(matching) + biases
                 + probe["window"],
                 "exact": queries + keys + D * c + read * c * D + paired + sum(matching) + probe["exact"],
                 "sparse": queries + gated + read * c * D + paired + matching[0] + probe["sparse"], "delta": delta}
    attention = {kind: count + scales[kind] for kind, count in attention.items()}
    forgets = set(model.get("forget_gate", ()))  # the kinds whose layers hold a forget gate: a weight and bias per head
    attention = {kind: count + ((D + 1) * H if kind in forgets else 0) for kind, count in attention.items()}

    def feed_forward(width, hidden):
        return 3 * width * hidden + multipliers(model, "shared", (hidden, width), (hidden, width), (width, hidden))

    def experts(hashed):
        L, E, n = model["latent_width"], model["expert_width"], model["n_experts"]
        k, nulls = model["top_k"], 0 if hashed else model.get("null_experts", 0)
        chosen = n if hashed else n * model.get("expert_pool", 1)  # a pool's experts: its layers' n each, held once
        routed = round(k * chosen / (chosen + nulls)) if active else n  # a balanced router's per token, nulls left out
        shared = SHARED_EXPERTS * feed_forward(D, model["shared_width"])
        capacity = 1 if hashed else model.get("shared_capacity", 1)
        if active:  # a token goes through the shared experts at the share capacity of the depth router's layers
            shared = round(shared * capacity)
        G = model.get("expert_groups", 1)
        count = shared + 2 * D * L + L + 3 * routed * E * L + (D if capacity < 1 else 0)  # the depth router
        count += multipliers(model, "latent", (L, D), (D, L))
        count += routed * G * multipliers(model, "routed", (E, L // G), (E, L // G), (L // G, E))  # per expert
        token_norm = D if model.get("context_routing") else 0  # context routing's norm of the token's embedding
        K = model.get("mixed_activations", 1)  # the weights of the activations each shared expert and group mixes
        count += (SHARED_EXPERTS + G) * K * D if K > 1 else 0
        return count if hashed else count + D * (chosen + nulls) * model.get("expert_groups", 1) + token_norm  # a router per group

    def engram():
        tables = (model["engram_order"] - 1 + (model.get("engram_word", 0) > 0)) * model["engram_heads"]
        width = tables * model["engram_dim"]
        rows = 0 if active else sum(_primes_from(model["engram_table_size"], tables))
        return rows * model["engram_dim"] + 2 * width * D + 3 * D + D * CONV_KERNEL

    def key_memory():
        rows = model.get("key_memory_rows", 0)
        side = round(rows ** 0.5)
        read = KEY_MEMORY_HEADS * KEY_MEMORY_TOP if active else rows  # the value rows a token reads, or all held
        # its queries, every half-key (each token scores them all), the value rows, its gate and its output
        return KEY_MEMORY_HEADS * D * D + KEY_MEMORY_HEADS * side * D + read * D + 2 * D * D

    ttt = D * TTT_KERNEL + D * D  # In-Place TTT's convolution and W_target
    layers = []
    kinds = layer_kinds(model)
    for number in built_layers(model):
        kind = kinds[number - 1]
        own = attention["delta" if number in model.get("delta_layers", ()) else kind]
        own += loglinear if number in model.get("loglinear_layers", ()) else 0
        gates = _gated(model, number) * stream_gate
        count = own + experts(number <= model.get("hash_layers", HASH_LAYERS)) + 2 * norm + 2 * mix + gates
        count += memory(model) if kind != "sparse" else 0
        count += 2 * D * CONV_KERNEL if model.get("canon_layers") else 0  # its two Canon convolutions
        count += 2 if model.get("value_residual") and number > 1 and kind != "sparse" and number not in model.get("delta_layers", ()) else 0  # its two weights
        if kind == "window" and number not in model.get("delta_layers", ()):  # a window memory's key per slot
            count += model.get("window_memory", 0) * c
        if model.get("loop_own_mix") and _looped(model, number):  # each later pass's own two sums, read by its
            count += (_most_passes(model) - 1) * (2 * mix + gates)  # tokens (the compute counts each pass's as all's)
        if (model.get("loop_own_router") and _looped(model, number)
                and number > model.get("hash_layers", HASH_LAYERS)):
            chosen = model["n_experts"] * model.get("expert_pool", 1)
            nulls = model.get("null_experts", 0)
            count += (_most_passes(model) - 1) * D * (chosen + nulls) * model.get("expert_groups", 1)
        if model.get("loop_reads") and _looped(model, number):  # its two sublayers' reads of the pass before: each a
            # gate (two norms, P 2D -> b, F and G b -> D) and with loop_blocks its reader's query (wpt_model.loop_reads)
            count += 2 * (2 * D + 4 * D * model["loop_reads"] + (D if model.get("loop_blocks") else 0))
        if model.get("delta_loop") and _looped(model, number) and number not in model.get("delta_layers", ()):
            # DeltaLoop pre-W_O controller: erase (2 H_r x H_r), down ((d + 2 H_r) x r_g), up (r_g x d), scale (1)
            r_g, d_r = model["delta_loop"], read * c
            count += 2 * read * read + (2 * d_r + 2 * read) * r_g + 1
        if model.get("loop_lora") and _looped(model, number):
            # Loop Matrix LoRA on looped layer's attention and shared FFN projections
            L_p, q = _most_passes(model), model["loop_lora"]
            attn_kind = "delta" if number in model.get("delta_layers", ()) else kind
            attn_shapes = {
                "window": ((D, H * c), (D, c), (D, c), (D, read * c), (read * c, D)),
                "exact": ((D, H * c), (D, c), (D, c), (read * c, D)),
                "sparse": ((D, H * c), (D, read * c), (read * c, D)),
                "delta": ((D, H * c), (D, H * c), (D, H * c), (D, H * c), (H * c, D)),
            }[attn_kind]
            sw = model["shared_width"]
            ffn_shapes = ((D, sw), (D, sw), (sw, D)) * SHARED_EXPERTS
            count += sum(L_p * q * (i + o) + L_p * L_p for i, o in attn_shapes + ffn_shapes)
        count += engram() if number in model["engram_layers"] else 0
        count += key_memory() if number in model.get("key_memory_layers", ()) else 0
        count += ttt if model.get("ttt", True) and _changes(number) else 0
        layers.append(count)
    multi_token = (2 * norm + 2 * D * D + norm + attention["window"] - sum(matching) + norm
                   + feed_forward(D, SHARED_EXPERTS * model["shared_width"]) + norm)
    # Future Summary Prediction's head: the multi-token prediction block's layer without its join and its two norms
    # (its bias, one per token, is counted with the vocabulary's tables)
    summary = multi_token - 2 * norm - 2 * D * D if model.get("future_summary") else 0
    # the first sublayer reads the embedding without a sum, and the output head reads one: 2 sums per layer (with
    # loop_layers, the loop's output and the coda's first sublayer stand for them; with branches, each branch's
    # output and the first sublayer of the part after it)
    r = model.get("memory_head", 0)
    grams = (model["engram_order"] - 1 + (model.get("engram_word", 0) > 0)) * model["engram_heads"]
    rows = 0 if active else sum(_primes_from(model["engram_table_size"], grams)) * model["engram_dim"]
    memory_head = rows + grams * model["engram_dim"] * r + r if r else 0  # its W₂ is a vocabulary table (parameters)
    K = model.get("head_facets", 1)
    facets = K * D * D + K * D + D * K if K > 1 else 0  # the mixture of softmaxes' P_k with their biases, and U
    # the spelling's table, held only as Engram's: a token reads a few of its rows
    spelling = 0 if active or not model.get("spelling") else (model["spelling_buckets"] + 1) * D
    b = model.get("loop_message", 0)  # each later pass's gate: its two norms, P (2D -> b), F and G (b -> D), and with
    #                                    loop_blocks its reader's query; with loop_anchor one gate for every pass
    passes = 1 if model.get("loop_anchor") else _most_passes(model) - 1
    gates = passes * (2 * D + 4 * D * b + (D if model.get("loop_blocks") else 0)) if b else 0
    # the halting router of the latent steps, or of the loop (loop_halt): a weight and a bias
    router = D + 1 if model.get("latent_steps") or model.get("loop_halt") else 0
    # the final norm, the multi-token prediction block, Future Summary Prediction's head, the head's facets, the
    # memory head (its tables held only), the loop's gates, the latent steps' router, the fusion of the branches, latent feedback's fusion
    # the window memory's scorer, which a token does not run: it runs once per chunk (compute_per_token)
    scorer = 0 if active else scorer_parameters(model)
    dm_extra = depth_memory_instances(model) * dm_step if dm_step else 0
    transitions = helix_transition_parameters(model)
    loop_ops = ((D if model.get("loop_clr") else 0)
                + (D * D if model.get("loop_fern_anchor") else 0)
                + (D if model.get("loop_srp") else 0)
                + ((_most_passes(model) - 1) * sum(_looped(model, n) for n in built_layers(model))
                   if model.get("loop_connection") else 0))
    return layers, (norm + multi_token + summary + facets + memory_head + spelling + gates + router + fusion(model)
            + feedback_parameters(model) + scorer + band_projections(model) + dm_extra + transitions + loop_ops)


def helix_transition_parameters(model: dict) -> int:
    """Parameters of HelixLoop Local pass-exit transition blocks (wpt_model.helix_loop)."""
    if model.get("loop_transition", "none") != "local":
        return 0
    D = model["d_model"]
    heads = max(1, D // 64)
    if D % heads != 0:
        heads = 1
    per_pass = 4 * D * D + 456 * D + 64 * heads
    return _most_passes(model) * per_pass


def depth_memory_step(model: dict) -> int:
    """Parameters of one Linear Depth Memory step (WriteCell + ReadCell)."""
    D = model["d_model"]
    G = model.get("depth_memory_groups", 8)
    Dk = model.get("depth_memory_key_dim", 8)
    H = model.get("depth_memory_hidden", 32)
    write = D + (D * H + H) + (H * G * Dk + G * Dk)
    if model.get("depth_memory_weight"):
        write += H * G + G
    if model.get("depth_memory_forget"):
        write += G
    read = D + (D * H + H) + (H * G * Dk + G * Dk) + (H * G + G) + G
    return write + read


def depth_memory_instances(model: dict) -> int:
    """How many DepthMemory modules WPT builds (each holds one extra step 0
    for the embedding write and final read)."""
    L = layer_count(model)
    if model.get("branches", 1) > 1:
        BP, B = model.get("branch_from", 0), model.get("branch_layers", 0)
        return model["branches"] + (1 if BP else 0) + (1 if BP + B < L else 0)
    P = model.get("loop_from", 0)
    K = model.get("loop_layers") or (L - P)
    S = model.get("loop_groups", 1) if model.get("loops") else 1
    n = S + (1 if P + K < L else 0) + (1 if P else 0)
    if model.get("loop_own_mix"):
        n += S * (_most_passes(model) - 1)
    return n


def multipliers(model: dict, matrices: str, *shapes: tuple) -> int:
    """The parameters of the multipliers (`multipliers`, wpt_model.layers.Multipliers) of matrices of these
    (rows, columns) shapes, of the kind `multiplied` names matrices ("attention", "shared", "latent" or
    "routed"): one each when scalar, its rows and columns when vector, none when the model has none there."""
    kind, named = model.get("multipliers", "none"), model.get("multiplied")
    if kind == "none" or (named is not None and matrices not in named):
        return 0
    return len(shapes) if kind == "scalar" else sum(rows + columns for rows, columns in shapes)


def _gated(model: dict, number: int) -> int:
    """How many of layer number's (from 1) two sublayers have a gate of
    Multi-Gate Residuals (`residual_streams`, n streams): in each run of
    the layers with streams of its own (every layer, or with loop_layers
    the prelude, the loop and the coda), the first n - 1 sublayers fill
    the streams and every later one gates; with loop_streams, every
    sublayer of the loop and the coda gates the streams handed to it;
    0 without it."""
    n = model.get("residual_streams", 0)
    if not n:
        return 0
    if model.get("loop_streams") and model.get("loops") and number > model.get("loop_from", 0):
        return 2
    start = 0  # the first layer of number's run, from 0
    if model.get("loops") and (model.get("loop_layers") or model.get("loop_groups", 1) > 1):
        before = model.get("loop_from", 0)
        looped = model.get("loop_layers") or (layer_count(model) - before)
        if number <= before:
            start = 0
        elif number <= before + looped:
            B = looped // model.get("loop_groups", 1)
            start = before + ((number - 1 - before) // B) * B
        else:
            start = before + looped
    first = 2 * (number - 1 - start)
    return sum(first + j >= n - 1 for j in (0, 1))


def feedback_parameters(model: dict) -> int:
    """The parameters of latent feedback (`feedback`, wpt_model.feedback):
    W^U and W^G, each d_model x d_model, and the norms of the embedding
    before the gate and of the fused input; 0 without it."""
    D = model["d_model"]
    return 2 * D * D + 2 * D if model.get("feedback") else 0


def scorer_parameters(model: dict) -> int:
    """The parameters of the window memory's scorer (wpt_model.window_memory.Scorer), 0 without one: W_in, the
    embeddings of places, roles and the summary, its blocks (two norms, qkv, out and a SwiGLU 4 times as wide),
    its final norm and its head; d its width, half the model's."""
    M = model.get("window_memory", 0)
    if not M:
        return 0
    D = model["d_model"]
    d = D // 2
    block = 16 * d * d + 2 * d
    return D * d + MEMORY_CHUNK * d + (M + 2) * d + d + SCORER_BLOCKS * block + d + d


def scorer_compute_per_token(model: dict) -> int:
    """The FLOPs the window memory's scorer spends per training token: once per chunk, over the M residents',
    the candidate's and the new context's tokens and M + 1 summaries, a sweep without gradients (2 FLOPs per
    parameter and token read) and a pass with them (6); its embeddings left out. An upper bound: the scorer
    runs only once the memory is full."""
    M = model.get("window_memory", 0)
    if not M:
        return 0
    d = model["d_model"] // 2
    read = (M + MEMORY_WINDOW_CHUNKS) * MEMORY_CHUNK + M + 1  # the tokens of one decision
    matrices = model["d_model"] * d + SCORER_BLOCKS * 16 * d * d + d
    return (2 + FLOPS_PER_PARAMETER) * matrices * read // MEMORY_CHUNK


def _most_passes(model: dict) -> int:
    """The most passes the loop runs: loops + 1, or more when training draws
    more (`loop_draw`, `loop_schedule`)."""
    return max(model.get("loops", 0) + 1, len(model.get("loop_draw") or ()),
               *(passes for passes, _ in model.get("loop_schedule") or ()))


def _trained_loops(model: dict) -> float | int:
    """The passes after the first an update of training runs: loops, or
    with `loop_draw` their mean under its weights, with `loop_schedule` their
    mean over its updates."""
    pairs = model.get("loop_schedule")
    if pairs:
        return sum(passes * updates for passes, updates in pairs) / sum(updates for _, updates in pairs) - 1
    weights = model.get("loop_draw")
    if not weights:
        return model.get("loops", 0)
    return sum(n * w for n, w in enumerate(weights, start=1)) / sum(weights) - 1


def _looped(model: dict, number: int) -> bool:
    """Whether the loop runs layer number (from 1) on every pass: those after
    the loop_from layers of its prelude, loop_layers of them, or all."""
    start = model.get("loop_from", 0)
    looped = model.get("loop_layers") or layer_count(model) - start
    return start < number <= start + looped


def memory(model: dict) -> int:
    """The parameters of one window or exact layer's Memory in a loop KV
    model (`loop_kv`): its key and value projections of the pass before's
    output, and its key's norm; 0 without loop KV."""
    c = model["attention_head_dim"]
    return 2 * model["d_model"] * c + c if model.get("loop_kv") else 0


def _changes(number: int) -> bool:
    """Whether layer `number` (from 1) has In-Place TTT (wpt_model.ttt.changes)."""
    return (number - 1) % TTT_EVERY == 0


def weighed_passes(model: dict) -> int:
    """The passes of the loop the next-token loss reads through the output
    head: those loop_losses weighs above 0, or loop_mixture's trailing
    passes, else the last alone."""
    mix = model.get("loop_mixture", 0)
    if mix >= 2:
        return min(mix, model.get("loops", 0) + 1)
    weights = model.get("loop_losses")
    return 1 if not weights else sum(1 for weight in weights if weight > 0)


def compute_per_token(model: dict, vocab_size: int, block_size: int, passes: int = 1) -> int:
    """The FLOPs of training the model on one token in windows of
    block_size tokens (the module's docstring): its layers'
    (layers_compute_per_token), the final norm's and the multi-token
    prediction block's 6 x their parameters, and the output head's, 6 x
    vocab_size x d_model each time it reads a token, once for each pass
    the loss weighs, once for the multi-token prediction block, once for
    Future Summary Prediction's head (and 6 x its bias), and with
    layer_losses once for each layer before the last. passes: latent
    feedback's passes (wpt_model.WPT.forward's feedback_passes), each after
    the first running the layers, the final norm, the output head (and the
    memory head's W₂) again, and the fusion's parameters, which the first
    pass does not run."""
    _, rest = _counts(model, active=True)
    fused = feedback_parameters(model)
    rest -= fused
    layered = layer_count(model) - 1 if model.get("layer_losses") else 0  # each layer before the last read too
    summary = 1 if model.get("future_summary") else 0  # the summary head's scores read the table, and its bias
    heads = ((weighed_passes(model) + MTP_HEADS + layered) * FLOPS_PER_PARAMETER * vocab_size * model["d_model"]
             * model.get("head_facets", 1)  # each facet reads the table of rows
             + summary * FLOPS_PER_PARAMETER * vocab_size * (model["d_model"] + 1)
             + FLOPS_PER_PARAMETER * vocab_size * model.get("memory_head", 0))  # the memory head's W₂, once
    latent = model.get("latent_steps", 0)
    if latent:  # the head read forward only (a third of training's) at each step but the last, and the router run
        # there, where rest counts it once
        heads += latent * FLOPS_PER_PARAMETER // 3 * vocab_size * model["d_model"] * model.get("head_facets", 1)
        rest += (latent - 1) * (model["d_model"] + 1)
    # each pass after the first: the layers, the final norm, the fusion, the head (and the memory head's W₂)
    head = model["d_model"] * model.get("head_facets", 1) + model.get("memory_head", 0)
    again = (layers_compute_per_token(model, block_size) + FLOPS_PER_PARAMETER * (model["d_model"] + fused)
             + FLOPS_PER_PARAMETER * vocab_size * head)
    return (layers_compute_per_token(model, block_size) + FLOPS_PER_PARAMETER * rest + heads + (passes - 1) * again
            + scorer_compute_per_token(model))


def layers_compute_per_token(model: dict, block_size: int) -> int:
    """The FLOPs of training the model's layers on one token in windows of
    block_size tokens: 6 x their active parameters + 12 x d_model x
    block_size each, plus In-Place TTT's update and change, two more
    d_model x 2 shared_width matrices in each layer that has it; every
    layer once per pass of the loop (loops + 1, or with loop_draw the mean
    number drawn), or with loop_layers the
    looped layers once per pass and the others once (loop_from's prelude
    included), and those after the loop again for each other pass the loss
    weighs; with branches, every layer built (built_layers) once. With
    latent_steps l, every layer l + 1 times, step k's attention term k
    times: step k reads k steps of every token."""
    layers, _ = _counts(model, active=True)

    deltas = set(model.get("delta_layers", ()))
    # a Parallax layer's probe reads every pair once more and weighs the values once more (arXiv 2605.29157,
    # Algorithm 1): twice the attention's term
    kinds, probed = layer_kinds(model), set(model.get("parallax", ()))
    H, c = model["attention_heads"], model["attention_head_dim"]
    # a Gated DeltaNet's mixing of tokens, training (3 x forward): per head and token, the chunk's own products
    # (q k^T, its scores by the values, the gathered keys, values and rewrites: about 10 x chunk x c) and
    # three products with the state (6 c^2), in place of attention's term
    chunk = delta_chunk(block_size)
    delta = 3 * H * (10 * chunk * c + 6 * c * c)
    loglinears = set(model.get("loglinear_layers", ()))
    loglinear = 3 * H * loglinear_flops(c, loglinear_levels(block_size), model.get("loglinear_mode") == "bilateral")

    def mixing_of(number):
        if number in loglinears:
            return loglinear
        if number in deltas:
            return delta
        return ATTENTION_FLOPS * model["d_model"] * block_size * (2 if kinds[number - 1] in probed else 1)

    def work(numbers, parameters):
        ttt = sum(_changes(number) for number in numbers)
        mixing = sum(mixing_of(number) for number in numbers)
        return (FLOPS_PER_PARAMETER * parameters + mixing
                + FLOPS_PER_PARAMETER * ttt * 2 * model["d_model"] * SHARED_EXPERTS * model["shared_width"])

    every = built_layers(model)
    steps = model.get("latent_steps", 0) + 1
    if steps > 1:  # never with a loop: step k reads k steps of every token, k - 1 attention terms more than work counts
        attention = sum(ATTENTION_FLOPS * model["d_model"] * block_size for number in every if number not in deltas)
        return steps * work(every, sum(layers)) + (steps * (steps + 1) // 2 - steps) * attention
    looped = model.get("loop_layers")
    if model.get("loop_kv"):  # each Memory runs in the passes after the first, on the pass before's output
        memories = memory(model) * sum(kind != "sparse" for kind in layer_kinds(model))
        return ((model["loops"] + 1) * work(every, sum(layers) - memories)
                + model["loops"] * FLOPS_PER_PARAMETER * memories)
    extra = _trained_loops(model)
    tbptt = model.get("loop_tbptt", 0)
    if tbptt and extra > 0:  # passes before the last loop_tbptt run forward-only (1/3 of full forward+backward)
        total_passes = extra + 1
        grad_passes = min(total_passes, tbptt)
        eff_passes = grad_passes + (total_passes - grad_passes) / 3
    else:
        eff_passes = extra + 1
    if looped is None:
        return round(eff_passes * work(every, sum(layers)))
    start = model.get("loop_from", 0)
    end = start + looped
    coda = range(end + 1, len(layers) + 1)
    extra_coda = 0 if model.get("loop_mixture_coda", "each") == "last" else weighed_passes(model) - 1
    return (work(every, sum(layers)) + round((eff_passes - 1) * work(range(start + 1, end + 1), sum(layers[start:end])))
            + extra_coda * work(coda, sum(layers[end:])))


def loglinear_levels(block_size: int) -> int:
    """The levels a log-linear layer computes over a window of block_size
    tokens: ceil(log2 block_size) + 1, at most LOGLINEAR_LEVELS."""
    return min(LOGLINEAR_LEVELS, (block_size - 1).bit_length() + 1)


def loglinear_flops(c: int, levels: int, bilateral: bool) -> int:
    """The forward FLOPs of a log-linear layer's mixing of tokens, per head
    and token, at head width c over `levels` levels (wpt_model.loglinear):
    the Gated DeltaNet's chunk with each read weighed by its level (about
    12 x DELTA_CHUNK x c and 2 x DELTA_CHUNK^2), the state's move through a
    chunk (2 c^2), and at each level a read of its matrices and a write
    into them (4 c^2) and their move through the chunk (2 c^3 /
    DELTA_CHUNK). A bilateral one adds its origin branch: the chunk's own
    reads (4 x DELTA_CHUNK x c), and a read and a write at each level
    (4 c^2)."""
    C = DELTA_CHUNK
    found = 12 * C * c + 2 * C * C + 2 * c * c + levels * (4 * c * c + 2 * c ** 3 // C)
    return found + (4 * C * c + levels * 4 * c * c if bilateral else 0)


def scored_pass_compute(model: dict, vocab_size: int, rows: int, width: int, scored: int,
                        forward_only: bool = False) -> int:
    """The FLOPs of one pass over rows sequences padded to width tokens
    whose output head reads only `scored` of their tokens, as the methods
    that score only the tokens they learn read it: the layers and the
    final norm at every token (padding included, which the pass computes
    too), the head (6 x vocab_size x d_model) at each token scored, the
    multi-token prediction block nowhere. Training, a forward and a
    backward pass; forward_only, a third of it (2 FLOPs per parameter
    instead of 6)."""
    tokens = rows * width
    found = (tokens * (layers_compute_per_token(model, width) + FLOPS_PER_PARAMETER * model["d_model"])
             + scored * FLOPS_PER_PARAMETER * vocab_size * model["d_model"] * model.get("head_facets", 1))
    return found // 3 if forward_only else found
