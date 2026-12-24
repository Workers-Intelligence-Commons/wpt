"""The attention kernels for Triton, on an NVIDIA or AMD GPU (Linux, and
Windows through triton-windows): the two operations of kernels.py, with the
contract and the results of pytorch_kernels.py. tests/test_kernels.py
compares them with it. PyTorch's FlexAttention cannot stand in for them:
exact attention must also give its chosen rows, and sparse attention reads
chosen rows alone.

Exact attention, forward and backward, is flash attention for one
key-value head (MQA): no score matrix is ever held, only tiles of it.
Because every head of a query reads the same keys, a program's tile of
queries stacks its queries' heads as rows (ROWS = queries x heads, heads
padded to a power of 2), so the matrix units get full tiles even at 4 or
8 heads. Scores are in FP32 from BF16 products, and the weights are cast
to the inputs' dtype before they multiply the values, as in flash
attention. These kernels are bound by the matrix units: at 32K tokens on
an RTX 5080 laptop GPU they run near its measured BF16 peak. So the
backward pass is one kernel, as in FlashAttention-2, which computes each
tile's scores and weights once: one program per block of keys sums its
keys' and values' gradients over every query that sees them, and adds the
block's share of those queries' gradients into an FP32 sum by atomic
additions. That is 5 tile products per tile against 7 for a kernel per
block of keys and one per block of queries; the order of the additions,
and with it the rounding of the queries' gradients, may differ from run to
run. A query sees the rows up to its own, so later queries cost more: the
forward pass and the choice below take their tiles of queries from the
last, which keeps the GPU from waiting on the costliest ones at the end.

The choice of each query's top_k rows is one kernel after the forward
pass, since a row's score (its largest weight over the heads) needs each
head's final softmax denominator; it writes no scores and waits on nothing
on the host. Each score becomes a key, its FP32 bits as an integer in the
same order. A program takes a tile of queries and streams their candidate
rows several times, recomputing the scores each time:

    counting  each pass counts the keys in BINS bins of 2^shift keys,
              8 bits a bin packed into int64s, until each query's top_k-th
              key lies in a bin of at most CANDIDATES rows or of a single
              key. The first pass's bins span about SPAN bits below
              log2(heads / top_k), above which no top_k-th score lies, or
              below the query's best score when that is lower; a pass that
              finds the top_k-th below its bins counts below them with
              bins 4 times wider, one that finds it in a bin splits that
              bin into BINS
    writing   one pass writes the rows above the bin, and puts the bin's
              rows into a buffer as (key, ~row)
    ranking   the rows still wanted are the bin's best by their rank
              among its rows: a higher score first, then an earlier row

So the choice is exact: it differs from torch.topk on the same scores only
among equal scores. A bin of one key holds equal scores only, and when it
has more rows than CANDIDATES its rows are taken in the order the pass
meets them. The pass count is decided per tile, so a tile does as many as
its slowest query needs. BINS, SPAN and CANDIDATES are a first choice from
a few measured at 32K tokens on an RTX 5080 laptop GPU on random inputs,
open to review on a trained model's scores.

Sparse attention is one program per query, which gathers its chosen rows
and its last `window` rows in blocks of BLOCK and keeps an online softmax
in FP32, the sink added to the denominator at the end. Its tiles are
(rows, heads), the heads padded to at least 8: the matrix units' smallest
tile is 8 wide in a product's last dimension and 16 in its first, so a
query's few heads waste less of each product there. The program for a
query's gradient loads its next block of rows while it computes on the
current one. Its backward pass
takes the window rows in tiles, as exact attention does with a band mask,
since neighbouring queries share them: one program per block of keys
writes their key and value gradients and one per block of queries its
queries' gradients, with no atomic additions. The chosen rows differ from
query to query. One program per query sums its gradient over its chosen
rows.

The chosen rows' gradients take one of two paths, by the number of heads,
since their cost is moving data. With more than GATHER_HEADS heads, the
program of each query also computes its share of its chosen rows' key and
value gradients, (rows, heads) x (heads, CP) products with the heads
padded to 16 (the products' middle dimension), and adds them by
atomic additions of 4 FP32 values onto the window's share; the order of
those additions, and with it the rounding, may differ from run to run.
That moves 2 x CP FP32 values per (query, row) pair, whatever the heads.
With GATHER_HEADS heads or fewer, the backward pass first inverts the
choice: for each row, the list of queries that chose it (a count per row,
its running sum, then each query written into its rows' lists), made
once for every sparse layer that reads the same choice
(pytorch_kernels.inverse). One
program per row then sums its key and value gradients over that list,
adds the window's share and writes them once, with no atomic additions
on the gradients; the queries' weights are computed again there, from
their q, d_out, lse and delta, on the vector units, since one row against
a few queries fills no matrix tile. Each pass gathers from memory: a
query's chosen rows of k and v, a row's choosers' q and d_out. That
moves 2 x heads x CP BF16 values per pair, which costs less than the atomic
additions at 2 heads and more at 4 heads, measured at 32K tokens on an RTX
5080 laptop GPU; 3 heads were not measured, and that limit is open to
review.

The lists are filled by atomic additions on their counters, so the order
of the queries in a list, and with it the rounding of a row's sum, may
differ from run to run. A list in the order of the queries (a stable sort)
cost about 6 ms more per sparse layer at 32K tokens on an RTX 5080 laptop
GPU, against about 2 ms for the atomic lists; that trade is open to review.

All of the above is the sparse layer's path by rows. Its other path is by
tiles, as exact attention runs: every (query, row) pair a query may see
(the rows up to its own) is computed on the matrix units, and the pairs it
does not read are masked by a bit mask of each query's chosen rows (B T,
N / 32 int32, made once for every sparse layer that reads the same choice,
pytorch_kernels.inverse), its window rows added by their distance. A tile
loads each of its queries' words of the mask once and spreads them over
the query's heads and rows. The forward pass is one program per tile of
queries, as the exact forward pass with an online softmax and the sink;
the backward pass is one kernel, as exact attention's: one program per
block of keys writes their key and value gradients and adds the block's
share of the queries' gradients into an FP32 sum by atomic additions, so
their rounding may differ from run to run. A tile whose pairs are all
masked is computed all the same: testing for it (with the mask loaded
word by word for each pair) made the backward pass 1.2 to 1.3 times
slower, and testing for it made the forward pass about twice as slow, at
4,096 to 32,768 tokens on an RTX 5080 laptop GPU; a query's 1,024 chosen
rows among thousands leave almost no tile of a text window empty. A row a query
both chose and has in its window counts once, as it does in the formula;
the exact layer's choice never names a window row. The tiles' cost grows
with the square of the text, the rows' with the text times top_k, so the
tiles win at short windows, where a query chooses a large share of the
rows it sees, and lose at long ones: on an RTX 5080 laptop GPU at 4
heads the backward pass by tiles took 6.1 ms against 32.6 ms by rows over
8 windows of 4,096 tokens, 22.6 against 35.2 ms over 2 of 16,384, and 46
against 39 ms over one of 32,768; the forward pass by tiles 2.2 against
6.0 ms at 4,096 tokens, 8.3 against 6.6 ms at 16,384. So each pass takes
the faster path for its shape, timed the first time the process meets the
shape (_faster), and each GPU keeps its own.

Tile sizes are chosen by Triton's autotuner, per head count and head width
(and, for the exact passes, per power of 2 of the queries; for the sparse
forward pass, per power of 2 of a query's chosen rows, which in generation
grow by one with each token read; for its backward pass, per number of
them), from configs that fit both an H100 (sm_90) and an RTX 5080 laptop
GPU (sm_120, about 100 KB of shared memory per block), plus, for the exact forward and
backward passes, tiles of 128 queries' heads by 128 keys, the size
FlashAttention-2 and -3 use on an H100 (the backward one fits only an
H100's shared memory, about 227 KB per block); a config whose compiled
kernel does not fit the GPU's shared memory is dropped before any run
(_fits), with ordered sums too. Every config of the exact passes
compiles for sm_90 with its warpgroup matrix instructions (wgmma), but
none was timed on an H100, so
the H100's choice among them is open to review there. The sparse forward
pass and the queries' gradients with GATHER_HEADS heads or fewer, bound
by their gathers, ran fastest on an RTX 5080 laptop GPU with one warp
per query and its rows in blocks of 16 or 32: the most programs at once
on each multiprocessor. Their configs also hold blocks of 2 to 4 warps,
for a GPU with more registers and memory bandwidth per multiprocessor,
such as an H100, where none was timed (open to review).

With the forget gate (pytorch_kernels.py), every kernel that computes
scores adds c_i - c_j to them, c_i loaded once per query and head and
c_j gathered per row and head from the (B, N, H) table, both in FP32 and
in base 2 as the scores are (_gates). A query's c adds to every score it
normalizes but the sink's, so its gradient is the sink's weight times
delta, computed outside the kernels (0 in exact attention). A row's c
gets minus the sum of dL/dz over the queries of each head, summed where
dk is: per block of keys, per row over its choosers, or by atomic
additions with the chosen rows' scattered dk. The autotuner times the
gated kernels apart (their gates' FP32 pointers change its key), while
_faster keeps one path per shape, gated or not. None of this was run on
a GPU yet: its speed and its compilation there are open to review.

With Softpick (softpick.py), every kernel computes its weights in place of
the softmax's, never with own. The online form keeps m at least 0 and
sums e^(x - m) - e^-m: its ReLU times the values, and its absolute value
for the denominator; both terms scale alike when m grows, so a new m
rescales both sums as the softmax's (_picked). The sink joins at the end
as one more column of zero value. The forward pass stores m plus the log
of the denominator in lse, so that each backward kernel computes u =
e^(x - lse) and s = u - e^-lse from it and applies softpick.py's Eq. 7,
with delta = d_out . out as its D (_slopes). The exact layer's choice
ranks the log of s. Softpick's weights move with a query's forget gate's
c, which the softmax's do not: its gradient, the sum of dL/dx over the
query's rows, is summed where dq is. None of this was run on a GPU yet.

With Parallax (pytorch_kernels.py's probe), every kernel also computes
r = rho . k for each pair, never with own. The forward pass keeps, beside
the weights' sums, the sums of w r v and of w r, rescaled as they are, and
ends with o (1 + R) - sum w r v / total (_parallax_end); it stores the
uncorrected o and R in FP32 for the backward pass. That pass gets D =
d_out . out + R d_out . o in place of delta, 1 + R and d_out . o per
query, and computes each pair's weight of dv, dL/dx and dL/dr from them
(_slopes): dL/dr goes to the probes' gradient where dq is summed and,
times the probe, to dk where dk is, outside its scale. Each forward
program holds a second (rows, head width) sum, so its tiles fit less
shared memory and registers; the autotuner times the probed kernels
apart. None of this was run on a GPU yet.

The autotuner keeps its choices in Triton's cache on disk (cache_results),
by kernel, GPU architecture and key: a later process on the machine reads
them instead of timing every config again, and keeps the same tiles, so
the rounding that depends on them does not change from run to run.

When PyTorch is told to use only operations that repeat
(torch.use_deterministic_algorithms), every pass gives the same bits from
run to run, at some cost in speed (_ordered). The queries' gradients of
exact attention and of the sparse path by tiles are then summed by one
program per tile of queries over its blocks of keys, in their order, in
place of the atomic additions: 7 tile products per tile against 5. The
lists of the queries that chose each row are in the order of the queries
(a stable sort), and the chosen rows' key and value gradients always take
those lists, never the atomic additions of more than GATHER_HEADS heads.
Each sparse pass takes its path by a rule on the shape (ORDERED_TILES)
instead of by timing, and every autotuned kernel takes the first of its
configs that fits instead of the fastest, since a tile's size changes the
order of its sums. The first config of each list is the one an RTX 5080
laptop GPU timed fastest on the most shapes in its autotuner's cache
(2026-12-12), so ordered sums lose little speed there; on another GPU
that choice is open to review.
"""

import math

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompileTimeAssertionFailure
from triton.runtime.errors import OutOfResources, PTXASError

from .pytorch_kernels import _forget_rows, chosen_columns, inverse, own_gradients, reads
from .softpick import EPS

NAME = "Triton"
FORGET = True  # computes the forget gate's bias (kernels.py)
SOFTPICK = True  # computes Softpick's weights, never with own (kernels.py)
PROBE = True  # computes Parallax's correction, with or without Softpick and the forget gate (kernels.py)
LOG2E = tl.constexpr(1.4426950408889634)  # scores are kept in base 2 inside the kernels, for exp2
LN2 = tl.constexpr(0.6931471805599453)
NONE = tl.constexpr(-(1 << 62))  # the key of a row a query may not choose, below every score's (_key)
ALL = tl.constexpr(1 << 62)  # above every score's key
BINS = 64  # bins per counting pass of the choice of rows, a power of 2 of at least 8
SPAN = 8.0  # the first counting pass's bins span about this many bits (base-2 log-weights) below its start
CANDIDATES = 512  # the most rows a query's last bin may hold to be ordered exactly between them
LEVELS = 16  # the most counting passes
GATHER_HEADS = 2  # the most heads for which each chosen row gathers its queries; above, the queries scatter
EVERY_ROW = 1 << 30  # a window wider than any position, to read every row
ORDERED_TILES = 8192  # with ordered sums, the sparse passes take the tiles up to this many table rows, the rows above


def _ordered():
    """Whether every sum must add in the same order on every run: PyTorch
    told to use only operations that repeat (torch.use_deterministic_algorithms)."""
    return torch.are_deterministic_algorithms_enabled()


def _configs(shapes):
    return [triton.Config({"ROWS": rows, "KEYS": keys}, num_warps=warps, num_stages=stages)
            for rows, keys, warps, stages in shapes]


def _prune(name):
    """The autotuner's config pruning (prune_configs_by) for the kernel `name` of this module (_fits)."""
    def prune(configs, arguments, **constants):
        return _fits(globals()[name], configs, arguments, constants)
    return {"early_config_prune": prune}


def _fits(kernel, configs, arguments, constants):
    """The configs whose tile of rows holds at least one query's heads and
    whose compiled kernel fits the GPU's shared memory; with ordered sums,
    the first of them alone, which the autotuner then runs without timing.
    The autotuner skips a config too large only among those it times, and
    a probed kernel's second sum makes some configs too large on an RTX
    5080 (about 99 KB of shared memory per block). Compiling them here
    costs nothing more: the autotuner compiles each config it runs, and
    Triton keeps what it compiled. When none fits, the first is kept, and
    its launch raises Triton's OutOfResources."""
    kept = [config for config in configs if config.kwargs.get("ROWS", constants["HP"]) >= constants["HP"]]
    kept = kept or configs[:1]
    fitting = []
    for config in kept:
        if _fits_shared_memory(kernel, config, arguments, constants):
            fitting.append(config)
            if _ordered():
                break
    return fitting or kept[:1]


def _fits_shared_memory(kernel, config, arguments, constants):
    """Whether kernel (an autotuned kernel) compiled with config for these
    arguments fits the current GPU's shared memory; True in Triton's
    interpreter, which compiles nothing. constants: the launch's keyword
    arguments, its grid among them."""
    constants = {name: value for name, value in constants.items() if name not in ("grid", "warmup")}
    try:
        compiled = kernel.fn.warmup(**arguments, **constants, **config.all_kwargs(), grid=(1,))
    except (OutOfResources, CompileTimeAssertionFailure, PTXASError):  # what the autotuner skips when it times
        return False
    if compiled is None:
        return True
    driver = triton.runtime.driver.active
    limit = driver.utils.get_device_properties(driver.get_current_device())["max_shared_mem"]
    return compiled.metadata.shared <= limit


_FORWARD = _configs([(128, 64, 8, 2), (128, 32, 4, 2), (64, 32, 4, 3), (64, 64, 4, 2), (256, 32, 8, 2), (128, 128, 8, 3)])
_CHOICE = _configs([(64, 64, 4, 2), (32, 64, 4, 2), (64, 32, 4, 2), (128, 64, 8, 2), (64, 128, 4, 2)])
_SPARSE = [triton.Config({"BLOCK": block}, num_warps=warps, num_stages=stages)
           for block, warps, stages in [(32, 1, 3), (32, 1, 1), (16, 1, 1), (64, 2, 1), (32, 2, 2), (64, 4, 2),
                                        (128, 4, 2)]]
_SPARSE_BACKWARD = [triton.Config({"BLOCK": block}, num_warps=warps, num_stages=stages)
                    for block, warps, stages in [(16, 1, 1), (16, 1, 2), (16, 4, 2), (32, 2, 2), (32, 4, 1),
                                                 (32, 4, 2), (32, 8, 2), (64, 4, 1), (64, 4, 2), (64, 8, 2),
                                                 (128, 8, 1)]]
_SPARSE_KEYS_BACKWARD = [triton.Config({"E": e}, num_warps=warps, num_stages=1)  # its loop prefetches by itself
                         for e, warps in [(1, 1), (4, 2), (4, 4), (8, 4), (8, 2), (8, 8), (16, 4), (16, 8), (32, 8)]]
_BACKWARD = _configs([(64, 128, 8, 2), (32, 128, 8, 2), (64, 64, 8, 2), (64, 64, 4, 2), (32, 64, 4, 2),
                      (128, 64, 8, 2), (16, 64, 4, 2), (32, 64, 4, 3), (128, 128, 8, 2)])
_WINDOW_KEYS = _configs([(32, 64, 4, 2), (16, 64, 4, 2), (32, 128, 4, 2), (64, 64, 4, 2), (64, 128, 8, 2)])
# the last config of _WINDOW_QUERIES and _TILE_QUERIES fits an RTX 5080's shared memory with both Parallax's probes
# and the forget gate, where every other one of their queries' backward kernels needs 100 to 160 KB; last, so that
# the kernels without both keep the first config that fits, and with ordered sums their rounding
_WINDOW_QUERIES = _configs([(64, 32, 4, 3), (128, 64, 8, 2), (128, 32, 4, 2), (64, 64, 4, 2), (64, 32, 4, 2)])
_TILE_KEYS = _configs([(32, 64, 4, 2), (64, 64, 4, 2), (64, 64, 8, 2), (64, 128, 8, 2), (32, 128, 8, 2),
                       (128, 64, 8, 2), (64, 64, 4, 3)])
_TILE_QUERIES = _configs([(64, 64, 4, 2), (128, 64, 8, 2), (64, 32, 4, 3), (128, 32, 4, 2), (64, 128, 8, 2),
                          (128, 128, 8, 2), (64, 32, 4, 2)])


def _size_class(T):
    """The autotuner's key for the number of queries: its power of 2, up to 8,192."""
    return min(triton.next_power_of_2(max(T, 1)), 8192)


def _rows_class(K):
    """The sparse forward pass's autotuner key for the chosen rows per
    query: 0, or their power of 2. In generation the chosen rows grow by one
    with each token read until they reach top_k; keyed on the count itself,
    every new count would time every config again."""
    return triton.next_power_of_2(K) if K else 0


def _heads(H, c, least=1):
    """The kernels' shape constants: heads padded to a power of 2 of at
    least `least`, the head width to one of at least 16."""
    return dict(H=H, HP=max(least, triton.next_power_of_2(H)), C=c, CP=max(16, triton.next_power_of_2(c)))


def _table(x):
    """A key or value table (B, N, c) whose last dimension is contiguous,
    such as the halves of a layer's entries: no copy when it already is."""
    return x if x.stride(-1) == 1 else x.contiguous()


def _gates(cq, ck):
    """The forget gate's c at each query's position (B, T, H) and at every
    row (B, N, H), in base 2 as the kernels' scores are, contiguous FP32;
    None without the gate."""
    if cq is None:
        return None
    return (cq.float() * LOG2E.value).contiguous(), (ck.float() * LOG2E.value).contiguous()


def _gate_pointers(gates, unread):
    """The kernels' cq and ck arguments: the gates, or unread twice without them."""
    return gates or (unread, unread)


# -- exact attention --

def exact_attention(q, k, v, positions, scale, top_k, window, own=None, forget=None, softpick=False, probe=None):
    """pytorch_kernels.exact_attention's result. forget: the forget gate's
    c (B, N, H), never with own. softpick: softpick.exact_attention's
    result instead. probe: (B, T, H, c), Parallax's probes. Neither
    softpick nor probe with own."""
    if (softpick or probe is not None) and own is not None:
        raise ValueError("the Triton kernels compute no own column with Softpick or Parallax")
    return _Exact.apply(q, k, v, positions, scale, top_k, window, *(own or (None, None)),
                        *_forget_rows(forget, positions), softpick, probe)


def _probe_delta(d_out, out, plain, R):
    """(delta, d_out . o): delta = d_out . out, and with Parallax its D =
    delta + R d_out . o (pytorch_kernels.py), o the uncorrected output;
    d_out . o is None without it. (B, T, H) in FP32."""
    delta = (d_out.float() * out.float()).sum(-1)  # sum_j p_j dp_j, the own column's included
    if plain is None:
        return delta, None
    go = (d_out.float() * plain).sum(-1)
    return delta + R * go, go


class _Exact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, positions, scale, top_k, window, own_k, own_v, cq=None, ck=None, pick=False,
                probe=None):
        q, k, v = q.contiguous(), _table(k), _table(v)
        own = None if own_k is None else (own_k.contiguous(), own_v.contiguous())
        probe = None if probe is None else probe.contiguous()
        gates = _gates(cq, ck)
        last = reads(positions, own).contiguous()  # the last row each query reads of the table
        out, lse, top, plain, R = _exact_forward(q, k, v, last, scale, own, gates, pick, probe)
        # with own, a query's last row is the one before its own, so its chosen rows end window - 1 rows before
        # that one: window rows before its own, as without own
        chosen = _choose(q, k, last, lse, top, scale, chosen_columns(top_k, window, k.shape[1]),
                         window - (own is not None), gates, pick)
        cq, ck = gates or (None, None)
        own_k, own_v = own or (None, None)
        ctx.save_for_backward(q, k, v, last, out, lse, cq, ck, own_k, own_v, probe, plain, R)
        ctx.scale, ctx.pick = scale, pick
        ctx.mark_non_differentiable(chosen)
        return out, chosen

    @staticmethod
    def backward(ctx, d_out, _d_chosen):
        q, k, v, last, out, lse, cq, ck, own_k, own_v, probe, plain, R = ctx.saved_tensors
        gates, own = (None if cq is None else (cq, ck)), (None if own_k is None else (own_k, own_v))
        d_out = d_out.contiguous()
        delta, go = _probe_delta(d_out, out, plain, R)
        share, d_own = _own_part(q, own, d_out, lse, delta, ctx.scale)
        dq, dk, dv, dc, dcq, d_probe = _exact_backward(q, k, v, last, lse, delta, d_out, ctx.scale, share, gates,
                                                       ctx.pick, (probe, R, go))
        # a query's c adds to every score the softmax normalizes, so it changes no weight there: its gradient is 0.
        # Softpick's weights change with it: the kernels sum it (dcq)
        return dq, dk, dv, None, None, None, None, *d_own, dcq, dc, None, d_probe


def _own_part(q, own, d_out, lse, delta, scale):
    """The own column's part of a backward pass (pytorch_kernels.own_gradients):
    (its share of dq in FP32 without the scale, or None; (d_own_k, d_own_v),
    or (None, None) without own)."""
    if not own:
        return None, (None, None)
    share, d_own_k, d_own_v = own_gradients(q, *own, d_out, lse, delta, scale)
    return share, (d_own_k.to(own[0].dtype), d_own_v.to(own[1].dtype))


def _exact_forward(q, k, v, positions, scale, own, gates=None, pick=False, probe=None):
    """(out, lse, top, and with probe the uncorrected output and R in FP32,
    else None and None)."""
    B, T, H, c = q.shape
    N = k.shape[1]
    out = torch.empty_like(q)
    lse = torch.empty(B, T, H, dtype=torch.float32, device=q.device)
    top = torch.empty_like(lse)
    plain, R = _probe_outputs(probe, q, lse)
    shape = _heads(H, c)
    own_k, own_v = own or (q, q)  # unread without own
    grid = lambda meta: (triton.cdiv(T, meta["ROWS"] // shape["HP"]), B)
    _exact_forward_kernel[grid](q, k, v, own_k, own_v, positions, out, lse, top, *_gate_pointers(gates, q),
                                q if probe is None else probe, *_written(plain, R, lse), scale * LOG2E.value, EPS, T,
                                N, k.stride(0), k.stride(1), v.stride(0), v.stride(1), _size_class(T),
                                OWN=own is not None, FORGET=gates is not None, PICK=pick, PROBE=probe is not None,
                                **shape)
    return out, lse, top, plain, R


def _probe_outputs(probe, q, lse):
    """With probe, the buffers of the uncorrected output (B, T, H, c) and of
    R (B, T, H), FP32, which the forward pass writes; else (None, None)."""
    if probe is None:
        return None, None
    return torch.empty(q.shape, dtype=torch.float32, device=q.device), torch.empty_like(lse)


def _written(plain, R, unread):
    """The kernels' plain_ptr and r_ptr: the buffers, or without them a
    tensor they never touch."""
    return (unread, unread) if plain is None else (plain, R)


def _choose(q, k, positions, lse, top, scale, K, window, gates=None, pick=False):
    """Each query's K rows among those at least window tokens before its
    position, by their largest weight over the heads: (B, T, K), -1 for
    none. top (B, T, H): the forward pass's running maximum of each head's
    scores, in natural logs, or anything above it. gates: _gates, or None.
    pick: the weights are Softpick's."""
    B, T, H, c = q.shape
    N = k.shape[1]
    chosen = torch.empty(B, T, K, dtype=torch.int32, device=q.device)
    if K == 0:
        return chosen
    shape = _heads(H, c)
    bin_rows = torch.empty(B, T, CANDIDATES, dtype=torch.long, device=q.device)
    grid = lambda meta: (triton.cdiv(T, meta["ROWS"] // shape["HP"]), B)
    _exact_choice_kernel[grid](q, k, positions, lse, top, chosen, bin_rows, *_gate_pointers(gates, q),
                               scale * LOG2E.value, T, N, K, window, k.stride(0), k.stride(1), _size_class(T),
                               BINS=BINS, LOG_BINS=BINS.bit_length() - 1, CAP=CANDIDATES,
                               LOG_WIDTH=round(math.log2(SPAN / BINS)), LEVELS=LEVELS, FORGET=gates is not None,
                               PICK=pick, **shape)
    return chosen


def _exact_backward(q, k, v, positions, lse, delta, d_out, scale, share=None, gates=None, pick=False, probed=None):
    """(dq, dk, dv, the gradient of the rows' c (B, N, H) or None without
    gates, the gradient of the queries' c (B, T, H) with gates and pick,
    else None, the probes' gradient or None without them); share: the own
    column's share of dq (_own_part), or None. pick: the weights are
    Softpick's. probed: (probe, R, d_out . o) with Parallax, delta then its
    D (_probe_delta), else None."""
    B, T, H, c = q.shape
    N = k.shape[1]
    reach = positions.cummax(1).values.contiguous()  # (B, T): the farthest row any query up to t sees
    dq = torch.zeros(B, T, H, c, dtype=torch.float32, device=q.device)  # FP32, the atomic additions' sum
    dk = torch.empty(B, N, c, dtype=k.dtype, device=k.device)
    dv = torch.empty(B, N, c, dtype=v.dtype, device=v.device)
    dc = None if gates is None else torch.empty(B, N, H, dtype=torch.float32, device=q.device)
    dcq = _query_gate_grads(gates, pick, (B, T, H), q.device)
    probe, d_probe, probing = _probe_pointers(probed, q, lse)
    shape, qk_scale, ordered, forget = _heads(H, c), scale * LOG2E.value, _ordered(), gates is not None
    strides = (k.stride(0), k.stride(1), v.stride(0), v.stride(1))
    _exact_backward_kernel[lambda meta: (triton.cdiv(N, meta["KEYS"]), B)](
        q, k, v, d_out, lse, delta, positions, reach, dq, dk, dv, *_gate_pointers(gates, q), q if dc is None else dc,
        dcq, *probing, d_probe, qk_scale, scale, T, N, *strides, _size_class(T), SHARE_DQ=not ordered, FORGET=forget,
        PICK=pick, PROBE=probe is not None, **shape)
    if ordered:  # each tile of queries sums its dq over every row, as the window's does over a window no query
        # outgrows: a padding query of a generation cache may sit rows past the table's last
        _window_queries_backward_kernel[lambda meta: (triton.cdiv(T, meta["ROWS"] // shape["HP"]), B)](
            q, k, v, d_out, lse, delta, positions, dq, *_gate_pointers(gates, q), dcq, *probing, d_probe, qk_scale,
            T, N, EVERY_ROW, *strides, FORGET=forget, PICK=pick, PROBE=probe is not None, **shape)
    return ((_with_share(dq, share) * scale).to(q.dtype), dk, dv, dc, dcq if forget and pick else None,
            None if probe is None else d_probe.to(probe.dtype))


def _probe_pointers(probed, q, lse):
    """(probe or None, the buffer of its gradient, the kernels' (probe_ptr,
    r_ptr, go_ptr)) from probed = (probe, R, d_out . o) or None. The
    gradient's buffer is zeros (B, T, H, c) in FP32 with a probe, for the
    atomic additions, else one value the kernels never read; never an
    input, since the autotuner zeroes it (_query_gate_grads)."""
    if probed is None or probed[0] is None:
        return None, torch.zeros(1, dtype=torch.float32, device=q.device), (q, lse, lse)
    probe, R, go = probed
    return probe, torch.zeros(probe.shape, dtype=torch.float32, device=q.device), (probe, R, go)


def _query_gate_grads(gates, pick, shape, device):
    """The buffer of the queries' c's gradient, zeros (B, T, H) in FP32,
    which the kernels sum with the gate and Softpick; else one of a single
    value they never read. Never an input: the autotuner zeroes it before
    each config it times (reset_to_zero), and autograd checks the versions
    of the inputs it saved."""
    return torch.zeros(shape if gates is not None and pick else (1,), dtype=torch.float32, device=device)


def _with_share(dq, share):
    """An FP32 dq without the scale, the own column's share added when there is one."""
    return dq if share is None else dq + share


@triton.jit
def _query_rows(pos_ptr, b, t0, T, end, H: tl.constexpr, HP: tl.constexpr, ROWS: tl.constexpr):
    """A tile's rows: query t0 + r // HP of T, head r % HP. (each row's
    query, head, whether it is a real query before end and a real head, its
    query's position)."""
    r = tl.arange(0, ROWS)
    t = t0 + r // HP
    h = r % HP
    p = tl.load(pos_ptr + b * T + t, mask=t < end, other=0)
    return t, h, (t < end) & (h < H), p


@triton.jit
def _load_rows(ptr, b, t, h, valid, T, H: tl.constexpr, C: tl.constexpr, CP: tl.constexpr):
    """The (ROWS, CP) values of each row's query and head, 0 where none."""
    d = tl.arange(0, CP)
    rows = (b * T + t) * H + h
    return tl.load(ptr + rows[:, None] * C + d[None, :], mask=valid[:, None] & (d[None, :] < C), other=0.0)


@triton.jit
def _load_keys(ptr, b, n, N, stride_b, stride_n, C: tl.constexpr, CP: tl.constexpr):
    """Rows n of a table (KEYS, CP), 0 past its N rows."""
    d = tl.arange(0, CP)
    return tl.load(ptr + b * stride_b + n[:, None] * stride_n + d[None, :], mask=(n[:, None] < N) & (d[None, :] < C),
                   other=0.0)


@triton.jit
def _forward_tile(q, acc, m, l, acc_r, l_r, rho, k_ptr, v_ptr, b, n0, N, p, qk_scale, stride_kb, stride_kn,
                  stride_vb, stride_vn, cq, ck_ptr, h, C: tl.constexpr, CP: tl.constexpr, KEYS: tl.constexpr,
                  MASKED: tl.constexpr, H: tl.constexpr, FORGET: tl.constexpr, PICK: tl.constexpr,
                  PROBE: tl.constexpr):
    n = n0 + tl.arange(0, KEYS)
    k = _load_keys(k_ptr, b, n, N, stride_kb, stride_kn, C, CP)
    z = tl.dot(q, tl.trans(k)) * qk_scale
    if FORGET:
        z += cq[:, None] - _gate(ck_ptr, b, n[None, :], h[:, None], N, H)
    seen = (n[None, :] <= p[:, None]) & (n[None, :] < N)
    if MASKED:
        z = tl.where(seen, z, float("-inf"))
    m_new = tl.maximum(m, tl.max(z, 1))  # every row reads row 0 in its first tile, or starts from its own column
    alpha = tl.exp2(m - m_new)
    v = _load_keys(v_ptr, b, n, N, stride_vb, stride_vn, C, CP)
    if PICK:  # m starts at 0, Softpick's m (_picked)
        e = _picked(z, m_new[:, None])
        if MASKED:
            e = tl.where(seen, e, 0.0)
        w = tl.maximum(e, 0.0)
        mass = tl.sum(tl.abs(e), 1)
    else:
        w = tl.exp2(z - m_new[:, None])
        mass = tl.sum(w, 1)
    if PROBE:  # Parallax's sums of w r v and w r, r = rho . k (_parallax_end)
        wr = w * tl.dot(rho, tl.trans(k))
        acc_r = acc_r * alpha[:, None] + tl.dot(wr.to(v.dtype), v)
        l_r = l_r * alpha + tl.sum(wr, 1)
    return acc * alpha[:, None] + tl.dot(w.to(v.dtype), v), m_new, l * alpha + mass, acc_r, l_r


@triton.jit
def _parallax_end(acc, acc_r, l_r, factor, AXIS: tl.constexpr):
    """Parallax's output o (1 + R) - sum_j w_j r_j v_j / total, the
    softmax's or Softpick's o = acc factor and R = l_r factor, factor each
    row's 1 / total and AXIS the axis of acc it lacks: (out, o, R). With
    the running sums of w r v (acc_r) and w r (l_r) beside acc and l,
    rescaled as they are, one pass gives what pytorch_kernels.py computes
    from the whole row."""
    f = tl.expand_dims(factor, AXIS)
    plain = acc * f
    R = l_r * factor
    return plain * (1 + tl.expand_dims(R, AXIS)) - acc_r * f, plain, R


@triton.jit
def _picked(z, m):
    """Softpick's e^(x - m) - e^-m of scores z in base 2 (softpick.py), m
    the running maximum, never below 0: the online form keeps Softpick's
    numerators as the softmax's, the sum of their ReLU times the values and
    the sum of their absolute values, and rescales both by 2^(m - m_new) when
    m grows, which changes both terms alike. 0 - 2^-m where z is -inf: the
    caller masks it."""
    return tl.exp2(z - m) - tl.exp2(-m)


@triton.jit
def _picked_end(l, m, sink, eps, SINK: tl.constexpr):
    """Softpick's denominator at the end of a row, l rescaled to the largest
    of m and the sink's score (base 2) when SINK, the sink's |e^(sink - m) -
    e^-m| and eps added: (the factor of l and acc, the denominator, the
    final m)."""
    if SINK:
        top = tl.maximum(m, sink)
        kept = tl.exp2(m - top)
        return kept, l * kept + tl.abs(_picked(sink, top)) + eps, top
    return tl.full(m.shape, 1.0, tl.float32), l + eps, m


@triton.jit
def _gate(ck_ptr, b, n, h, N, H: tl.constexpr):
    """The forget gate's c at rows n for heads h, broadcast against each
    other, from its (B, N, H) table in base 2 (_gates); 0 where none."""
    return tl.load(ck_ptr + (b * N + n) * H + h, mask=(n >= 0) & (n < N) & (h < H), other=0.0)


@triton.jit
def _query_gates(cq_ptr, rows, valid, FORGET: tl.constexpr):
    """The forget gate's c of each (query, head) row rows, in base 2; 0 without the gate or where none."""
    if FORGET:
        return tl.load(cq_ptr + rows, mask=valid, other=0.0)
    return tl.zeros(rows.shape, tl.float32)


@triton.jit
def _own_rows(ptr, b, t, valid, T, C: tl.constexpr, CP: tl.constexpr):
    """The (ROWS, CP) own key or value (B, T, C) of each row's query, in FP32, 0 where none."""
    d = tl.arange(0, CP)
    return tl.load(ptr + (b * T + t)[:, None] * C + d[None, :], mask=valid[:, None] & (d[None, :] < C),
                   other=0.0).to(tl.float32)


@triton.autotune(configs=_FORWARD, key=["H", "C", "size", "PICK", "PROBE"],
                 prune_configs_by=_prune("_exact_forward_kernel"), cache_results=True)
@triton.jit
def _exact_forward_kernel(q_ptr, k_ptr, v_ptr, own_k_ptr, own_v_ptr, pos_ptr, out_ptr, lse_ptr, top_ptr, cq_ptr,
                          ck_ptr, probe_ptr, plain_ptr, r_ptr, qk_scale, eps, T, N, stride_kb, stride_kn, stride_vb,
                          stride_vn, size, H: tl.constexpr, HP: tl.constexpr, C: tl.constexpr, CP: tl.constexpr,
                          ROWS: tl.constexpr, KEYS: tl.constexpr, OWN: tl.constexpr, FORGET: tl.constexpr,
                          PICK: tl.constexpr, PROBE: tl.constexpr):
    """OWN: the online softmax starts from each query's own key and value
    (pytorch_kernels.py), its first column, so a query that reads no row
    of the table still has a finite maximum. FORGET: each score gets the
    forget gate's c_i - c_j (_gates). PICK: Softpick's weights, never with
    OWN; lse is then log of its denominator plus m (_picked_end), so that
    e^(x - lse) is softpick.py's u. PROBE: Parallax's correction, never
    with OWN, the uncorrected output o into plain_ptr (B, T, H, C) and R
    into r_ptr (B, T, H), both in FP32, which the backward pass reads."""
    QT: tl.constexpr = ROWS // HP
    b = tl.program_id(1).to(tl.int64)
    t0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * QT  # the last queries, which see the most rows, first
    t, h, valid, p = _query_rows(pos_ptr, b, t0, T, T, H, HP, ROWS)
    q = _load_rows(q_ptr, b, t, h, valid, T, H, C, CP)
    cq = _query_gates(cq_ptr, (b * T + t) * H + h, valid, FORGET)
    end = tl.minimum(tl.max(tl.where(valid, p, 0)) + 1, N)
    full = tl.minimum(tl.min(tl.where(valid, p, N)) + 1, N) // KEYS * KEYS  # tiles every row sees whole
    if OWN:
        m = tl.sum(q.to(tl.float32) * _own_rows(own_k_ptr, b, t, valid, T, C, CP), 1) * qk_scale
        l = tl.full([ROWS], 1.0, tl.float32)
        acc = _own_rows(own_v_ptr, b, t, valid, T, C, CP)
    else:
        m = tl.full([ROWS], 0.0 if PICK else float("-inf"), tl.float32)
        l = tl.zeros([ROWS], tl.float32)
        acc = tl.zeros([ROWS, CP], tl.float32)
    acc_r = tl.zeros([ROWS, CP], tl.float32)
    l_r = tl.zeros([ROWS], tl.float32)
    if PROBE:
        rho = _load_rows(probe_ptr, b, t, h, valid, T, H, C, CP)
    else:
        rho = q
    for n0 in range(0, full, KEYS):
        acc, m, l, acc_r, l_r = _forward_tile(q, acc, m, l, acc_r, l_r, rho, k_ptr, v_ptr, b, n0, N, p, qk_scale,
                                              stride_kb, stride_kn, stride_vb, stride_vn, cq, ck_ptr, h, C, CP, KEYS,
                                              False, H, FORGET, PICK, PROBE)
    for n0 in range(full, end, KEYS):
        acc, m, l, acc_r, l_r = _forward_tile(q, acc, m, l, acc_r, l_r, rho, k_ptr, v_ptr, b, n0, N, p, qk_scale,
                                              stride_kb, stride_kn, stride_vb, stride_vn, cq, ck_ptr, h, C, CP, KEYS,
                                              True, H, FORGET, PICK, PROBE)
    if PICK:
        _, l, m = _picked_end(l, m, m, eps, False)
    d = tl.arange(0, CP)
    rows = (b * T + t) * H + h
    there = valid[:, None] & (d[None, :] < C)
    if PROBE:
        out, plain, R = _parallax_end(acc, acc_r, l_r, 1 / l, 1)
        tl.store(plain_ptr + rows[:, None] * C + d[None, :], plain, mask=there)
        tl.store(r_ptr + rows, R, mask=valid)
    else:
        out = acc / l[:, None]
    tl.store(out_ptr + rows[:, None] * C + d[None, :], out.to(out_ptr.dtype.element_ty), mask=there)
    tl.store(lse_ptr + rows, (m + tl.log2(l)) * LN2, mask=valid)
    tl.store(top_ptr + rows, m * LN2, mask=valid)


@triton.jit
def _head_rows(pos_ptr, b, t0, T, H: tl.constexpr, HP: tl.constexpr, ROWS: tl.constexpr):
    """A tile's rows head by head: query t0 + r % QT, head r // QT, QT =
    ROWS // HP. (each row's query, head, whether it is a real query and
    head, its query's position)."""
    QT: tl.constexpr = ROWS // HP
    r = tl.arange(0, ROWS)
    t = t0 + r % QT
    h = r // QT
    p = tl.load(pos_ptr + b * T + t, mask=t < T, other=0)
    return t, h, (t < T) & (h < H), p


@triton.jit
def _score_keys(q, lse, k_ptr, b, n0, N, last, qk_scale, stride_kb, stride_kn, cq, ck_ptr, h, C: tl.constexpr,
                CP: tl.constexpr, QT: tl.constexpr, HP: tl.constexpr, KEYS: tl.constexpr, H: tl.constexpr,
                FORGET: tl.constexpr, PICK: tl.constexpr):
    """The scores of rows n0 .. n0 + KEYS for a tile's queries, its rows
    head by head (_head_rows), as keys (QT, KEYS) int64 (_key), NONE where
    a query may not choose the row; and the rows. FORGET: with the forget
    gate's c_i - c_j, cq each row's c_i. PICK: the log2 of Softpick's
    weights, -inf where 0."""
    n = n0 + tl.arange(0, KEYS)
    k = _load_keys(k_ptr, b, n, N, stride_kb, stride_kn, C, CP)
    if PICK:
        z = tl.dot(q, tl.trans(k)) * qk_scale
        if FORGET:
            z += cq[:, None] - _gate(ck_ptr, b, n[None, :], h[:, None], N, H)
        # e^(x - lse) - e^-lse, softpick.py's s; 0, and so -inf, where lse is +inf
        z = tl.log2(tl.maximum(tl.exp2(z - lse[:, None]) - tl.exp2(-lse)[:, None], 0.0))
    else:
        z = tl.dot(q, tl.trans(k)) * qk_scale - lse[:, None]  # lse is +inf on rows that are no real query and head
        if FORGET:
            z += cq[:, None] - _gate(ck_ptr, b, n[None, :], h[:, None], N, H)
    s = tl.max(tl.reshape(z, (HP, QT, KEYS)), 0)
    return tl.where(n[None, :] <= last[:, None], _key(s), NONE), n


@triton.jit
def _key(s):
    """The bits of FP32 scores as int64 in the same order: a higher score,
    a larger key; equal keys, equal scores."""
    bits = s.to(tl.int32, bitcast=True)
    return (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64)


@triton.jit
def _column(x, j, J: tl.constexpr):
    """Column j (QT,) of x (QT, J), j (QT,) one column per row; 0 where j is outside 0 .. J - 1."""
    return tl.sum(tl.where(tl.arange(0, J)[None, :] == j[:, None], x, 0), 1)


@triton.jit
def _bin_counts(q, lse, k_ptr, b, end, N, last, hi, top, shift, open_, qk_scale, stride_kb, stride_kn, cq, ck_ptr, h,
                C: tl.constexpr, CP: tl.constexpr, QT: tl.constexpr, HP: tl.constexpr, KEYS: tl.constexpr,
                BINS: tl.constexpr, H: tl.constexpr, FORGET: tl.constexpr, PICK: tl.constexpr):
    """One counting pass: (QT, BINS), column j the rows of the open
    queries with a key at most hi in bins 0 .. j, bin j holding the keys
    top - key in [j, j + 1) 2^shift, bin 0 also those above top. The bins
    are counted 8 bits a bin, 8 bins to an int64, one sum per 8 bins and
    tile."""
    j = tl.arange(0, BINS)
    counts = tl.zeros([QT, BINS], tl.int32)
    for n0 in range(0, end, KEYS):
        key, n = _score_keys(q, lse, k_ptr, b, n0, N, last, qk_scale, stride_kb, stride_kn, cq, ck_ptr, h, C, CP, QT,
                             HP, KEYS, H, FORGET, PICK)
        counted = (key <= hi[:, None]) & open_[:, None]
        bin = tl.where(counted, tl.minimum(tl.maximum((top[:, None] - key) >> shift[:, None], 0), BINS), BINS)
        bin = bin.to(tl.int32)
        one = tl.full([QT, KEYS], 1, tl.int64) << ((bin % 8) * 8).to(tl.int64)
        for a in tl.static_range(BINS // 8):
            packed = tl.sum(tl.where(bin // 8 == a, one, 0), 1)  # (QT,): bins 8a .. 8a + 7, 8 bits each
            counts += tl.where(j[None, :] // 8 == a, ((packed[:, None] >> ((j[None, :] % 8) * 8)) & 255).to(tl.int32),
                               0)
    return tl.cumsum(counts, 1)


@triton.autotune(configs=_CHOICE, key=["H", "C", "size", "PICK"], prune_configs_by=_prune("_exact_choice_kernel"),
                 cache_results=True)
@triton.jit
def _exact_choice_kernel(q_ptr, k_ptr, pos_ptr, lse_ptr, top_ptr, chosen_ptr, bin_ptr, cq_ptr, ck_ptr, qk_scale, T, N,
                         K, window, stride_kb, stride_kn, size, H: tl.constexpr, HP: tl.constexpr, C: tl.constexpr,
                         CP: tl.constexpr, ROWS: tl.constexpr, KEYS: tl.constexpr, BINS: tl.constexpr,
                         LOG_BINS: tl.constexpr, CAP: tl.constexpr, LOG_WIDTH: tl.constexpr, LEVELS: tl.constexpr,
                         FORGET: tl.constexpr, PICK: tl.constexpr):
    """The chosen rows (B, T, K) of a tile of queries, from streaming passes
    over their candidate rows (the module's docstring): passes that count
    their scores' keys in BINS bins until each query's top_k-th key lies in
    a bin [lo, hi] of at most CAP rows, or of one key, one that writes the
    rows above hi and puts the bin's rows into bin_ptr (B, T, CAP), then
    the bin's best rows by their exact order."""
    QT: tl.constexpr = ROWS // HP
    b = tl.program_id(1).to(tl.int64)
    t0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * QT  # the last queries, which see the most rows, first
    t, h, valid, p = _head_rows(pos_ptr, b, t0, T, H, HP, ROWS)
    q = _load_rows(q_ptr, b, t, h, valid, T, H, C, CP)
    rows = (b * T + t) * H + h
    lse = tl.load(lse_ptr + rows, mask=valid, other=float("inf")) * LOG2E
    cq = _query_gates(cq_ptr, rows, valid, FORGET)
    best = tl.load(top_ptr + rows, mask=valid, other=0.0) * LOG2E - lse
    best = tl.max(tl.reshape(best, (HP, QT)), 0)  # (QT,): no score is above it
    queries = t0 + tl.arange(0, QT)
    real = queries < T
    last = tl.minimum(tl.load(pos_ptr + b * T + queries, mask=real, other=0) - window, N - 1)
    last = tl.where(real, last, -1)  # (QT,): the last row each query may choose
    count = tl.maximum(last + 1, 0)
    wanted = tl.minimum(count, K)  # rows to choose; every candidate when there are no more than K
    end = tl.max(last) + 1
    # the bin: rows with a key above hi are chosen, the top_k-th has a key in [lo, hi]
    open_ = wanted < count
    hi = tl.where(open_, ALL, NONE)
    lo = hi
    above = tl.where(open_, 0, wanted)  # rows with a key above hi
    in_bin = tl.zeros([QT], tl.int32)
    # The weights of a query's best `wanted` rows add up to at most H, so its wanted-th score is at most
    # log2(H / wanted): the first pass's bins start from there, or from its best score when lower, and are
    # about SPAN / BINS = 2^LOG_WIDTH bits wide there: 2^shift keys, that width over the FP32 spacing there
    start = tl.minimum(best, tl.log2(H / tl.maximum(wanted, 1).to(tl.float32)))
    top = _key(start)
    exponent = tl.maximum(((start.to(tl.int32, bitcast=True) >> 23) & 255) - 127, 0)
    shift = tl.minimum(tl.maximum(23 - exponent + LOG_WIDTH, 0), 40).to(tl.int64)
    level = 0
    while (tl.max(open_.to(tl.int32)) > 0) & (level < LEVELS):
        counts = _bin_counts(q, lse, k_ptr, b, end, N, last, hi, top, shift, open_, qk_scale, stride_kb, stride_kn,
                             cq, ck_ptr, h, C, CP, QT, HP, KEYS, BINS, H, FORGET, PICK)
        need = wanted - above
        first = tl.sum((counts < need[:, None]).to(tl.int32), 1)  # the first bin whose count reaches need
        found = first < BINS
        before = tl.where(first > 0, _column(counts, first - 1, BINS), 0)
        reached = _column(counts, first, BINS)
        width = tl.full([QT], 1, tl.int64) << shift
        bin_top = tl.where(first > 0, top - first.to(tl.int64) * width, top)
        settled = found & ((reached - before <= CAP) | (shift == 0))  # one key: equal scores
        settled = settled | (level == LEVELS - 1)
        # found: into the bin, its keys split into BINS bins; else every row counted is chosen, and the next
        # pass counts below them, its bins 4 times wider
        lowest = top - BINS * width
        hi = tl.where(open_, tl.where(found, tl.where(first > 0, bin_top, hi), lowest), hi)
        lo = tl.where(open_ & found, top - (first + 1).to(tl.int64) * width + 1,
                      tl.where(open_ & settled, NONE + 1, lo))
        above = tl.where(open_, above + tl.where(found, before, _column(counts, tl.full([QT], BINS - 1, tl.int32),
                                                                        BINS)), above)
        in_bin = tl.where(open_ & found, reached - before, tl.where(open_ & settled, CAP + 1, in_bin))
        top = tl.where(open_, tl.where(found, bin_top, lowest), top)
        shift = tl.where(open_, tl.where(found, tl.maximum(shift - LOG_BINS, 0), shift + 2), shift)
        open_ = open_ & ~settled
        level += 1
    # the writing pass: rows with a key above hi into the first `above` columns, the bin's rows after them
    # when it holds more than CAP (equal scores, taken in the order met), else into bin_ptr
    direct = in_bin > CAP
    chosen_base = chosen_ptr + (b * T + queries) * K
    bin_base = bin_ptr + (b * T + queries) * CAP
    sure_slot = tl.zeros([QT], tl.int32)
    bin_slot = tl.zeros([QT], tl.int32)
    any_direct = tl.max(direct.to(tl.int32)) > 0
    # running counts along a tile's rows: the rows above hi count 1 and the bin's 256, exact in int32
    for n0 in range(0, end, KEYS):
        key, n = _score_keys(q, lse, k_ptr, b, n0, N, last, qk_scale, stride_kb, stride_kn, cq, ck_ptr, h, C, CP, QT,
                             HP, KEYS, H, FORGET, PICK)
        sure = (key > hi[:, None]) & (key != NONE)
        in_it = (key >= lo[:, None]) & (key <= hi[:, None]) & (key != NONE)
        marks = sure.to(tl.int32) + in_it.to(tl.int32) * 256
        running = tl.cumsum(marks, 1)
        slot = sure_slot[:, None] + running % 256 - 1
        tl.store(chosen_base[:, None] + slot, n[None, :].to(tl.int32), mask=sure)
        slot = bin_slot[:, None] + running // 256 - 1
        if any_direct:
            tl.store(chosen_base[:, None] + above[:, None] + slot, n[None, :].to(tl.int32),
                     mask=in_it & direct[:, None] & (above[:, None] + slot < wanted[:, None]))
        tl.store(bin_base[:, None] + slot, (key << 32) | (n[None, :].to(tl.int64) ^ 0xFFFFFFFF),
                 mask=in_it & ~direct[:, None])
        added = tl.sum(marks, 1)
        sure_slot += added % 256
        bin_slot += added // 256
    # other threads of the program wrote the rows that the ranking reads
    tl.debug_barrier()
    # the bin's best rows, `need` of them, by their rank among its rows: (key, ~row) larger first, a higher
    # score, then an earlier row
    need = tl.where(direct, 0, wanted - above)
    listed = tl.max(tl.where(need > 0, in_bin, 0))
    for c0 in range(0, listed, KEYS):
        c = c0 + tl.arange(0, KEYS)
        present = (c[None, :] < in_bin[:, None]) & (need[:, None] > 0)
        ranked = tl.load(bin_base[:, None] + c[None, :], mask=present, other=0)
        rank = tl.zeros([QT, KEYS], tl.int32)
        for i in range(0, listed):
            other = tl.load(bin_base + i, mask=(i < in_bin) & (need > 0), other=0)
            rank += ((other[:, None] > ranked) & (i < in_bin)[:, None]).to(tl.int32)
        tl.store(chosen_base[:, None] + above[:, None] + rank, ranked & 0xFFFFFFFF ^ 0xFFFFFFFF,
                 mask=present & (rank < need[:, None]))
    # -1 past each query's rows
    for c0 in range(tl.min(tl.where(real, wanted, K)) // KEYS * KEYS, K, KEYS):
        col = c0 + tl.arange(0, KEYS)
        tl.store(chosen_base[:, None] + col[None, :], tl.full([QT, KEYS], -1, tl.int32),
                 mask=real[:, None] & (col[None, :] >= wanted[:, None]) & (col[None, :] < K))


@triton.jit
def _first_at_least(ptr, T, value):
    """The first t of a nondecreasing (T,) row whose value is at least value, or T."""
    lo = T * 0
    hi = T + 0
    while lo < hi:
        mid = (lo + hi) // 2
        reached = tl.load(ptr + mid) >= value
        hi = tl.where(reached, mid, hi)
        lo = tl.where(reached, lo, mid + 1)
    return lo


@triton.jit
def _slopes(z, seen, lse, gv, delta, r, wide, go, PICK: tl.constexpr, PROBE: tl.constexpr):
    """A tile's (weights of dv, dL/dx, dL/dr) from its scores z in base 2,
    the forget gate's bias added, which pairs are seen, lse and delta
    broadcast against z, and gv = d_out . v_j: the softmax's p, p (gv -
    delta), or with PICK Softpick's s = u - e^-lse and softpick.py's Eq. 7,
    u (step(x) gv - sign(x) delta), u = e^(x - lse). PROBE: Parallax's
    correction (pytorch_kernels.py), r = rho . k_j, wide = 1 + R and go =
    d_out . o broadcast against z, delta its D: the weights p (wide - r),
    gv becomes (wide - r) gv + r go, and dL/dr = p (go - gv); dL/dr is p
    itself without it. 0 where not seen."""
    u = tl.where(seen, tl.exp2(z - lse), 0.0)
    if PROBE:
        a = (wide - r) * gv + r * go
    else:
        a = gv
    if PICK:
        ds = u * (tl.where(z > 0, a, 0.0) - tl.where(z >= 0, 1.0, -1.0) * delta)
        w = tl.maximum(u - tl.exp2(-lse), 0.0)
    else:
        ds = u * (a - delta)
        w = u
    if PROBE:
        return w * (wide - r), ds, w * (go - gv)
    return w, ds, w


@triton.jit
def _probe_rows(r_ptr, go_ptr, rows, valid, PROBE: tl.constexpr):
    """Parallax's 1 + R and d_out . o (_slopes) of each (query, head) row rows, 0 where none or without it."""
    if PROBE:
        return 1 + tl.load(r_ptr + rows, mask=valid, other=0.0), tl.load(go_ptr + rows, mask=valid, other=0.0)
    return tl.zeros(rows.shape, tl.float32), tl.zeros(rows.shape, tl.float32)


@triton.jit
def _exact_tile(dk, dv, dc, dkp, k, v, n, q_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr, dq_ptr, cq_ptr, ck_ptr, dcq_ptr,
                probe_ptr, r_ptr, go_ptr, dprobe_ptr, b, t0, T, N, qk_scale, H: tl.constexpr, HP: tl.constexpr,
                C: tl.constexpr, CP: tl.constexpr, ROWS: tl.constexpr, SHARE_DQ: tl.constexpr, FORGET: tl.constexpr,
                PICK: tl.constexpr, PROBE: tl.constexpr):
    """One tile of queries' share of a block's dk and dv, and with SHARE_DQ
    the block's share of the tile's dq, added into dq_ptr in FP32 by atomic
    additions; with FORGET, its share of dc (KEYS, HP), the sum over the
    queries of each row and head's dL/dz (_gate_sums), and with PICK too
    and SHARE_DQ, the block's share of the queries' c's gradient, its sum
    of dL/dz over the rows, into dcq_ptr (B, T, H) by atomic additions.
    PROBE: the probes' share of dk into dkp (KEYS, CP), without the scale,
    and with SHARE_DQ the block's share of the probes' gradient into
    dprobe_ptr (B, T, H, C) by atomic additions. Every tile is masked
    (_window_keys_tile says why)."""
    t, h, valid, p = _query_rows(pos_ptr, b, t0, T, T, H, HP, ROWS)
    q = _load_rows(q_ptr, b, t, h, valid, T, H, C, CP)
    do = _load_rows(do_ptr, b, t, h, valid, T, H, C, CP)
    rows = (b * T + t) * H + h
    lse = tl.load(lse_ptr + rows, mask=valid, other=0.0) * LOG2E
    delta = tl.load(delta_ptr + rows, mask=valid, other=0.0)
    seen = (n[:, None] <= p[None, :]) & (n[:, None] < N) & valid[None, :]
    z = tl.dot(k, tl.trans(q)) * qk_scale
    if FORGET:
        z += _query_gates(cq_ptr, rows, valid, FORGET)[None, :] - _gate(ck_ptr, b, n[:, None], h[None, :], N, H)
    wide, go = _probe_rows(r_ptr, go_ptr, rows, valid, PROBE)
    if PROBE:
        rho = _load_rows(probe_ptr, b, t, h, valid, T, H, C, CP)
        r = tl.dot(k, tl.trans(rho))
    else:
        r = 0.0
    w, ds, dr = _slopes(z, seen, lse[None, :], tl.dot(v, tl.trans(do)), delta[None, :], r, wide[None, :],
                        go[None, :], PICK, PROBE)  # (KEYS, ROWS)
    dv += tl.dot(w.to(do.dtype), do)
    if PROBE:
        dr = dr.to(q.dtype)
        dkp += tl.dot(dr, rho)
        if SHARE_DQ:
            d = tl.arange(0, CP)
            tl.atomic_add(dprobe_ptr + rows[:, None] * C + d[None, :], tl.dot(tl.trans(dr), k),
                          mask=valid[:, None] & (d[None, :] < C), sem="relaxed")
    if FORGET:
        dc += _gate_sums(ds, ROWS // HP, HP)
        if PICK:
            if SHARE_DQ:
                tl.atomic_add(dcq_ptr + rows, tl.sum(ds, 0), mask=valid, sem="relaxed")
    ds = ds.to(q.dtype)
    if SHARE_DQ:
        d = tl.arange(0, CP)
        tl.atomic_add(dq_ptr + rows[:, None] * C + d[None, :], tl.dot(tl.trans(ds), k),
                      mask=valid[:, None] & (d[None, :] < C), sem="relaxed")
    return dk + tl.dot(ds, q), dv, dc, dkp


@triton.jit
def _gate_sums(ds, QT: tl.constexpr, HP: tl.constexpr):
    """ds (KEYS, QT HP), the rows in _query_rows' order, summed over the
    queries of each head: (KEYS, HP)."""
    return tl.sum(tl.reshape(ds, (ds.shape[0], QT, HP)), 1)


@triton.jit
def _store_gate_sums(dc_ptr, dc, b, n, N, H: tl.constexpr, HP: tl.constexpr):
    """Stores minus dc (KEYS, HP), the rows n's sums of dL/dz, as their c's
    gradient in the (B, N, H) table dc_ptr."""
    heads = tl.arange(0, HP)
    tl.store(dc_ptr + (b * N + n)[:, None] * H + heads[None, :], -dc, mask=(n[:, None] < N) & (heads[None, :] < H))


@triton.autotune(configs=_BACKWARD, key=["H", "C", "size", "PICK", "PROBE"],
                 prune_configs_by=_prune("_exact_backward_kernel"),
                 reset_to_zero=["dq_ptr", "dcq_ptr", "dprobe_ptr"], cache_results=True)
@triton.jit
def _exact_backward_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr, reach_ptr, dq_ptr, dk_ptr, dv_ptr,
                           cq_ptr, ck_ptr, dc_ptr, dcq_ptr, probe_ptr, r_ptr, go_ptr, dprobe_ptr, qk_scale, scale, T,
                           N, stride_kb, stride_kn, stride_vb, stride_vn, size, H: tl.constexpr, HP: tl.constexpr,
                           C: tl.constexpr, CP: tl.constexpr, ROWS: tl.constexpr, KEYS: tl.constexpr,
                           SHARE_DQ: tl.constexpr, FORGET: tl.constexpr, PICK: tl.constexpr, PROBE: tl.constexpr):
    """dk and dv of one block of KEYS rows, over every query that sees one
    of them (those from the first whose reach, the largest position up to
    it, gets to the block), and with SHARE_DQ the block's share of those
    queries' dq (FP32, without the scale); with FORGET, the gradient of
    the rows' c too (FP32), and with PICK and SHARE_DQ the block's share of
    the queries' c's (_exact_tile). PICK: Softpick's weights. PROBE:
    Parallax's correction, delta_ptr its D, and with SHARE_DQ the block's
    share of the probes' gradient (_exact_tile)."""
    QT: tl.constexpr = ROWS // HP
    b = tl.program_id(1).to(tl.int64)
    n = tl.program_id(0) * KEYS + tl.arange(0, KEYS)
    k = _load_keys(k_ptr, b, n, N, stride_kb, stride_kn, C, CP)
    v = _load_keys(v_ptr, b, n, N, stride_vb, stride_vn, C, CP)
    dk = tl.zeros([KEYS, CP], tl.float32)
    dv = tl.zeros([KEYS, CP], tl.float32)
    dc = tl.zeros([KEYS, HP], tl.float32)
    dkp = tl.zeros([KEYS, CP], tl.float32)
    first = _first_at_least(reach_ptr + b * T, T, tl.program_id(0) * KEYS)  # the first query that sees the block
    for t0 in range(first // QT * QT, T, QT):
        dk, dv, dc, dkp = _exact_tile(dk, dv, dc, dkp, k, v, n, q_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr, dq_ptr,
                                      cq_ptr, ck_ptr, dcq_ptr, probe_ptr, r_ptr, go_ptr, dprobe_ptr, b, t0, T, N,
                                      qk_scale, H, HP, C, CP, ROWS, SHARE_DQ, FORGET, PICK, PROBE)
    if FORGET:
        _store_gate_sums(dc_ptr, dc, b, n, N, H, HP)
    d = tl.arange(0, CP)
    there = (n[:, None] < N) & (d[None, :] < C)
    offsets = (b * N + n)[:, None] * C + d[None, :]
    dk = dk * scale
    if PROBE:
        dk += dkp
    tl.store(dk_ptr + offsets, dk.to(dk_ptr.dtype.element_ty), mask=there)
    tl.store(dv_ptr + offsets, dv.to(dv_ptr.dtype.element_ty), mask=there)


# -- sparse attention --

def sparse_attention(q, k, v, sink, idx, positions, scale, window, own=None, forget=None, softpick=False,
                     probe=None):
    """pytorch_kernels.sparse_attention's result. forget: the forget gate's
    c (B, N, H), never with own. softpick: softpick.sparse_attention's
    result instead. probe: (B, T, H, c), Parallax's probes. Neither
    softpick nor probe with own."""
    if (softpick or probe is not None) and own is not None:
        raise ValueError("the Triton kernels compute no own column with Softpick or Parallax")
    return _Sparse.apply(q, k, v, sink, idx, positions, scale, window, *(own or (None, None)),
                         *_forget_rows(forget, positions), softpick, probe)


class _Sparse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, idx, positions, scale, window, own_k, own_v, cq=None, ck=None, pick=False,
                probe=None):
        q, k, v, idx = q.contiguous(), _table(k), _table(v), idx.contiguous()
        own = None if own_k is None else (own_k.contiguous(), own_v.contiguous())
        probe = None if probe is None else probe.contiguous()
        gates = _gates(cq, ck)
        # with own, a query's window reads the window - 1 rows up to the one before its own
        last, window = reads(positions, own).contiguous(), window - (own is not None)
        inputs = (q, k, v, sink.contiguous(), idx, last, scale, window, own, gates, pick, probe)
        out, lse, plain, R = _faster(_FORWARD_PATHS, q, k, idx, inputs)(*inputs)
        cq, ck = gates or (None, None)
        own_k, own_v = own or (None, None)
        ctx.save_for_backward(q, k, v, sink, idx, last, out, lse, cq, ck, own_k, own_v, probe, plain, R)
        ctx.scale, ctx.window, ctx.pick = scale, window, pick
        return out

    @staticmethod
    def backward(ctx, d_out):
        q, k, v, sink, idx, last, out, lse, cq, ck, own_k, own_v, probe, plain, R = ctx.saved_tensors
        gates, own = (None if cq is None else (cq, ck)), (None if own_k is None else (own_k, own_v))
        d_out = d_out.contiguous()
        delta, go = _probe_delta(d_out, out, plain, R)
        share, d_own = _own_part(q, own, d_out, lse, delta, ctx.scale)
        inputs = (q, k, v, d_out, idx, last, lse, delta, ctx.scale, ctx.window, share, gates, ctx.pick,
                  (probe, R, go))
        dq, dk, dv, dc, dcq, d_probe = _faster(_BACKWARD_PATHS, q, k, idx, inputs)(*inputs)
        sunk = (sink.float() - lse).exp() * delta  # the sink carries no value
        if ctx.pick:  # Softpick's slope for a column of no value: -u sign(sink) delta
            sunk = sunk * torch.where(sink.float() >= 0, 1.0, -1.0)
        # a query's c adds to every score the softmax normalizes but the sink's: its gradient is the sink's,
        # turned. Softpick's weights do not sum to 1: the kernels sum it (dcq)
        d_cq = None if gates is None else dcq if ctx.pick else sunk
        return (dq, dk, dv, (-sunk.sum((0, 1))).to(sink.dtype), None, None, None, None, *d_own, d_cq, dc, None,
                d_probe)


def _forward_by_rows(q, k, v, sink, idx, positions, scale, window, own, gates=None, pick=False, probe=None):
    """The sparse forward pass one program per query, over its chosen rows
    and its window (the module's docstring), with own's column
    (pytorch_kernels.py) unless it is None, the forget gate's bias with
    gates (_gates), Softpick's weights with pick, and Parallax's correction
    with probe. (out, lse, and with probe the uncorrected output and R
    (_exact_forward), else None and None)."""
    B, T, H, c = q.shape
    out = torch.empty_like(q)
    lse = torch.empty(B, T, H, dtype=torch.float32, device=q.device)
    plain, R = _probe_outputs(probe, q, lse)
    own_k, own_v = own or (q, q)  # unread without own
    _sparse_forward_kernel[(B * T,)](q, k, v, sink, own_k, own_v, idx, positions, out, lse, *_gate_pointers(gates, q),
                                     q if probe is None else probe, *_written(plain, R, lse), scale * LOG2E.value,
                                     EPS, T, k.shape[1], idx.shape[-1], window, k.stride(0), k.stride(1), v.stride(0),
                                     v.stride(1), _rows_class(idx.shape[-1]), OWN=own is not None,
                                     FORGET=gates is not None, PICK=pick, PROBE=probe is not None, **_heads(H, c, 8))
    return out, lse, plain, R


def _forward_by_tiles(q, k, v, sink, idx, positions, scale, window, own, gates=None, pick=False, probe=None):
    """The sparse forward pass in tiles over every (query, row) pair a
    query may see, each pair kept by the bit mask of the rows it reads,
    with own's column unless it is None, the forget gate's bias with gates
    (_gates), Softpick's weights with pick, and Parallax's correction with
    probe. (out, lse, plain, R) as _forward_by_rows."""
    B, T, H, c = q.shape
    N = k.shape[1]
    mask = inverse(idx, ("mask", N), lambda: _choice_mask(idx, N))
    out = torch.empty_like(q)
    lse = torch.empty(B, T, H, dtype=torch.float32, device=q.device)
    plain, R = _probe_outputs(probe, q, lse)
    shape = _heads(H, c)
    own_k, own_v = own or (q, q)  # unread without own
    _tile_forward_kernel[lambda meta: (triton.cdiv(T, meta["ROWS"] // shape["HP"]), B)](
        q, k, v, sink, own_k, own_v, positions, mask, out, lse, *_gate_pointers(gates, q),
        q if probe is None else probe, *_written(plain, R, lse), scale * LOG2E.value, EPS, T, N, triton.cdiv(N, 32),
        window, k.stride(0), k.stride(1), v.stride(0), v.stride(1), _size_class(max(T, N)), OWN=own is not None,
        FORGET=gates is not None, PICK=pick, PROBE=probe is not None, **shape)
    return out, lse, plain, R


def _by_rows(q, k, v, d_out, idx, positions, lse, delta, scale, window, share, gates=None, pick=False, probed=None):
    """The sparse backward pass row by row: the window rows in tiles, then
    each query over its chosen rows (the module's docstring). (dq, dk, dv,
    the gradient of the rows' c or None without gates, the queries' c's
    with gates and pick, else None, the probes' or None without them).
    share: the own column's share of dq (_own_part), or None. pick: the
    weights are Softpick's. probed: as _exact_backward's."""
    B, T, H, c = q.shape
    N = k.shape[1]
    reach = positions.cummax(1).values.contiguous()  # (B, T): the farthest row any query up to t sees
    floor = positions.flip(1).cummin(1).values.flip(1).contiguous()  # (B, T): the nearest any from t on sees
    near_dq = torch.empty(B, T, H, c, dtype=torch.float32, device=q.device)
    near_dk = torch.empty(B, N, c, dtype=torch.float32, device=q.device)
    near_dv = torch.empty(B, N, c, dtype=torch.float32, device=q.device)
    forget = gates is not None
    # unread without forget, but never q: the autotuner restores dc_ptr after each config it times (restore_value),
    # and its copy_ would raise q's version, which autograd checks where another operation saved q
    near_dc = torch.empty((B, N, H) if forget else (1,), dtype=torch.float32, device=q.device)
    # the queries' c's gradient over their window rows, then over all their rows: written, not summed
    near_dcq, dcq = (torch.empty((B, T, H) if forget and pick else (1,), dtype=torch.float32, device=q.device)
                     for _ in range(2))
    cq, ck = _gate_pointers(gates, q)
    probe, _, probing = _probe_pointers(probed, q, lse)
    probing_ = probe is not None
    # the probes' gradient over their window rows, then over all their rows: written, not summed
    near_dprobe, d_probe = (torch.empty(q.shape if probing_ else (1,), dtype=torch.float32, device=q.device)
                            for _ in range(2))
    qk_scale, shape = scale * LOG2E.value, _heads(H, c)
    strides = (k.stride(0), k.stride(1), v.stride(0), v.stride(1))
    _window_keys_backward_kernel[lambda meta: (triton.cdiv(N, meta["KEYS"]), B)](
        q, k, v, d_out, lse, delta, positions, reach, floor, near_dk, near_dv, cq, ck, near_dc, *probing, qk_scale,
        scale, T, N, window, *strides, FORGET=forget, PICK=pick, PROBE=probing_, **shape)
    _window_queries_backward_kernel[lambda meta: (triton.cdiv(T, meta["ROWS"] // shape["HP"]), B)](
        q, k, v, d_out, lse, delta, positions, near_dq, cq, ck, near_dcq, *probing, near_dprobe, qk_scale, T, N,
        window, *strides, FORGET=forget, PICK=pick, PROBE=probing_, **shape)
    if share is not None:
        near_dq += share
    dq = torch.empty_like(q)
    scatter = H > GATHER_HEADS and not _ordered()  # near_dk, near_dv and near_dc then receive the chosen rows' shares
    _sparse_queries_backward_kernel[(B * T,)](q, k, v, d_out, idx, lse, delta, near_dq, dq, near_dk, near_dv,
                                              cq, ck, near_dc, near_dcq, dcq, *probing, near_dprobe, d_probe,
                                              qk_scale, scale, T, N, idx.shape[-1], *strides, SCATTER=scatter,
                                              FORGET=forget, PICK=pick, PROBE=probing_,
                                              **_heads(H, c, 16 if scatter else 8))
    dcq = dcq if forget and pick else None
    d_probe = d_probe.to(probe.dtype) if probing_ else None
    if scatter:
        return dq, near_dk.to(k.dtype), near_dv.to(v.dtype), near_dc if forget else None, dcq, d_probe
    starts, choosers = inverse(idx, ("choosers", N), lambda: _choosers(idx, N))
    dk = torch.empty(B, N, c, dtype=k.dtype, device=q.device)
    dv = torch.empty(B, N, c, dtype=v.dtype, device=q.device)
    dc = torch.empty_like(near_dc) if forget else q
    _sparse_keys_backward_kernel[(B * N,)](q, k, v, d_out, lse, delta, starts, choosers, near_dk, near_dv,
                                           dk, dv, cq, ck, near_dc, dc, *probing, qk_scale, scale, N, *strides,
                                           FORGET=forget, PICK=pick, PROBE=probing_, **shape)
    return dq, dk, dv, dc if forget else None, dcq, d_probe


def _by_tiles(q, k, v, d_out, idx, positions, lse, delta, scale, window, share, gates=None, pick=False, probed=None):
    """The sparse backward pass in tiles over every (query, row) pair a
    query may see, each pair kept by a bit mask of the rows it reads, in one
    kernel as exact attention's backward pass (the module's docstring).
    (dq, dk, dv, dc, dcq, d_probe) as _by_rows. share: the own column's
    share of dq, or None. pick, probed: as _by_rows's."""
    B, T, H, c = q.shape
    N = k.shape[1]
    mask = inverse(idx, ("mask", N), lambda: _choice_mask(idx, N))
    reach = positions.cummax(1).values.contiguous()
    qk_scale, shape = scale * LOG2E.value, _heads(H, c)
    dq = torch.zeros(B, T, H, c, dtype=torch.float32, device=q.device)  # FP32, the atomic additions' sum
    dk = torch.empty(B, N, c, dtype=k.dtype, device=q.device)
    dv = torch.empty(B, N, c, dtype=v.dtype, device=q.device)
    forget = gates is not None
    dc = torch.empty(B, N, H, dtype=torch.float32, device=q.device) if forget else None
    dcq = _query_gate_grads(gates, pick, (B, T, H), q.device)
    probe, d_probe, probing = _probe_pointers(probed, q, lse)
    cq, ck = _gate_pointers(gates, q)
    ordered, strides = _ordered(), (k.stride(0), k.stride(1), v.stride(0), v.stride(1))
    _tile_backward_kernel[lambda meta: (triton.cdiv(N, meta["KEYS"]), B)](
        q, k, v, d_out, lse, delta, positions, reach, mask, dq, dk, dv, cq, ck, q if dc is None else dc, dcq,
        *probing, d_probe, qk_scale, scale, T, N, triton.cdiv(N, 32), window, *strides, _size_class(max(T, N)),
        SHARE_DQ=not ordered, FORGET=forget, PICK=pick, PROBE=probe is not None, **shape)
    if ordered:
        _tile_queries_backward_kernel[lambda meta: (triton.cdiv(T, meta["ROWS"] // shape["HP"]), B)](
            q, k, v, d_out, lse, delta, positions, mask, dq, cq, ck, dcq, *probing, d_probe, qk_scale, T, N,
            triton.cdiv(N, 32), window, *strides, _size_class(max(T, N)), FORGET=forget, PICK=pick,
            PROBE=probe is not None, **shape)
    return ((_with_share(dq, share) * scale).to(q.dtype), dk, dv, dc, dcq if forget and pick else None,
            None if probe is None else d_probe.to(probe.dtype))


_FORWARD_PATHS = (_forward_by_rows, _forward_by_tiles)
_BACKWARD_PATHS = (_by_rows, _by_tiles)
_CHOSEN = {}  # (paths, device, heads, head width, powers of 2 of the queries, rows and chosen columns) -> the faster
TIMED_PASSES = 3  # timed passes of each path, after one untimed, the first time a shape meets them


def _faster(paths, q, k, idx, inputs):
    """The faster of two paths (by rows, by tiles) of the sparse forward or
    backward pass for this shape, timed on these inputs the first time the
    shape is met in the process, then kept. A CUDA graph's recording
    (graphs.py) records passes it ran before it, which met the shape and
    timed the paths; a shape first met while recording takes the rows.
    Which is faster depends on the GPU and on the share of the rows a query
    may see that it chose: the tiles compute every pair a query may see, the
    rows only the pairs it reads."""
    B, T, H, c = q.shape
    if idx.shape[-1] == 0:  # a window layer's, with no chosen rows: the tiles would compute every pair for its window
        return paths[0]
    if torch.version.hip:  # the tiles' backward kernels aborted the process on an AMD GPU
        return paths[0]
    if _ordered():  # a timing differs from process to process, and each path rounds its own way
        return paths[-1] if k.shape[1] <= ORDERED_TILES else paths[0]  # the tiles are the last
    # the powers of 2 themselves: the autotuner's size classes stop at 8,192, and the faster path changes past it
    key = (paths, q.device, H, c, _rows_class(B * T), _rows_class(k.shape[1]), _rows_class(idx.shape[-1]))
    path = _CHOSEN.get(key)
    if path is None:
        if torch.cuda.is_current_stream_capturing():
            return paths[0]
        times = []
        for candidate in paths:
            candidate(*inputs)  # compiled and autotuned before it is timed
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(TIMED_PASSES):
                candidate(*inputs)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        path = _CHOSEN[key] = paths[times.index(min(times))]
    return path


def _choice_mask(idx, N):
    """The rows each query chose as bits: (B T, ceil(N / 32)) int32, bit n %
    32 of word n // 32 of row b T + t set when query t of batch row b chose
    row n."""
    B, T, K = idx.shape
    mask = torch.zeros(B * T, triton.cdiv(N, 32), dtype=torch.int32, device=idx.device)
    if K:
        _choice_mask_kernel[(B * T,)](idx, mask, K, mask.shape[1], KP=triton.next_power_of_2(K))
    return mask


@triton.jit
def _choice_mask_kernel(idx_ptr, mask_ptr, K, W, KP: tl.constexpr):
    """One query's chosen rows set as bits of its row of the mask; atomic
    OR, since several of its rows may share a word."""
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, KP)
    n = tl.load(idx_ptr + row * K + j, mask=j < K, other=-1)
    there = n >= 0
    bit = tl.full([KP], 1, tl.int32) << (n % 32).to(tl.int32)
    tl.atomic_or(mask_ptr + row * W + n // 32, bit, mask=there, sem="relaxed")


def _choosers(idx, N):
    """The inverse of the chosen rows idx (B, T, K) of a table of N rows:
    (starts (B N + 1,) int64, choosers int32), where row n of batch row b
    was chosen by the queries choosers[starts[b N + n]:starts[b N + n + 1]],
    each b T + t, in no particular order, or in their order with ordered
    sums (_ordered)."""
    B, T, K = idx.shape
    starts = torch.zeros(B * N + 1, dtype=torch.int64, device=idx.device)
    if K and _ordered():
        # each list in the order of its queries: the (row, query) pairs sorted stably by row, a pair with no row
        # sorted past every row, each row's list starting at the first pair of a row at least its own; nothing
        # here waits on the host, so a CUDA graph records it
        if B * N < 2**31:  # 32-bit keys carry every pair, half the traffic of int64
            batches = torch.arange(B, device=idx.device, dtype=torch.int32)[:, None, None] * N
            rows = torch.where(idx >= 0, idx.to(torch.int32) + batches, B * N).view(-1)
        else:
            rows = torch.where(idx >= 0, idx + N * torch.arange(B, device=idx.device)[:, None, None], B * N).view(-1)
        rows, order = torch.sort(rows, stable=True)
        starts = torch.searchsorted(rows, torch.arange(B * N + 1, device=idx.device))
        return starts, (order // K).to(torch.int32)  # pair b T K + t K + j is query b T + t's
    choosers = torch.empty(max(1, B * T * K), dtype=torch.int32, device=idx.device)
    if K:
        counts = torch.zeros(B * N, dtype=torch.int32, device=idx.device)
        _choosers_kernel[(B * T,)](idx, counts, choosers, T, N, K, KP=triton.next_power_of_2(K), PLACE=False)
        starts[1:] = counts.cumsum(0)
        _choosers_kernel[(B * T,)](idx, starts[:-1].clone(), choosers, T, N, K, KP=triton.next_power_of_2(K),
                                   PLACE=True)
    return starts, choosers


@triton.jit
def _choosers_kernel(idx_ptr, slots_ptr, choosers_ptr, T, N, K, KP: tl.constexpr, PLACE: tl.constexpr):
    """One query's chosen rows: counts it in each row's slot, or, PLACE,
    writes it at each row's slot, the next free place in that row's list."""
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, KP)
    n = tl.load(idx_ptr + row * K + j, mask=j < K, other=-1)
    there = n >= 0
    at = tl.atomic_add(slots_ptr + row // T * N + n, 1, mask=there, sem="relaxed")
    if PLACE:
        tl.store(choosers_ptr + at, row.to(tl.int32), mask=there)


@triton.jit
def _sparse_rows(idx_ptr, row, p, j0, N, K, window, BLOCK: tl.constexpr):
    """Rows j0 .. j0 + BLOCK of a query's list, its K chosen rows then its
    last window: (each row, or 0 where none; whether it is there)."""
    j = j0 + tl.arange(0, BLOCK)
    chosen = tl.load(idx_ptr + row * K + j, mask=j < K, other=-1)
    n = tl.where(j < K, chosen, p - window + 1 + (j - K))
    there = (j < K + window) & (n >= 0) & (n < N)
    return tl.where(there, n, 0), there


@triton.jit
def _query_columns(ptr, row, H: tl.constexpr, HP: tl.constexpr, C: tl.constexpr, CP: tl.constexpr):
    """A query's (CP, HP) values, its heads as columns, 0 for padded heads
    and dimensions."""
    heads, d = tl.arange(0, HP), tl.arange(0, CP)
    return tl.load(ptr + (row * H + heads)[None, :] * C + d[:, None], mask=(heads[None, :] < H) & (d[:, None] < C),
                   other=0.0)


@triton.autotune(configs=_SPARSE, key=["H", "C", "rows", "PICK", "PROBE"],
                 prune_configs_by=_prune("_sparse_forward_kernel"), cache_results=True)
@triton.jit(do_not_specialize=["rows"])
def _sparse_forward_kernel(q_ptr, k_ptr, v_ptr, sink_ptr, own_k_ptr, own_v_ptr, idx_ptr, pos_ptr, out_ptr, lse_ptr,
                           cq_ptr, ck_ptr, probe_ptr, plain_ptr, r_ptr, qk_scale, eps, T, N, K, window, stride_kb,
                           stride_kn, stride_vb, stride_vn, rows, H: tl.constexpr, HP: tl.constexpr, C: tl.constexpr,
                           CP: tl.constexpr, BLOCK: tl.constexpr, OWN: tl.constexpr, FORGET: tl.constexpr,
                           PICK: tl.constexpr, PROBE: tl.constexpr):
    """One query: its tiles are (rows, heads) and its sums (CP, HP), the
    heads as the matrix products' last dimension, where the matrix units'
    smallest tile is narrowest. OWN: its own key and value join the
    denominator and the output at the end, as the sink does. FORGET: each
    row's score gets the forget gate's c_i - c_j (_gates). PICK: Softpick's
    weights, never with OWN (_exact_forward_kernel). PROBE: Parallax's
    correction, never with OWN, as _exact_forward_kernel's; the sink, a row
    of zero key and value, adds nothing to its sums."""
    row = tl.program_id(0).to(tl.int64)
    b = row // T
    p = tl.load(pos_ptr + row)
    q = _query_columns(q_ptr, row, H, HP, C, CP)
    heads = tl.arange(0, HP)
    cq = _query_gates(cq_ptr, row * H + heads, heads < H, FORGET)
    m = tl.full([HP], 0.0 if PICK else float("-inf"), tl.float32)
    l = tl.zeros([HP], tl.float32)
    acc = tl.zeros([CP, HP], tl.float32)
    acc_r = tl.zeros([CP, HP], tl.float32)
    l_r = tl.zeros([HP], tl.float32)
    if PROBE:
        rho = _query_columns(probe_ptr, row, H, HP, C, CP)
    else:
        rho = q
    for j0 in range(0, K + window, BLOCK):
        n, there = _sparse_rows(idx_ptr, row, p, j0, N, K, window, BLOCK)
        keys = _load_keys(k_ptr, b, tl.where(there, n, N), N, stride_kb, stride_kn, C, CP)
        z = tl.dot(keys, q) * qk_scale
        if FORGET:
            z += cq[None, :] - _gate(ck_ptr, b, n[:, None], heads[None, :], N, H)
        z = tl.where(there[:, None], z, float("-inf"))
        m_new = tl.maximum(m, tl.max(z, 0))
        values = _load_keys(v_ptr, b, tl.where(there, n, N), N, stride_vb, stride_vn, C, CP)
        if PICK:  # m starts at 0 (_picked)
            alpha = tl.exp2(m - m_new)
            e = tl.where(there[:, None], _picked(z, m_new[None, :]), 0.0)
            w = tl.maximum(e, 0.0)
            mass = tl.sum(tl.abs(e), 0)
        else:
            safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m - safe)
            w = tl.exp2(z - safe[None, :])
            mass = tl.sum(w, 0)
        acc = acc * alpha[None, :] + tl.dot(tl.trans(values), w.to(values.dtype))
        l = l * alpha + mass
        if PROBE:  # Parallax's sums (_forward_tile)
            wr = w * tl.dot(keys, rho)
            acc_r = acc_r * alpha[None, :] + tl.dot(tl.trans(values), wr.to(values.dtype))
            l_r = l_r * alpha + tl.sum(wr, 0)
        m = m_new
    d = tl.arange(0, CP)
    sink = tl.load(sink_ptr + heads, mask=heads < H, other=0.0) * LOG2E
    if PICK:
        kept, total, top = _picked_end(l, m, sink, eps, True)
    else:
        top = tl.maximum(m, sink)
        if OWN:
            own_k = tl.load(own_k_ptr + row * C + d, mask=d < C, other=0.0).to(tl.float32)
            mine = tl.sum(q.to(tl.float32) * own_k[:, None], 0) * qk_scale  # (HP,)
            top = tl.maximum(top, mine)
        kept = tl.exp2(m - top)
        total = l * kept + tl.exp2(sink - top)  # the sink joins the denominator
        if OWN:
            total += tl.exp2(mine - top)
    there_o = (heads[None, :] < H) & (d[:, None] < C)
    if PROBE:
        out, plain, R = _parallax_end(acc, acc_r, l_r, kept / total, 0)
        tl.store(plain_ptr + (row * H + heads)[None, :] * C + d[:, None], plain, mask=there_o)
        tl.store(r_ptr + row * H + heads, R, mask=heads < H)
    else:
        out = acc * (kept / total)[None, :]
    if OWN:
        own_v = tl.load(own_v_ptr + row * C + d, mask=d < C, other=0.0).to(tl.float32)
        out += own_v[:, None] * (tl.exp2(mine - top) / total)[None, :]
    tl.store(out_ptr + (row * H + heads)[None, :] * C + d[:, None], out.to(out_ptr.dtype.element_ty), mask=there_o)
    tl.store(lse_ptr + row * H + heads, (top + tl.log2(total)) * LN2, mask=heads < H)


@triton.autotune(configs=_SPARSE_BACKWARD, key=["H", "C", "K", "PICK", "PROBE"],
                 prune_configs_by=_prune("_sparse_queries_backward_kernel"),
                 restore_value=["dk_ptr", "dv_ptr", "dc_ptr"], cache_results=True)
@triton.jit
def _sparse_queries_backward_kernel(q_ptr, k_ptr, v_ptr, do_ptr, idx_ptr, lse_ptr, delta_ptr, near_dq_ptr, dq_ptr,
                                    dk_ptr, dv_ptr, cq_ptr, ck_ptr, dc_ptr, near_dcq_ptr, dcq_ptr, probe_ptr, r_ptr,
                                    go_ptr, near_dprobe_ptr, dprobe_ptr, qk_scale, scale, T, N, K, stride_kb,
                                    stride_kn, stride_vb, stride_vn, H: tl.constexpr, HP: tl.constexpr,
                                    C: tl.constexpr, CP: tl.constexpr, BLOCK: tl.constexpr, SCATTER: tl.constexpr,
                                    FORGET: tl.constexpr, PICK: tl.constexpr, PROBE: tl.constexpr):
    """One query's dq through its chosen rows, the window rows' share
    near_dq added; tiles (rows, heads) and sums (CP, HP), as the forward
    pass. SCATTER: also adds its share of each chosen row's dk and dv
    (B, N, C) in FP32, both rows of a (rows, heads) x (heads, CP) product,
    by atomic additions; HP is then at least 16, a product's middle
    dimension; with FORGET, its share of their c's gradient dc (B, N, H)
    too. FORGET and PICK: the query's c's gradient dcq (B, T, H), its
    window rows' share near_dcq added. PICK: Softpick's weights. PROBE:
    Parallax's correction, delta_ptr its D: the probe's gradient dprobe,
    its window rows' share near_dprobe added, and with SCATTER the probe's
    share of dk too."""
    row = tl.program_id(0).to(tl.int64)
    b = row // T
    q = _query_columns(q_ptr, row, H, HP, C, CP)
    do = _query_columns(do_ptr, row, H, HP, C, CP)
    heads, d = tl.arange(0, HP), tl.arange(0, CP)
    lse = tl.load(lse_ptr + row * H + heads, mask=heads < H, other=0.0) * LOG2E
    cq = _query_gates(cq_ptr, row * H + heads, heads < H, FORGET)
    delta = tl.load(delta_ptr + row * H + heads, mask=heads < H, other=0.0)
    rows = (row * H + heads)[None, :] * C + d[:, None]
    there_q = (heads[None, :] < H) & (d[:, None] < C)
    dq = tl.load(near_dq_ptr + rows, mask=there_q, other=0.0)
    if FORGET:
        if PICK:
            dcq = tl.load(near_dcq_ptr + row * H + heads, mask=heads < H, other=0.0)
    wide, go = _probe_rows(r_ptr, go_ptr, row * H + heads, heads < H, PROBE)
    if PROBE:
        rho = _query_columns(probe_ptr, row, H, HP, C, CP)
        d_rho = tl.load(near_dprobe_ptr + rows, mask=there_q, other=0.0)
    n, there = _sparse_rows(idx_ptr, row, 0, 0, N, K, 0, BLOCK)
    keys = _load_keys(k_ptr, b, tl.where(there, n, N), N, stride_kb, stride_kn, C, CP)
    values = _load_keys(v_ptr, b, tl.where(there, n, N), N, stride_vb, stride_vn, C, CP)
    for j0 in range(0, K, BLOCK):
        n2, there2 = _sparse_rows(idx_ptr, row, 0, j0 + BLOCK, N, K, 0, BLOCK)
        keys2 = _load_keys(k_ptr, b, tl.where(there2, n2, N), N, stride_kb, stride_kn, C, CP)
        values2 = _load_keys(v_ptr, b, tl.where(there2, n2, N), N, stride_vb, stride_vn, C, CP)
        z = tl.dot(keys, q) * qk_scale
        if FORGET:
            z += cq[None, :] - _gate(ck_ptr, b, n[:, None], heads[None, :], N, H)
        if PROBE:
            r = tl.dot(keys, rho)
        else:
            r = 0.0
        w, ds, dr = _slopes(z, there[:, None], lse[None, :], tl.dot(values, do), delta[None, :], r, wide[None, :],
                            go[None, :], PICK, PROBE)
        if FORGET:
            if PICK:
                dcq += tl.sum(ds, 0)
        dq += tl.dot(tl.trans(keys), ds.to(keys.dtype))
        if PROBE:
            dr = dr.to(keys.dtype)
            d_rho += tl.dot(tl.trans(keys), dr)
        if SCATTER:
            out = (b * N + n)[:, None] * C + d[None, :]
            there_out = there[:, None] & (d[None, :] < C)
            d_keys = tl.dot((ds * scale).to(q.dtype), tl.trans(q))
            if PROBE:
                d_keys += tl.dot(dr, tl.trans(rho))
            tl.atomic_add(dk_ptr + out, d_keys, mask=there_out, sem="relaxed")
            tl.atomic_add(dv_ptr + out, tl.dot(w.to(do.dtype), tl.trans(do)), mask=there_out, sem="relaxed")
            if FORGET:
                tl.atomic_add(dc_ptr + (b * N + n)[:, None] * H + heads[None, :], -ds,
                              mask=there[:, None] & (heads[None, :] < H), sem="relaxed")
        keys, values, there, n = keys2, values2, there2, n2
    tl.store(dq_ptr + rows, (dq * scale).to(dq_ptr.dtype.element_ty), mask=there_q)
    if FORGET:
        if PICK:
            tl.store(dcq_ptr + row * H + heads, dcq, mask=heads < H)
    if PROBE:
        tl.store(dprobe_ptr + rows, d_rho, mask=there_q)


@triton.autotune(configs=_SPARSE_KEYS_BACKWARD, key=["H", "C", "PICK", "PROBE"],
                 prune_configs_by=_prune("_sparse_keys_backward_kernel"), cache_results=True)
@triton.jit
def _sparse_keys_backward_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, starts_ptr, choosers_ptr,
                                 near_dk_ptr, near_dv_ptr, dk_ptr, dv_ptr, cq_ptr, ck_ptr, near_dc_ptr, dc_ptr,
                                 probe_ptr, r_ptr, go_ptr, qk_scale, scale, N, stride_kb, stride_kn, stride_vb,
                                 stride_vn, H: tl.constexpr, HP: tl.constexpr, C: tl.constexpr, CP: tl.constexpr,
                                 E: tl.constexpr, FORGET: tl.constexpr, PICK: tl.constexpr, PROBE: tl.constexpr):
    """One table row's dk and dv: the window rows' share near_dk and
    near_dv plus every query that chose it, written once in the table's
    dtype. E queries' heads at a time on the vector units (one row against
    a few queries fills no matrix tile), the next E loaded while the
    current ones compute, since the loop waits on these gathers; each
    (query, head) row's products add up in its own row of an (E HP, CP)
    sum, reduced to one row at the end, so no step waits on a reduction
    across threads. FORGET: each score gets the forget gate's c_i - c_j,
    and the row's c gets its gradient, near_dc's (B, N, H) share added.
    PICK: Softpick's weights. PROBE: Parallax's correction, delta_ptr its
    D, the probes' share of dk added."""
    key = tl.program_id(0).to(tl.int64)
    b = key // N
    n = key % N
    d = tl.arange(0, CP)
    k = tl.load(k_ptr + b * stride_kb + n * stride_kn + d, mask=d < C, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + b * stride_vb + n * stride_vn + d, mask=d < C, other=0.0).to(tl.float32)
    start = tl.load(starts_ptr + key)
    end = tl.load(starts_ptr + key + 1)
    r = tl.arange(0, E * HP)
    e, h = r // HP, r % HP
    dk = tl.zeros([E * HP, CP], tl.float32)
    dv = tl.zeros([E * HP, CP], tl.float32)
    dc = tl.zeros([E * HP], tl.float32)
    dkp = tl.zeros([E * HP, CP], tl.float32)
    if FORGET:
        ck = _gate(ck_ptr, b, n, h, N, H)  # (E HP,): the row's c for each row's head
    else:
        ck = tl.zeros([E * HP], tl.float32)
    q, do, lse, delta, cq, there = _chooser_rows(q_ptr, do_ptr, lse_ptr, delta_ptr, cq_ptr, choosers_ptr, start + e,
                                                 end, h, d, H, C, FORGET)
    rho, wide, go = _chooser_probes(probe_ptr, r_ptr, go_ptr, choosers_ptr, start + e, end, h, d, H, C, PROBE)
    for i0 in range(start, end, E):
        q2, do2, lse2, delta2, cq2, there2 = _chooser_rows(q_ptr, do_ptr, lse_ptr, delta_ptr, cq_ptr, choosers_ptr,
                                                           i0 + E + e, end, h, d, H, C, FORGET)
        rho2, wide2, go2 = _chooser_probes(probe_ptr, r_ptr, go_ptr, choosers_ptr, i0 + E + e, end, h, d, H, C,
                                           PROBE)
        q, do = q.to(tl.float32), do.to(tl.float32)
        z = tl.sum(q * k[None, :], 1) * qk_scale
        if FORGET:
            z += cq - ck
        if PROBE:
            rk = tl.sum(rho * k[None, :], 1)
        else:
            rk = 0.0
        w, ds, dr = _slopes(z, there, lse * LOG2E, tl.sum(do * v[None, :], 1), delta, rk, wide, go, PICK, PROBE)
        dk += ds[:, None] * q
        dv += w[:, None] * do
        dc += ds
        if PROBE:
            dkp += dr[:, None] * rho
        q, do, lse, delta, cq, there = q2, do2, lse2, delta2, cq2, there2
        rho, wide, go = rho2, wide2, go2
    if FORGET:
        heads = tl.arange(0, HP)
        at = key * H + heads
        dc = tl.load(near_dc_ptr + at, mask=heads < H, other=0.0) - tl.sum(tl.reshape(dc, (E, HP)), 0)
        tl.store(dc_ptr + at, dc, mask=heads < H)
    out = key * C + d
    dk = tl.sum(dk, 0) * scale + tl.load(near_dk_ptr + out, mask=d < C, other=0.0)
    if PROBE:
        dk += tl.sum(dkp, 0)
    dv = tl.sum(dv, 0) + tl.load(near_dv_ptr + out, mask=d < C, other=0.0)
    tl.store(dk_ptr + out, dk.to(dk_ptr.dtype.element_ty), mask=d < C)
    tl.store(dv_ptr + out, dv.to(dv_ptr.dtype.element_ty), mask=d < C)


@triton.jit
def _chooser_rows(q_ptr, do_ptr, lse_ptr, delta_ptr, cq_ptr, choosers_ptr, i, end, h, d, H: tl.constexpr,
                  C: tl.constexpr, FORGET: tl.constexpr):
    """The (query, head) rows of the list entries i (rows past end are
    not there): their q and d_out in the inputs' dtype, lse, delta, their
    forget gate's c (_query_gates), and whether each is there."""
    there = (i < end) & (h < H)
    rows = tl.load(choosers_ptr + i, mask=i < end, other=0).to(tl.int64) * H + h
    mask = there[:, None] & (d[None, :] < C)
    q = tl.load(q_ptr + rows[:, None] * C + d[None, :], mask=mask, other=0.0)
    do = tl.load(do_ptr + rows[:, None] * C + d[None, :], mask=mask, other=0.0)
    lse = tl.load(lse_ptr + rows, mask=there, other=0.0)
    delta = tl.load(delta_ptr + rows, mask=there, other=0.0)
    return q, do, lse, delta, _query_gates(cq_ptr, rows, there, FORGET), there


@triton.jit
def _chooser_probes(probe_ptr, r_ptr, go_ptr, choosers_ptr, i, end, h, d, H: tl.constexpr, C: tl.constexpr,
                    PROBE: tl.constexpr):
    """With PROBE, the (query, head) rows of the list entries i, as
    _chooser_rows: their probes in the inputs' dtype, 1 + R and d_out . o
    (_slopes), all in FP32; else zeros of those shapes, never read."""
    if PROBE:
        there = (i < end) & (h < H)
        rows = tl.load(choosers_ptr + i, mask=i < end, other=0).to(tl.int64) * H + h
        wide, go = _probe_rows(r_ptr, go_ptr, rows, there, PROBE)
        rho = tl.load(probe_ptr + rows[:, None] * C + d[None, :], mask=there[:, None] & (d[None, :] < C),
                      other=0.0).to(tl.float32)
    else:
        wide, go = _probe_rows(r_ptr, go_ptr, h, h < H, PROBE)
        rho = tl.zeros([h.shape[0], d.shape[0]], tl.float32)
    return rho, wide, go


@triton.jit
def _window_keys_tile(dk, dv, dc, dkp, k, v, n, q_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr, cq_ptr, ck_ptr, probe_ptr,
                      r_ptr, go_ptr, b, t0, T, N, qk_scale, window, H: tl.constexpr, HP: tl.constexpr,
                      C: tl.constexpr, CP: tl.constexpr, ROWS: tl.constexpr, FORGET: tl.constexpr, PICK: tl.constexpr,
                      PROBE: tl.constexpr):
    """One tile of queries' share of a block's dk and dv, each query seeing
    only its last `window` rows. Every tile is masked: tiles split into
    masked and whole ones ran 3 to 5 times slower on the one GPU this was
    measured on (an AMD Radeon 860M), and this choice is open to review on
    NVIDIA GPUs. PROBE: the probes' share of dk into dkp (_exact_tile)."""
    t, h, valid, p = _query_rows(pos_ptr, b, t0, T, T, H, HP, ROWS)
    q = _load_rows(q_ptr, b, t, h, valid, T, H, C, CP)
    do = _load_rows(do_ptr, b, t, h, valid, T, H, C, CP)
    rows = (b * T + t) * H + h
    lse = tl.load(lse_ptr + rows, mask=valid, other=0.0) * LOG2E
    delta = tl.load(delta_ptr + rows, mask=valid, other=0.0)
    seen = (n[:, None] <= p[None, :]) & (n[:, None] < N) & valid[None, :] & (p[None, :] - n[:, None] < window)
    z = tl.dot(k, tl.trans(q)) * qk_scale
    if FORGET:
        z += _query_gates(cq_ptr, rows, valid, FORGET)[None, :] - _gate(ck_ptr, b, n[:, None], h[None, :], N, H)
    wide, go = _probe_rows(r_ptr, go_ptr, rows, valid, PROBE)
    if PROBE:
        rho = _load_rows(probe_ptr, b, t, h, valid, T, H, C, CP)
        r = tl.dot(k, tl.trans(rho))
    else:
        r = 0.0
    w, ds, dr = _slopes(z, seen, lse[None, :], tl.dot(v, tl.trans(do)), delta[None, :], r, wide[None, :],
                        go[None, :], PICK, PROBE)  # (KEYS, ROWS)
    dv += tl.dot(w.to(do.dtype), do)
    if FORGET:
        dc += _gate_sums(ds, ROWS // HP, HP)
    if PROBE:
        dkp += tl.dot(dr.to(q.dtype), rho)
    return dk + tl.dot(ds.to(q.dtype), q), dv, dc, dkp


@triton.jit
def _window_queries_tile(q, do, dq, dcq, rho, d_rho, wide, go, lse, delta, k_ptr, v_ptr, b, n0, N, p, qk_scale,
                         window, stride_kb, stride_kn, stride_vb, stride_vn, cq, ck_ptr, h, C: tl.constexpr,
                         CP: tl.constexpr, KEYS: tl.constexpr, H: tl.constexpr, FORGET: tl.constexpr,
                         PICK: tl.constexpr, PROBE: tl.constexpr):
    """One tile of keys' share of a tile of queries' dq, without the scale,
    each query seeing only its last `window` rows; with FORGET and PICK,
    of their c's gradient dcq too; with PROBE, of their probes' d_rho,
    rho their probes and wide and go as _slopes reads them."""
    n = n0 + tl.arange(0, KEYS)
    k = _load_keys(k_ptr, b, n, N, stride_kb, stride_kn, C, CP)
    v = _load_keys(v_ptr, b, n, N, stride_vb, stride_vn, C, CP)
    z = tl.dot(q, tl.trans(k)) * qk_scale
    if FORGET:
        z += cq[:, None] - _gate(ck_ptr, b, n[None, :], h[:, None], N, H)
    seen = (n[None, :] <= p[:, None]) & (n[None, :] < N) & (p[:, None] - n[None, :] < window)
    if PROBE:
        r = tl.dot(rho, tl.trans(k))
    else:
        r = 0.0
    _, ds, dr = _slopes(z, seen, lse[:, None], tl.dot(do, tl.trans(v)), delta[:, None], r, wide[:, None],
                        go[:, None], PICK, PROBE)
    if FORGET:
        if PICK:
            dcq += tl.sum(ds, 1)
    if PROBE:
        d_rho += tl.dot(dr.to(k.dtype), k)
    return dq + tl.dot(ds.to(k.dtype), k), dcq, d_rho


@triton.autotune(configs=_WINDOW_KEYS, key=["H", "C", "PICK", "PROBE"],
                 prune_configs_by=_prune("_window_keys_backward_kernel"), cache_results=True)
@triton.jit
def _window_keys_backward_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr, reach_ptr, floor_ptr, dk_ptr,
                                 dv_ptr, cq_ptr, ck_ptr, dc_ptr, probe_ptr, r_ptr, go_ptr, qk_scale, scale, T, N,
                                 window, stride_kb, stride_kn, stride_vb, stride_vn, H: tl.constexpr,
                                 HP: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, ROWS: tl.constexpr,
                                 KEYS: tl.constexpr, FORGET: tl.constexpr, PICK: tl.constexpr, PROBE: tl.constexpr):
    """The window rows' share of a sparse layer's dk and dv, for one block
    of KEYS rows, written in FP32 without atomic additions: the queries from
    the first whose reach (the largest position up to it) gets to the block
    to the first whose floor (the smallest position from it on) is past the
    block's last row plus the window. FORGET: and of their c's gradient dc
    (B, N, H). PICK: Softpick's weights. PROBE: Parallax's correction,
    delta_ptr its D, the probes' share of dk added."""
    QT: tl.constexpr = ROWS // HP
    b = tl.program_id(1).to(tl.int64)
    n = tl.program_id(0) * KEYS + tl.arange(0, KEYS)
    k = _load_keys(k_ptr, b, n, N, stride_kb, stride_kn, C, CP)
    v = _load_keys(v_ptr, b, n, N, stride_vb, stride_vn, C, CP)
    dk = tl.zeros([KEYS, CP], tl.float32)
    dv = tl.zeros([KEYS, CP], tl.float32)
    dc = tl.zeros([KEYS, HP], tl.float32)
    dkp = tl.zeros([KEYS, CP], tl.float32)
    first = _first_at_least(reach_ptr + b * T, T, tl.program_id(0) * KEYS)
    stop = _first_at_least(floor_ptr + b * T, T, tl.program_id(0) * KEYS + KEYS - 1 + window)
    for t0 in range(first // QT * QT, stop, QT):
        dk, dv, dc, dkp = _window_keys_tile(dk, dv, dc, dkp, k, v, n, q_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr,
                                            cq_ptr, ck_ptr, probe_ptr, r_ptr, go_ptr, b, t0, T, N, qk_scale, window,
                                            H, HP, C, CP, ROWS, FORGET, PICK, PROBE)
    if FORGET:
        _store_gate_sums(dc_ptr, dc, b, n, N, H, HP)
    d = tl.arange(0, CP)
    there = (n[:, None] < N) & (d[None, :] < C)
    offsets = (b * N + n)[:, None] * C + d[None, :]
    dk = dk * scale
    if PROBE:
        dk += dkp
    tl.store(dk_ptr + offsets, dk, mask=there)
    tl.store(dv_ptr + offsets, dv, mask=there)


@triton.autotune(configs=_WINDOW_QUERIES, key=["H", "C", "PICK", "PROBE"],
                 prune_configs_by=_prune("_window_queries_backward_kernel"), cache_results=True)
@triton.jit
def _window_queries_backward_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr, dq_ptr, cq_ptr, ck_ptr,
                                    dcq_ptr, probe_ptr, r_ptr, go_ptr, dprobe_ptr, qk_scale, T, N, window, stride_kb,
                                    stride_kn, stride_vb, stride_vn, H: tl.constexpr, HP: tl.constexpr,
                                    C: tl.constexpr, CP: tl.constexpr, ROWS: tl.constexpr, KEYS: tl.constexpr,
                                    FORGET: tl.constexpr, PICK: tl.constexpr, PROBE: tl.constexpr):
    """The window rows' share of a sparse layer's dq, in FP32 and without
    the scale, for one tile of queries: the rows from the earliest query's
    window to the latest query; with FORGET and PICK, of their c's
    gradient dcq (B, T, H) too. PICK: Softpick's weights. PROBE:
    Parallax's correction, delta_ptr its D, and the probes' gradient
    written into dprobe_ptr (B, T, H, C) in FP32."""
    QT: tl.constexpr = ROWS // HP
    b = tl.program_id(1).to(tl.int64)
    t, h, valid, p = _query_rows(pos_ptr, b, tl.program_id(0) * QT, T, T, H, HP, ROWS)
    q = _load_rows(q_ptr, b, t, h, valid, T, H, C, CP)
    do = _load_rows(do_ptr, b, t, h, valid, T, H, C, CP)
    rows = (b * T + t) * H + h
    lse = tl.load(lse_ptr + rows, mask=valid, other=0.0) * LOG2E
    delta = tl.load(delta_ptr + rows, mask=valid, other=0.0)
    cq = _query_gates(cq_ptr, rows, valid, FORGET)
    start = tl.maximum(tl.min(tl.where(valid, p, N)) - window + 1, 0) // KEYS * KEYS
    end = tl.minimum(tl.max(tl.where(valid, p, 0)) + 1, N)
    dq = tl.zeros([ROWS, CP], tl.float32)
    dcq = tl.zeros([ROWS], tl.float32)
    d_rho = tl.zeros([ROWS, CP], tl.float32)
    wide, go = _probe_rows(r_ptr, go_ptr, rows, valid, PROBE)
    if PROBE:
        rho = _load_rows(probe_ptr, b, t, h, valid, T, H, C, CP)
    else:
        rho = q
    for n0 in range(start, end, KEYS):
        dq, dcq, d_rho = _window_queries_tile(q, do, dq, dcq, rho, d_rho, wide, go, lse, delta, k_ptr, v_ptr, b, n0,
                                              N, p, qk_scale, window, stride_kb, stride_kn, stride_vb, stride_vn, cq,
                                              ck_ptr, h, C, CP, KEYS, H, FORGET, PICK, PROBE)
    d = tl.arange(0, CP)
    tl.store(dq_ptr + rows[:, None] * C + d[None, :], dq, mask=valid[:, None] & (d[None, :] < C))
    if PROBE:
        tl.store(dprobe_ptr + rows[:, None] * C + d[None, :], d_rho, mask=valid[:, None] & (d[None, :] < C))
    if FORGET:
        if PICK:
            tl.store(dcq_ptr + rows, dcq, mask=valid)


@triton.jit
def _seen_bits(mask_ptr, pos_ptr, b, t0, n0, T, N, W, window, QT: tl.constexpr, KEYS: tl.constexpr):
    """Whether each query t0 .. t0 + QT reads each row n0 .. n0 + KEYS, n0
    a multiple of 32: the row is one of the query's chosen rows (its bit in
    the mask) or within its last window rows. Each query's KEYS / 32 words
    are loaded once and spread over their rows. (QT, KEYS)."""
    t = t0 + tl.arange(0, QT)
    real = t < T
    p = tl.load(pos_ptr + b * T + t, mask=real, other=0)
    w = n0 // 32 + tl.arange(0, KEYS // 32)
    words = tl.load(mask_ptr + (b * T + t)[:, None] * W + w[None, :], mask=real[:, None] & (w < W)[None, :], other=0)
    words = tl.reshape(tl.broadcast_to(words[:, :, None], (QT, KEYS // 32, 32)), (QT, KEYS))
    n = n0 + tl.arange(0, KEYS)
    chosen = ((words >> (n % 32).to(tl.int32)[None, :]) & 1) != 0
    near = (n[None, :] <= p[:, None]) & (p[:, None] - n[None, :] < window)
    return (chosen | near) & (n < N)[None, :] & real[:, None]


@triton.jit
def _by_heads(x, QT: tl.constexpr, HP: tl.constexpr, KEYS: tl.constexpr):
    """x (QT, KEYS) repeated for each query's HP heads: (QT HP, KEYS), the
    rows in _query_rows' order."""
    return tl.reshape(tl.broadcast_to(x[:, None, :], (QT, HP, KEYS)), (QT * HP, KEYS))


@triton.autotune(configs=_BACKWARD, key=["H", "C", "size", "PICK", "PROBE"],
                 prune_configs_by=_prune("_tile_backward_kernel"),
                 reset_to_zero=["dq_ptr", "dcq_ptr", "dprobe_ptr"], cache_results=True)
@triton.jit
def _tile_backward_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr, reach_ptr, mask_ptr, dq_ptr, dk_ptr,
                          dv_ptr, cq_ptr, ck_ptr, dc_ptr, dcq_ptr, probe_ptr, r_ptr, go_ptr, dprobe_ptr, qk_scale,
                          scale, T, N, W, window, stride_kb, stride_kn, stride_vb, stride_vn, size, H: tl.constexpr,
                          HP: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, ROWS: tl.constexpr,
                          KEYS: tl.constexpr, SHARE_DQ: tl.constexpr, FORGET: tl.constexpr, PICK: tl.constexpr,
                          PROBE: tl.constexpr):
    """A sparse layer's dk and dv for one block of KEYS rows, written once in
    the table's dtype, and with SHARE_DQ the block's share of the queries'
    dq (FP32, without the scale) added by atomic additions, as
    _exact_backward_kernel does: every tile of queries from the first whose reach gets to the
    block, the pairs it does not read masked (_seen_bits), a tile whose
    pairs are all masked computed all the same. FORGET: with the forget
    gate's c_i - c_j in each score, and the rows' c's gradient (FP32), and
    with PICK and SHARE_DQ the queries' c's, added into dcq_ptr (B, T, H)
    by atomic additions. PICK: Softpick's weights. PROBE: Parallax's
    correction, as _exact_backward_kernel's."""
    QT: tl.constexpr = ROWS // HP
    b = tl.program_id(1).to(tl.int64)
    n0 = tl.program_id(0) * KEYS
    n = n0 + tl.arange(0, KEYS)
    k = _load_keys(k_ptr, b, n, N, stride_kb, stride_kn, C, CP)
    v = _load_keys(v_ptr, b, n, N, stride_vb, stride_vn, C, CP)
    dk = tl.zeros([KEYS, CP], tl.float32)
    dv = tl.zeros([KEYS, CP], tl.float32)
    dc = tl.zeros([KEYS, HP], tl.float32)
    dkp = tl.zeros([KEYS, CP], tl.float32)
    d = tl.arange(0, CP)
    first = _first_at_least(reach_ptr + b * T, T, n0)
    for t0 in range(first // QT * QT, T, QT):
        t, h, valid, _ = _query_rows(pos_ptr, b, t0, T, T, H, HP, ROWS)
        seen = tl.trans(_by_heads(_seen_bits(mask_ptr, pos_ptr, b, t0, n0, T, N, W, window, QT, KEYS), QT, HP, KEYS))
        seen = seen & valid[None, :]  # (KEYS, ROWS)
        q = _load_rows(q_ptr, b, t, h, valid, T, H, C, CP)
        do = _load_rows(do_ptr, b, t, h, valid, T, H, C, CP)
        rows = (b * T + t) * H + h
        lse = tl.load(lse_ptr + rows, mask=valid, other=0.0) * LOG2E
        delta = tl.load(delta_ptr + rows, mask=valid, other=0.0)
        z = tl.dot(k, tl.trans(q)) * qk_scale
        if FORGET:
            z += _query_gates(cq_ptr, rows, valid, FORGET)[None, :] - _gate(ck_ptr, b, n[:, None], h[None, :], N, H)
        wide, go = _probe_rows(r_ptr, go_ptr, rows, valid, PROBE)
        if PROBE:
            rho = _load_rows(probe_ptr, b, t, h, valid, T, H, C, CP)
            r = tl.dot(k, tl.trans(rho))
        else:
            r = 0.0
        w, ds, dr = _slopes(z, seen, lse[None, :], tl.dot(v, tl.trans(do)), delta[None, :], r, wide[None, :],
                            go[None, :], PICK, PROBE)
        dv += tl.dot(w.to(do.dtype), do)
        if PROBE:
            dr = dr.to(q.dtype)
            dkp += tl.dot(dr, rho)
            if SHARE_DQ:
                tl.atomic_add(dprobe_ptr + rows[:, None] * C + d[None, :], tl.dot(tl.trans(dr), k),
                              mask=valid[:, None] & (d[None, :] < C), sem="relaxed")
        if FORGET:
            dc += _gate_sums(ds, QT, HP)
            if PICK:
                if SHARE_DQ:
                    tl.atomic_add(dcq_ptr + rows, tl.sum(ds, 0), mask=valid, sem="relaxed")
        ds = ds.to(q.dtype)
        if SHARE_DQ:
            tl.atomic_add(dq_ptr + rows[:, None] * C + d[None, :], tl.dot(tl.trans(ds), k),
                          mask=valid[:, None] & (d[None, :] < C), sem="relaxed")
        dk += tl.dot(ds, q)
    if FORGET:
        _store_gate_sums(dc_ptr, dc, b, n, N, H, HP)
    there = (n[:, None] < N) & (d[None, :] < C)
    offsets = (b * N + n)[:, None] * C + d[None, :]
    dk = dk * scale
    if PROBE:
        dk += dkp
    tl.store(dk_ptr + offsets, dk.to(dk_ptr.dtype.element_ty), mask=there)
    tl.store(dv_ptr + offsets, dv.to(dv_ptr.dtype.element_ty), mask=there)


@triton.autotune(configs=_TILE_QUERIES, key=["H", "C", "size", "PICK", "PROBE"],
                 prune_configs_by=_prune("_tile_queries_backward_kernel"), cache_results=True)
@triton.jit
def _tile_queries_backward_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, pos_ptr, mask_ptr, dq_ptr, cq_ptr,
                                  ck_ptr, dcq_ptr, probe_ptr, r_ptr, go_ptr, dprobe_ptr, qk_scale, T, N, W, window,
                                  stride_kb, stride_kn, stride_vb, stride_vn, size, H: tl.constexpr, HP: tl.constexpr,
                                  C: tl.constexpr, CP: tl.constexpr, ROWS: tl.constexpr, KEYS: tl.constexpr,
                                  FORGET: tl.constexpr, PICK: tl.constexpr, PROBE: tl.constexpr):
    """A sparse layer's dq for one tile of queries, in FP32 and without the
    scale, over every block of keys up to its latest query in their order,
    the pairs it does not read masked (_seen_bits): with ordered sums, in
    place of _tile_backward_kernel's atomic additions; with FORGET and
    PICK, their c's gradient dcq (B, T, H) too; with PROBE, their probes'
    gradient, written into dprobe_ptr."""
    QT: tl.constexpr = ROWS // HP
    b = tl.program_id(1).to(tl.int64)
    t0 = tl.program_id(0) * QT
    t, h, valid, p = _query_rows(pos_ptr, b, t0, T, T, H, HP, ROWS)
    q = _load_rows(q_ptr, b, t, h, valid, T, H, C, CP)
    do = _load_rows(do_ptr, b, t, h, valid, T, H, C, CP)
    rows = (b * T + t) * H + h
    lse = tl.load(lse_ptr + rows, mask=valid, other=0.0) * LOG2E
    delta = tl.load(delta_ptr + rows, mask=valid, other=0.0)
    cq = _query_gates(cq_ptr, rows, valid, FORGET)
    end = tl.minimum(tl.max(tl.where(valid, p, 0)) + 1, N)
    dq = tl.zeros([ROWS, CP], tl.float32)
    dcq = tl.zeros([ROWS], tl.float32)
    d_rho = tl.zeros([ROWS, CP], tl.float32)
    wide, go = _probe_rows(r_ptr, go_ptr, rows, valid, PROBE)
    if PROBE:
        rho = _load_rows(probe_ptr, b, t, h, valid, T, H, C, CP)
    else:
        rho = q
    for n0 in range(0, end, KEYS):
        n = n0 + tl.arange(0, KEYS)
        seen = _by_heads(_seen_bits(mask_ptr, pos_ptr, b, t0, n0, T, N, W, window, QT, KEYS), QT, HP, KEYS)
        seen = seen & valid[:, None]
        k = _load_keys(k_ptr, b, n, N, stride_kb, stride_kn, C, CP)
        v = _load_keys(v_ptr, b, n, N, stride_vb, stride_vn, C, CP)
        z = tl.dot(q, tl.trans(k)) * qk_scale
        if FORGET:
            z += cq[:, None] - _gate(ck_ptr, b, n[None, :], h[:, None], N, H)
        if PROBE:
            r = tl.dot(rho, tl.trans(k))
        else:
            r = 0.0
        _, ds, dr = _slopes(z, seen, lse[:, None], tl.dot(do, tl.trans(v)), delta[:, None], r, wide[:, None],
                            go[:, None], PICK, PROBE)
        if FORGET:
            if PICK:
                dcq += tl.sum(ds, 1)
        if PROBE:
            d_rho += tl.dot(dr.to(k.dtype), k)
        dq += tl.dot(ds.to(k.dtype), k)
    d = tl.arange(0, CP)
    tl.store(dq_ptr + rows[:, None] * C + d[None, :], dq, mask=valid[:, None] & (d[None, :] < C))
    if PROBE:
        tl.store(dprobe_ptr + rows[:, None] * C + d[None, :], d_rho, mask=valid[:, None] & (d[None, :] < C))
    if FORGET:
        if PICK:
            tl.store(dcq_ptr + rows, dcq, mask=valid)


@triton.autotune(configs=_TILE_QUERIES, key=["H", "C", "size", "PICK", "PROBE"],
                 prune_configs_by=_prune("_tile_forward_kernel"), cache_results=True)
@triton.jit
def _tile_forward_kernel(q_ptr, k_ptr, v_ptr, sink_ptr, own_k_ptr, own_v_ptr, pos_ptr, mask_ptr, out_ptr, lse_ptr,
                         cq_ptr, ck_ptr, probe_ptr, plain_ptr, r_ptr, qk_scale, eps, T, N, W, window, stride_kb,
                         stride_kn, stride_vb, stride_vn, size, H: tl.constexpr, HP: tl.constexpr, C: tl.constexpr,
                         CP: tl.constexpr, ROWS: tl.constexpr, KEYS: tl.constexpr, OWN: tl.constexpr,
                         FORGET: tl.constexpr, PICK: tl.constexpr, PROBE: tl.constexpr):
    """A sparse layer's output for one tile of queries: an online softmax
    over every block of keys up to its latest query, the pairs it does not
    read masked (_seen_bits), the sink, and with OWN each query's own key
    and value, added at the end. The tiles of the last queries first. A
    block whose pairs are all masked adds nothing and is computed all the
    same (the module's docstring says why). FORGET: each score gets the
    forget gate's c_i - c_j (_gates). PICK: Softpick's weights, never with
    OWN (_exact_forward_kernel). PROBE: Parallax's correction, as
    _sparse_forward_kernel's."""
    QT: tl.constexpr = ROWS // HP
    b = tl.program_id(1).to(tl.int64)
    t0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * QT
    t, h, valid, p = _query_rows(pos_ptr, b, t0, T, T, H, HP, ROWS)
    q = _load_rows(q_ptr, b, t, h, valid, T, H, C, CP)
    cq = _query_gates(cq_ptr, (b * T + t) * H + h, valid, FORGET)
    end = tl.minimum(tl.max(tl.where(valid, p, 0)) + 1, N)
    m = tl.full([ROWS], 0.0 if PICK else float("-inf"), tl.float32)
    l = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, CP], tl.float32)
    acc_r = tl.zeros([ROWS, CP], tl.float32)
    l_r = tl.zeros([ROWS], tl.float32)
    if PROBE:
        rho = _load_rows(probe_ptr, b, t, h, valid, T, H, C, CP)
    else:
        rho = q
    for n0 in range(0, end, KEYS):
        n = n0 + tl.arange(0, KEYS)
        seen = _by_heads(_seen_bits(mask_ptr, pos_ptr, b, t0, n0, T, N, W, window, QT, KEYS), QT, HP, KEYS)
        seen = seen & valid[:, None]
        k = _load_keys(k_ptr, b, n, N, stride_kb, stride_kn, C, CP)
        z = tl.dot(q, tl.trans(k)) * qk_scale
        if FORGET:
            z += cq[:, None] - _gate(ck_ptr, b, n[None, :], h[:, None], N, H)
        z = tl.where(seen, z, float("-inf"))
        m_new = tl.maximum(m, tl.max(z, 1))
        v = _load_keys(v_ptr, b, n, N, stride_vb, stride_vn, C, CP)
        if PICK:  # m starts at 0 (_picked)
            alpha = tl.exp2(m - m_new)
            e = tl.where(seen, _picked(z, m_new[:, None]), 0.0)
            w = tl.maximum(e, 0.0)
            mass = tl.sum(tl.abs(e), 1)
        else:
            safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # a row that has read nothing yet
            alpha = tl.exp2(m - safe)
            w = tl.exp2(z - safe[:, None])
            mass = tl.sum(w, 1)
        acc = acc * alpha[:, None] + tl.dot(w.to(v.dtype), v)
        l = l * alpha + mass
        if PROBE:  # Parallax's sums (_forward_tile)
            wr = w * tl.dot(rho, tl.trans(k))
            acc_r = acc_r * alpha[:, None] + tl.dot(wr.to(v.dtype), v)
            l_r = l_r * alpha + tl.sum(wr, 1)
        m = m_new
    sink = tl.load(sink_ptr + h, mask=h < H, other=0.0) * LOG2E
    if PICK:
        kept, total, top = _picked_end(l, m, sink, eps, True)
    else:
        top = tl.maximum(m, sink)
        if OWN:
            mine = tl.sum(q.to(tl.float32) * _own_rows(own_k_ptr, b, t, valid, T, C, CP), 1) * qk_scale
            top = tl.maximum(top, mine)
        kept = tl.exp2(m - top)
        total = l * kept + tl.exp2(sink - top)  # the sink joins the denominator
        if OWN:
            total += tl.exp2(mine - top)
    d = tl.arange(0, CP)
    rows = (b * T + t) * H + h
    there = valid[:, None] & (d[None, :] < C)
    if PROBE:
        out, plain, R = _parallax_end(acc, acc_r, l_r, kept / total, 1)
        tl.store(plain_ptr + rows[:, None] * C + d[None, :], plain, mask=there)
        tl.store(r_ptr + rows, R, mask=valid)
    else:
        out = acc * (kept / total)[:, None]
    if OWN:
        out += _own_rows(own_v_ptr, b, t, valid, T, C, CP) * (tl.exp2(mine - top) / total)[:, None]
    tl.store(out_ptr + rows[:, None] * C + d[None, :], out.to(out_ptr.dtype.element_ty), mask=there)
    tl.store(lse_ptr + rows, (top + tl.log2(total)) * LN2, mask=valid)
