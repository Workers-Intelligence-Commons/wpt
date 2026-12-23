"""What the Triton kernels do beyond the shapes test_kernels.py compares:
a generation cache's pass, whose rows sit at different places and may sit
past the table's last row, with keys and values that are halves of a
layer's entries, with and without a loop KV pass's own keys and values;
the forget gate and Softpick; and the choice of rows through several
counting passes and among equal scores. Both against the PyTorch form
(softpick.py's with Softpick), on a GPU where Triton runs."""

import importlib

import pytest
import torch

from wpt_model import pytorch_kernels, softpick
from wpt_utils.device import select_device


def triton_kernels():
    """The Triton kernel module, or None where it cannot run (no GPU, or
    Triton not installed)."""
    if select_device().type != "cuda":  # select_device first: AMD GPUs need it
        return None
    try:
        return importlib.import_module("wpt_model.triton_kernels")
    except ImportError:
        return None


KERNELS = triton_kernels()
needs_triton = pytest.mark.skipif(KERNELS is None, reason="needs a GPU where Triton runs")
needs_tiles = pytest.mark.skipif(bool(torch.version.hip), reason="the sparse attention runs by rows alone on an AMD GPU")


def relative_error(got, expected):
    return float((got.float() - expected.float()).abs().max() / expected.float().abs().max())


def tolerance(extra):
    """The largest relative error of an output or gradient from BF16 inputs: 1e-2, and 2e-2 with Softpick. The
    kernels round the weights, the output, its D and dL/dx to BF16, as flash attention does, where the PyTorch form
    keeps FP32; at a query that reads one or two rows, dL/dx = u (a - D) nearly cancels and multiplies those
    roundings. With Softpick these cases reached 1.5e-2 (the exact layer's probes' gradient) against 1e-5 from FP32
    inputs and 1.4e-3 from FP16, the roundings' share; without it, at most 7.5e-3."""
    return 2e-2 if "softpick" in extra else 1e-2


def assert_chosen_alike(q, k, positions, chosen, expected, own_k=None, forget=None, pick=False):
    """chosen has expected's shape and its -1s in the same places, and
    every row it chose is one the reference weighs within 1e-2 (in log) of
    its own last choice, since BF16 scores may order near ties another
    way. own_k: a loop KV pass's own keys, whose scores join each
    denominator in place of the query's own row, or None. forget: the
    forget gate's c (B, N, H), whose bias the weights read, or None. pick:
    the weights are Softpick's, never with own_k."""
    N = k.shape[1]
    z = torch.einsum("bthc,bnc->bthn", q.float(), k.float()) * q.shape[-1] ** -0.5
    if forget is not None:  # c at each query's position, the last row's past the table
        at = positions.clamp(max=N - 1)[..., None].expand(-1, -1, forget.shape[-1])
        z = z + (torch.gather(forget, 1, at)[..., None] - forget.transpose(1, 2)[:, None])
    last = positions if own_k is None else positions - 1
    z = z.masked_fill(torch.arange(N, device=q.device) > last[..., None, None], float("-inf"))
    if own_k is not None:
        z = torch.cat([z, torch.einsum("bthc,btc->bth", q.float(), own_k.float())[..., None] * q.shape[-1] ** -0.5], -1)
    log_weights = softpick.parts(z)[0].log() if pick else z - z.logsumexp(-1, keepdim=True)
    score = log_weights[..., :N].amax(2)  # (B, T, N): each row's largest log-weight
    kth = score.gather(-1, expected.clamp(min=0)).masked_fill(expected < 0, float("inf")).amin(-1)
    picked = score.gather(-1, chosen.clamp(min=0)).masked_fill(chosen < 0, float("inf"))
    assert chosen.shape == expected.shape and ((chosen >= 0) == (expected >= 0)).all()
    assert (picked >= kth[..., None] - 1e-2).all()


def forget_sums(B, N, H, generator, device):
    """A forget gate's c (B, N, H) in FP32: the running sums of log sigmoid of random gates."""
    gates = torch.randn(B, N, H, generator=generator) * 2 + 2
    return torch.nn.functional.logsigmoid(gates).cumsum(1).to(device).requires_grad_()


def probes(B, T, H, c, generator, device):
    """A Parallax layer's probes (B, T, H, c) in BF16, of about half the scale of the queries."""
    return (torch.randn(B, T, H, c, generator=generator) * 0.5).to(device, torch.bfloat16).requires_grad_()


def forms(extra, forget, probe=None):
    """(the Triton kernels, the reference), each as (module, its keyword
    arguments): Softpick's weights and softpick.py's form when extra names
    softpick, else the PyTorch form; forget: the forget gate's c, or None;
    probe: Parallax's probes, or None."""
    gated = {} if forget is None else {"forget": forget}
    if probe is not None:
        gated["probe"] = probe
    if "softpick" in extra:
        return (KERNELS, {**gated, "softpick": True}), (softpick, gated)
    return (KERNELS, gated), (pytorch_kernels, gated)


EXTRAS = ["", "own", "forget", "softpick", "softpick+forget", "parallax", "parallax+forget", "softpick+parallax+forget"]


@needs_triton
@pytest.mark.parametrize("extra", EXTRAS)
def test_a_generation_pass_gives_the_pytorch_result(extra):
    # three rows of a cache at different places, the last one's later
    # queries past the table (padding), reading the halves of an entries
    # table as keys and values, and with own a loop KV pass's own keys and
    # values, the halves of its own entries, with forget a forget gate's c,
    # with softpick Softpick's weights, with parallax Parallax's probes: outputs, chosen rows and gradients
    # match. With Softpick, rows of weight 0 tie, which each form breaks its
    # own way, so both sparse passes read the reference's rows
    device = select_device()
    generator = torch.Generator().manual_seed(0)
    B, T, H, c, N, top_k, window = 3, 4, 4, 128, 400, 64, 16

    def rand(*shape):
        return torch.randn(*shape, generator=generator).to(device, torch.bfloat16).requires_grad_()

    q, entries = rand(B, T, H, c), rand(B, N, 2 * c)
    k, v = entries[..., :c], entries[..., c:]
    sink = torch.randn(H, generator=generator).to(device).requires_grad_()
    positions = torch.tensor([[396, 397, 398, 399], [100, 101, 102, 103], [398, 399, 400, 401]], device=device)
    mine = rand(B, T, 2 * c) if extra == "own" else None
    pair = None if mine is None else (mine[..., :c], mine[..., c:])
    forget = forget_sums(B, N, H, generator, device) if "forget" in extra else None
    probe = probes(B, T, H, c, generator, device) if "parallax" in extra else None
    leaves = (q, entries, sink, *(x for x in (mine, forget, probe) if x is not None))
    pick = "softpick" in extra
    if pick:
        with torch.no_grad():
            _, read = softpick.exact_attention(q, k, v, positions, c ** -0.5, top_k, window, forget=forget)
    results = []
    for form, options in forms(extra, forget, probe):
        out, chosen = form.exact_attention(q, k, v, positions, c ** -0.5, top_k, window, pair, **options)
        sparse = form.sparse_attention(q, k, v, sink, read if pick else chosen, positions, c ** -0.5, window, pair,
                                       **options)
        weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(device)
        grads = torch.autograd.grad(((out.float() + sparse.float()) * weights).sum(), leaves)
        results.append((out, chosen, sparse, grads))
    (out, chosen, sparse, grads), (out_, chosen_, sparse_, grads_) = results
    assert relative_error(out, out_) < 1e-2 and relative_error(sparse, sparse_) < 1e-2
    assert_chosen_alike(q, k, positions, chosen, chosen_, None if pair is None else pair[0], forget, pick)
    assert all(relative_error(a, b) < 1e-2 for a, b in zip(grads, grads_))


@needs_triton
@pytest.mark.parametrize("span, candidates", [(0.5, 4), (64.0, 2)])
def test_the_rows_chosen_through_several_counting_passes_are_the_pytorch_ones(monkeypatch, span, candidates):
    # bins that hold at most a few rows, so that each query's top_k-th
    # score is found through several counting passes, its first one
    # spanning too little (0.5 bits: the passes go on below it) or much
    # (64 bits: they go on into its bins)
    device = select_device()
    monkeypatch.setattr(KERNELS, "SPAN", span)
    monkeypatch.setattr(KERNELS, "CANDIDATES", candidates)
    generator = torch.Generator().manual_seed(2)
    B, T, H, c = 2, 300, 4, 128
    q, k, v = (torch.randn(*shape, generator=generator).to(device, torch.bfloat16)
               for shape in ((B, T, H, c), (B, T, c), (B, T, c)))
    positions = torch.arange(T, device=device).expand(B, T)
    _, chosen = KERNELS.exact_attention(q, k, v, positions, c ** -0.5, 32, 8)
    _, expected = pytorch_kernels.exact_attention(q, k, v, positions, c ** -0.5, 32, 8)
    assert_chosen_alike(q, k, positions, chosen, expected)


@needs_triton
@pytest.mark.parametrize("candidates", [512, 4])
def test_rows_of_equal_scores_are_chosen_as_many_as_wanted(monkeypatch, candidates):
    # every key one of two vectors, so most scores are equal: each query
    # still chooses top_k distinct rows, every one with a score at least
    # its top_k-th, whether the equal rows fit the last bin (512) or not (4)
    device = select_device()
    monkeypatch.setattr(KERNELS, "CANDIDATES", candidates)
    generator = torch.Generator().manual_seed(3)
    B, T, H, c, top_k, window = 1, 400, 2, 128, 64, 8
    q = torch.randn(B, T, H, c, generator=generator).to(device, torch.bfloat16)
    pair = torch.randn(2, c, generator=generator)
    k = pair[(torch.arange(T) % 7 == 0).long()][None].to(device, torch.bfloat16)
    v = torch.randn(B, T, c, generator=generator).to(device, torch.bfloat16)
    positions = torch.arange(T, device=device).expand(B, T)
    _, chosen = KERNELS.exact_attention(q, k, v, positions, c ** -0.5, top_k, window)
    _, expected = pytorch_kernels.exact_attention(q, k, v, positions, c ** -0.5, top_k, window)
    assert_chosen_alike(q, k, positions, chosen, expected)
    for row in chosen[0]:
        kept = row[row >= 0]
        assert len(set(kept.tolist())) == len(kept)


@needs_triton
def test_a_generation_times_the_sparse_forward_pass_once_per_power_of_2_of_its_chosen_rows():
    # in generation a query's chosen rows grow by one with each token read
    # until they reach top_k; keyed on the count itself, the autotuner timed
    # every config again at each token, minutes on a fresh machine
    assert KERNELS._sparse_forward_kernel.keys == ["H", "C", "rows", "PICK", "PROBE"]
    classes = {KERNELS._rows_class(K) for K in range(0, 257)}
    assert classes == {0, 1, 2, 4, 8, 16, 32, 64, 128, 256}


def only(monkeypatch, path):
    """The sparse forward and backward passes made to take one path, "rows" or "tiles", with no choice kept."""
    forward, backward = {"rows": (KERNELS._forward_by_rows, KERNELS._by_rows),
                         "tiles": (KERNELS._forward_by_tiles, KERNELS._by_tiles)}[path]
    monkeypatch.setattr(KERNELS, "_FORWARD_PATHS", (forward,))
    monkeypatch.setattr(KERNELS, "_BACKWARD_PATHS", (backward,))
    monkeypatch.setattr(KERNELS, "_CHOSEN", {})


def assert_sparse_alike(q, k, v, sink, positions, top_k, window, generator, own=None, forget=None, extra="",
                        probe=None):
    """The Triton sparse attention's output and gradients within tolerance(extra) of the PyTorch form's, over the rows
    the PyTorch exact layer chooses; the sink's within 3e-2, a sum over every query of a product read from
    the BF16 output, which both paths compute alike, and so the forget gate's c's, whose queries' share is
    the sink's. own: a loop KV pass's own keys and values, or None. forget: the forget gate's c, or None.
    extra: Softpick's weights when it names softpick (forms). probe: Parallax's probes, or None."""
    c = q.shape[-1]
    (kernels, options), (reference, gated) = forms(extra, forget, probe)
    with torch.no_grad():
        _, idx = reference.exact_attention(q, k, v, positions, c ** -0.5, top_k, window, own, **gated)
    weights = torch.randn(q.shape, generator=generator).to(q.device)
    leaves = (q, k, v, sink, *(own or ()), *(() if forget is None else (forget,)), *(() if probe is None else (probe,)))
    results = []
    for form, chosen in ((kernels, options), (reference, gated)):
        out = form.sparse_attention(q, k, v, sink, idx, positions, c ** -0.5, window, own, **chosen)
        results.append((out, *torch.autograd.grad((out.float() * weights).sum(), leaves)))
    errors = [relative_error(a, b) for a, b in zip(*results)]
    wide = [4] + ([5 + 2 * (own is not None)] if forget is not None else [])  # the sink's, and the forget gate's c's
    assert max(e for i, e in enumerate(errors) if i not in wide) < tolerance(extra), errors
    assert max(errors[i] for i in wide) < 3e-2, errors


@needs_triton
@pytest.mark.parametrize("extra", EXTRAS)
@pytest.mark.parametrize("path", ["rows", pytest.param("tiles", marks=needs_tiles)])
@pytest.mark.parametrize("B, T, N, H, top_k, window", [(2, 300, 300, 4, 16, 32), (2, 700, 700, 2, 64, 128),
                                                       (1, 900, 900, 3, 1024, 128), (2, 200, 450, 4, 64, 16)])
def test_each_sparse_path_gives_the_pytorch_result(monkeypatch, path, B, T, N, H, top_k, window, extra):
    # both paths the forward and backward passes choose between, each made the only one: by rows, where each
    # query reads its chosen rows, and by tiles, every pair it may see masked by the rows it chose; a pass of
    # the table's last queries too (N > T), as a segment of a window reads; with own, a loop KV pass's own keys
    # and values; with forget, a forget gate's c; with softpick, Softpick's weights; with parallax, its probes
    device = select_device()
    only(monkeypatch, path)
    generator = torch.Generator().manual_seed(4)
    c = 128

    def rand(*shape):
        return torch.randn(*shape, generator=generator).to(device, torch.bfloat16).requires_grad_()

    q, k, v = rand(B, T, H, c), rand(B, N, c), rand(B, N, c)
    sink = torch.randn(H, generator=generator).to(device).requires_grad_()
    positions = (N - T + torch.arange(T, device=device)).expand(B, T)
    own = (rand(B, T, c), rand(B, T, c)) if extra == "own" else None
    forget = forget_sums(B, N, H, generator, device) if "forget" in extra else None
    probe = probes(B, T, H, c, generator, device) if "parallax" in extra else None
    assert_sparse_alike(q, k, v, sink, positions, top_k, window, generator, own, forget, extra, probe)


@pytest.fixture
def ordered(monkeypatch):
    """PyTorch told to use only operations that repeat, as wpt train --repeat tells it, for one test."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(before)


@needs_triton
@pytest.mark.parametrize("extra", ["", "softpick+forget", "softpick+parallax+forget"])
@pytest.mark.parametrize("layer", ["exact", "rows", pytest.param("tiles", marks=needs_tiles)])
@pytest.mark.parametrize("H", [2, 4])
def test_with_ordered_sums_each_pass_repeats_bit_for_bit_and_gives_the_pytorch_result(monkeypatch, ordered, layer,
                                                                                       H, extra):
    # more blocks of keys than two add into each late query's gradient, the case where atomic additions round
    # their own way from run to run; at 4 heads the chosen rows' gradients would otherwise be scattered by them.
    # With softpick+forget, the queries' c's gradients too, which only Softpick's weights give; with parallax,
    # the probes' gradients, summed where dq is
    device = select_device()
    generator = torch.Generator().manual_seed(6)
    B, T, c, top_k, window = 2, 700, 128, 64, 128

    def rand(*shape):
        return torch.randn(*shape, generator=generator).to(device, torch.bfloat16).requires_grad_()

    q, k, v = rand(B, T, H, c), rand(B, T, c), rand(B, T, c)
    sink = torch.randn(H, generator=generator).to(device).requires_grad_()
    positions = torch.arange(T, device=device).expand(B, T)
    forget = forget_sums(B, T, H, generator, device) if "forget" in extra else None
    probe = probes(B, T, H, c, generator, device) if "parallax" in extra else None
    (kernels, options), (reference, gated) = forms(extra, forget, probe)
    gates = tuple(x for x in (forget, probe) if x is not None)
    if layer == "exact":
        weights = torch.randn(q.shape, generator=generator).to(device)
        results = []
        for form, chosen in [(kernels, options)] * 3 + [(reference, gated)]:
            out, _ = form.exact_attention(q, k, v, positions, c ** -0.5, top_k, window, **chosen)
            results.append((out, *torch.autograd.grad((out.float() * weights).sum(), (q, k, v, *gates))))
        errors = [relative_error(a, b) for a, b in zip(results[0], results[3])]
        assert max(errors) < tolerance(extra), errors
    else:
        only(monkeypatch, layer)
        assert_sparse_alike(q, k, v, sink, positions, top_k, window, generator, forget=forget, extra=extra,
                            probe=probe)
        with torch.no_grad():
            _, idx = reference.exact_attention(q, k, v, positions, c ** -0.5, top_k, window, **gated)
        weights = torch.randn(q.shape, generator=generator).to(device)
        results = []
        for _ in range(3):
            out = kernels.sparse_attention(q, k, v, sink, idx, positions, c ** -0.5, window, **options)
            results.append((out, *torch.autograd.grad((out.float() * weights).sum(), (q, k, v, sink, *gates))))
    for again in results[1:3]:
        assert all(torch.equal(a, b) for a, b in zip(results[0], again))


@needs_triton
def test_with_ordered_sums_the_lists_of_choosers_are_in_query_order_and_a_cuda_graph_records_them(ordered):
    # each row's list holds the queries that chose it, in their order, and making the lists waits on nothing on
    # the host, which a pass recorded as a CUDA graph forbids
    device = select_device()
    B, T, K, N = 2, 50, 6, 40
    generator = torch.Generator().manual_seed(7)
    idx = torch.randint(-1, N, (B, T, K), generator=generator).to(device)
    starts, choosers = KERNELS._choosers(idx, N)
    for b in range(B):
        for n in range(N):
            got = choosers[starts[b * N + n]:starts[b * N + n + 1]].tolist()
            assert got == [b * T + t for t in range(T) for j in range(K) if idx[b, t, j] == n]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        recorded = KERNELS._choosers(idx, N)
    graph.replay()
    assert torch.equal(recorded[0], starts) and torch.equal(recorded[1], choosers)


@needs_triton
@needs_tiles
def test_a_generation_pass_gets_the_pytorch_result_through_the_tiles(monkeypatch):
    # rows of a cache at different places, the last one's queries past the table: the tiles' masks and their
    # window reach only the rows each query reads
    device = select_device()
    only(monkeypatch, "tiles")
    generator = torch.Generator().manual_seed(5)
    B, T, H, c, N = 3, 4, 4, 128, 400

    def rand(*shape):
        return torch.randn(*shape, generator=generator).to(device, torch.bfloat16).requires_grad_()

    q, k, v = rand(B, T, H, c), rand(B, N, c), rand(B, N, c)
    sink = torch.randn(H, generator=generator).to(device).requires_grad_()
    positions = torch.tensor([[396, 397, 398, 399], [100, 101, 102, 103], [398, 399, 400, 401]], device=device)
    assert_sparse_alike(q, k, v, sink, positions, 64, 16, generator)


@needs_triton
@needs_tiles
def test_a_sparse_pass_times_its_two_paths_once_per_shape_and_keeps_the_faster(monkeypatch):
    # the first backward pass of a shape runs each path, one untimed pass and TIMED_PASSES timed ones, keeps
    # the faster and runs it for its gradients; a later pass of that shape runs it alone, and another shape
    # is timed again
    device = select_device()
    calls = []

    def path(name, slow):
        def run(q, k, *rest):
            calls.append(name)
            if slow:
                torch.cuda._sleep(10_000_000)  # some milliseconds of GPU time
            # dq, dk, dv, dc, dcq, d_probe
            return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(k), None, None, None
        return run

    only(monkeypatch, "rows")
    monkeypatch.setattr(KERNELS, "_BACKWARD_PATHS", (path("rows", True), path("tiles", False)))
    monkeypatch.setattr(KERNELS, "TIMED_PASSES", 2)
    for T in (64, 64, 300):
        q = torch.randn(1, T, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, T, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        idx = torch.full((1, T, 8), -1, device=device)
        KERNELS.sparse_attention(q, k, k, torch.zeros(4, device=device), idx,
                                 torch.arange(T, device=device)[None], 128 ** -0.5, 16).sum().backward()
    assert calls == ["rows"] * 3 + ["tiles"] * 4 + ["tiles"] + ["rows"] * 3 + ["tiles"] * 4


@needs_triton
@needs_tiles
def test_each_power_of_2_of_a_long_window_times_the_two_paths_again(monkeypatch):
    # the autotuner's size classes stop at 8,192 tokens, and the tiles that win at 8,192 lose at 32,768: a
    # window of 16,384 tokens after one of 8,192 is timed again, not handed the path the shorter one chose
    device = select_device()
    calls = []

    def path(name):
        def run(q, k, *rest):
            calls.append(name)
            # dq, dk, dv, dc, dcq, d_probe
            return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(k), None, None, None
        return run

    only(monkeypatch, "rows")
    monkeypatch.setattr(KERNELS, "_BACKWARD_PATHS", (path("rows"), path("tiles")))
    monkeypatch.setattr(KERNELS, "TIMED_PASSES", 1)
    for T in (8192, 16384):
        q = torch.randn(1, T, 1, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, T, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
        idx = torch.full((1, T, 8), -1, device=device)
        KERNELS.sparse_attention(q, k, k, torch.zeros(1, device=device), idx,
                                 torch.arange(T, device=device)[None], 16 ** -0.5, 16).sum().backward()
    assert len(calls) == 2 * (2 * 2 + 1)
