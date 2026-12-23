"""The two attention operations of kernels.py:
the PyTorch form against the formulas, every kernel module that runs here
against the PyTorch form, and which form a run gets. The kernel tests are
the one place where any kernel module, Triton's or TileLang's, is compared
with the reference; a kernel not written yet skips its tests."""

import importlib
import sys
import types

import pytest
import torch

import wpt_model
from wpt_model import kernels as dispatch
from wpt_model import pytorch_kernels
from wpt_model.kernels import KernelUnavailable, kernels
from wpt_utils.device import select_device


# -- the formulas, one query at a time --

def own_rows(k, v, own, b, t, p):
    """The keys and values a query at position p reads: rows 0 .. p, or
    with own rows 0 .. p - 1 and then its own key and value."""
    if own is None:
        return k[b, :p + 1], v[b, :p + 1]
    return torch.cat([k[b, :p], own[0][b, t, None]]), torch.cat([v[b, :p], own[1][b, t, None]])


def parallax_by_formula(weights, q, keys, probe):
    """Parallax's weights (arXiv 2605.29157, Eq. 8) of one query, from its
    softmax weights (H, n) over keys (n, c), its query q (H, c) and its
    probe (H, c): w (1 - t + tbar) / sum w (1 - t + tbar), t = rho . (k -
    q), tbar = sum w t. Weights that sum below 1 leave the rest to a sink,
    a row of zero key and value."""
    t = probe @ keys.T - (probe * q).sum(-1, keepdim=True)  # (H, n)
    t_sink = -(probe * q).sum(-1, keepdim=True)
    sink = 1 - weights.sum(-1, keepdim=True)
    tbar = (weights * t).sum(-1, keepdim=True) + sink * t_sink
    corrected = weights * (1 - t + tbar)
    return corrected / (corrected.sum(-1, keepdim=True) + sink * (1 - t_sink + tbar))


def exact_by_formula(q, k, v, positions, scale, top_k, window, own=None, probe=None, forget=None):
    """(output, the set of chosen rows of each query) of exact attention:
    softmax over rows 0 .. p, and the top_k rows among 0 .. p - window by
    their largest weight over the heads. With own (own_k, own_v), its own
    key and value in place of row p. With probe (B, T, H, c), the weights
    Parallax corrects (parallax_by_formula), the choice made on the
    softmax's. With forget (B, N, H), the forget gate's c: row j's score
    gets c_p - c_j, and the choice reads those weights."""
    B, T, H, c = q.shape
    out = torch.zeros(B, T, H, c)
    chosen = [[set() for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            p = int(positions[b, t])
            keys, values = own_rows(k, v, own, b, t, p)
            z = (q[b, t] @ keys.T) * scale
            if forget is not None:
                z = z + forget[b, p][:, None] - forget[b, :p + 1].T
            weights = torch.softmax(z, -1)  # (H, p + 1)
            read = weights if probe is None else parallax_by_formula(weights, q[b, t], keys, probe[b, t])
            out[b, t] = read @ values
            far = p + 1 - window
            if far > 0:
                score = weights[:, :far].amax(0)
                chosen[b][t] = set(score.topk(min(top_k, far)).indices.tolist())
    return out, chosen


def sparse_by_formula(q, k, v, sink, idx, positions, scale, window, own=None, probe=None, forget=None):
    """Each query over its rows idx and its last window rows, with each
    head's sink in the denominator. With own (own_k, own_v), its own key
    and value in place of row p; with probe, the weights Parallax
    corrects."""
    B, T, H, c = q.shape
    out = torch.zeros(B, T, H, c)
    for b in range(B):
        for t in range(T):
            p = int(positions[b, t])
            rows = sorted({int(i) for i in idx[b, t] if i >= 0}
                          | set(range(max(0, p - window + 1), p + (own is None))))
            keys, values = k[b, rows], v[b, rows]
            if own is not None:
                keys, values = torch.cat([keys, own[0][b, t, None]]), torch.cat([values, own[1][b, t, None]])
            z = (q[b, t] @ keys.T) * scale  # (H, rows)
            if forget is not None:  # each row at its own position; the sink gets none
                z = z + forget[b, p][:, None] - forget[b, rows].T
            denominator = z.exp().sum(-1) + sink.exp()
            weights = z.exp() / denominator[:, None]
            if probe is not None:
                weights = parallax_by_formula(weights, q[b, t], keys, probe[b, t])
            out[b, t] = weights @ values
    return out


def own_inputs(B, T, c, seed=7, dtype=torch.float32, device="cpu"):
    """A loop KV pass's own keys and values (own_k, own_v), each (B, T, c)."""
    generator = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(B, T, c, generator=generator).to(device, dtype).requires_grad_() for _ in range(2))


def inputs(B=2, T=40, H=3, c=16, N=None, seed=0, dtype=torch.float32, device="cpu"):
    """q (B, T, H, c), k and v (B, N, c), sink (H,) and the positions of a
    pass whose T queries are the table's last ones."""
    generator = torch.Generator().manual_seed(seed)
    N = N or T

    def rand(*shape):
        return torch.randn(*shape, generator=generator).to(device, dtype).requires_grad_()

    positions = (N - T + torch.arange(T)).expand(B, T).to(device)
    return rand(B, T, H, c), rand(B, N, c), rand(B, N, c), rand(H), positions


@pytest.mark.parametrize("own", [False, True])
def test_exact_attention_and_its_gradients_follow_the_formula(monkeypatch, own):
    # in blocks of a few queries, so that the blocks' joins are exercised;
    # the pass's queries are the table's last 30 of 50; with own, each
    # query's own key and value in place of its row (a loop KV pass)
    monkeypatch.setattr(pytorch_kernels, "BLOCK_VALUES", 4 * 3 * 50)
    q, k, v, _, positions = inputs(T=30, N=50)
    own = own_inputs(2, 30, 16) if own else None
    out, chosen = pytorch_kernels.exact_attention(q, k, v, positions, 0.3, 5, 8, own)
    expected, expected_chosen = exact_by_formula(q, k, v, positions, 0.3, 5, 8, own)
    assert torch.allclose(out, expected, atol=1e-5)
    assert chosen.shape == (2, 30, 5)
    assert [[set(row[row >= 0].tolist()) for row in query] for query in chosen] == expected_chosen
    weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(1))
    leaves = (q, k, v, *(own or ()))
    got = torch.autograd.grad((out * weights).sum(), leaves)
    want = torch.autograd.grad((expected * weights).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(got, want))


def probes(B, T, H, c, seed=5):
    """Parallax probes (B, T, H, c), large enough that some weights go below zero."""
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(B, T, H, c, generator=generator) * 0.5).requires_grad_()


def test_parallax_exact_attention_and_its_gradients_follow_the_paper_s_formula(monkeypatch):
    # the probe's correction, written as the paper's Eq. 8 with the query's
    # part of t, and its gradients, the probe's included; the rows still
    # chosen by the softmax's weights
    monkeypatch.setattr(pytorch_kernels, "BLOCK_VALUES", 4 * 3 * 50)
    q, k, v, _, positions = inputs(T=30, N=50)
    probe = probes(2, 30, 3, 16)
    out, chosen = pytorch_kernels.exact_attention(q, k, v, positions, 0.3, 5, 8, probe=probe)
    expected, expected_chosen = exact_by_formula(q, k, v, positions, 0.3, 5, 8, probe=probe)
    plain, _ = exact_by_formula(q, k, v, positions, 0.3, 5, 8)
    assert (out - plain).abs().max() > 0.1  # the probe changes the output
    assert torch.allclose(out, expected, atol=1e-5)
    assert [[set(row[row >= 0].tolist()) for row in query] for query in chosen] == expected_chosen
    weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(1))
    leaves = (q, k, v, probe)
    got = torch.autograd.grad((out * weights).sum(), leaves)
    want = torch.autograd.grad((expected * weights).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(got, want))


def test_parallax_sparse_attention_and_its_gradients_follow_the_paper_s_formula(monkeypatch):
    # the sink counts as a row of zero key and value
    monkeypatch.setattr(pytorch_kernels, "BLOCK_VALUES", 4 * 12 * 16)
    q, k, v, sink, positions = inputs(T=30, N=50)
    probe = probes(2, 30, 3, 16)
    generator = torch.Generator().manual_seed(2)
    idx = torch.stack([torch.stack([torch.randperm(int(p) - 4, generator=generator)[:6]
                                    if int(p) >= 10 else torch.full((6,), -1) for p in row]) for row in positions])
    idx[:, ::3, -2:] = -1
    out = pytorch_kernels.sparse_attention(q, k, v, sink, idx, positions, 0.3, 5, probe=probe)
    expected = sparse_by_formula(q, k, v, sink, idx, positions, 0.3, 5, probe=probe)
    assert torch.allclose(out, expected, atol=1e-5)
    weights = torch.randn(out.shape, generator=generator)
    leaves = (q, k, v, sink, probe)
    got = torch.autograd.grad((out * weights).sum(), leaves)
    want = torch.autograd.grad((expected * weights).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(got, want))


def forget_sums(B, N, H, seed=9):
    """A forget gate's c (B, N, H): the running sums of log sigmoid of random gates, some near 0, some far below."""
    generator = torch.Generator().manual_seed(seed)
    gates = torch.nn.functional.logsigmoid(torch.randn(B, N, H, generator=generator) * 2 + 1)
    return gates.cumsum(1).detach().requires_grad_()


@pytest.mark.parametrize("probed", [False, True], ids=["softmax", "parallax"])
def test_forget_gate_exact_attention_and_its_gradients_follow_the_formula(monkeypatch, probed):
    # FoX's bias c_i - c_j on every pair, alone or under Parallax's correction, its gradients reaching c; the rows
    # chosen by the gated weights
    monkeypatch.setattr(pytorch_kernels, "BLOCK_VALUES", 4 * 3 * 50)
    q, k, v, _, positions = inputs(T=30, N=50)
    forget, probe = forget_sums(2, 50, 3), probes(2, 30, 3, 16) if probed else None
    out, chosen = pytorch_kernels.exact_attention(q, k, v, positions, 0.3, 5, 8, probe=probe, forget=forget)
    expected, expected_chosen = exact_by_formula(q, k, v, positions, 0.3, 5, 8, probe=probe, forget=forget)
    plain, _ = exact_by_formula(q, k, v, positions, 0.3, 5, 8, probe=probe)
    assert (out - plain).abs().max() > 0.1  # the gate changes the output
    assert torch.allclose(out, expected, atol=1e-5)
    assert [[set(row[row >= 0].tolist()) for row in query] for query in chosen] == expected_chosen
    weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(1))
    leaves = (q, k, v, forget) + ((probe,) if probed else ())
    got = torch.autograd.grad((out * weights).sum(), leaves)
    want = torch.autograd.grad((expected * weights).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(got, want))


@pytest.mark.parametrize("probed", [False, True], ids=["softmax", "parallax"])
def test_forget_gate_sparse_attention_reads_each_chosen_row_at_its_own_position(monkeypatch, probed):
    monkeypatch.setattr(pytorch_kernels, "BLOCK_VALUES", 4 * 12 * 16)
    q, k, v, sink, positions = inputs(T=30, N=50)
    forget, probe = forget_sums(2, 50, 3), probes(2, 30, 3, 16) if probed else None
    generator = torch.Generator().manual_seed(2)
    idx = torch.stack([torch.stack([torch.randperm(int(p) - 4, generator=generator)[:6]
                                    if int(p) >= 10 else torch.full((6,), -1) for p in row]) for row in positions])
    idx[:, ::3, -2:] = -1
    out = pytorch_kernels.sparse_attention(q, k, v, sink, idx, positions, 0.3, 5, probe=probe, forget=forget)
    expected = sparse_by_formula(q, k, v, sink, idx, positions, 0.3, 5, probe=probe, forget=forget)
    assert torch.allclose(out, expected, atol=1e-5)
    weights = torch.randn(out.shape, generator=generator)
    leaves = (q, k, v, sink, forget) + ((probe,) if probed else ())
    got = torch.autograd.grad((out * weights).sum(), leaves)
    want = torch.autograd.grad((expected * weights).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(got, want))


def test_a_query_with_fewer_far_tokens_than_top_k_chooses_them_all():
    # a query at position p has p + 1 - window rows outside its window;
    # the column count is what the table's last query has, the rest -1
    q, k, v, _, positions = inputs(T=12)
    _, chosen = pytorch_kernels.exact_attention(q, k, v, positions, 0.25, 100, 4)
    assert chosen.shape == (2, 12, 8)
    for t in range(12):
        assert set(chosen[0, t][chosen[0, t] >= 0].tolist()) == set(range(max(0, t - 3)))


@pytest.mark.parametrize("own", [False, True])
def test_sparse_attention_and_its_gradients_follow_the_formula(monkeypatch, own):
    monkeypatch.setattr(pytorch_kernels, "BLOCK_VALUES", 4 * 12 * 16)
    q, k, v, sink, positions = inputs(T=30, N=50)
    own = own_inputs(2, 30, 16) if own else None
    generator = torch.Generator().manual_seed(2)
    # rows outside each query's window, -1 here and there
    idx = torch.stack([torch.stack([torch.randperm(int(p) - 4, generator=generator)[:6]
                                    if int(p) >= 10 else torch.full((6,), -1) for p in row]) for row in positions])
    idx[:, ::3, -2:] = -1
    out = pytorch_kernels.sparse_attention(q, k, v, sink, idx, positions, 0.3, 5, own)
    expected = sparse_by_formula(q, k, v, sink, idx, positions, 0.3, 5, own)
    assert torch.allclose(out, expected, atol=1e-5)
    weights = torch.randn(out.shape, generator=generator)
    leaves = (q, k, v, sink, *(own or ()))
    got = torch.autograd.grad((out * weights).sum(), leaves)
    want = torch.autograd.grad((expected * weights).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(got, want))


# -- Softpick's form (softpick.py), against the paper's formula --

def softpick_by_formula(x):
    """Softpick's weights of the scores x (..., n), the paper's Eq. 2 (arXiv
    2504.20966) with m the largest score and its epsilon 1e-6."""
    m = x.amax(-1, keepdim=True)
    shifted = (x - m).exp() - (-m).exp()
    return torch.relu(shifted) / (shifted.abs().sum(-1, keepdim=True) + 1e-6)


def picked_by_formula(z, keys, values, probe=None, sink=None):
    """One query's output (H, c) over keys and values (n, c): Softpick's
    weights of its scores z (H, n), with sink (H,) as one more column of
    zero value, corrected by the probe (H, c) as attention.py says."""
    weights = softpick_by_formula(z if sink is None else torch.cat([z, sink[:, None]], -1))[:, :z.shape[-1]]
    if probe is not None:
        r = probe @ keys.T
        weights = weights * (1 + (weights * r).sum(-1, keepdim=True) - r)
    return weights @ values


@pytest.mark.parametrize("extra", ["", "own", "probe", "forget", "probe+forget"])
def test_softpick_exact_attention_and_its_gradients_follow_the_paper_s_formula(monkeypatch, extra):
    # in blocks of a few queries; the rows chosen are those of the largest Softpick weight over the heads, compared
    # by their scores since rows of weight 0 tie. With the forget gate, its bias joins the scores Softpick weighs,
    # and the gradients reach its sums
    from wpt_model import softpick
    monkeypatch.setattr(pytorch_kernels, "BLOCK_VALUES", 4 * 3 * 50)
    q, k, v, _, positions = inputs(T=30, N=50)
    own = own_inputs(2, 30, 16) if extra == "own" else None
    probe = probes(2, 30, 3, 16) if "probe" in extra else None
    forget = forget_sums(2, 50, 3) if "forget" in extra else None
    out, chosen = softpick.exact_attention(q, k, v, positions, 0.3, 5, 8, own, probe, forget)
    expected = torch.zeros_like(out)
    for b in range(2):
        for t in range(30):
            p = int(positions[b, t])
            keys, values = own_rows(k, v, own, b, t, p)
            z = (q[b, t] @ keys.T) * 0.3
            if forget is not None:
                z = z + forget[b, p][:, None] - forget[b, :p + 1].T
            expected[b, t] = picked_by_formula(z, keys, values, None if probe is None else probe[b, t])
            far = p + 1 - 8
            score = softpick_by_formula(z)[:, :far].amax(0)
            got = chosen[b, t][chosen[b, t] >= 0]
            assert torch.equal(score[got].sort().values, score.topk(min(5, far)).values.sort().values)
    assert torch.allclose(out, expected, atol=1e-5)
    weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(1))
    leaves = (q, k, v, *(own or ()), *(() if probe is None else (probe,)), *(() if forget is None else (forget,)))
    got = torch.autograd.grad((out * weights).sum(), leaves)
    want = torch.autograd.grad((expected * weights).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(got, want))


@pytest.mark.parametrize("extra", ["", "own", "probe", "forget", "probe+forget"])
def test_softpick_sparse_attention_and_its_gradients_follow_the_paper_s_formula(monkeypatch, extra):
    # the sink is one more column of zero value, whose score learns; the forget gate reads each row at its own
    # position, and the sink gets no bias
    from wpt_model import softpick
    monkeypatch.setattr(pytorch_kernels, "BLOCK_VALUES", 4 * 12 * 16)
    q, k, v, sink, positions = inputs(T=30, N=50)
    own = own_inputs(2, 30, 16) if extra == "own" else None
    probe = probes(2, 30, 3, 16) if "probe" in extra else None
    forget = forget_sums(2, 50, 3) if "forget" in extra else None
    generator = torch.Generator().manual_seed(2)
    idx = torch.stack([torch.stack([torch.randperm(int(p) - 4, generator=generator)[:6]
                                    if int(p) >= 10 else torch.full((6,), -1) for p in row]) for row in positions])
    idx[:, ::3, -2:] = -1
    out = softpick.sparse_attention(q, k, v, sink, idx, positions, 0.3, 5, own, probe, forget)
    expected = torch.zeros_like(out)
    for b in range(2):
        for t in range(30):
            p = int(positions[b, t])
            rows = sorted({int(i) for i in idx[b, t] if i >= 0} | set(range(max(0, p - 5 + 1), p + (own is None))))
            keys, values = k[b, rows], v[b, rows]
            if own is not None:
                keys, values = torch.cat([keys, own[0][b, t, None]]), torch.cat([values, own[1][b, t, None]])
            z = (q[b, t] @ keys.T) * 0.3
            if forget is not None:
                z = z + forget[b, p][:, None] - forget[b, rows].T
            expected[b, t] = picked_by_formula(z, keys, values, None if probe is None else probe[b, t], sink)
    assert torch.allclose(out, expected, atol=1e-5)
    weights = torch.randn(out.shape, generator=generator)
    leaves = (q, k, v, sink, *(own or ()), *(() if probe is None else (probe,)),
              *(() if forget is None else (forget,)))
    got = torch.autograd.grad((out * weights).sum(), leaves)
    want = torch.autograd.grad((expected * weights).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(got, want))


def test_softpick_weights_are_never_below_zero_and_sum_to_at_most_one():
    # over scores far above and below zero, columns not read among them: finite, a column not read weighs nothing,
    # a row of scores all below zero weighs nothing anywhere, and the paper's formula where it is finite
    from wpt_model import softpick
    x = torch.randn(64, 40, generator=torch.Generator().manual_seed(3)) * 60
    x[::4, 5:20] = float("-inf")
    x[1] = -x[1].abs() - 1
    s = softpick.weights(x)
    assert torch.isfinite(s).all() and (s >= 0).all() and (s.sum(-1) <= 1).all()
    assert (s[::4, 5:20] == 0).all() and (s[1] == 0).all()
    small = torch.randn(8, 12, generator=torch.Generator().manual_seed(4))
    assert torch.allclose(softpick.weights(small), softpick_by_formula(small), atol=1e-6)


# -- every kernel module that runs here, against the PyTorch form --

def runnable_kernels():
    """The kernel modules that can run on this machine's GPU: TileLang on an
    NVIDIA GPU under Linux with TileLang and nvcc, Triton on any GPU it
    supports. Each is tested, whichever kernels() would choose."""
    device = select_device()  # select_device: AMD GPUs need it
    found = []
    if device.type != "cuda":
        return found
    for name, needs in (("tilelang_kernels", torch.version.cuda and dispatch.nvcc()), ("triton_kernels", True)):
        try:
            module = importlib.import_module(f"wpt_model.{name}") if needs else None
        except ImportError:
            module = None
        if module is not None:
            found.append(module)
    return found


KERNELS = runnable_kernels()
each_kernel = pytest.mark.parametrize("chosen", KERNELS, ids=lambda module: module.NAME)
# (heads, head width, tokens, top k): the orders' heads and head width over windows where the choice matters,
# with the window and the top k of the model (128 and 1,024) in the last; 12 heads, the series' widest size, fill
# more than the sparse kernels' 8 head columns; 2 heads take the sparse backward pass where each row gathers its
# queries, more heads the one where each query adds its share to its rows
SHAPES = [(2, 128, 700, 64, 128), (4, 128, 300, 16, 32), (12, 128, 300, 16, 32), (8, 128, 700, 64, 128),
          (8, 128, 2000, 1024, 128)]


def relative_error(got, expected):
    """The largest difference, as a share of the expected values' largest
    magnitude."""
    return float((got.float() - expected.float()).abs().max() / expected.float().abs().max())


def written(operation, *args):
    """operation(*args), or a skip when the kernel is not written yet."""
    try:
        return operation(*args)
    except NotImplementedError as missing:
        pytest.skip(str(missing))


@each_kernel
@pytest.mark.parametrize("own", [False, True], ids=["", "own"])
@pytest.mark.parametrize("heads, width, T, top_k, window", SHAPES)
def test_the_exact_attention_kernel_gives_the_pytorch_result(chosen, heads, width, T, top_k, window, own):
    # from BF16 inputs: the output and gradients within 1e-2 of their
    # largest value; each query chose as many rows as the reference, in any
    # order (pytorch_kernels.py), and every row the kernel chose is one the
    # reference weighs within 1e-2 (in log) of its own top_k-th, since BF16
    # scores may order near ties another way. With own, a loop KV pass's
    # own keys and values in place of each query's row, and their gradients
    device = select_device()
    q, k, v, _, positions = inputs(B=2, T=T, H=heads, c=width, dtype=torch.bfloat16, device=device)
    own = own_inputs(2, T, width, dtype=torch.bfloat16, device=device) if own else None
    leaves = (q, k, v, *(own or ()))
    out, rows = written(chosen.exact_attention, q, k, v, positions, width ** -0.5, top_k, window, own)
    weights = torch.randn(out.shape, device=device, generator=torch.Generator(device).manual_seed(1))
    got = torch.autograd.grad((out.float() * weights).sum(), leaves)
    expected, expected_rows = pytorch_kernels.exact_attention(q, k, v, positions, width ** -0.5, top_k, window, own)
    want = torch.autograd.grad((expected.float() * weights).sum(), leaves)
    assert out.dtype == q.dtype and rows.shape == expected_rows.shape
    assert relative_error(out, expected) < 1e-2
    assert all(relative_error(a, b) < 1e-2 for a, b in zip(got, want))
    z = torch.einsum("bthc,bnc->bthn", q.float(), k.float()) * width ** -0.5
    z = z.masked_fill(torch.arange(T, device=device) > positions[..., None, None] - int(own is not None), float("-inf"))
    if own is not None:  # the own column joins each denominator
        mine = torch.einsum("bthc,btc->bth", q.float(), own[0].float()) * width ** -0.5
        z = torch.cat([z, mine[..., None]], -1)
    score = (z - z.logsumexp(-1, keepdim=True))[..., :T].amax(2)  # (B, T, N): each row's largest log-weight
    kth = score.gather(-1, expected_rows.clamp(min=0)).masked_fill(expected_rows < 0, float("inf")).amin(-1)
    picked = score.gather(-1, rows.clamp(min=0)).masked_fill(rows < 0, float("inf"))
    assert ((rows >= 0).sum(-1) == (expected_rows >= 0).sum(-1)).all() and (picked >= kth[..., None] - 1e-2).all()


@each_kernel
@pytest.mark.parametrize("own", [False, True], ids=["", "own"])
@pytest.mark.parametrize("heads, width, T, top_k, window", SHAPES)
def test_the_sparse_attention_kernel_gives_the_pytorch_result(chosen, heads, width, T, top_k, window, own):
    # over the rows the reference chose, -1 among them, from BF16 inputs:
    # the output and gradients within 1e-2 of their largest value; with
    # own, a loop KV pass's own keys and values in place of each query's row
    device = select_device()
    q, k, v, sink, positions = inputs(B=2, T=T, H=heads, c=width, dtype=torch.bfloat16, device=device)
    sink = sink.detach().float().requires_grad_()
    own = own_inputs(2, T, width, dtype=torch.bfloat16, device=device) if own else None
    leaves = (q, k, v, sink, *(own or ()))
    with torch.no_grad():
        _, idx = pytorch_kernels.exact_attention(q, k, v, positions, width ** -0.5, top_k, window, own)
    out = written(chosen.sparse_attention, q, k, v, sink, idx, positions, width ** -0.5, window, own)
    weights = torch.randn(out.shape, device=device, generator=torch.Generator(device).manual_seed(1))
    got = torch.autograd.grad((out.float() * weights).sum(), leaves)
    expected = pytorch_kernels.sparse_attention(q, k, v, sink, idx, positions, width ** -0.5, window, own)
    want = torch.autograd.grad((expected.float() * weights).sum(), leaves)
    assert out.dtype == q.dtype and relative_error(out, expected) < 1e-2
    assert all(relative_error(a, b) < 1e-2 for a, b in zip(got, want))


@each_kernel
@pytest.mark.parametrize("own", [False, True], ids=["", "own"])
def test_a_window_layer_s_attention_gives_the_pytorch_result(chosen, own):
    # a window layer's: no chosen rows, each query its last 128 tokens, or
    # with own the 127 before it and its own key and value (a loop KV pass)
    device = select_device()
    q, k, v, sink, positions = inputs(B=2, T=700, H=4, c=128, dtype=torch.bfloat16, device=device)
    sink = sink.detach().float().requires_grad_()
    own = own_inputs(2, 700, 128, dtype=torch.bfloat16, device=device) if own else None
    leaves = (q, k, v, sink, *(own or ()))
    idx = positions.new_empty((2, 700, 0))
    out = written(chosen.sparse_attention, q, k, v, sink, idx, positions, 128 ** -0.5, 128, own)
    weights = torch.randn(out.shape, device=device, generator=torch.Generator(device).manual_seed(1))
    got = torch.autograd.grad((out.float() * weights).sum(), leaves)
    expected = pytorch_kernels.sparse_attention(q, k, v, sink, idx, positions, 128 ** -0.5, 128, own)
    want = torch.autograd.grad((expected.float() * weights).sum(), leaves)
    assert relative_error(out, expected) < 1e-2
    assert all(relative_error(a, b) < 1e-2 for a, b in zip(got, want))


@each_kernel
def test_sparse_layers_that_read_one_choice_get_the_pytorch_gradients(chosen):
    # two sparse layers reading the same rows idx with their own queries
    # and sinks, as the sparse layers after one exact layer do: with 2
    # heads the kernels invert idx once for both backward passes
    # (pytorch_kernels.inverse), and the gradients of both outputs together
    # stay the reference's
    device = select_device()
    heads, width, T, top_k, window = 2, 128, 300, 16, 32
    q, k, v, sink, positions = inputs(B=2, T=T, H=heads, c=width, dtype=torch.bfloat16, device=device)
    q2 = (q.detach() * 0.5).flip(1).requires_grad_()
    sink = sink.detach().float().requires_grad_()
    sink2 = (sink.detach() - 1).requires_grad_()
    with torch.no_grad():
        _, idx = pytorch_kernels.exact_attention(q, k, v, positions, width ** -0.5, top_k, window)
    weights = torch.randn(q.shape, device=device, generator=torch.Generator(device).manual_seed(1))

    def gradients(form):
        first = written(form.sparse_attention, q, k, v, sink, idx, positions, width ** -0.5, window)
        second = written(form.sparse_attention, q2, k, v, sink2, idx, positions, width ** -0.5, window)
        return torch.autograd.grad(((first.float() + 2 * second.float()) * weights).sum(), (q, q2, k, v, sink, sink2))

    got, want = gradients(chosen), gradients(pytorch_kernels)
    assert all(relative_error(a, b) < 1e-2 for a, b in zip(got, want))


# -- which form runs --

def fake_kernels(fails):
    """A stand-in for a kernel module, whose kernels fail with fails."""
    def kernel(*_):
        raise fails
    return types.SimpleNamespace(NAME="Triton", exact_attention=kernel, sparse_attention=kernel)


def test_installed_kernels_that_cannot_work_stop_instead_of_falling_back(monkeypatch):
    # which form runs is decided once, Triton before TileLang;
    # TileLang installed without nvcc, or kernels that do not run on this GPU, are an error
    # with its reason, and neither TileLang nor Triton installed means
    # PyTorch. Stand-ins play the installed packages and an NVIDIA GPU
    # under Linux, whatever runs the test: neither the real import nor a GPU
    # is exercised
    gpu = torch.device("cuda")
    monkeypatch.setattr(dispatch, "_kernels", dispatch._UNDECIDED)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(dispatch, "_installed", lambda name: name == "tilelang")
    monkeypatch.setattr(dispatch, "nvcc", lambda: None)
    with pytest.raises(KernelUnavailable, match="nvcc"):
        kernels(gpu)

    monkeypatch.setattr(dispatch, "_installed", lambda name: True)  # both installed: Triton, the faster, is chosen
    monkeypatch.setitem(sys.modules, "wpt_model.triton_kernels", fake_kernels(RuntimeError("no image")))
    monkeypatch.delattr(wpt_model, "triton_kernels", raising=False)
    monkeypatch.setattr(dispatch, "_try", lambda chosen, device, loop_kv: chosen.exact_attention())
    with pytest.raises(KernelUnavailable, match="Triton kernels do not run on this GPU: RuntimeError: no image"):
        kernels(gpu)

    monkeypatch.setattr(dispatch, "_installed", lambda name: False)
    assert kernels(gpu) is None and kernels(torch.device("cpu")) is None


def test_named_kernels_that_cannot_work_stop_instead_of_another_form(monkeypatch):
    # a form a run names is the one that runs or the run
    # stops with the reason: kernels not installed, TileLang off an NVIDIA
    # GPU under Linux, kernels without a GPU; pytorch is PyTorch though
    # kernels are installed, and another form named once it is decided is
    # an error too. Stand-ins play the installed packages and the
    # machine, as above
    gpu = torch.device("cuda")
    monkeypatch.setattr(dispatch, "_kernels", dispatch._UNDECIDED)
    monkeypatch.setattr(dispatch, "_installed", lambda name: name == "tilelang")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(KernelUnavailable, match="Triton kernels were asked for, and triton is not installed"):
        kernels(gpu, "triton")
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(KernelUnavailable, match="TileLang kernels run on an NVIDIA GPU under Linux only"):
        kernels(gpu, "tilelang")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", None)  # an AMD GPU
    with pytest.raises(KernelUnavailable, match="TileLang kernels run on an NVIDIA GPU under Linux only"):
        kernels(gpu, "tilelang")
    with pytest.raises(KernelUnavailable, match="Triton kernels run on a GPU, and this process runs on cpu"):
        kernels(torch.device("cpu"), "triton")

    monkeypatch.setattr(dispatch, "_installed", lambda name: True)
    assert kernels(gpu, "pytorch") is None and kernels(torch.device("cpu"), "pytorch") is None
    with pytest.raises(KernelUnavailable, match="the attention's form is pytorch in this process"):
        kernels(gpu, "triton")


def test_a_loop_kv_model_with_the_tilelang_kernels_stops_with_the_reason(monkeypatch):
    # the TileLang kernels compute no own key and
    # value, so a loop KV model's attention that names them, or would get
    # them unnamed, stops before any form is decided, never switching to
    # another; once TileLang is decided, a loop KV call stops the same way.
    # Stand-ins play the installed packages and an NVIDIA GPU under Linux
    gpu = torch.device("cuda")
    monkeypatch.setattr(dispatch, "_kernels", dispatch._UNDECIDED)
    monkeypatch.setattr(dispatch, "_installed", lambda name: name == "tilelang")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(sys, "platform", "linux")
    refused = "TileLang kernels do not compute a loop KV model's passes after the first.*name triton or pytorch"
    for form in ("tilelang", None):
        with pytest.raises(KernelUnavailable, match=refused):
            kernels(gpu, form, loop_kv=True)
    assert dispatch._kernels is dispatch._UNDECIDED
    tilelang = fake_kernels(RuntimeError("not called"))
    monkeypatch.setattr(dispatch, "_kernels", tilelang)
    monkeypatch.setattr(dispatch, "_form", "tilelang")
    assert kernels(gpu) is tilelang
    with pytest.raises(KernelUnavailable, match=refused):
        kernels(gpu, loop_kv=True)


def test_a_forget_gate_s_call_goes_to_kernels_that_add_its_bias_and_else_to_the_pytorch_form(monkeypatch):
    # the decided kernels compute a gated call when they say so (FORGET, as Triton's), its c given to them in
    # FP32; kernels that do not (TileLang's) leave it to the PyTorch form, which gives the formula's result.
    # Stand-ins play the decided kernels, on the CPU
    q, k, v, sink, positions = inputs(T=30, N=50)
    forget = forget_sums(2, 50, 3).double()
    calls = []

    def recorded(name):
        def kernel(*args, **kwargs):
            calls.append((name, kwargs["forget"].dtype))
            return name
        return kernel

    taking = types.SimpleNamespace(NAME="Triton", FORGET=True, exact_attention=recorded("exact"),
                                   sparse_attention=recorded("sparse"))
    monkeypatch.setattr(dispatch, "kernels", lambda device, form=None, loop_kv=False: taking)
    assert dispatch.exact_attention(q, k, v, positions, 0.3, 5, 8, forget=forget) == "exact"
    assert dispatch.sparse_attention(q, k, v, sink, positions[..., None], positions, 0.3, 5, forget=forget) == "sparse"
    assert calls == [("exact", torch.float32), ("sparse", torch.float32)]

    monkeypatch.setattr(dispatch, "kernels", lambda device, form=None, loop_kv=False: fake_kernels(RuntimeError("no")))
    out, chosen = dispatch.exact_attention(q, k, v, positions, 0.3, 5, 8, forget=forget)
    expected, expected_chosen = exact_by_formula(q, k, v, positions, 0.3, 5, 8, forget=forget.float())
    assert torch.allclose(out, expected, atol=1e-5)
    assert [[set(row[row >= 0].tolist()) for row in query] for query in chosen] == expected_chosen


def test_a_softpick_call_goes_to_kernels_that_compute_it_and_else_to_its_pytorch_form(monkeypatch):
    # the decided kernels compute a Softpick call when they say so (SOFTPICK, as Triton's), told softpick and
    # given the forget gate's c in FP32; with a probe they do not compute, or kernels that do not compute
    # Softpick (TileLang's), softpick.py's form gives the result. Stand-ins play the decided kernels, on the CPU
    from wpt_model import softpick
    q, k, v, sink, positions = inputs(T=30, N=50)
    forget = forget_sums(2, 50, 3).double()
    calls = []

    def recorded(name):
        def kernel(*args, **kwargs):
            calls.append((name, kwargs["forget"].dtype, kwargs["softpick"]))
            return name
        return kernel

    taking = types.SimpleNamespace(NAME="Triton", FORGET=True, SOFTPICK=True, exact_attention=recorded("exact"),
                                   sparse_attention=recorded("sparse"))
    monkeypatch.setattr(dispatch, "kernels", lambda device, form=None, loop_kv=False: taking)
    assert dispatch.exact_attention(q, k, v, positions, 0.3, 5, 8, forget=forget, softpick=True) == "exact"
    idx = positions[..., None]
    assert dispatch.sparse_attention(q, k, v, sink, idx, positions, 0.3, 5, forget=forget, softpick=True) == "sparse"
    assert calls == [("exact", torch.float32, True), ("sparse", torch.float32, True)]

    probe = probes(2, 30, 3, 16)
    out = dispatch.sparse_attention(q, k, v, sink, idx, positions, 0.3, 5, probe=probe, softpick=True)
    expected = softpick.sparse_attention(q, k, v, sink, idx, positions.expand(2, -1), 0.3, 5, probe=probe)
    assert len(calls) == 2 and torch.allclose(out, expected, atol=1e-6)

    monkeypatch.setattr(dispatch, "kernels", lambda device, form=None, loop_kv=False: fake_kernels(RuntimeError("no")))
    out, chosen = dispatch.exact_attention(q, k, v, positions, 0.3, 5, 8, forget=forget, softpick=True)
    expected, expected_chosen = softpick.exact_attention(q, k, v, positions.expand(2, -1), 0.3, 5, 8,
                                                         forget=forget.float())
    assert torch.allclose(out, expected, atol=1e-6) and torch.equal(chosen, expected_chosen)


def test_a_parallax_call_goes_to_kernels_that_compute_its_probe_and_else_to_the_pytorch_form(monkeypatch):
    # the decided kernels compute a probed call when they say so (PROBE, as Triton's), given the probes in the
    # compute dtype, with the forget gate and Softpick too; kernels that do not (TileLang's) leave it to the
    # PyTorch form. Stand-ins play the decided kernels, on the CPU
    q, k, v, sink, positions = inputs(T=30, N=50)
    forget, probe = forget_sums(2, 50, 3), probes(2, 30, 3, 16).double()
    calls = []

    def recorded(name):
        def kernel(*args, **kwargs):
            calls.append((name, kwargs["probe"].dtype, "forget" in kwargs, kwargs.get("softpick", False)))
            return name
        return kernel

    taking = types.SimpleNamespace(NAME="Triton", FORGET=True, SOFTPICK=True, PROBE=True,
                                   exact_attention=recorded("exact"), sparse_attention=recorded("sparse"))
    monkeypatch.setattr(dispatch, "kernels", lambda device, form=None, loop_kv=False: taking)
    idx = positions[..., None]
    assert dispatch.exact_attention(q, k, v, positions, 0.3, 5, 8, probe=probe) == "exact"
    assert dispatch.sparse_attention(q, k, v, sink, idx, positions, 0.3, 5, probe=probe, forget=forget,
                                     softpick=True) == "sparse"
    assert calls == [("exact", torch.float32, False, False), ("sparse", torch.float32, True, True)]


    monkeypatch.setattr(dispatch, "kernels", lambda device, form=None, loop_kv=False: fake_kernels(RuntimeError("no")))
    out = dispatch.sparse_attention(q, k, v, sink, idx, positions, 0.3, 5, probe=probe)
    expected = pytorch_kernels.sparse_attention(q, k, v, sink, idx, positions.expand(2, -1), 0.3, 5,
                                                probe=probe.float())
    assert torch.allclose(out, expected, atol=1e-6)
