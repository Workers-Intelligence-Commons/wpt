"""The three kinds of attention layer against
HySparse2's formulas, one token at a time."""

import copy
import importlib
import importlib.util
import sys

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model import attention
from wpt_model import kernels as dispatch
from wpt_model.kernels import nvcc
from wpt_utils.device import select_device
from wpt_model.attention import ROPE_DIMS, WINDOW, ExactAttention, SparseAttention, WindowAttention
from wpt_model.sequence import WHOLE

CONFIG = ModelConfig(vocab_size=50, block_size=300, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=32,
                     attention_heads=4, attention_head_dim=64 + 16, n_experts=4, top_k=2, expert_width=8,
                     latent_width=8, shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4,
                     engram_table_size=31, residual_groups=3)


def rms(x, weight):
    return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() * weight


def rope(x, position):
    """Rotary encoding of the last ROPE_DIMS dimensions of x (..., d), in
    adjacent pairs, base 10000, at position."""
    rest, turning = x[..., :-ROPE_DIMS], x[..., -ROPE_DIMS:]
    pairs = torch.arange(ROPE_DIMS // 2, dtype=torch.float32)
    angle = position / 10000 ** (2 * pairs / ROPE_DIMS)
    even, odd = turning[..., 0::2], turning[..., 1::2]
    turned = torch.stack([even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos()], -1)
    return torch.cat([rest, turned.flatten(-2)], -1)


def heads(layer, x):
    """Each query head of one token, normalized: (H, c)."""
    return rms((layer.q.weight @ x).view(layer.heads, layer.head_dim), layer.q_norm.weight)


def key(layer, x):
    return rms(layer.k.weight @ x, layer.k_norm.weight)


def attend(q, keys, values, sink, scale):
    """softmax over the keys, each head's sink in the denominator (none when sink is None)."""
    z = (q @ keys.T) * scale
    denominator = z.exp().sum(-1) + (0 if sink is None else sink.exp())
    return (z.exp() / denominator[:, None]) @ values


def gated_output(layer, o, x):
    return layer.out.weight @ (o.flatten() * torch.sigmoid(layer.gate.weight @ x))


def randomized(layer):
    """The layer with its sinks and norms away from their starting values, so they count."""
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if name == "sink" or name.endswith("norm.weight"):
                p.normal_(mean=1 if name.endswith("norm.weight") else 0, std=0.5)
    return layer


@pytest.mark.parametrize("start", ["plain", "poisson"])
def test_a_window_layer_gives_the_formula_s_result(start):
    # QK-norm, rotary encoding of the last 64 dimensions of each query and
    # key, the last 128 tokens, a sink per head and a sigmoid gate; 300
    # tokens, so the window crosses its blocks of 128. Under the poisson
    # start, the biases are added to those 64 dimensions before they turn
    torch.manual_seed(0)
    layer = randomized(WindowAttention(ModelConfig(**{**CONFIG.__dict__, "attention_start": start})))
    x = torch.randn(1, 300, CONFIG.d_model)
    scale = layer.head_dim ** -0.5
    rest = layer.head_dim - ROPE_DIMS
    k_bias, q_bias = ((0, 0) if start == "plain" else
                      (torch.cat([torch.zeros(rest), layer.k_bias]), torch.cat([torch.zeros(layer.heads, rest), layer.q_bias], -1)))
    keys = torch.stack([rope(key(layer, x[0, t]) + k_bias, t) for t in range(300)])
    values = (layer.v.weight @ x[0].T).T
    expected = []
    for t in range(300):
        seen = slice(max(0, t - WINDOW + 1), t + 1)
        o = attend(rope(heads(layer, x[0, t]) + q_bias, t), keys[seen], values[seen], layer.sink, scale)
        expected.append(gated_output(layer, o, x[0, t]))
    with torch.no_grad():
        assert torch.allclose(layer(x)[0], torch.stack(expected), atol=1e-5)


def test_a_window_layer_reading_one_new_token_per_row_computes_no_block_of_padded_queries():
    # generation reads one new token per row:
    # the window attention of 256 rows then holds at most a few copies of
    # the keys it reads at once, never the scores of a block of WINDOW
    # queries, 12.8 times those keys at these heads
    from torch.profiler import ProfilerActivity, profile

    rows, H, c = 256, CONFIG.attention_heads, CONFIG.attention_head_dim
    torch.manual_seed(0)
    q, table = torch.randn(rows, 1, H, c), torch.randn(rows, WINDOW, c)
    positions = 500 + torch.arange(rows)[:, None]
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as run:
        attention.window_attention(q, table, table, torch.zeros(H), positions, c ** -0.5)
    largest = max(event.cpu_memory_usage for event in run.events())
    assert largest <= 3 * table.nbytes


def gpu_form(name):
    """The kernel module of form name (kernels.FORMS) if it runs on this GPU, else skips the test."""
    device = select_device()
    if device.type != "cuda":
        pytest.skip("needs a GPU")
    if name == "tilelang" and not (sys.platform == "linux" and torch.version.cuda and nvcc()
                                   and importlib.util.find_spec("tilelang")):
        pytest.skip("TileLang runs on an NVIDIA GPU under Linux with nvcc")
    try:
        return importlib.import_module(f"wpt_model.{name}_kernels")
    except ImportError as error:
        pytest.skip(f"{name} does not import: {error}")


@pytest.mark.parametrize("loop_kv", [False, True], ids=["", "loop_kv"])
@pytest.mark.parametrize("form", ["tilelang", "triton"])
def test_a_window_layer_through_the_kernels_is_as_close_to_the_exact_result_as_its_pytorch_form(monkeypatch, form,
                                                                                                 loop_kv):
    # a window layer on a GPU runs as sparse attention with no chosen rows, through either GPU form: a whole
    # pass of 300 tokens and the same text as two segments (the second reading the 127 entries before it),
    # in BF16 under autocast, at the head width 80 of CONFIG; against the layer in FP64, its output and every
    # gradient are within twice the distance of its PyTorch form under the same autocast, plus 1e-3 of the
    # norm: the rounding that form makes. With loop_kv, a loop KV pass after the first: the Memory's keys and
    # values of the tokens before, made of another input, and the layer's own at each token
    module = gpu_form(form)
    if loop_kv and form not in dispatch.LOOP_KV:
        pytest.skip(f"the {module.NAME} kernels compute no loop KV pass (kernels.LOOP_KV)")
    device = select_device()
    monkeypatch.setattr(attention, "kernels", lambda device, form=None, loop_kv=False: module)
    monkeypatch.setattr(dispatch, "kernels", lambda device, form=None, loop_kv=False: module)
    torch.manual_seed(0)
    config = ModelConfig(**{**CONFIG.__dict__, "loops": 1, "loop_kv": True}) if loop_kv else CONFIG
    layer = randomized(WindowAttention(config)).to(device)
    x = torch.randn(2, 384, CONFIG.d_model, device=device)
    memory = torch.randn(2, 384, CONFIG.d_model, device=device) if loop_kv else None
    direction = torch.randn(2, 384, CONFIG.d_model, device=device)

    def run(model, dtype, segments):
        model.zero_grad()
        inputs = x.to(dtype).requires_grad_()
        made = None if memory is None else memory.to(dtype).requires_grad_()

        def part(start, end, place):
            return model(inputs[:, start:end], place, None if made is None else made[:, start:end])

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype != torch.float64):
            if segments:
                first = WPT.carried(0, {})
                head = part(0, 256, first)
                out = torch.cat([head, part(256, 384, WPT.carried(256, first.passed))], 1)
            else:
                out = part(0, 384, WHOLE)
        (out.double() * direction.double()).sum().backward()
        return [out.detach().double(), inputs.grad.double(), *([] if made is None else [made.grad.double()]),
                *(p.grad.double() for p in model.parameters())]

    def pytorch_form(*args):
        with monkeypatch.context() as patched:
            patched.setattr(attention, "kernels", lambda device, form=None, loop_kv=False: None)
            return run(*args)

    exact = pytorch_form(copy.deepcopy(layer).double(), torch.float64, False)
    for segments in (False, True):
        fused = run(layer, torch.float32, segments)
        plain = pytorch_form(layer, torch.float32, segments)
        for got, pytorch, reference in zip(fused, plain, exact):
            gap = float((got - reference).norm() / reference.norm())
            assert gap <= 2 * float((pytorch - reference).norm() / reference.norm()) + 1e-3


def test_exact_and_sparse_layers_give_the_formula_s_result(monkeypatch):
    # the exact layer: QK-norm, no position encoding, every token up to
    # itself, keys and values from the input it is given (here another
    # than its queries', as in the second half); it picks for each query
    # the tokens it weighs most (the largest weight over its heads) among
    # those at least the window back. The sparse layer reads, through its
    # own queries, those tokens and its window, with a sink and a gate.
    # A window of 8 and 4 picks, so that 40 tokens exercise the choice
    monkeypatch.setattr(attention, "WINDOW", 8)
    monkeypatch.setattr(attention, "TOP_K", 4)
    torch.manual_seed(0)
    exact, sparse = ExactAttention(CONFIG), randomized(SparseAttention(CONFIG))
    x, source, later = (torch.randn(1, 40, CONFIG.d_model) for _ in range(3))
    scale = exact.head_dim ** -0.5
    keys = torch.stack([key(exact, source[0, t]) for t in range(40)])
    values = (exact.v.weight @ source[0].T).T
    expected_exact, expected_sparse = [], []
    for t in range(40):
        q = heads(exact, x[0, t])
        expected_exact.append(exact.out.weight @ attend(q, keys[:t + 1], values[:t + 1], None, scale).flatten())
        weights = torch.softmax((q @ keys[:t + 1].T) * scale, -1).amax(0)
        far = weights[:max(0, t + 1 - 8)]
        rows = set(far.topk(min(4, len(far))).indices.tolist()) | set(range(max(0, t - 7), t + 1))
        rows = sorted(rows)
        o = attend(heads(sparse, later[0, t]), keys[rows], values[rows], sparse.sink, scale)
        expected_sparse.append(gated_output(sparse, o, later[0, t]))
    with torch.no_grad():
        out, handoff = exact(x, source)
        assert torch.allclose(out[0], torch.stack(expected_exact), atol=1e-5)
        assert torch.allclose(sparse(later, handoff)[0], torch.stack(expected_sparse), atol=1e-5)


def test_the_layers_follow_the_layout_numbers():
    # window layers on each side of an exact layer, then groups of one
    # exact layer and its sparse layers
    config = ModelConfig(**{**CONFIG.__dict__, "window_layers": 2, "sparse_groups": 2, "sparse_layers": 3,
                            "residual_groups": 3})
    kinds = [type(layer.attention) for layer in WPT(config).layers]
    window, exact, sparse = WindowAttention, ExactAttention, SparseAttention
    assert kinds == [window, window, exact, window, window, exact, sparse, sparse, sparse, exact, sparse, sparse,
                     sparse]
    assert config.n_layer == 13 and config.first_half == 5


def test_only_an_exact_layer_sparse_layers_follow_picks_tokens(monkeypatch):
    # the first half's exact layer hands its choice to no sparse layer
    monkeypatch.setattr(attention, "WINDOW", 8)
    model = WPT(CONFIG)
    first, second = [layer.attention for layer in model.layers if isinstance(layer.attention, ExactAttention)]
    x = torch.randn(1, 40, CONFIG.d_model)
    with torch.no_grad():
        assert first(x, x)[1][2].shape[-1] == 0
        assert second(x, x)[1][2].shape[-1] == 40 - 8


def test_the_second_half_reads_the_first_half_s_output_for_its_keys_and_values():
    # changing a second-half exact layer's own input, its queries' input,
    # leaves the keys and values it hands on as they were: they come from
    # the first half's output
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**CONFIG.__dict__, "sparse_groups": 2})).eval()
    handed = []
    second = model.layers[CONFIG.first_half + CONFIG.sparse_layers + 1]  # the exact layer of the second group
    assert isinstance(second.attention, ExactAttention)
    second.attention.register_forward_hook(lambda module, args, out: handed.append(out[1][:2]))
    ids = torch.randint(50, (1, 20), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        model(ids)
        torch.nn.init.normal_(model.layers[CONFIG.first_half + 1].experts_norm.weight)  # changes later inputs only
        model(ids)
    (k1, v1), (k2, v2) = handed
    assert torch.equal(k1, k2) and torch.equal(v1, v2)


def test_the_mtp_block_sees_only_the_last_128_tokens():
    # its attention is a window layer's: a change at position 10 reaches
    # positions 10 .. 137 and no other
    torch.manual_seed(0)
    mtp = WPT(CONFIG).mtp.eval()
    hidden, following = torch.randn(1, 300, CONFIG.d_model), torch.randn(1, 300, CONFIG.d_model)
    changed = hidden.clone()
    changed[:, 10] += 1
    with torch.no_grad():
        before, after = mtp(hidden, following), mtp(changed, following)
    differs = (before - after).abs().amax(-1)[0] > 1e-5
    assert differs[10:10 + WINDOW].all() and not differs[:10].any() and not differs[10 + WINDOW:].any()


@pytest.mark.parametrize("bad", [{"attention_head_dim": 32}, {"attention_head_dim": 65}, {"sparse_groups": 0},
                                 {"attention_start": "rope"}, {"attention_start": "poisson", "differential": True}])
def test_a_config_the_layers_cannot_have_is_refused(bad):
    # a window layer rotates 64 dimensions in pairs, and the second half
    # holds at least one group
    with pytest.raises(ValueError, match="model config"):
        ModelConfig(**{**CONFIG.__dict__, **bad})


def lookbacks(layer, T=300):
    """How far back each head of a window layer whose query and key
    projections are zero reads from token T - 1 at its median weight, its
    scores then made of the rotary biases alone: (H,)."""
    with torch.no_grad():
        for product in (layer.q, layer.k):
            product.weight.zero_()
        x, positions = torch.randn(1, T, CONFIG.d_model), torch.arange(T)
        q = layer.queries(x, positions)[0, -1]
        k = layer.entries(x, positions)[0, -WINDOW:, :layer.head_dim]
        p = torch.softmax(q @ k.T * layer.head_dim ** -0.5, -1)
    return (p.flip(-1).cumsum(-1) < 0.5).sum(-1)


def test_the_poisson_start_gives_each_head_its_own_lookback_and_shrinks_the_sharp_heads_output():
    # arXiv 2612.12933: biases alone make head h read a kernel of median lookback about 10000^(h/H) tokens, within
    # the window (1, 10, 100, 1000 for 4 heads), where the plain start reads every token alike (median 63 of 128);
    # gamma_h shrinks head h's slice of the output projection, the sharp heads' below 1, the wide heads' not at all,
    # and nothing else of the layer changes
    config = ModelConfig(**{**CONFIG.__dict__, "attention_start": "poisson"})
    torch.manual_seed(0)
    plain = WindowAttention(CONFIG)
    torch.manual_seed(0)
    poisson = WindowAttention(config)
    _, _, gamma = attention.poisson_start(config.attention_heads, config.attention_head_dim, config.block_size)
    c = config.attention_head_dim
    assert torch.equal(poisson.out.weight, plain.out.weight * gamma.repeat_interleave(c))
    assert gamma[0] < gamma[1] < 1 and torch.equal(gamma[2:], torch.ones(2))
    assert all(torch.equal(p, poisson.state_dict()[name]) for name, p in plain.state_dict().items()
               if name != "out.weight")
    assert set(poisson.state_dict()) - set(plain.state_dict()) == {"q_bias", "k_bias"}
    found = lookbacks(poisson)
    assert found[0] <= 1 and 5 <= found[1] <= 15 and found[2] >= 40 and (found[1:] > found[:-1]).all(), found
    assert (lookbacks(plain) == WINDOW // 2 - 1).all()
