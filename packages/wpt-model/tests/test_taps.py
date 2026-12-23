import inspect
from pathlib import Path

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model import attention, attention_taps, pytorch_kernels, taps
from wpt_model.taps import listening, tap

TINY = dict(vocab_size=50, block_size=256, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3, hash_layers=1)
EVERY_KIND = ["window", "exact", "sparse"]


@pytest.fixture
def few_chosen(monkeypatch):
    """Exact layers pick 16 tokens instead of 1,024, so that the sparse layers read chosen rows and a window."""
    monkeypatch.setattr(attention, "TOP_K", 16)


def built(**changes):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**TINY, **changes})).eval()


def ids(length=200, rows=2):
    return torch.randint(50, (rows, length), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("changes", [{}, {"forget_gate": EVERY_KIND}, {"parallax": EVERY_KIND},
                                     {"softpick": True, "parallax": EVERY_KIND, "forget_gate": EVERY_KIND},
                                     {"residual_streams": 4, "residual_groups": 10}, {"differential": True},
                                     {"loops": 1, "loop_kv": True}])
def test_listening_hears_every_layer_and_changes_nothing_the_model_computes(few_chosen, changes):
    # the taps' contract: each kind of layer offers its taps when listened to,
    # and the scores are the same bits with every tap open as with none
    model = built(**changes)
    tokens = ids()
    with torch.no_grad():
        plain = model(tokens)
        with listening(model) as heard:
            listened = model(tokens)
    assert torch.equal(plain, listened)
    for number in range(len(model.layers)):
        assert f"layers.{number}.attention.entropy" in heard
        assert f"layers.{number}.hidden" in heard
    assert "hidden" in heard and "layers.1.engram.ratio" in heard
    assert "layers.2.experts.scores" in heard and "layers.0.experts.choices" in heard
    assert ("layers.0.attention.forget.gate" in heard) == ("forget_gate" in changes)
    assert ("layers.0.attention.parallax" in heard) == ("parallax" in changes)
    assert ("residuals.gates.0.gate" in heard) == ("residual_streams" in changes)
    entropy, rows = heard["layers.4.attention.entropy"][0], heard["layers.4.attention.rows"][0]
    assert entropy.shape == (2, 200, 2) and rows.shape == (2, 200)
    assert bool((entropy >= -1e-5).all()) and bool((entropy <= rows[..., None].float().log() + 1e-4).all())
    weights, sink = heard["layers.4.attention.weights"][0], heard.get("layers.4.attention.sink")
    assert weights.shape[:3] == (2, 200, 2) and weights.shape[3] >= 200
    if "softpick" not in changes:  # the table's rows and the sink share the softmax's whole weight
        summed = weights.sum(-1) + (0 if sink is None else sink[0])
        assert torch.allclose(summed, torch.ones_like(summed), atol=1e-5)


def test_listening_keeps_the_taps_its_patterns_name_and_opens_once():
    model = built()
    with torch.no_grad(), listening(model, "layers.0.*") as heard:
        model(ids(20))
    assert heard and all(name.startswith("layers.0.") for name in heard)
    with listening(model):
        with pytest.raises(RuntimeError, match="one at a time"):
            with listening(model):
                pass
    tap(model, "hidden", torch.zeros(1))  # no listening open: nothing to keep, nothing raised


def entropies(z, sink=None):
    """Each query head's entropy of the softmax over the scores z (..., H, Q, K), -inf where not read, and a sink."""
    if sink is not None:
        z = torch.cat([z, sink.float()[:, None, None].expand_as(z[..., :1])], -1)
    p = z.softmax(-1)
    return -torch.where(p > 0, p * p.log(), 0.0).sum(-1)


def test_the_entropy_taps_are_those_of_the_weights_the_layers_read(monkeypatch):
    # the taps recompute the weights (attention_taps.py): they must be the
    # ones the layer's own form computes, the forget gate's bias included.
    # The window layers' are read inside dense_attention, the exact layers'
    # inside the PyTorch form's scores; 100 tokens: one block of a window
    model = built(forget_gate=EVERY_KIND)
    window_layer, exact_layer = model.layers[0].attention, model.layers[1].attention
    seen = {}
    dense = attention.dense_attention

    def kept_dense(q, k, v, sink, visible, scale, own=None, probe=None, bias=None, **options):
        z = torch.einsum("...qhc,...kc->...hqk", q, k).float() * scale + bias
        seen.setdefault("window", entropies(z.masked_fill(~visible[..., None, :, :], float("-inf")), sink))
        return dense(q, k, v, sink, visible, scale, own, probe, bias, **options)

    biased = pytorch_kernels._forget_bias

    def kept_bias(z, cq, ck, part, rows):
        found = biased(z, cq, ck, part, rows)
        seen.setdefault("exact", entropies(found.transpose(1, 2)))
        return found

    monkeypatch.setattr(attention, "dense_attention", kept_dense)
    monkeypatch.setattr(pytorch_kernels, "_forget_bias", kept_bias)
    with torch.no_grad(), listening(model, "layers.0.attention.entropy", "layers.1.attention.entropy") as heard:
        model(ids(100))
    assert window_layer is not exact_layer
    for kind, number in (("window", 0), ("exact", 1)):
        tapped = heard[f"layers.{number}.attention.entropy"][0].transpose(1, 2)  # (B, H, T)
        assert torch.allclose(tapped, seen[kind], atol=1e-5), kind


def capture(graphs):
    def backend(module, inputs):
        graphs.append(module.graph)
        return module.forward
    return backend


def tap_lines():
    """(file, line) of every line of the model's code that calls a tap, and attention_taps.py itself."""
    found = set()
    for path in Path(attention.__file__).parent.glob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "tap(" in line or "wanted(" in line:
                found.add((str(path), number))
    return found


def from_taps(graph, lines):
    """The graph's nodes whose code is a tap's, by the stack trace torch.compile keeps."""
    taps_file = inspect.getsourcefile(attention_taps)
    found = []
    for node in graph.nodes:
        trace = node.meta.get("stack_trace") or ""
        for line in trace.splitlines():
            line = line.strip()
            if line.startswith("File ") and (taps_file in line or any(
                    f'"{file}", line {number},' in line for file, number in lines)):
                found.append(node)
    return found


def test_a_compiled_pass_holds_no_tap_when_none_listens():
    # the taps cost nothing in a compiled training pass: torch.compile keeps
    # none of their work in the graph while no listening is open, and does
    # keep it when one is (which shows the check sees it)
    torch._dynamo.reset()
    model = built(forget_gate=EVERY_KIND).train()
    layer = model.layers[1]  # an exact layer with Engram: its gate, its entropy, its hidden state, Engram's ratio
    h = torch.randn(2, 64, 16, requires_grad=True)
    canonical = model._canonical(ids(64))
    lines = tap_lines()
    graphs = []
    torch.compile(layer.attend, backend=capture(graphs))(h, canonical)
    assert graphs and not any(from_taps(graph, lines) for graph in graphs)
    graphs.clear()
    with listening(model):
        torch.compile(layer.attend, backend=capture(graphs))(h, canonical)
    assert any(from_taps(graph, lines) for graph in graphs)
    torch._dynamo.reset()
    assert taps._open is None


@pytest.mark.parametrize("changes", [{}, {"loop_message": 4, "loop_reads": 4},
                                     {"loop_message": 4, "loop_anchor": True},
                                     {"residual_streams": 2, "loop_streams": True, "loop_message": 4}])
def test_a_looped_model_offers_its_pass_taps_once_per_pass_and_the_coda_s_own_once(changes):
    # 1 layer, then 2 looped 3 times, then 2: the pass taps tell passes apart,
    # each loop gate offers one value per pass after the first, and the coda
    # run again for pass_read offers none of its own taps
    model = built(**{"loops": 2, "loop_from": 1, "loop_layers": 2, "residual_groups": 10, **changes})
    tokens = ids(20)
    with torch.no_grad():
        plain = model(tokens)
        with listening(model) as heard:
            listened = model(tokens)
    assert torch.equal(plain, listened)
    assert [len(heard[name]) for name in ("pass_in", "pass_out", "pass_read")] == [3, 3, 3]
    assert torch.equal(heard["pass_read"][-1], heard["hidden"][0])
    streamed = (2,) if "loop_streams" in changes else ()
    assert heard["pass_out"][0].shape == streamed + (2, 20, 16) and heard["pass_read"][0].shape == (2, 20, 16)
    assert len(heard["layers.4.hidden"]) == 1  # the coda's, once: the last pass's
    gates = [name for name in heard if name.endswith(".kept")]
    assert sum(len(heard[name]) for name in gates if name.startswith("loop_gates.")) == 2 * ("loop_message" in changes)
    reads = [name for name in gates if name.startswith("loop_reads.")]
    assert len(reads) == 4 * ("loop_reads" in changes) and all(len(heard[name]) == 2 for name in reads)


def test_unheard_keeps_no_tap_and_the_listening_hears_again_after():
    model = built()
    with listening(model) as heard:
        with taps.unheard():
            tap(model, "hidden", torch.zeros(1))
        assert not heard
        tap(model, "hidden", torch.zeros(1))
    assert len(heard["hidden"]) == 1
