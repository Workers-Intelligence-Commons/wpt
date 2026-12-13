"""scripts/expert_starvation.py: each layer's routed experts' norms and usage, and its attention's mean distance,
of a model reading a few texts."""

import importlib.util
from pathlib import Path

import torch

from wpt_model import WPT, ModelConfig
from wpt_model.attention import WINDOW

ROOT = Path(__file__).resolve().parents[4]
TINY = dict(vocab_size=50, block_size=300, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3, hash_layers=1)


def script():
    spec = importlib.util.spec_from_file_location("expert_starvation", ROOT / "scripts" / "expert_starvation.py")
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def test_a_fresh_model_s_experts_are_at_their_start_and_used_and_its_window_heads_read_nearer_with_the_poisson_start():
    # at the start, every expert's norm is near the one it was drawn at; every routed layer uses each of its experts;
    # window layers whose queries and keys are zero read every token of the window alike
    # with their sink, nearer with the poisson start's biases
    measure, texts = script().measure, [torch.randint(50, (300,), generator=torch.Generator().manual_seed(n)).tolist()
                                        for n in range(2)]
    found = {}
    for start in ("plain", "poisson"):
        torch.manual_seed(0)
        model = WPT(ModelConfig(**TINY, attention_start=start)).eval()
        with torch.no_grad():
            for layer in model.layers:
                if layer.kind == "window":
                    layer.attention.q.weight.zero_()
                    layer.attention.k.weight.zero_()
        found[start] = rows = measure(model, texts)
        assert [row["layer"] for row in rows] == [1, 2, 3, 4, 5]
        assert all(0.8 < row["norm_over_start"]["median"] < 1.2 for row in rows)
        assert [row["hashed"] for row in rows] == [True, False, False, False, False]
        assert all(row["usage"]["never_chosen"] == 0 for row in rows[1:])
        assert all(row["attention"]["sink_share"] is None for row in rows if row["kind"] == "exact")
    # query t reads n = min(t + 1, WINDOW) keys at weight 1 / (n + 1) each, the sink at 0 taking the rest: the
    # distances' mean (n - 1) / 2, weighed by n / (n + 1)
    reads = [min(t + 1, WINDOW) for t in range(300)]
    uniform = sum(n / (n + 1) * (n - 1) / 2 for n in reads) / sum(n / (n + 1) for n in reads)
    for plain, poisson in zip(found["plain"], found["poisson"]):
        if plain["kind"] == "window":
            assert abs(plain["attention"]["mean_distance"] - uniform) < 1e-3
            assert poisson["attention"]["mean_distance"] < uniform / 2
