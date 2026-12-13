"""The parametrization (transfer.py): "standard" changes nothing, and
"complete" scales each kind of parameter's start, rate, weight decay and
epsilon, the output head's input and each sublayer's output, by its rule."""

import math

import pytest
import torch

from wpt_model import WPT, ModelConfig, NorMuonAdamW
from wpt_model.attention import poisson_start
from wpt_model.config import TRANSFER
from wpt_model.residuals import Residuals

TINY = dict(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=32,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3, hash_layers=1)


def built(**settings):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**TINY, **settings}))


def test_standard_describes_starts_and_scales_the_model_as_before_the_parametrization_existed():
    model, named = built(), built(parametrization="standard")
    assert not set(TRANSFER) & set(named.config.numbers())
    assert named.optimizer_scales() is None
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), named.state_dict().values()))


def test_the_settings_of_complete_are_refused_under_standard_and_an_unknown_parametrization_too():
    with pytest.raises(ValueError, match="base_width is read only under parametrization complete"):
        ModelConfig(**{**TINY, "base_width": 64})
    with pytest.raises(ValueError, match="depth_scale is read only under parametrization complete"):
        ModelConfig(**{**TINY, "depth_scale": "branch"})
    with pytest.raises(ValueError, match="parametrization 'mup'"):
        ModelConfig(**{**TINY, "parametrization": "mup"})
    complete = ModelConfig(**{**TINY, "parametrization": "complete", "base_width": 16})
    assert complete.numbers()["parametrization"] == "complete" and complete.numbers()["base_width"] == 16


LOGLINEAR = {"delta_layers": [1], "loglinear_layers": [1], "loglinear_mode": "bilateral"}
# a log-linear layer's projections to its few numbers per head, which read the width as a router does
LEVEL_WEIGHTS = tuple(f"attention.{name}.weight" for name in ("level", "origin_level", "write", "route"))


@pytest.mark.parametrize("exponent,layers", [(0.0, {}), (-0.5, {}), (0.0, LOGLINEAR)])
def test_complete_scales_each_kind_of_parameter_by_its_rule(exponent, layers):
    # twice the base width: m_N = 2
    standard = built(**layers)
    complete = built(parametrization="complete", base_width=16, table_rate_exponent=exponent, **layers)
    m = 2.0
    scales, before = complete.optimizer_scales(), dict(standard.named_parameters())
    seen = set()
    for name, p, role, _ in complete.optimizer_roles():
        start, scale = p / before[name], scales[id(p)]
        if name.endswith(("router.weight", "depth.weight", *LEVEL_WEIGHTS)):
            kind, expected = "router", (m ** -0.5, (1 / m, 1.0, 1 / m))
        elif name.endswith(".query"):
            kind, expected = "mix", (1.0, (1 / m, 1.0, 1 / m))
        elif name in ("head.weight", "embedding.weight"):
            kind, expected = "vocabulary", (1.0, (m ** exponent, 1.0, 1 / m))
        elif role == "table":
            kind, expected = "table", (1.0, (m ** exponent, 1.0, 1 / m))
        elif role == "matrix":
            kind, expected = "matrix", (min(1.0, math.sqrt(p.shape[-2] / p.shape[-1])), (m ** -0.5, m, 1.0))
        else:
            kind, expected = "vector", (1.0, (1.0, 1.0, 1 / m))
        seen.add(kind)
        drawn = before[name] != 0  # a start of zero stays zero
        assert torch.allclose(start[drawn], torch.full_like(start[drawn], expected[0])), name
        assert scale == pytest.approx(expected[1]), name
    assert seen == {"router", "mix", "vocabulary", "table", "matrix", "vector"}
    optimizer = NorMuonAdamW(complete.optimizer_roles(), 0.01, 0.1, table_lr_factor=5.0, scales=scales)
    for group in optimizer.param_groups:
        for p in group["params"]:
            rate, decay, eps = scales[id(p)]
            factor = 5.0 if any(p is q for _, q, role, _ in complete.optimizer_roles() if role == "table") else 1.0
            assert group["lr"] == pytest.approx(0.01 * factor * rate)
            assert group["weight_decay"] == pytest.approx((0.0 if factor == 5.0 else 0.1) * decay)
            if not group["muon"]:
                assert group["eps"] == pytest.approx(1e-8 * eps)


def test_complete_s_output_head_reads_its_input_over_the_width_ratio():
    standard, complete = built(), built(parametrization="complete", base_width=16, base_depth=5)
    complete.load_state_dict(standard.state_dict())
    read = {}
    for key, model in (("standard", standard), ("complete", complete)):
        model.head.register_forward_hook(lambda m, i, out, key=key: read.setdefault(key, i[0]))
        model(torch.randint(0, 50, (2, 16), generator=torch.Generator().manual_seed(1)))
    assert torch.allclose(read["complete"], read["standard"] / 2, atol=1e-6)


def test_the_branch_multiplier_is_the_base_depth_over_the_depth_or_nothing_without_a_depth_scale():
    for depth_scale, branch in (("branch", 2.0), ("none", 1.0)):
        model = built(parametrization="complete", base_width=32, base_depth=10, depth_scale=depth_scale)
        assert model.config.n_layer == 5 and model.residuals.branch == branch


def test_each_sublayer_s_output_joins_the_sources_times_the_branch_multiplier():
    residuals = Residuals(8, 2, groups=2, branch=0.25)
    embedding, out = torch.randn(1, 3, 8), torch.randn(1, 3, 8)
    sources = residuals.start(embedding)
    sources.output(0, out)
    assert torch.allclose(sources.values[1].float(), 0.25 * out)


def test_a_tied_table_under_complete_gives_an_embedding_whose_size_does_not_depend_on_the_width():
    for width in (32, 64):
        model = built(parametrization="complete", base_width=16, tied_tables=True, d_model=width)
        assert model.embedding.scale == pytest.approx(48 ** 0.5)
        assert model.head.weight.std().item() == pytest.approx(48 ** -0.5, rel=0.05)
        rate, _, _ = model.optimizer_scales()[id(model.head.weight)]
        assert rate == 1.0
    assert built(tied_tables=True).embedding.scale == pytest.approx(96 ** 0.5)  # standard: the model's own width


@pytest.mark.parametrize("parametrization", ["standard", "complete"])
def test_the_rotary_biases_of_the_poisson_start_take_no_weight_decay_and_keep_their_start(parametrization):
    # arXiv 2612.12933 trains them with no weight decay; every other parameter keeps its rule, and their start
    # does not depend on the width
    complete = {} if parametrization == "standard" else {"base_width": 16}
    model = built(parametrization=parametrization, attention_start="poisson", **complete)
    other = built(parametrization=parametrization, **complete)
    scales, theirs = model.optimizer_scales(), other.optimizer_scales()
    rules = {name: scales[id(p)] for name, p, _, _ in model.optimizer_roles()}
    biases = {name for name in rules if name.endswith(("q_bias", "k_bias"))}
    assert len(biases) == 2 * (2 * TINY["window_layers"] + 1)  # each window layer's and the MTP block's
    m = 1.0 if parametrization == "standard" else 2.0
    assert all(rules[name] == pytest.approx((1.0, 0.0, 1 / m)) for name in biases)
    plain = {name: (1.0, 1.0, 1.0) if theirs is None else theirs[id(p)] for name, p, _, _ in other.optimizer_roles()}
    assert {name: rule for name, rule in rules.items() if name not in biases} == plain
    optimizer = NorMuonAdamW(model.optimizer_roles(), 0.01, 0.1, scales=scales)
    decays = {id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]}
    assert all(decays[id(p)] == 0 for name, p, _, _ in model.optimizer_roles() if name in biases)
    query, key, _ = poisson_start(TINY["attention_heads"], TINY["attention_head_dim"], TINY["block_size"])
    assert torch.equal(model.layers[0].attention.q_bias, query) and torch.equal(model.mtp.attention.k_bias, key)
