"""Learnable multipliers (ModelConfig.multipliers, layers.Multipliers): each
multiplied matrix computes as s W or r_i W_ij c_j, the multipliers start at
1, train as vectors at their own rate and decay, and a model without them
is the model as before they existed."""

import pytest
import torch

from wpt_model import WPT, ModelConfig, NorMuonAdamW
from wpt_model.config import MULTIPLIERS
from wpt_model.experts import Experts
from wpt_model.layers import Linear, Multipliers

TINY = dict(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=32,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3, hash_layers=1)


def built(**settings):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**TINY, **settings}))


def test_without_multipliers_the_model_and_its_config_are_as_before_they_existed():
    model, named = built(), built(multipliers="none")
    assert not set(MULTIPLIERS) & set(named.config.numbers())
    assert not any(isinstance(m, (Multipliers, Linear)) for m in named.modules())
    assert named.optimizer_scales() is None
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), named.state_dict().values()))


def test_the_settings_of_multipliers_are_refused_without_them_and_unknown_matrices_too():
    with pytest.raises(ValueError, match="multiplied is read only with multipliers"):
        ModelConfig(**TINY, multiplied=["attention"])
    with pytest.raises(ValueError, match="multipliers 'row'"):
        ModelConfig(**TINY, multipliers="row")
    with pytest.raises(ValueError, match="multiplied names one or more of"):
        ModelConfig(**TINY, multipliers="vector", multiplied=["embedding"])
    config = ModelConfig(**TINY, multipliers="scalar", multiplied=["routed"])
    assert config.numbers()["multiplied"] == ["routed"] and ModelConfig(**config.numbers()) == config


def _merged(model, plain):
    """plain's weights become model's, each multiplied matrix as model computes with it."""
    weights = dict(model.named_parameters())
    with torch.no_grad():
        for name, p in plain.named_parameters():
            p.copy_(weights[name])
        for name, module in model.named_modules():
            if isinstance(module, Linear):
                plain.get_submodule(name).weight.copy_(module.scaled())
            elif isinstance(module, Experts) and module.multipliers is not None:
                for p, w in zip((plain.get_submodule(name).w_gate, plain.get_submodule(name).w_up,
                                 plain.get_submodule(name).w_down), module.weights()):
                    p.copy_(w)


@pytest.mark.parametrize("kind", ["scalar", "vector"])
def test_a_multiplied_model_computes_what_its_merged_matrices_compute(kind):
    # starting at 1, the multipliers change nothing; drawn at random, the model's scores are those of the plain
    # model whose matrices hold s W or r_i W_ij c_j: the scale reaches every multiplied matrix, and only those
    plain, model = built(), built(multipliers=kind)
    ids = torch.randint(50, (2, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.equal(model(ids), plain(ids))
        found = [p for n, p in model.named_parameters() if ".multipliers." in n]
        assert found and all(p.ndim == 1 or "experts.multipliers" in n for n, p in model.named_parameters()
                             if ".multipliers." in n)
        for p in found:
            p.copy_(torch.rand(p.shape, generator=torch.Generator().manual_seed(p.numel())) + 0.5)
        _merged(model, plain)
        scores = model(ids)
        assert not torch.allclose(scores, built()(ids), atol=1e-3)  # the multipliers change the scores
        assert torch.allclose(scores, plain(ids), atol=1e-5)
    layer = model.layers[0]
    if kind == "vector":  # a row and a column scale for each multiplied matrix, each routed expert its own
        assert layer.attention.out.multipliers.rows.shape == (32,)
        assert layer.attention.out.multipliers.columns.shape == (128,)
        assert layer.experts.multipliers[2].rows.shape == (4, 8)
    else:
        assert layer.attention.out.multipliers.scale.shape == (1,)
        assert layer.experts.multipliers[2].scale.shape == (4, 1)


def test_multiplied_scales_only_the_matrices_it_names():
    model = built(multipliers="vector", multiplied=["shared"])
    names = {n.rsplit(".multipliers.", 1)[0] for n, _ in model.named_parameters() if ".multipliers." in n}
    assert names and all(".shared." in n or n.startswith("mtp.feed_forward.") for n in names)


@pytest.mark.parametrize("parametrization", ["standard", "complete"])
def test_the_multipliers_train_as_vectors_at_their_own_rate_and_decay(parametrization):
    settings = dict(multipliers="vector", multiplier_rate=3.0, multiplier_decay=0.5,
                    parametrization=parametrization, **({"base_width": 16} if parametrization == "complete" else {}))
    model = built(**settings)
    m = 2.0 if parametrization == "complete" else 1.0
    scales = model.optimizer_scales()
    multipliers = [p for n, p, role, _ in model.optimizer_roles() if ".multipliers." in n]
    assert all(role == "vector" for n, _, role, _ in model.optimizer_roles() if ".multipliers." in n)
    assert all(scales[id(p)] == pytest.approx((3.0, 0.5, 1 / m)) for p in multipliers)
    if parametrization == "standard":  # every other parameter keeps the order's settings
        assert all(scales[id(p)] == (1.0, 1.0, 1.0) for n, p, _, _ in model.optimizer_roles()
                   if ".multipliers." not in n)
    optimizer = NorMuonAdamW(model.optimizer_roles(), 0.01, 0.1, vector_lr_factor=2.0, scales=scales)
    for group in optimizer.param_groups:
        if any(p is q for p in group["params"] for q in multipliers):
            assert all(any(p is q for q in multipliers) for p in group["params"])
            assert group["lr"] == pytest.approx(0.01 * 2.0 * 3.0) and group["weight_decay"] == pytest.approx(0.05)
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        x, y = torch.randint(0, 50, (2, 16), generator=g), torch.randint(0, 50, (2, 16), generator=g)
        loss = sum(model(x, y, targets=(y, torch.randint(0, 50, (2, 16), generator=g)))[:2])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert all(not torch.equal(p, torch.ones_like(p)) for p in multipliers)  # each learned


def test_a_pool_of_experts_holds_its_multipliers_once_for_its_layers():
    model = built(multipliers="scalar", multiplied=["routed"], expert_pool=2)
    pooled = [m for m in model.modules() if isinstance(m, Experts) and m.pool is not None]
    assert pooled and all(m.multipliers is None for m in pooled)
    assert model.pools[0].multipliers[0].scale.shape == (8, 1)  # one per expert of the pool


def test_a_multiplied_model_reads_through_its_cache_as_through_the_whole_text():
    # every layer routed by hash, so the cache's choices are the whole text's; multipliers away from 1
    model = built(multipliers="vector", hash_layers=5).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".multipliers." in n:
                p.copy_(torch.rand(p.shape, generator=torch.Generator().manual_seed(p.numel())) + 0.5)
        ids = torch.randint(50, (2, 40), generator=torch.Generator().manual_seed(1))
        whole = model(ids)
        cache = model.new_cache(2)
        pieces = [model.extend(ids[:, start:start + 10], cache)[0] for start in range(0, 40, 10)]
    assert torch.allclose(torch.cat(pieces, 1), whole, atol=1e-4)
