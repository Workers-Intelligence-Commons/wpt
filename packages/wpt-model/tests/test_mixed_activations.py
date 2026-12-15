"""Mixture of Activations (ModelConfig.mixed_activations, layers.glu): each
token weighs the activations of its experts' up branch, every shared and
routed expert's, and a model without it is the model as before it existed."""

import pytest
import torch

from wpt_model import WPT, ModelConfig, NorMuonAdamW
from wpt_model.experts import Experts
from wpt_model.layers import MIXED_ACTIVATIONS, expert_forward, glu, situ_glu

TINY = dict(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3, hash_layers=1)


def built(**settings):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**TINY, **settings}))


def test_glu_mixes_each_row_s_activations_by_its_own_weights_under_situ_glu_s_cap():
    gate, up = torch.randn(3, 5) * 4, torch.randn(3, 5) * 4
    identity = torch.zeros(3, len(MIXED_ACTIVATIONS))
    identity[:, 0] = 1
    assert torch.allclose(glu(gate, up, identity), situ_glu(gate, up))  # the identity alone: SiTU-GLU
    mix = torch.rand(3, 3)
    mixed = mix[:, :1] * up + mix[:, 1:2] * torch.nn.functional.gelu(up) + mix[:, 2:] * torch.nn.functional.silu(up)
    assert torch.allclose(glu(gate, up, mix),
                          4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(mixed / 25))


def test_glu_gives_up_s_type_when_the_mix_comes_in_another():
    gate, up = torch.randn(3, 5).bfloat16(), torch.randn(3, 5).bfloat16()
    assert glu(gate, up, torch.rand(3, 3)).dtype == torch.bfloat16  # the down projection's kernel takes one type


def test_without_mixing_the_model_and_its_config_are_as_before_it_existed():
    model, named = built(), built(mixed_activations=1)
    assert "mixed_activations" not in named.config.numbers()
    assert all(m.activation_gates is None for m in named.modules() if isinstance(m, Experts))
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), named.state_dict().values()))
    for wrong in (0, 8, 2.5):
        with pytest.raises(ValueError, match="mixed_activations must be a whole number from 1 to 7"):
            ModelConfig(**TINY, mixed_activations=wrong)
    config = ModelConfig(**TINY, mixed_activations=7)
    assert config.numbers()["mixed_activations"] == 7 and ModelConfig(**config.numbers()) == config


def test_mixing_changes_the_scores_and_leaves_every_other_weight_where_it_started():
    plain, mixing = built(), built(mixed_activations=7)
    gates = {n for n, _ in mixing.named_parameters() if ".activation_gates." in n}
    assert len(gates) == mixing.config.n_layer
    weights = dict(plain.named_parameters())
    assert all(torch.equal(p, weights[n]) for n, p in mixing.named_parameters() if n not in gates)
    ids = torch.randint(0, 50, (2, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert not torch.allclose(plain(ids), mixing(ids))


@pytest.mark.parametrize("groups", [1, 2])
def test_each_routed_copy_mixes_with_its_token_s_weights_for_its_group(groups):
    # the dispatch carries each token's weights with its copies: every routed expert computes as it would on the
    # token alone, with the weights of the token's group
    torch.manual_seed(0)
    config = ModelConfig(**{**TINY, "n_experts": 8, "top_k": 3, "expert_groups": groups, "mixed_activations": 5})
    experts = Experts(config, hashed=False)
    flat = torch.randn(3, 16)
    z = experts.down(flat)
    mix = torch.rand(3 * groups, 5)
    picks = torch.tensor([[0, 1, 2], [3, 4, 5], [5, 6, 7]])
    if groups == 2:
        picks = torch.stack([picks, picks + 8], 1).reshape(-1, 3)
    given = torch.full((len(picks), 3), 1 / 3)
    experts.route = lambda *args, **kwargs: (picks, given)
    u = experts._routed(flat, z, None, False, None, None, 0, mix).reshape(len(picks), -1)
    slices = z.reshape(len(picks), -1)
    for row in range(len(picks)):
        expected = sum(expert_forward(slices[row][None], experts.w_gate[e], experts.w_up[e], experts.w_down[e],
                                      mix[row][None])[0] / 3 for e in picks[row].tolist())
        assert torch.allclose(u[row], expected, atol=1e-6), row


@pytest.mark.parametrize("parametrization", ["standard", "complete"])
def test_a_training_step_moves_the_weights_of_the_activations(parametrization):
    settings = dict(mixed_activations=7, parametrization=parametrization,
                    **({"base_width": 8} if parametrization == "complete" else {}))
    model = built(**settings)
    gates = [p for n, p in model.named_parameters() if ".activation_gates." in n]
    before = [p.detach().clone() for p in gates]
    optimizer = NorMuonAdamW(model.optimizer_roles(), 0.01, 0.1, scales=model.optimizer_scales())
    g = torch.Generator().manual_seed(1)
    x, y = torch.randint(0, 50, (2, 16), generator=g), torch.randint(0, 50, (2, 16), generator=g)
    loss = sum(model(x, y, targets=(y, torch.randint(0, 50, (2, 16), generator=g)))[:2])
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert all(not torch.equal(p, b) for p, b in zip(gates, before))
