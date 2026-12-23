import json

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model.edits import SKIP, TWICE, editing, layer_names
from wpt_observe import layer_effect

# one group of Attention Residuals: a layer in the middle of it adds its outputs to a sum that is there before
# it and goes on after it, so a layer whose outputs are zero adds exactly what a skipped one does, nothing
TINY = dict(vocab_size=50, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=1, hash_layers=1)
LOOPED = dict(loops=2, loop_from=1, loop_layers=2)  # 1 layer, 2 looped 3 times, the rest after
EDITED = "layers.2"  # no Engram, in the middle of its part in both layouts: layer 3, the loop's second


def built(**changes):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**TINY, **changes}))


def windows(rows=3, length=40):
    return torch.randint(50, (rows, length), generator=torch.Generator().manual_seed(1))


def silenced(model, name):
    """model with the layer named name giving zero outputs from both sublayers: a layer that adds nothing."""
    layer = model.get_submodule(name)
    attend, feed = layer.attend, layer.feed

    def zero_attend(*args, **kwargs):
        out, given = attend(*args, **kwargs)
        return out * 0, given

    layer.attend = zero_attend
    layer.feed = lambda *args, **kwargs: feed(*args, **kwargs) * 0
    return model


def shut(model, place):
    """model (Multi-Gate Residuals) with the gates of the layer at place (from 0) of the loop's part, every layer
    without a loop, shut: its outputs go into no stream."""
    residuals = model.residuals
    with torch.no_grad():
        for j in (2 * place, 2 * place + 1):
            residuals.gates[j - residuals.filled].bias[0] = 1e4
    return model


def test_the_unchanged_loss_is_the_model_s_own_and_every_layer_has_an_entry():
    model = built().eval()
    tokens = windows()
    found = layer_effect(model, tokens)
    json.dumps(found, allow_nan=False)
    with torch.no_grad():
        scores = model(tokens)
    loss = torch.nn.functional.cross_entropy(scores[:, :-1].reshape(-1, 50), tokens[:, 1:].reshape(-1))
    assert found["unchanged"]["loss"] == pytest.approx(float(loss), rel=1e-5)
    assert list(found["layers"]) == layer_names(model) and all(one["runs"] == 1 for one in found["layers"].values())
    # a layer that does something: skipping or doubling it changes the loss
    assert all(one["skipped"]["loss"] != found["unchanged"]["loss"] != one["twice"]["loss"]
               for one in found["layers"].values())
    # a partial opening lies between: neither the model unchanged nor the full second run; 1 is the full one
    for one in found["layers"].values():
        assert set(one["opened"]) == {"0.25", "0.5", "1.0"} and one["opened"]["1.0"] == one["twice"]
        assert found["unchanged"]["loss"] != one["opened"]["0.5"]["loss"] != one["twice"]["loss"]
        losses = {0.0: found["unchanged"]["loss"], **{float(g): r["loss"] for g, r in one["opened"].items()}}
        assert one["best"] == {"opening": min(losses, key=losses.get), "loss": min(losses.values())}


@pytest.mark.parametrize("changes", [{}, LOOPED], ids=["plain", "looped"])
def test_a_layer_that_adds_nothing_changes_nothing_skipped_or_run_twice(changes):
    found = layer_effect(silenced(built(**changes), EDITED), windows())
    edited = found["layers"][EDITED]
    assert edited["runs"] == (3 if changes else 1)  # a loop layer is edited in each of its passes
    assert edited["skipped"]["loss"] == pytest.approx(found["unchanged"]["loss"], rel=1e-6)
    assert edited["twice"]["loss"] == pytest.approx(found["unchanged"]["loss"], rel=1e-6)
    assert all(one["loss"] == pytest.approx(found["unchanged"]["loss"], rel=1e-6) for one in edited["opened"].values())


@pytest.mark.parametrize("changes", [{}, dict(LOOPED, loop_streams=True)], ids=["plain", "looped"])
def test_with_multi_gate_residuals_a_layer_whose_gates_are_shut_changes_nothing(changes):
    # layers.2 is the third layer, or the loop's second after one layer before the loop
    model = shut(built(residual_streams=2, residual_groups=10, **changes), 1 if changes else 2)
    found = layer_effect(model, windows())
    edited = found["layers"][EDITED]
    assert edited["skipped"]["loss"] == pytest.approx(found["unchanged"]["loss"], rel=1e-6)
    assert edited["twice"]["loss"] == pytest.approx(found["unchanged"]["loss"], rel=1e-6)
    assert all(one["loss"] == pytest.approx(found["unchanged"]["loss"], rel=1e-6) for one in edited["opened"].values())


@pytest.mark.parametrize("changes", [{}, LOOPED, dict(residual_streams=2, residual_groups=10),
                                     dict(LOOPED, residual_streams=2, residual_groups=10, loop_streams=True)],
                         ids=["plain", "looped", "multigate", "looped-multigate"])
def test_a_second_run_at_opening_0_is_the_model_unchanged_and_at_1_the_full_second_run(changes):
    model = built(**changes).eval()
    tokens = windows()
    with torch.no_grad():
        unchanged = model(tokens)
        for name in layer_names(model):
            with editing(model, name, TWICE, 0.0):
                assert torch.allclose(model(tokens), unchanged, rtol=0, atol=1e-5), name
            with editing(model, name, TWICE):
                twice = model(tokens)
            with editing(model, name, TWICE, 1.0):
                assert torch.equal(model(tokens), twice), name


def test_targets_and_groups_choose_what_is_read():
    model = built()
    tokens = windows()
    targets = torch.full_like(tokens, -100)
    targets[:, 9], targets[:, 19] = tokens[:, 10], tokens[:, 20]
    groups = torch.zeros_like(tokens)
    groups[:, 19] = 1
    found = layer_effect(model, tokens, targets, groups)
    unchanged = found["unchanged"]
    assert set(unchanged["by_group"]) == {"0", "1"}
    assert unchanged["loss"] == pytest.approx((unchanged["by_group"]["0"]["loss"]
                                               + unchanged["by_group"]["1"]["loss"]) / 2)
    assert set(found["layers"][EDITED]["skipped"]["by_group"]) == {"0", "1"}


def test_an_edit_refuses_an_unknown_layer_a_second_edit_and_a_pass_with_gradients():
    model = built()
    with pytest.raises(ValueError, match="no layer"):
        with editing(model, "layers.99", SKIP):
            pass
    with pytest.raises(ValueError, match="skips"):
        with editing(model, EDITED, "thrice"):
            pass
    for how, opening in ((TWICE, 1.5), (TWICE, -0.1), (SKIP, 0.5)):
        with pytest.raises(ValueError, match="opening"):
            with editing(model, EDITED, how, opening):
                pass
    with editing(model, EDITED, SKIP):
        with pytest.raises(RuntimeError, match="open already"):
            with editing(model, EDITED, SKIP):
                pass
        with pytest.raises(RuntimeError, match="without gradients"):
            model(windows())
