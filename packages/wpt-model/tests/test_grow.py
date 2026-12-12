"""A model grown in depth (ModelConfig.grow_from): it runs its shallow
layers alone, then grow gives every other layer the weights of one of the
same kind it ran, and from then on it is the whole model."""

import pytest
import torch

from wpt_model import WPT, ModelConfig

# 2 window layers on each side of the first exact layer, then an exact layer and 3 sparse ones: 9 layers;
# grown from 1 window layer on each side and 1 sparse layer, the first layers of each kind
TINY = dict(vocab_size=50, block_size=16, window_layers=2, sparse_groups=1, sparse_layers=3, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=18, grow_from={"window_layers": 1, "sparse_layers": 1})


def scores(model, ids):
    with torch.no_grad():
        return model(ids)


def test_the_shallow_layers_are_the_first_of_each_kind_and_the_others_repeat_them_in_turn():
    config = ModelConfig(**TINY)
    assert config.kinds == ("window", "window", "exact", "window", "window", "exact", "sparse", "sparse", "sparse")
    assert config.shallow_layers == (1, 2, 3, 6, 7)
    assert config.grown_from == {4: 1, 5: 2, 8: 7, 9: 7}
    assert config.shallow_numbers()["residual_groups"] == 10  # the full form of the 5 layers' 10 sublayers
    assert config.numbers()["grow_from"] == {"sparse_layers": 1, "window_layers": 1}
    assert "grow_from" not in config.grown().numbers()


def test_before_growing_the_layers_it_does_not_run_change_nothing_and_after_it_each_is_its_source():
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY)).eval()
    ids = torch.randint(50, (2, 16))
    before = scores(model, ids)
    with torch.no_grad():
        for number in (4, 5, 8, 9):
            for value in model.layers[number - 1].parameters():
                value.add_(1.0)
    assert torch.equal(scores(model, ids), before)
    with pytest.raises(ValueError, match="once it has grown"):
        model.extend(ids, model.new_cache(2))
    model.grow()
    assert model.grown and "grow_from" not in model.config.numbers()
    for number, source in model.config.__class__(**TINY).grown_from.items():
        # every weight both have; a router where the source hashes its tokens to its experts (layers 1 to 3), or
        # In-Place TTT's target where the source has one (layers 1 and 7), is the source's to lack or keep alone
        mine, theirs = model.layers[number - 1].state_dict(), model.layers[source - 1].state_dict()
        shared = mine.keys() & theirs.keys()
        assert len(shared) > 10 and all(torch.equal(mine[name], theirs[name]) for name in shared)
        for j in (0, 1):
            given, made = model.residuals.mixes[2 * (source - 1) + j - 1], model.residuals.mixes[2 * (number - 1) + j - 1]
            assert torch.equal(made.query, given.query) and torch.equal(made.norm_weight, given.norm_weight)
    assert not torch.equal(scores(model, ids), before)  # every layer runs now
    with pytest.raises(ValueError, match="grown already"):
        model.grow()


def test_a_grown_model_s_config_json_builds_a_model_that_never_grew(tmp_path):
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY)).eval()
    model.grow()
    ids = torch.randint(50, (1, 16))
    model.config.save(tmp_path / "config.json")  # what a saved model folder holds (checkpoint.save_model)
    again = WPT(ModelConfig.load(tmp_path / "config.json")).eval()
    again.load_state_dict(model.state_dict())
    assert again.grown and torch.equal(scores(again, ids), scores(model, ids))


def test_grow_from_refuses_what_makes_layers_of_one_kind_differ():
    with pytest.raises(ValueError, match="engram_layers"):
        ModelConfig(**{**TINY, "engram_layers": [2]})
    with pytest.raises(ValueError, match="nothing to grow"):
        ModelConfig(**{**TINY, "grow_from": {"window_layers": 2, "sparse_layers": 3}})
