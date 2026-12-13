"""Branches (the Multi-Branch Transformer, arXiv 2611.19800): the
branch_layers layers after the first branch_from run as several branches
side by side, each with weights of its own, from the same input, and the
layers after them read their outputs fused into one. With one branch
nothing of them exists. A text read through the cache, in any number of
calls, gives what the forward pass gives."""

import json

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model import attention, ttt
from wpt_model.model import RESIDUALS, part_of
from wpt_model.optimizer import NorMuonAdamW

# window, exact, window, then two groups of an exact and a sparse layer: the second half's exact layers make their
# keys and values from the input of layer 4
CONFIG = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=2, sparse_layers=1, d_model=16,
              attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
              shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
              residual_groups=14)
LAYOUTS = [dict(branches=2, branch_from=1, branch_layers=2),  # an exact and a window layer; the coda's first is 4
           # an exact and its sparse layer, from layer 4's input; groups of Attention Residuals cut across the parts
           dict(branches=2, branch_from=3, branch_layers=2, residual_groups=5),
           dict(branches=3, branch_layers=7, branch_fusion="sum")]  # every layer, no prelude, no coda


def model(**settings):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**{**CONFIG, **settings})).eval()
    with torch.no_grad():  # the parameters that start at zero (sinks, convolutions, queries) made to count
        for p in found.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    return found


def text(T=150):
    ids = torch.randint(256, (2, T), generator=torch.Generator().manual_seed(1))
    ids[:, 70] = ttt.END_OF_DOCUMENT
    return ids


def fused_inputs(branched, ids):
    """The scores of ids, and the branches' outputs as the fusion reads them."""
    seen = []
    hook = branched.fusion.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    try:
        with torch.no_grad():
            scores = branched(ids)
    finally:
        hook.remove()
    return scores, seen[0]


def first_branch(branched):
    P, B = branched.config.branch_from, branched.config.branch_layers
    return torch.nn.ModuleList(list(branched.layers)[P:P + B])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_branches_read_one_input_and_differ_by_their_weights_alone(layout):
    branched, ids = model(**layout), text()
    _, outputs = fused_inputs(branched, ids)
    assert len(outputs) == layout["branches"]
    assert not torch.allclose(outputs[0], outputs[1], atol=1e-3)  # weights of their own
    # given the first branch's weights and sums, every branch gives the first's output: they read the same input
    for layers, residuals in zip(branched.branches, branched.branch_residuals):
        layers.load_state_dict(first_branch(branched).state_dict())
        residuals.load_state_dict(branched.residuals.state_dict())
    _, outputs = fused_inputs(branched, ids)
    assert all(torch.equal(outputs[0], output) for output in outputs[1:])


@pytest.mark.parametrize("layout", LAYOUTS[:2])
def test_the_branches_run_side_by_side_so_swapping_two_changes_nothing(layout):
    # one branch after the other would not be symmetric: the coda reads the fusion of outputs made from one input
    branched, ids = model(**layout), text()
    scores, _ = fused_inputs(branched, ids)
    first, second = first_branch(branched), branched.branches[0]
    state = {"layers": {k: v.clone() for k, v in first.state_dict().items()},
             "residuals": {k: v.clone() for k, v in branched.residuals.state_dict().items()}}
    first.load_state_dict(second.state_dict())
    branched.residuals.load_state_dict(branched.branch_residuals[0].state_dict())
    second.load_state_dict(state["layers"])
    branched.branch_residuals[0].load_state_dict(state["residuals"])
    fusion, D = branched.fusion, CONFIG["d_model"]
    with torch.no_grad():
        norms = [norm.weight.clone() for norm in fusion.norms]
        fusion.norms[0].weight.copy_(norms[1])
        fusion.norms[1].weight.copy_(norms[0])
        fusion.project.weight.copy_(torch.cat([fusion.project.weight[:, D:], fusion.project.weight[:, :D]], 1))
    swapped, _ = fused_inputs(branched, ids)
    assert torch.allclose(swapped, scores, atol=1e-4)  # the projection adds its halves in another order


@pytest.mark.parametrize("fusion", ["concat", "sum"])
def test_the_fusion_norms_each_output_then_projects_them_side_by_side_or_sums_them(fusion):
    branched, ids = model(**LAYOUTS[0], branch_fusion=fusion), text()
    seen = []
    hook = branched.fusion.register_forward_hook(lambda module, inputs, output: seen.append((inputs[0], output)))
    with torch.no_grad():
        branched(ids)
    hook.remove()
    outputs, fused = seen[0]
    normed = [norm(z) for norm, z in zip(branched.fusion.norms, outputs)]
    expected = (branched.fusion.project(torch.cat(normed, -1)) if fusion == "concat"
                else sum(normed) / len(normed) ** 0.5)
    assert torch.allclose(fused, expected, atol=1e-6)
    assert (branched.fusion.project is None) == (fusion == "sum")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_text_read_through_the_cache_in_pieces_gives_the_forward_pass(monkeypatch, layout):
    monkeypatch.setattr(attention, "TOP_K", 16)  # the sparse layers choose among the earlier tokens
    monkeypatch.setattr(ttt, "CHUNK", 32)  # In-Place TTT changes its weights within the text
    branched, ids = model(**layout), text()
    with torch.no_grad():
        whole = branched(ids)
        cache = branched.new_cache(2)
        pieces = torch.cat([branched.extend(ids[:, a:b], cache)[0] for a, b in ((0, 100), (100, 101), (101, 102),
                                                                               (102, 150))], 1)
    assert torch.allclose(pieces, whole, atol=1e-4)
    # each branch keeps its own values of the earlier tokens
    branch_modules = {id(module) for layers in branched.branches for module in layers.modules()}
    assert branch_modules & {module for module, _, _ in cache.text.values}


def test_the_first_branch_and_the_shared_layers_start_as_the_model_without_branches_and_the_others_apart():
    # each part draws its start under its own name, so a trial with branches starts from its reference's weights
    plain, branched = WPT(ModelConfig(**CONFIG)), WPT(ModelConfig(**CONFIG, **LAYOUTS[0]))
    for mine, theirs in zip(plain.layers, branched.layers):
        assert all(torch.equal(a, b) for a, b in zip(mine.state_dict().values(), theirs.state_dict().values()))
    second = branched.branches[0][0].attention.q.weight
    assert not torch.equal(second, branched.layers[1].attention.q.weight)


def test_every_parameter_of_the_branches_has_its_layer_s_part_and_the_fusion_links_them():
    branched = model(**LAYOUTS[0])
    for name, _ in branched.named_parameters():
        if name.startswith("branches."):
            _, _, place, *rest = name.split(".")
            assert part_of(name) == part_of(".".join(["layers", str(1 + int(place)), *rest]))
        elif name.startswith(("fusion.", "branch_residuals.")):
            assert part_of(name) == RESIDUALS
    assert sum(len(found) for found in branched.parts().values()) == len(list(branched.parameters()))


def test_every_part_of_the_branches_learns():
    branched = model(**LAYOUTS[0]).train()
    ids = text()[:, :66]
    loss, mtp = branched(ids[:, :64], ids[:, 1:65], targets=(ids[:, 1:65], ids[:, 2:66]))
    (loss + mtp).backward()
    learned = [branched.fusion.project.weight, branched.branches[0][0].attention.q.weight,
               branched.branch_residuals[0].mixes[0].query, branched.residuals.mixes[0].query,
               branched.prelude_residuals.mixes[0].query, branched.coda_residuals.mixes[0].query]
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in learned)
    optimizer = NorMuonAdamW(list(branched.optimizer_roles()), lr=0.02, weight_decay=0.1)
    before = branched.fusion.project.weight.clone()
    optimizer.step()
    assert not torch.equal(before, branched.fusion.project.weight)


def test_under_complete_the_fusion_s_projection_takes_the_rule_of_a_hidden_matrix():
    # fan-in K d_model, fan-out d_model: its start 1/sqrt(K) of its draw, its rate m_N^-1/2, its decay m_N; the depth
    # counts a branch's layers once
    standard = WPT(ModelConfig(**CONFIG, **LAYOUTS[0]))
    complete = WPT(ModelConfig(**CONFIG, **LAYOUTS[0], parametrization="complete", base_width=8, base_depth=7))
    assert torch.allclose(complete.fusion.project.weight, standard.fusion.project.weight / 2 ** 0.5)
    assert complete.optimizer_scales()[id(complete.fusion.project.weight)] == (2 ** -0.5, 2.0, 1.0)
    assert complete.optimizer_scales()[id(complete.fusion.norms[0].weight)] == (1.0, 1.0, 0.5)


def test_one_branch_is_no_branch_and_is_saved_as_before_branches_existed(tmp_path):
    assert ModelConfig(**CONFIG, branches=1) == ModelConfig(**CONFIG)
    ModelConfig(**CONFIG).save(tmp_path / "config.json")
    saved = json.loads((tmp_path / "config.json").read_text())
    assert not {"branches", "branch_from", "branch_layers", "branch_fusion"} & set(saved)
    plain = WPT(ModelConfig(**CONFIG))
    assert not hasattr(plain, "branches") and not hasattr(plain, "fusion")
    ModelConfig(**CONFIG, **LAYOUTS[0]).save(tmp_path / "branched.json")
    assert ModelConfig.load(tmp_path / "branched.json") == ModelConfig(**CONFIG, **LAYOUTS[0])


@pytest.mark.parametrize("settings, problem", [
    (dict(branches=0), "branches must be at least 1"),
    (dict(branch_layers=2), "branch_layers shapes the branches, and branches is 1"),
    (dict(branches=2), "branch_layers at least 1"),
    (dict(branches=2, branch_from=5, branch_layers=3), "together at most the 7 layers"),
    (dict(branches=2, branch_layers=2, branch_fusion="mean"), "branch_fusion 'mean': concat or sum"),
    (dict(branches=2, branch_from=4, branch_layers=2), "start the branches on sparse layer 5, whose exact layer 4"),
    (dict(branches=2, branch_from=3, branch_layers=1), "end before sparse layer 5"),
    (dict(branches=2, branch_from=2, branch_layers=3), "the input of layer 4,.*exact layer 6 after the branches"),
    (dict(branches=2, branch_layers=2, loops=1), "leave one of them out"),
    (dict(branches=2, branch_layers=2, value_residual=True), "value_residual"),
    (dict(branches=2, branch_layers=2, layer_losses=0.1), "layer_losses"),
    (dict(branches=2, branch_layers=2, expert_pool=2, hash_layers=1), "expert_pool"),
])
def test_branches_that_cannot_hold_are_refused(settings, problem):
    with pytest.raises(ValueError, match=problem):
        ModelConfig(**{**CONFIG, **settings})


def test_a_feature_inside_the_branches_is_refused():
    branched = model(**LAYOUTS[0])
    with torch.no_grad():
        branched(text(), features=(1, 3, 7))  # the prelude's output, the fusion's, the last layer's
        with pytest.raises(ValueError, match=r"layers \[2\] are one per branch"):
            branched(text(), features=(2,))
