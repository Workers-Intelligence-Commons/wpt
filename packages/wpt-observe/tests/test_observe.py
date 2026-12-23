import ast
import json
from pathlib import Path

import pytest
import torch

import wpt_observe
from wpt_model import WPT, ModelConfig
from wpt_observe import SETS, observe

TINY = dict(vocab_size=50, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3, hash_layers=1)
# what wpt_observe may take of wpt_model, and read of a model: its taps, its edits, its forward pass, its output
# head
ALLOWED_IMPORTS = {"wpt_model.taps": {"listening"}, "wpt_model.edits": {"SKIP", "TWICE", "editing", "layer_names"}}
ALLOWED_READS = {"eval", "train", "training", "parameters", "final_norm", "scores"}


def built(**changes):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**TINY, **changes}))


def windows(rows=3, length=40):
    return torch.randint(50, (rows, length), generator=torch.Generator().manual_seed(1)).tolist()


def test_observe_gives_every_set_s_summary_ready_for_json_and_leaves_the_model_as_it_was():
    model = built(residual_streams=4, residual_groups=10, forget_gate=["window", "exact", "sparse"]).train()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    found = observe(model, windows())
    assert model.training and all(torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert set(found) == set(SETS)
    json.dumps(found, allow_nan=False)
    head = found["attention"]["layers.4.attention"]
    assert head["queries"] == 3 * 40 and len(head["normalized"]) == 2 and 0 <= head["collapsed"] <= 1
    assert found["attention"]["layers.1.attention"]["sink"] == [0.0, 0.0]  # an exact layer has no sink
    assert len(found["gates"]["residuals.gates.0"]["variation"]) == 4  # one per stream
    assert len(found["gates"]["layers.0.attention.forget"]["mean"]) == 2  # one per head
    assert list(found["residual"])[-1] == "output" and len(found["residual"]) == len(model.layers) + 1
    experts = found["experts"]["layers.2.experts"]
    assert sum(experts["load"]) == 3 * 40 * 2 and 0 <= experts["router_entropy_share"] <= 1
    assert "router_entropy" not in found["experts"]["layers.0.experts"]  # hashed: no router
    assert set(found["engram"]) == {"layers.1.engram"}


def test_the_lens_of_the_output_is_the_model_s_own_loss():
    # the lens reads every layer through the final norm and the head; read on
    # what the head itself reads, it gives the model's next-token loss
    model = built().eval()
    tokens = torch.tensor(windows())
    lens = observe(model, tokens, ["lens"])["lens"]
    with torch.no_grad():
        scores = model(tokens)
    loss = torch.nn.functional.cross_entropy(scores[:, :-1].reshape(-1, 50), tokens[:, 1:].reshape(-1))
    assert lens["output"] == pytest.approx(float(loss), rel=1e-5)
    assert list(lens) == [f"layers.{n}" for n in range(len(model.layers))] + ["output"]


LOOPED = dict(loops=2, loop_from=1, loop_layers=2, residual_groups=10)  # 1 layer, 2 looped 3 times, 2 after


@pytest.mark.parametrize("changes", [{}, dict(loop_message=4, loop_reads=4), dict(loop_message=4, loop_anchor=True),
                                     dict(residual_streams=2, loop_streams=True),
                                     dict(residual_streams=2, loop_streams=True, loop_message=4, loop_anchor=True)])
def test_the_loops_and_the_pass_lens_give_one_entry_per_pass(changes):
    model = built(**LOOPED, **changes)
    found = observe(model, windows(), ["loops", "pass_lens", "lens"])
    json.dumps(found, allow_nan=False)
    passes, streams = found["loops"]["passes"], changes.get("residual_streams")
    assert len(passes) == 3 and passes[0]["step"] is None and all(one["step"] is not None for one in passes[1:])
    assert all(len(one["norm"]) == streams if streams else isinstance(one["norm"], float) for one in passes)
    gates = found["loops"].get("gates", {})
    assert set(gates) == ({"loop_gates"} if "loop_message" in changes else set()) | {
        f"loop_reads.{j}.gate" for j in range(4 * ("loop_reads" in changes))}
    assert all(len(calls) == 2 and 0 <= calls[0]["kept"]["mean"] <= 1 for calls in gates.values())
    lens = found["pass_lens"]["passes"]
    assert len(lens) == 3 and lens[-1]["loss"] == pytest.approx(found["lens"]["output"], rel=1e-5)


def test_a_model_that_does_not_loop_has_one_pass_and_the_new_sets_change_no_other():
    model = built()
    alone = observe(model, windows(), ["attention", "gates", "residual", "experts", "engram", "lens"])
    found = observe(model, windows())
    assert {name: found[name] for name in alone} == alone
    assert len(found["loops"]["passes"]) == 1 and "gates" not in found["loops"]
    assert found["pass_lens"]["passes"][0]["loss"] == pytest.approx(found["lens"]["output"], rel=1e-5)


def test_observe_refuses_a_set_it_does_not_have():
    with pytest.raises(ValueError, match="no observation set"):
        observe(built(), windows(), ["attention", "nothing"])


def test_wpt_observe_reaches_the_model_through_its_taps_and_head_alone():
    # the package's boundary: of wpt_model it imports the taps' listening
    # alone, and of a model it reads only how to run it and read its head
    for path in Path(wpt_observe.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] == "wpt_model" for alias in node.names), path
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "wpt_model":
                assert {alias.name for alias in node.names} <= ALLOWED_IMPORTS.get(node.module, set()), path
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "model":
                assert node.attr in ALLOWED_READS, (path, node.attr)
