"""scripts/research/storage_flow.py: its two tasks hold what they claim, and one run trains and writes its result."""

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]
# the family's layout cut to 5 layers and 4 experts, so a run takes seconds
TINY = dict(window_layers=1, sparse_groups=1, sparse_layers=1, attention_heads=1, attention_head_dim=64, n_experts=4,
            top_k=2, hash_layers=1, engram_layers=(), engram_order=3, engram_heads=2, engram_dim=4,
            engram_table_size=31, tied_tables=True, ttt=True, parametrization="complete")


def script():
    spec = importlib.util.spec_from_file_location("storage_flow", ROOT / "scripts" / "research" / "storage_flow.py")
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def test_a_biography_states_its_person_s_values_whatever_its_order_and_wordings():
    task = script().Biographies(300, seed=1)
    who = torch.tensor([0, 7, 299, 7])
    draw = torch.Generator().manual_seed(0)
    orders = torch.rand(4, len(task.CLAUSES), generator=draw).argsort(1)
    wordings = torch.randint(task.WORDINGS, (4, len(task.CLAUSES)), generator=draw)
    bios, places = task.bios(who, wordings, orders)
    assert bios.shape == (4, task.LENGTH)
    for row, person in enumerate(who.tolist()):
        assert bios[row, 1] - task.first_names == task.first[person]
        assert bios[row, 2] - task.last_names == task.last[person]
        for a in range(len(task.ATTRIBUTES)):
            assert bios[row, places[row, a]] - task.value_ids[a] == task.values[person, a]
        # each clause's relation word, in its wording, sits right before its first value
        for c, attributes in enumerate(task.CLAUSES):
            word = task.RELATIONS + c * task.WORDINGS + wordings[row, c]
            assert bios[row, places[row, attributes[0]] - 1] == word
        # start, names, relation words, values and end fill the biography, none at another's place
        words = [places[row, attributes[0]].item() - 1 for attributes in task.CLAUSES]
        filled = [0, 1, 2, task.LENGTH - 1, *words, *places[row].tolist()]
        assert sorted(filled) == list(range(task.LENGTH))
    assert ((bios >= 0) & (bios < task.vocab_size)).all()
    names = task.first * task.LAST + task.last
    assert len(set(names.tolist())) == 300  # one distinct name each
    windows, targets = task.batch(3, draw)
    assert windows.shape == targets.shape == (3, 127) and (windows[:, 1:] == targets[:, :-1]).all()


def test_bits_stored_are_the_values_entropy_less_the_cross_entropy():
    # a model that knows every value has stored all of their bits; one that guesses uniformly, none
    bits = script().bits_stored
    assert bits([0.0, 0.0], 10, [12, 100]) == pytest.approx([10 * math.log2(12), 10 * math.log2(100)])
    assert bits([10 * math.log2(12), 10 * math.log2(100) + 5], 10, [12, 100]) == [0.0, 0.0]


def test_each_target_is_the_node_its_hops_reach_from_the_start_read_just_before_it():
    # what training feeds: the target at a place is the node k hops after the start the model reads at that very
    # place, so one hop is the copy an induction head makes (the start read a place earlier left every k at chance)
    task = script().Pointers(nodes=20, length=9, queries=5, hops=6)
    x, y = task.batch(50, torch.Generator().manual_seed(3))
    assert x.shape == y.shape == (50, task.sequence - 1)
    kept = y != -100
    assert kept.sum() == 50 * task.queries and (kept.nonzero()[:, 1].view(50, -1) == task.answers - 1).all()
    for row, targets in zip(x.tolist(), y.tolist()):
        links = row[1:1 + 3 * task.length]
        following = {links[i]: links[i + 1] for i in range(0, len(links), 3)}
        assert all(links[i + 2] == task.SEPARATOR for i in range(0, len(links), 3))
        assert len(following) == task.length and set(following.values()) == set(following)  # one cycle's links
        for place in (task.answers - 1).tolist():
            question, hop, start = row[place - 2:place + 1]
            assert question == task.QUESTION and 0 <= hop - task.HOPS < task.hops
            node = start
            for _ in range(hop - task.HOPS + 1):
                node = following[node]
            assert targets[place] == node != start
    sequences, hops = task.draw(50, torch.Generator().manual_seed(3))
    assert (sequences[:, task.answers - 2] == task.HOPS + hops - 1).all()  # the hops draw() reports are those asked


def test_a_question_s_chain_follows_its_links_from_its_start():
    task = script().Pointers(nodes=20, length=9, queries=5, hops=6)
    sequences, hops = task.draw(30, torch.Generator().manual_seed(4))
    chain, places = task.chains(sequences)
    assert chain.shape == (30, 5, 7) and places.shape == (30, 5, 6)
    assert (chain[..., 0] == sequences[:, task.answers - 1]).all()
    assert (chain.gather(2, hops[..., None])[..., 0] == sequences[:, task.answers]).all()  # the answer is n_hops
    for row, sequence in enumerate(sequences):
        # hop h's link is "n(h-1) n(h) ,", at its place
        assert (sequence[places[row]] == chain[row, :, :-1]).all()
        assert (sequence[places[row] + 1] == chain[row, :, 1:]).all()


def test_the_chain_probe_finds_a_node_planted_in_its_states_and_not_one_absent():
    # a state that holds n_1 by construction (its one-hot code, with noise) and nothing of n_2
    found = script()
    draw = torch.Generator().manual_seed(5)
    labels = torch.randint(16, (800, 2), generator=draw)
    states = torch.nn.functional.one_hot(labels[:, 0], 16).float() + 0.15 * torch.randn(800, 16, generator=draw)
    guesses = found.probe_guesses(states[:400], labels[:400], 16, states[400:])
    hit = (guesses == labels[400:]).float().mean(0)
    assert guesses.shape == (400, 2) and hit[0] > 0.95 and hit[1] < 0.2


@pytest.mark.parametrize("task, streams", [("storage", 4), ("flow", 0)])
def test_one_run_trains_and_writes_its_result(task, streams, tmp_path):
    found = script().train(task, 16, streams, 0, 3, tmp_path, rows=4, micro=2, people=40, nodes=12, length=8,
                           queries=2, hops=3, layout=TINY, device="cpu")
    written = json.loads((tmp_path / f"{task}-w16-r{streams}-s0.json").read_text(encoding="utf-8"))
    assert written == found and written["steps"] == 3 and math.isfinite(written["final_train_loss"])
    parameters = written["parameters"]
    assert parameters["body"] + parameters["table"] == parameters["trained"] < parameters["all"]  # no MTP loss
    if task == "storage":
        assert set(written["result"]["attributes"]) == {name for name, _ in script().Biographies.ATTRIBUTES}
        assert written["result"]["bits_per_parameter"]["trained"] >= 0
    else:
        assert set(written["result"]["accuracy_by_hops"]) == {"1", "2", "3"}


def test_a_looping_run_takes_the_loop_s_flags_and_measures_each_number_of_passes(tmp_path, monkeypatch):
    # every rule of the loop's reads at once, on the tiny layout's middle (layer 1 once, layers 2 and 3 looped, 4
    # and 5 once); one gate for every pass, so the trained weights run at any number of passes
    found = script()
    monkeypatch.setattr(found, "LAYOUT", TINY)
    found.main(["flow", "--width", "16", "--streams", "0", "--seed", "0", "--steps", "3", "--out", str(tmp_path),
                "--rows", "4", "--micro", "2", "--nodes", "12", "--length", "8", "--queries", "2", "--hops", "3",
                "--device", "cpu", "--loops", "2", "--loop-from", "1", "--loop-layers", "2", "--residual-groups", "5",
                "--loop-message", "4", "--loop-reads", "4", "--loop-blocks", "--loop-normed",
                "--loop-history", "--loop-anchor",
                "--loop-draw", "1,1,2", "--eval-loops", "1,4", "--tag", "inkling"])
    written = json.loads((tmp_path / "flow-w16-r0-s0-inkling.json").read_text(encoding="utf-8"))
    assert written["loop"] == {"loops": 2, "loop_from": 1, "loop_layers": 2, "loop_message": 4, "loop_reads": 4,
                               "loop_blocks": True, "loop_normed": True, "loop_history": True,
                               "loop_anchor": True, "loop_draw": [1.0, 1.0, 2.0]}
    assert written["residual_groups"] == 5 and math.isfinite(written["final_train_loss"])
    by_loops = written["result"]["by_loops"]
    assert set(by_loops) == {"1", "4"} and all(set(r["accuracy_by_hops"]) == {"1", "2", "3"} for r in by_loops.values())


def test_a_run_with_loop_streams_hands_the_streams_along_the_loop_and_records_it(tmp_path, monkeypatch):
    found = script()
    monkeypatch.setattr(found, "LAYOUT", TINY)
    found.main(["flow", "--width", "16", "--streams", "2", "--seed", "0", "--steps", "2", "--out", str(tmp_path),
                "--rows", "4", "--micro", "2", "--nodes", "12", "--length", "8", "--queries", "2", "--hops", "2",
                "--device", "cpu", "--loops", "1", "--loop-from", "1", "--loop-layers", "2", "--loop-streams",
                "--observe-every", "1"])
    written = json.loads((tmp_path / "flow-w16-r2-s0.json").read_text(encoding="utf-8"))
    assert written["loop"] == {"loops": 1, "loop_from": 1, "loop_layers": 2, "loop_streams": True}
    assert math.isfinite(written["final_train_loss"])
    # a look after each update and one at the end, each pass of the loop apart
    looks = [json.loads(line) for line in (tmp_path / "flow-w16-r2-s0-observe.jsonl").read_text(encoding="utf-8")
             .splitlines()]
    assert [(one["update"], one["averaged"]) for one in looks] == [(1, False), (2, False), (2, True)]
    last = looks[-1]
    assert last["seconds"] > 0 and len(last["sets"]["loops"]["passes"]) == 2
    assert len(last["sets"]["loops"]["passes"][0]["norm"]) == 2  # one per stream handed on
    assert len(last["answers_by_pass"]) == 2
    assert set(last["answers_by_pass"][1]["accuracy_by_hops"]) == {"1", "2"}
    # which node of the chain each pass's answers name, n_0 to n_2: shares that add to at most 1, and at j = hops
    for one in last["answers_by_pass"]:
        assert set(one["node_share"]) == {"0", "1", "2"} and sum(one["node_share"].values()) <= 1 + 1e-9
        assert set(one["node_share_by_hops"]["1"]) == {"1", "2"}
        assert one["node_share_by_hops"]["1"]["1"] == pytest.approx(one["accuracy_by_hops"]["1"])
        assert one["node_share_by_hops"]["2"]["2"] == pytest.approx(one["accuracy_by_hops"]["2"])
    # whether a pass changes the answers the pass before chose: from the second pass on
    assert "changed" not in last["answers_by_pass"][0]
    assert 0 <= last["answers_by_pass"][1]["changed"] <= 1
    assert set(last["answers_by_pass"][1]["changed_by_hops"]) == {"1", "2"}
    # the chain probe: the state before the loop, then one after each pass, a node of the chain each from n0
    probe = last["chain_probe"]
    assert probe["chance"] == 1 / 12 and probe["features"] == 2 * 16 and len(probe["states"]) == 3
    assert all(set(state["accuracy"]) == set(state["needed"]) == {"0", "1", "2"} for state in probe["states"])
    # where attention looks: the looped layers (2 and 3) once per pass, the others once
    layers = last["chain_attention"]["layers"]
    assert {path: len(calls) for path, calls in layers.items()} == {
        f"layers.{n}.attention": 2 if n in (1, 2) else 1 for n in range(5)}
    assert set(layers["layers.1.attention"][1]["hops"]) == {"1", "2"}
    assert all(0 <= call["first"] <= call["links"] <= 1 + 1e-5 for calls in layers.values() for call in calls)
    # each layer's input, then the output, read at the answers alone: the looped layers once per pass
    for measure in ("answer_lens", "likeness"):
        assert {name: len(calls) for name, calls in last[measure].items()} == {
            **{f"layers.{n}": 2 if n in (1, 2) else 1 for n in range(5)}, "output": 1}
    assert set(last["answer_lens"]["layers.2"][1]["accuracy_by_hops"]) == {"1", "2"}
    assert all(-1 - 1e-5 <= call[side] <= 1 + 1e-5 for calls in last["likeness"].values() for call in calls
               for side in ("embedding", "answer"))
    # each layer skipped and run twice, read at the answers by hops, on the last look alone: unchanged, the last
    # pass's answers
    assert all("layer_effect" not in one for one in looks[:-1])
    effect = last["layer_effect"]
    assert effect["unchanged"]["loss"] == pytest.approx(last["answers_by_pass"][-1]["loss"], rel=1e-5)
    assert set(effect["unchanged"]["by_group"]) == {"1", "2"}
    assert {name: one["runs"] for name, one in effect["layers"].items()} == {
        f"layers.{n}": 2 if n in (1, 2) else 1 for n in range(5)}
    assert set(effect["layers"]["layers.1"]["twice"]["by_group"]) == {"1", "2"}
    assert set(effect["layers"]["layers.1"]["opened"]) == {"0.25", "0.5", "1.0"}
    assert set(effect["layers"]["layers.1"]["opened"]["0.5"]["by_group"]) == {"1", "2"}
    assert effect["layers"]["layers.1"]["best"]["opening"] in (0.0, 0.25, 0.5, 1.0)


def test_the_curriculum_limits_the_hops_a_training_question_asks_and_the_default_draws_are_unchanged():
    found = script()
    # from 1 hop at the first update to every hop count at update 1 + U x (hops - 1) / hops
    assert [found.hops_limit(u, 6, 12) for u in (1, 2, 3, 4, 7, 11, 12, 13, 100)] == [1, 1, 2, 2, 4, 6, 6, 6, 6]
    assert [found.hops_limit(u, 6, 0) for u in (1, 50)] == [6, 6]  # no curriculum: every hop count
    task = found.Pointers(nodes=20, length=9, queries=5, hops=6)
    plain = task.draw(30, torch.Generator().manual_seed(7))
    same = task.draw(30, torch.Generator().manual_seed(7), 6)
    assert all((a == b).all() for a, b in zip(plain, same))  # no limit draws as the limit of every hop count
    assert (plain[1] > 2).any()
    limited, hops = task.draw(30, torch.Generator().manual_seed(7), 2)
    assert hops.max() <= 2 and (limited[:, task.answers - 2] == task.HOPS + hops - 1).all()
    x, y = task.batch(30, torch.Generator().manual_seed(7), 1)
    assert (x[:, task.answers - 2] == task.HOPS).all()  # one hop asked everywhere


def test_the_chain_nodes_a_pass_names_add_to_at_most_one_and_the_asked_one_is_the_accuracy():
    task = script().Pointers(nodes=20, length=9, queries=5, hops=4)
    sequences, hops = task.draw(40, torch.Generator().manual_seed(8))
    chain, _ = task.chains(sequences)
    right = sequences[:, task.answers]
    shares = script().chain_nodes(task, right, chain, hops)  # every answer right: the node k hops after the start
    assert shares["node_share"]["0"] == 0 and sum(shares["node_share"].values()) == pytest.approx(1)
    for j in range(5):
        for k in range(1, 5):
            assert shares["node_share_by_hops"][str(j)][str(k)] == (1.0 if j == k else 0.0)
    earlier = chain.gather(2, (hops - 1)[..., None])[..., 0]  # every answer one node early
    shares = script().chain_nodes(task, earlier, chain, hops)
    assert all(shares["node_share_by_hops"][str(k)][str(k)] == 0 for k in range(1, 5))
    assert sum(shares["node_share"].values()) == pytest.approx(1) and shares["node_share"]["4"] < 1


def test_a_run_takes_the_loss_curriculum_and_layer_flags_and_records_the_layout(tmp_path, monkeypatch):
    found = script()
    monkeypatch.setattr(found, "LAYOUT", TINY)
    common = ["flow", "--width", "16", "--streams", "0", "--seed", "0", "--steps", "3", "--out", str(tmp_path),
              "--rows", "4", "--micro", "2", "--nodes", "12", "--length", "8", "--queries", "2", "--hops", "3",
              "--device", "cpu"]
    found.main([*common, "--loops", "1", "--loop-from", "1", "--loop-layers", "2", "--loop-losses", "1,2",
                "--curriculum", "3", "--window-layers", "2", "--sparse-layers", "1", "--tag", "flags"])
    written = json.loads((tmp_path / "flow-w16-r0-s0-flags.json").read_text(encoding="utf-8"))
    assert written["loop"] == {"loops": 1, "loop_from": 1, "loop_layers": 2, "loop_losses": [1.0, 2.0]}
    assert written["curriculum"] == 3
    assert written["layout"] == {"window_layers": 2, "sparse_groups": 1, "sparse_layers": 1, "layers": 7}
    assert set(written["result"]["accuracy_by_hops"]) == {"1", "2", "3"}  # the measure asks every hop count
    # the config's refusals come out as the parser's
    with pytest.raises(SystemExit) as refused:
        found.main([*common, "--loops", "2", "--loop-draw", "1,1,1", "--loop-losses", "1,1,1"])
    assert refused.value.code == 2
    with pytest.raises(SystemExit):
        found.main(["storage", *common[1:], "--curriculum", "3"])


def test_a_halting_loop_is_trained_and_its_looks_say_how_many_passes_each_hop_count_takes(tmp_path, monkeypatch):
    found = script()
    monkeypatch.setattr(found, "LAYOUT", TINY)
    found.main(["flow", "--width", "16", "--streams", "0", "--seed", "0", "--steps", "2", "--out", str(tmp_path),
                "--rows", "4", "--micro", "2", "--nodes", "12", "--length", "8", "--queries", "2", "--hops", "2",
                "--device", "cpu", "--loops", "2", "--loop-from", "1", "--loop-layers", "2", "--loop-halt",
                "--loop-halt-weight", "0.05", "--observe-every", "2"])
    written = json.loads((tmp_path / "flow-w16-r0-s0.json").read_text(encoding="utf-8"))
    assert written["loop"] == {"loops": 2, "loop_from": 1, "loop_layers": 2, "loop_halt": True,
                               "loop_halt_weight": 0.05}
    assert math.isfinite(written["final_train_loss"])
    last = [json.loads(line) for line in (tmp_path / "flow-w16-r0-s0-observe.jsonl").read_text(encoding="utf-8")
            .splitlines()][-1]["loop_halt"]
    assert set(last["passes"]["by_hops"]) == {"1", "2"} and 1 <= last["passes"]["overall"] <= 3
    assert len(last["exit"]) == 3 and 1 <= last["everywhere"] <= 3
    assert sum(one["1"] for one in last["exit"]) == pytest.approx(1)  # the exit probabilities of a question add to 1


def test_a_halting_loop_cannot_have_a_target_for_each_pass(tmp_path):
    with pytest.raises(SystemExit):
        script().main(["flow", "--width", "16", "--streams", "0", "--seed", "0", "--steps", "1", "--out",
                       str(tmp_path), "--loops", "2", "--loop-halt", "--step-targets"])

def test_a_pass_schedule_becomes_the_updates_of_each_number_of_passes():
    found = script()
    assert found.schedule_updates(((1, 0.2), (2, 0.2), (3, 0.2), (4, 0.2), (5, 0.2)), 10) == (
        (1, 2), (2, 2), (3, 2), (4, 2), (5, 2))
    assert found.schedule_updates(((5, 0.5), (4, 0.125), (3, 0.125), (2, 0.125), (1, 0.125)), 16) == (
        (5, 8), (4, 2), (3, 2), (2, 2), (1, 2))
    assert found.schedule_updates(((1, 0.1), (2, 0.9)), 3) == ((2, 3),)  # a share under half an update is dropped
    for bad in (((1, 0.5),), ((1, 0.5), (0, 0.5)), ((1, 1.5), (2, -0.5)), ()):
        with pytest.raises(ValueError):
            found.schedule_updates(bad, 10)


def test_a_run_under_a_pass_schedule_records_it_and_the_parser_refuses_what_needs_a_fixed_number(tmp_path, monkeypatch):
    found = script()
    monkeypatch.setattr(found, "LAYOUT", TINY)
    common = ["flow", "--width", "16", "--streams", "0", "--seed", "0", "--steps", "4", "--out", str(tmp_path),
              "--rows", "4", "--micro", "2", "--nodes", "12", "--length", "8", "--queries", "2", "--hops", "3",
              "--device", "cpu", "--loops", "2", "--loop-from", "1", "--loop-layers", "2"]
    found.main([*common, "--pass-schedule", "1:0.5,3:0.25,2:0.25", "--eval-loops", "1", "--tag", "scheduled"])
    written = json.loads((tmp_path / "flow-w16-r0-s0-scheduled.json").read_text(encoding="utf-8"))
    assert written["pass_schedule"] == {"shares": [[1, 0.5], [3, 0.25], [2, 0.25]],
                                        "updates": [[1, 2], [3, 1], [2, 1]]}
    assert written["loop"]["loop_schedule"] == [[1, 2], [3, 1], [2, 1]] and set(written["result"]["by_loops"]) == {"1"}
    for refused in (["--loop-draw", "1,1,1"], ["--loop-losses", "1,1,1"], ["--step-targets"], ["--loops", "1"]):
        with pytest.raises(SystemExit) as error:
            found.main([*common, "--pass-schedule", "1:0.5,3:0.5", *refused])
        assert error.value.code == 2
    for bad in ("1:0.5,2:0.4", "4:1", "x:1", "1"):  # shares not summing to 1, too many passes, not pairs
        with pytest.raises(SystemExit):
            found.main([*common, "--pass-schedule", bad])
    with pytest.raises(SystemExit):
        found.main([*(c for c in common if c not in ("--loops", "2")), "--pass-schedule", "1:1"])
