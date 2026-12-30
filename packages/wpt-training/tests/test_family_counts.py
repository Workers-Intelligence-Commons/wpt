"""The sizes of the model families against the models they train: wpt_orders.counts counts the
parameters each model has, and a size reads exactly the start of the
corpus it shares."""

from pathlib import Path

import numpy as np
import pytest
import torch

from wpt_model.spelling import Spelling
from wpt_model.key_memory import HEADS, TOP, KeyMemory
from wpt_model import PARTS, ModelConfig, WPT
from wpt_model.engram import Engram, MemoryHead
from wpt_model.experts import Experts
from wpt_model.window_memory import Scorer
from wpt_orders import Orders, counts, family
from dock import api
from wpt_corpus.files import DockFiles
from wpt_corpus.shards import write_shard
from wpt_telemetry import Telemetry
from wpt_tokenizer import END
from wpt_training import Data, Strategy, load_step

ROOT = Path(__file__).resolve().parents[3]


def models():
    """The model section of every size of every family of the repository, by its FAMILY:SIZE."""
    repo = Orders(ROOT)
    return {f"{name}:{size}": repo.model_order(f"{name}:{size}")["model"]
            for name in repo.names("family") for size in family.sizes(repo.family(name))}


# options a row may turn on (the screen of 13/12), each at its value when off
OPTIONS = {"rebalance": False, "multipliers": "none", "residual_streams": 0, "future_summary": 0, "latent_steps": 0,
           "attention_start": "plain", "branches": 1, "feedback": False, "parallax": [], "window_memory": 0,
           "loglinear_layers": [], "depth_memory": "none", "loop_groups": 1, "loop_lora": 0, "delta_loop": 0,
           "loop_tbptt": 0, "loop_last_kv": False, "loop_transition": "none", "loop_mixture": 0, "loop_draw": [],
           "loop_mixture_coda": "each", "loop_own_router": False, "loop_clr": False,
           "loop_fern_anchor": False, "loop_srp": False, "loop_losses": []}


OWN = ("forget_gate", "softpick", "parallax", "mixed_activations")  # options a size may hold that refuse or repeat
# some of the changes the count test adds (Loop KV, latent steps, mixed activations)


def _measured(model):
    """(config, model built on the meta device, its tables' parameters, all its parameters) for a size's model."""
    config = ModelConfig(vocab_size=32768, block_size=32768, **model)
    with torch.device("meta"):
        built = WPT(config)
    parts = built.parts()
    tables = (sum(p.numel() for p in parts["embedding"]) + built.head.weight.numel()  # the head's facets are not a table
              + (built.memory_head.out.weight.numel() if built.memory_head is not None else 0)
              + (built.future.bias.numel() if hasattr(built, "future") else 0))  # the summary's bias per token
    return config, built, tables, sum(p.numel() for p in built.parameters())


def test_the_counts_are_the_parameters_of_the_model_each_size_builds():
    # the count without the vocabulary tables decides a size's tokens per parameter: it must be the model's own,
    # so it is checked against the model wpt_model builds at every size
    for size, model in models().items():
        if model.get("table_bands"):  # the bands' rows and projections, on the one table they need
            with torch.device("meta"):
                banded = WPT(ModelConfig(vocab_size=32768, block_size=32768, **model))
            rows = sum(p.numel() for p in banded.band_rows()) + banded.head.parametrizations.weight.original.numel()
            every = sum(p.numel() for p in banded.parameters())
            assert counts.parameters(model, 32768) == (every - rows, every), size
        # the rest on the plain table, untied and tied
        model = {key: value for key, value in model.items() if key not in ("tied_tables", "table_bands", "table_factor")}
        config, built, tables, everything = _measured(model)
        assert counts.parameters(model, 32768) == (everything - tables, everything), size
        assert tuple(counts.layer_kinds(model)) == config.kinds and counts.layer_count(model) == config.n_layer
        if any(key in model for key in OWN):  # the changes below from the size without them, as they refuse some
            model = {key: value for key, value in model.items() if key not in OWN}
            config, built, tables, everything = _measured(model)
        with torch.device("meta"):
            tied = WPT(ModelConfig(vocab_size=32768, block_size=32768, **model, tied_tables=True))
        one_table = sum(p.numel() for p in tied.parameters())
        assert counts.parameters({**model, "tied_tables": True}, 32768) == (everything - tables, one_table), size
        assert one_table == everything - built.head.weight.numel(), size  # the embedding table is gone
        if any(model.get(key, off) != off for key, off in OPTIONS.items()):
            continue  # an option's own row: the variants below, some of which refuse it, run on the rows without
        # a loop over the first half: the loop's output and the coda's first sublayer take the sums of one
        # boundary, and nothing else changes
        looping = {**model, "loops": 1, "loop_layers": config.first_half, "layer_losses": 0.0, "grow_from": {},  # no loss of its own
                   "loop_from": 0, "loop_own_mix": False, "loop_message": 0}  # a loop from the first layer,
        with torch.device("meta"):                                                   # every pass the same sums
            coda = WPT(ModelConfig(vocab_size=32768, block_size=32768, **looping))
        own = sum(p.numel() for p in built.pass_residuals.parameters()) if model.get("loop_own_mix") else 0
        own += sum(p.numel() for p in built.loop_gates.parameters()) if model.get("loop_message") else 0
        assert sum(p.numel() for p in coda.parameters()) == everything - own, size  # less each pass's own sums, gates
        assert counts.parameters(looping, 32768) == (everything - own - tables, everything - own), size
        # loop KV: each window and exact layer's Memory
        recalling = {**model, "loops": 1, "loop_layers": None, "loop_kv": True, "value_residual": False, "loop_decay": 1, "layer_losses": 0.0, "grow_from": {},
                     "loop_from": 0, "loop_own_mix": False, "loop_message": 0,
                     "memory_head": 0, "delta_layers": []}  # Loop KV excludes these
        with torch.device("meta"):
            kv = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **recalling)).parameters())
        memory = model.get("memory_head", 0) * 32768 + (sum(p.numel() for p in built.memory_head.parameters())
                                                       if built.memory_head is not None else 0)
        # Loop KV excludes the Gated DeltaNet layers, so the model it is compared with drops them too
        without = counts.parameters({**model, "delta_layers": []}, 32768)[1]
        assert kv > without - memory and counts.parameters(recalling, 32768)[1] == kv, size
        # latent steps: the halting router, a weight and a bias
        thinking = {**model, "latent_steps": 2, "loops": 0, "layer_losses": 0.0, "loop_decay": 1, "loop_layers": None,
                    "loop_from": 0, "loop_own_mix": False, "loop_message": 0, "loop_kv": False}
        with torch.device("meta"):
            steps = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **thinking)).parameters())
        assert steps == everything - own + model["d_model"] + 1 and \
            counts.parameters(thinking, 32768) == (steps - tables, steps), size
        # the poisson start: each window layer's and the MTP block's rotary query and key biases
        biased = {**model, "attention_start": "poisson", "differential": False}
        with torch.device("meta"):
            plain = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768,
                                                           **{**biased, "attention_start": "plain"})).parameters())
            poisson = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **biased)).parameters())
        assert poisson > plain and counts.parameters(biased, 32768) == (poisson - tables, poisson), size
        # branches: the layers of the first half but the first run twice, side by side, then their fusion
        branched = {**model, "branches": 2, "branch_from": 1, "branch_layers": config.first_half - 1, "loops": 0,
                    "loop_layers": None, "loop_kv": False, "loop_decay": 1, "layer_losses": 0.0, "grow_from": {},
                    "value_residual": False, "expert_pool": 1, "loop_from": 0, "loop_own_mix": False,
                    "loop_message": 0, "decay_last_pass": False, "loop_losses": None}
        if config.window_layers:  # (a first half of one layer leaves no layer to branch after the first)
            with torch.device("meta"):
                two = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **branched)).parameters())
            assert counts.parameters(branched, 32768) == (two - tables, two), size
        # log-linear Gated DeltaNets, forward and bilateral, in the first window layer: each holds its levels'
        # weights, and a bilateral one its origin branch's too
        for mode in ("forward", "bilateral"):
            leveled = {**model, "delta_layers": [1], "loglinear_layers": [1], "loglinear_mode": mode,
                       "value_residual": False, "loop_kv": False, "grow_from": {}}
            with torch.device("meta"):
                held = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **leveled)).parameters())
            assert counts.parameters(leveled, 32768) == (held - tables, held), size
        # grouped experts: a router per group, so twice the groups hold more
        grouped = {**model, "expert_groups": 2 * model.get("expert_groups", 1), "expert_pool": 1}
        if grouped.get("latent_width") is None or grouped["latent_width"] % grouped["expert_groups"] == 0:
            # (a removal's latent width of 1 cannot split into groups: no grouped model of it exists; a model
            # whose every layer routes by hash has no router to repeat per group)
            with torch.device("meta"):
                two = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **grouped)).parameters())
            assert (two > everything or model.get("expert_pool", 1) > 1 or config.hash_layers >= config.n_layer) and \
                counts.parameters(grouped, 32768) == (two - tables, two), size
        # differential attention, over twice the heads: the output and the gate read half of them, and each layer
        # holds its lambdas and its pair's norm
        paired = {**model, "attention_heads": 2 * model["attention_heads"], "differential": True}
        with torch.device("meta"):
            pairs = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **paired)).parameters())
        assert counts.parameters(paired, 32768) == (pairs - tables, pairs), size
        # Parallax in every kind of layer: each attention, the multi-token prediction block's too, holds W_R and
        # its norm
        probed = {**model, "parallax": ["window", "exact", "sparse"]}
        with torch.device("meta"):
            held = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **probed)).parameters())
        assert counts.parameters(probed, 32768) == (held - tables, held), size
        # a pool of experts: each router-balanced layer's router chooses among its pool's, held once
        pooled = {**model, "expert_pool": 2 * model.get("expert_pool", 1), "expert_groups": 1}
        if (config.n_layer > config.hash_layers and (config.n_layer - config.hash_layers) % pooled["expert_pool"] == 0
                and model.get("expert_groups", 1) == 1):
            with torch.device("meta"):
                shared = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **pooled)).parameters())
            assert shared > everything and counts.parameters(pooled, 32768) == (shared - tables, shared), size
        # a shared capacity: each router-balanced layer holds its depth router
        depth = {**model, "shared_capacity": model.get("shared_capacity", 1) / 2}
        with torch.device("meta"):
            gated = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **depth)).parameters())
        assert gated >= everything and counts.parameters(depth, 32768) == (gated - tables, gated), size
        # Multi-Gate Residuals: a query per sum instead of a query and a norm, and a gate per sublayer after the
        # first n - 1 of each run of the layers (4 streams where every run has 8 sublayers or more)
        streams = {**model, "residual_streams": 4 if min(config.residual_parts) >= 8 else 2,
                   "residual_groups": 2 * config.n_layer, "depth_scale": "none", "grow_from": {}}
        with torch.device("meta"):
            gated = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **streams)).parameters())
        assert counts.parameters(streams, 32768) == (gated - tables, gated), size
        # null experts: each routed layer's router scores them too, and they hold nothing else
        nulls = {**model, "null_experts": model.get("null_experts", 0) + 4}
        with torch.device("meta"):
            held = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **nulls)).parameters())
        routed = config.n_layer > config.hash_layers  # a model whose every layer routes by hash has no router
        assert (held > everything or not routed) and counts.parameters(nulls, 32768) == (held - tables, held), size
        # mixed activations: each layer's weights of the activations its shared experts and groups mix
        mixing = {**model, "mixed_activations": 7}
        with torch.device("meta"):
            held = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **mixing)).parameters())
        assert held > everything and counts.parameters(mixing, 32768) == (held - tables, held), size
        assert counts.active_parameters(mixing) - counts.active_parameters(model) == held - everything, size  # all used
        # multipliers: a scale per row and column of every multiplied matrix, or one per matrix
        for scaled in ({"multipliers": "vector", "multiplied": None},
                       {"multipliers": "scalar", "multiplied": ["attention", "routed"]}):
            with torch.device("meta"):
                scaling = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768,
                                                                 **{**model, **scaled})).parameters())
            assert counts.parameters({**model, **scaled}, 32768) == (scaling - tables, scaling), size
        # Future Summary Prediction's head: its layer counts with the rest, its bias with the vocabulary's tables
        summing = {**model, "future_summary": 12}
        with torch.device("meta"):
            summary = WPT(ModelConfig(vocab_size=32768, block_size=32768, **summing))
        held = sum(p.numel() for p in summary.parameters())
        assert held > everything and counts.parameters(summing, 32768) == (held - tables - 32768, held), size
        # with multipliers, the summary's feed-forward has them as the multi-token prediction block's does
        scaled = {**summing, "multipliers": "vector"}
        with torch.device("meta"):
            held = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **scaled)).parameters())
        assert counts.parameters(scaled, 32768) == (held - tables - 32768, held), size
        # latent feedback: W^U, W^G and their two norms, beside the rest (no loop, no loss per layer)
        if not model.get("loops") and not model.get("layer_losses"):
            fed = {**model, "feedback": True}
            with torch.device("meta"):
                fusing = WPT(ModelConfig(vocab_size=32768, block_size=32768, **fed))
            fusing = sum(p.numel() for p in fusing.parameters())
            assert fusing > everything and counts.parameters(fed, 32768) == (fusing - tables, fusing), size
        # a window memory: its scorer, and each window layer's key per slot (not loop KV's)
        remembering = {**model, "window_memory": 4, "loop_kv": False}
        with torch.device("meta"):
            kept = sum(p.numel() for p in WPT(ModelConfig(vocab_size=32768, block_size=32768, **remembering)).parameters())
        assert kept > everything and counts.parameters(remembering, 32768) == (kept - tables, kept), size


def test_the_counts_of_the_parameters_one_token_uses_are_those_of_the_model_each_size_builds():
    # the model's own count without the vocabulary tables, less the routed experts a token does not reach
    # (n_experts - top_k of each group's stacked experts), less the rows a memory of product keys does not read,
    # less Engram's lookup tables, and less the window memory's scorer
    for size, model in [(size, variant) for size, model in models().items()
                        for variant in (model, {**model, "multipliers": "vector", "multiplied": None})]:
        with torch.device("meta"):
            built = WPT(ModelConfig(vocab_size=32768, block_size=32768, **model))
        unused = tables = 0
        for module in built.modules():
            if isinstance(module, Experts):
                holder = module if module.pool is None else module.pool  # its routed experts' multipliers, if any
                scales = sum(p.numel() for p in holder.multipliers.parameters()) if holder.multipliers is not None else 0
                routed = (sum(p.numel() for p in module.weights()) + scales) // module.sharers  # a pool is held once
                reached = round(module.k * module.per / module.slots)  # of top_k choices, the experts among them
                unused += routed - routed * module.sharers // module.n * reached * module.groups  # in each group
                shared = sum(p.numel() for p in module.shared.parameters())
                unused += shared - round(shared * module.capacity)  # the shared experts its tokens skip
            if isinstance(module, (Engram, MemoryHead)):
                tables += sum(p.numel() for p in module.tables.parameters())
            if isinstance(module, Spelling):
                tables += module.table.weight.numel()
            if isinstance(module, KeyMemory):  # the value rows a token does not read
                unused += module.values.numel() - HEADS * TOP * module.values.shape[1]
            if isinstance(module, Scorer):  # the window memory's scorer runs once per chunk, not for a token
                unused += sum(p.numel() for p in module.parameters())
        assert unused > 0
        assert counts.active_parameters(model) == counts.parameters(model, 0)[0] - unused - tables, size


@pytest.mark.parametrize("reads", [
    {"loop_reads": 16}, {"loop_reads": 16, "loop_blocks": True, "loop_normed": True},
    {"loop_message": 16, "loop_own_mix": True, "loop_draw": [1, 1, 3, 1, 1]},
    {"loop_message": 16, "loop_own_mix": True, "loop_schedule": [[1, 3], [5, 2], [2, 5]]},
    {"loop_message": 16, "loop_blocks": True, "loop_anchor": True, "loop_own_mix": False},
    {"loop_message": 16, "loop_reads": 8, "loop_blocks": True, "loop_history": True},
    {"loop_reads": 8, "loop_message": 16, "loop_blocks": True, "loop_anchor": True, "loop_own_mix": False,
     "loop_draw": [1, 1, 3, 1, 1]}])
def test_the_counts_of_the_loop_s_reads_are_the_parameters_of_the_model_they_build(reads):
    # the loop's reads (wpt_model.loop_reads) on a family row that loops the middle through a gated message
    model = {**Orders(ROOT).model_order("cobaye:32-t100-inkling-middle")["model"], **reads}
    config, built, tables, everything = _measured(model)
    assert counts.parameters(model, 32768) == (everything - tables, everything)
    assert counts.active_parameters(model) < everything - tables


@pytest.mark.parametrize("handed", [{"loop_own_mix": True}, {"loop_own_mix": False, "loop_reads": 8, "loop_blocks": True}])
def test_the_counts_of_streams_handed_along_a_loop_are_the_parameters_of_the_model_they_build(handed):
    # loop_streams: the loop's and the coda's every sublayer gates, the prelude's and the loop's runs hold no pool
    # for the output head, the loop's and the coda's one for their first sublayer
    model = {**Orders(ROOT).model_order("cobaye:32-t100-inkling-middle")["model"], "residual_streams": 2,
             "loop_streams": True, **handed}
    config, built, tables, everything = _measured(model)
    assert counts.parameters(model, 32768) == (everything - tables, everything)


@pytest.fixture
def dataset(tmp_path):
    """A dock holding 4 token files of 100 tokens each, token i at place i
    of the corpus's plain text, each file its own text; and the corpus's
    record."""
    dock = (tmp_path / "dock").as_uri()
    shards = []
    for i in range(4):
        path = tmp_path / f"{i}.parquet"
        digest = write_shard(path, [(list(range(100 * i, 100 * i + 100)), f"s{i}", f"s{i}/d", "p", 0)])
        stored = api.put_from(dock, f"corpora/d/{digest}.parquet", path)
        shards.append({"key": stored["key"], "sha256": stored["sha256"], "token_sha256": digest, "rows": 1,
                       "tokens": 100})
    record = {"shards": {"plain": shards}, "total_tokens": 400}
    return DockFiles(dock, tmp_path / "reader"), record


def windows(dock, record, prefix, stream_shards=None):
    """Every window the read-text step draws reading its prefix 20 times in updates of 8 windows of 16 tokens."""
    step = load_step({"step": "read-text", "settings": {
        "stages": [{"block_size": 16, "share": 1}], "tokens_per_update": 128, "prefix_tokens": prefix,
        "readings": 20}}, PARTS)
    step.check_corpus(record, dock)
    data = Data(step.name, dock, record, None, Strategy(torch.device("cpu")), Telemetry.off(), lambda _: None, 1337,
                1, stream_shards=stream_shards)
    environment = step.start_environment(data)
    try:
        [stage] = step.stages()
        found = [x.numpy() for update in range(1, stage["steps"] + 1) for x, _ in environment.batch(update, None, None)]
        return np.concatenate(found), environment.learned
    finally:
        environment.close()


@pytest.mark.parametrize("stream_shards", [None, 2])
def test_a_smaller_size_reads_exactly_the_start_of_the_corpus_built_for_a_larger_one(dataset, stream_shards):
    # a prefix of 250 tokens ends inside the third token file: every window is a run of the first
    # 250 tokens, the windows reach its end, and the step learned from those 250 tokens alone; the
    # same windows on every run
    dock, record = dataset
    found, learned = windows(dock, record, 250, stream_shards)
    opened = found[:, 0] == END  # half the windows opened by END, the rest a run of the corpus's tokens
    assert opened.any() and (~opened).any() and (opened | (found[:, 0] == found[:, 1] - 1)).all()
    assert (found[:, 2:] == found[:, 1:-1] + 1).all()
    assert found[:, 1:].min() >= 0 and found[:, 1:].max() <= 249 and found[:, 1:].max() >= 240
    assert learned == {"plain": 250}
    again, _ = windows(dock, record, 250, stream_shards)
    assert (found == again).all()
    # the largest size's prefix: the whole corpus
    everything, learned = windows(dock, record, 400, stream_shards)
    assert everything.max() >= 250 and learned == {"plain": 400}


def test_a_prefix_longer_than_the_corpus_is_refused_before_any_step_runs(dataset):
    dock, record = dataset
    with pytest.raises(ValueError, match="reads the first 401 tokens; the corpus has 400"):
        windows(dock, record, 401)


def test_half_the_windows_open_on_end_drawn_by_their_key_and_seed_alone():
    # text-windows.py, _opened: whether a window's first token is read as END depends on its key (its place in
    # the walk) and the seeds only, so the same window opens the same way on any machine, whatever batch it is in
    import importlib
    module = importlib.import_module("wpt_training.environments.text-windows")
    rows = np.arange(4000 * 3).reshape(4000, 3) % 200
    keys = list(range(0, 4000 * 7, 7))
    once = module._opened(rows.copy(), keys, 1337, 1)
    opened = once[:, 0] == END
    assert abs(opened.mean() - module.OPENED) < 0.03
    reversed_ = module._opened(rows[::-1].copy(), keys[::-1], 1337, 1)
    assert (reversed_[::-1] == once).all()
    assert (module._opened(rows.copy(), keys, 1338, 1)[:, 0] == END).tolist() != opened.tolist()
