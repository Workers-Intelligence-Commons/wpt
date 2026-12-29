import importlib.util
import shutil
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from wpt_model import BALANCING, MULTI_TOKEN_PREDICTION, PARTS, ROUTERS, WPT, ModelConfig, Routes
from wpt_model import attention
from wpt_model.experts import Experts
from wpt_model.layers import expert_forward, grouped_experts
from wpt_model import model as model_module
from wpt_model.sequence import WHOLE
from wpt_model.model import Head, _fused_loss, fused_loss_failure
from wpt_utils.device import select_device

TINY = dict(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)


@pytest.fixture
def few_chosen(monkeypatch):
    """Exact layers pick 16 tokens instead of 1,024, so that the choice
    matters within a few hundred tokens."""
    monkeypatch.setattr(attention, "TOP_K", 16)


@pytest.mark.parametrize("changes", [{}, {"value_residual": True}, {"canon_layers": True}, {"differential": True},
                                     {"shared_capacity": 0.5}, {"engram_word": 4}, {"head_facets": 3}, {"memory_head": 8}, {"context_routing": True}, {"key_memory_layers": [1], "key_memory_rows": 256}, {"spelling": "input", "spelling_buckets": 64}, {"spelling": "both", "spelling_buckets": 64}, {"delta_layers": [1]}, {"expert_pool": 2, "window_layers": 3}, {"residual_streams": 4, "residual_groups": 10}, {"attention_start": "poisson"},
                                     {"parallax": ["window", "exact", "sparse"]},
                                     {"softpick": True, "parallax": ["window", "exact", "sparse"]},
                                     {"forget_gate": ["window", "exact", "sparse"]},
                                     {"delta_layers": [1], "loglinear_layers": [1], "loglinear_mode": "bilateral"},
                                     {"tied_tables": True, "table_bands": [0.5], "table_factor": 4},
                                     {"softpick": True, "forget_gate": ["window", "exact", "sparse"]},
                                     {"parallax": ["window", "exact", "sparse"], "softpick": True,
                                      "forget_gate": ["window", "exact", "sparse"], "mixed_activations": 7,
                                      "tied_tables": True, "table_bands": [0.5], "table_factor": 4}])
def test_a_token_never_changes_the_scores_before_it(few_chosen, changes):
    # a language model must not see ahead: changing token 150 leaves every
    # score at positions 0 .. 149 as it was, through the window layers, the
    # exact layers (their choice of tokens too), the sparse layers, Engram,
    # the experts and Attention Residuals; 300 tokens let the window slide
    # and the exact layers choose
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 300, **changes})).eval()
    with torch.no_grad():  # the residual's weights and Canon's convolutions away from their start
        for name, p in model.named_parameters():
            if name.endswith(".mix") or "_canon." in name or ".probe.norm." in name:
                p.normal_(0, 0.5)
    ids = torch.randint(50, (2, 300))
    changed = ids.clone()
    changed[:, 150] = (ids[:, 150] + 1) % 50
    with torch.no_grad():
        before, after = model(ids), model(changed)
    assert torch.allclose(before[:, :150], after[:, :150], atol=1e-5)
    assert not torch.allclose(before[:, 150], after[:, 150])


def test_quantile_balancing_gives_each_expert_its_share():
    # a router that favours some experts ends up sending each one about k/n
    # of the tokens, with no auxiliary loss
    torch.manual_seed(0)
    experts = Experts(ModelConfig(**{**TINY, "n_experts": 8}), hashed=False)
    with torch.no_grad():
        experts.router.weight[:3] += 0.5  # with inputs of positive mean, experts 0, 1 and 2 score higher
    x, ids = torch.randn(4, 256, 16) + 0.5, torch.zeros(4, 256, dtype=torch.long)

    def shares():
        chosen, _ = experts.route(x.reshape(-1, 16), ids.reshape(-1))
        return torch.bincount(chosen.reshape(-1), minlength=8) / chosen.numel()

    assert shares().max() > 0.3
    experts.train()
    for _ in range(40):  # the same batch each step: the biases settle
        experts(x, ids)
        experts.balance(lambda tensor, op: tensor)
    assert torch.allclose(shares(), torch.full((8,), 1 / 8), atol=0.02)


def test_expert_groups_route_each_slice_within_its_own_group_and_balance_each_group_on_its_own():
    # experts.py with expert_groups 2: each token's two slices of the latent choose k experts each among their own
    # group's (group 1's from n on), hash-routed layers too, and the balance gives each expert of each group k/n of
    # the slices with its group's biases at mean 0, a router that favours one group's experts included
    torch.manual_seed(0)
    config = ModelConfig(**{**TINY, "n_experts": 8, "expert_groups": 2})
    experts = Experts(config, hashed=False)
    with torch.no_grad():
        experts.router.weight[:3] += 0.5  # group 0's experts 0, 1 and 2 score higher
    x, ids = torch.randn(4, 256, 16) + 0.5, torch.randint(50, (4, 256))

    def chosen():
        found, weights = experts.route(x.reshape(-1, 16), ids.reshape(-1))
        assert torch.allclose(weights.sum(-1), torch.ones(len(weights)))
        return found

    for routed in (chosen(), Experts(config, hashed=True).route(x.reshape(-1, 16), ids.reshape(-1))[0]):
        group = torch.arange(len(routed)) % 2
        assert ((routed // 8) == group[:, None]).all()
    experts.train()
    for _ in range(40):
        experts(x, ids)
        experts.balance(lambda tensor, op: tensor)
    shares = torch.bincount(chosen().reshape(-1), minlength=16) / (chosen().numel() / 2)
    assert torch.allclose(shares, torch.full((16,), 1 / 8), atol=0.02)
    assert torch.allclose(experts.bias.view(2, 8).mean(1), torch.zeros(2), atol=1e-6)
    assert experts(x, ids).shape == x.shape


def test_a_pool_of_experts_is_held_once_and_each_of_its_layers_chooses_among_all_of_it():
    # experts.py, ExpertPool: with expert_pool 2, layers 4 and 5 (the first two router-balanced ones) read the
    # same 2 n_experts experts, each through its own router; the model holds the pool once, as many parameters as
    # two layers' own experts, and each router scores twice as many experts
    alone = WPT(ModelConfig(**{**TINY, "window_layers": 3}))
    pooled = WPT(ModelConfig(**{**TINY, "window_layers": 3, "expert_pool": 2}))
    fourth, fifth = pooled.layers[3].experts, pooled.layers[4].experts
    assert all(a is b for a, b in zip(fourth.weights(), fifth.weights()))
    assert fourth.weights()[0].shape[0] == 2 * TINY["n_experts"] and fourth.router.out_features == 2 * TINY["n_experts"]
    assert not hasattr(pooled.layers[2].experts, "router") and pooled.layers[2].experts.pool is None
    routers = (pooled.config.n_layer - 3) * TINY["d_model"] * TINY["n_experts"]  # each router's extra scores
    assert sum(p.numel() for p in pooled.parameters()) == sum(p.numel() for p in alone.parameters()) + routers
    assert {name.split(".")[0] for name, _ in pooled.named_parameters() if "w_gate" in name} == {"layers", "pools"}
    loss = pooled(torch.randint(50, (2, 16)), targets=(torch.randint(50, (2, 16)),))
    loss.backward()
    assert pooled.pools[0].w_gate.grad is not None and pooled.pools[0].w_gate.grad.abs().sum() > 0


def test_a_shared_capacity_sends_its_share_of_the_tokens_through_the_shared_experts_and_the_rest_past_them():
    # experts.py with shared_capacity 0.25: once balanced, a quarter of the tokens pass, each weighted by its
    # depth router's score; a token that does not pass gets the routed experts alone; hash-routed layers have no
    # depth router
    torch.manual_seed(0)
    config = ModelConfig(**{**TINY, "shared_capacity": 0.25})
    experts = Experts(config, hashed=False)
    x, ids = torch.randn(4, 256, 16) + 0.5, torch.randint(50, (4, 256))
    experts.train()
    for _ in range(5):
        experts(x, ids)
        experts.balance(lambda tensor, op: tensor)
    experts.eval()
    flat = x.reshape(-1, 16)
    weights = experts._passes(flat, False)
    assert abs((weights > 0).float().mean() - 0.25) < 0.02
    passing = torch.sigmoid(experts.depth(flat)).squeeze(-1)
    assert torch.equal(weights[weights > 0], passing[weights > 0])
    with torch.no_grad():
        got = experts(x, ids).reshape(-1, 16)
        shared = sum(expert(flat) for expert in experts.shared)
        routed = experts.up(experts.latent_norm(experts._routed(flat, experts.down(flat), ids.reshape(-1), False,
                                                                None, None, 0)))
    assert torch.allclose(got, weights[:, None] * shared + routed, atol=1e-6)
    assert not hasattr(Experts(config, hashed=True), "depth")


@pytest.mark.parametrize("groups", [1, 2])
def test_null_experts_take_their_share_of_the_choices_and_of_the_weights_and_compute_nothing(groups):
    # experts.py with null_experts 2 beside 8 experts per group and k 3: the balance gives every choice, nulls
    # included, k/10 of the slices; a slice's output is the sum over its chosen experts alone of weight x expert,
    # the weights summing to one over the k choices; a slice that chose nulls only gets nothing; hash-routed
    # layers have no nulls
    torch.manual_seed(0)
    config = ModelConfig(**{**TINY, "n_experts": 8, "top_k": 3, "null_experts": 2, "expert_groups": groups})
    experts = Experts(config, hashed=False)
    x, ids = torch.randn(4, 256, 16) + 0.5, torch.randint(50, (4, 256))
    experts.train()
    for _ in range(40):
        experts(x, ids)
        experts.balance(lambda tensor, op: tensor)
    experts.eval()
    chosen, weights = experts.route(x.reshape(-1, 16), ids.reshape(-1))
    assert torch.allclose(weights.sum(-1), torch.ones(len(weights)))
    shares = torch.bincount(chosen.reshape(-1), minlength=10 * groups) / (len(chosen) / groups)
    assert torch.allclose(shares, torch.full((10 * groups,), 3 / 10), atol=0.03)
    assert (Experts(config, hashed=True).route(x.reshape(-1, 16), ids.reshape(-1))[0] % 8 < 8).all()
    assert Experts(config, hashed=True).slots == 8

    flat = x.reshape(-1, 16)[:3]
    z = experts.down(flat)
    picks = torch.tensor([[8, 9, 0], [1, 8, 2], [8, 9, 3]])  # group 0's choices: 8 and 9 are its nulls
    if groups == 2:  # group 1's choices are numbered from 10, its experts from 8
        picks = torch.stack([picks, picks + 10], 1).reshape(-1, 3)
    given = torch.rand(len(picks), 3)
    given = given / given.sum(-1, keepdim=True)
    given[0] = torch.tensor([0.5, 0.5, 0.0])  # token 0's first slice: nulls only, and an expert at weight 0
    experts.route = lambda *args, **kwargs: (picks, given)
    u = experts._routed(flat, z, None, False, None, None, 0).reshape(len(picks), -1)
    slices = z.reshape(len(picks), -1)
    for row in range(len(picks)):
        expected = torch.zeros_like(slices[row])
        for choice, weight in zip(picks[row].tolist(), given[row]):
            group, j = divmod(choice, 10)
            if j < 8:
                e = group * 8 + j
                expected += weight * expert_forward(slices[row][None], experts.w_gate[e], experts.w_up[e],
                                                    experts.w_down[e])[0]
        assert torch.allclose(u[row], expected, atol=1e-6), row
    assert (u[0] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped matrix multiplications need a CUDA device")
def test_null_experts_give_nothing_through_the_grouped_matrix_multiplications():
    # the CUDA path (BF16 tokens) sorts the nulls' copies after every expert's, past the last end the grouped
    # multiplications read: their rows must come out as zeros and the rest as the loop over experts gives them
    torch.manual_seed(0)
    config = ModelConfig(**{**TINY, "n_experts": 8, "top_k": 3, "null_experts": 2})
    experts = Experts(config, hashed=False)
    flat = torch.randn(300, 16)
    picks = torch.randint(10, (300, 3))
    picks[0] = torch.tensor([8, 9, 8])  # nulls only
    given = torch.rand(300, 3)
    given = given / given.sum(-1, keepdim=True)
    experts.route = lambda *args, **kwargs: (picks.to(flat.device), given.to(flat.device))
    with torch.no_grad():
        expected = experts._routed(flat, experts.down(flat), None, False, None, None, 0)
        experts.cuda()
        flat = flat.cuda()
        got = experts._routed(flat, experts.down(flat).bfloat16(), None, False, None, None, 0).float().cpu()
    assert (got[0] == 0).all() and torch.isfinite(got).all()
    assert torch.allclose(got, expected, atol=0.05, rtol=0.05)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped matrix multiplications need a CUDA device")
def test_grouped_experts_equal_each_expert_on_its_own_tokens_with_an_expert_that_has_none():
    # the CUDA path of Experts._routed (BF16 tokens) must give what the loop
    # over experts gives, in outputs and in every weight's gradient, the
    # gradient of an expert no token chose being zero; on a GPU where
    # grouped.py's kernels run, the experts' tokens span several of their
    # tiles of 64 rows, the last one part empty
    torch.manual_seed(0)
    n, E, L = 4, 16, 8
    sizes = [5, 0, 150, 64]  # expert 1 has no token
    weights = [torch.randn(n, E, L, device="cuda") for _ in range(2)] + [torch.randn(n, L, E, device="cuda")]
    x = torch.randn(sum(sizes), L, device="cuda").bfloat16()

    def run(compute):
        for w in weights:
            w.grad = None
        out = compute()
        out.float().square().sum().backward()
        return out, [w.grad for w in weights]

    ends = torch.tensor(sizes, device="cuda").cumsum(0).to(torch.int32)
    for w in weights:
        w.requires_grad_()
    grouped, grouped_grads = run(lambda: grouped_experts(x, ends, *weights))
    loop, loop_grads = run(lambda: torch.cat([expert_forward(part, *(w[j].bfloat16() for w in weights))
                                              for j, part in enumerate(x.split(sizes))]))
    torch.testing.assert_close(grouped, loop)
    for a, b in zip(grouped_grads, loop_grads):
        torch.testing.assert_close(a, b)
        assert not a[1].any()


def test_a_replayed_pass_routes_each_token_through_the_experts_recorded_while_writing_it():
    # R3: routes recorded by growing prefixes, as
    # sampling reads them, route a later pass over the whole sequence the
    # same way, even when the routers would now choose other experts
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY)).eval()
    ids = torch.randint(50, (1, 12))
    routes = Routes()
    with torch.no_grad():
        for end in range(5, 13):  # a prompt of 5 tokens, then one more token at a time
            model(ids[:, :end], record=routes)
        written = model(ids)
        routed = [layer.experts for layer in model.layers if not layer.experts.hashed]
        for experts in routed:
            experts.bias.copy_(torch.tensor([0.0, 0.0, 10.0, 10.0]))  # experts 2 and 3 for every token now
        assert not torch.allclose(model(ids), written, atol=1e-4)
        assert torch.allclose(model(ids, replay=routes), written, atol=1e-5)
    assert [len(routes.chosen[experts, 0]) for experts in routed] == [12, 12]


def test_recomputing_layers_trains_the_same_and_counts_each_token_once(few_chosen, monkeypatch):
    # --recompute only trades time for memory: the same gradients bit for
    # bit, the exact layers' keys and values reaching the sparse layers
    # included, and the layers' second run adds nothing to balancing; the
    # exact and sparse layers' attention runs once, never again for the
    # backward pass
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 256})).train()
    ids, after = torch.randint(50, (2, 200)), torch.randint(50, (2, 200))
    runs = []
    for name in ("exact_attention", "sparse_attention"):
        def counted(*args, kernel=getattr(attention, name), name=name):
            runs.append(name)
            return kernel(*args)
        monkeypatch.setattr(attention, name, counted)
    results = []
    for recompute in (False, True):
        model.recompute = recompute
        model.zero_grad()
        runs.clear()
        logits, ahead = model(ids, next_tokens=after)
        (logits.logsumexp(-1).mean() + ahead.logsumexp(-1).mean()).backward()
        experts = model.layers[3].experts
        results.append(([p.grad.clone() for p in model.parameters()], experts.histogram.clone(), sorted(runs)))
        experts.histogram = None
    (grads, counts, ran), (grads_again, counts_again, ran_again) = results
    assert all(torch.equal(a, b) for a, b in zip(grads, grads_again))
    assert torch.equal(counts, counts_again)
    assert ran == ran_again == ["exact_attention", "exact_attention", "sparse_attention"]


def training_pass(model, ids, after):
    """One forward and backward pass as text windows train: (scores, gradients
    by name, the last layer's balancing counts)."""
    model.zero_grad()
    logits, ahead = model(ids, next_tokens=after)
    (logits.logsumexp(-1).mean() + ahead.logsumexp(-1).mean()).backward()
    experts = model.layers[3].experts
    found = logits.detach(), {name: p.grad.clone() for name, p in model.named_parameters()}, experts.histogram.clone()
    experts.histogram = None
    return found


@pytest.mark.skipif(shutil.which("g++") is None, reason="torch.compile needs a C++ compiler on the CPU")
@pytest.mark.parametrize("recompute", [False, True], ids=["kept", "recomputed"])
def test_a_compiled_training_pass_trains_as_the_uncompiled_one_under_the_same_names(recompute):
    # the same scores and gradients
    # within rounding, balancing counting each token once, and weights
    # that load in either mode; evaluation and a window in parts stay uncompiled
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 256})).train()
    model.recompute = recompute
    ids, after = torch.randint(50, (2, 128)), torch.randint(50, (2, 128))
    names = list(model.state_dict())
    scores, grads, counts = training_pass(model, ids, after)
    with torch.no_grad():
        carried = model(ids[:, :64], sequence=model.carried(0, {}, collect=False)), model.eval()(ids)
    model.train()

    model.compile_training()
    scores_again, grads_again, counts_again = training_pass(model, ids, after)
    assert torch.allclose(scores, scores_again, atol=2e-3)
    assert grads.keys() == grads_again.keys()
    assert all(torch.allclose(grads[name], grads_again[name], atol=2e-3) for name in grads)
    assert counts.sum() == counts_again.sum()

    assert list(model.state_dict()) == names
    other = WPT(ModelConfig(**{**TINY, "block_size": 256}))
    other.load_state_dict(model.state_dict())

    with torch.no_grad():
        model.train()
        assert torch.equal(model(ids[:, :64], sequence=model.carried(0, {}, collect=False)), carried[0])
        assert torch.equal(model.eval()(ids), carried[1])


@pytest.mark.skipif(select_device().type != "cuda" or not torch.version.cuda,
                    reason="needs an NVIDIA GPU, where torch.compile writes Triton code (on the AMD Radeon 860M the "
                           "model's uncompiled pass already stops with a segmentation fault)")
def test_a_compiled_training_pass_on_a_gpu_trains_as_the_uncompiled_one():
    # on a GPU, through the
    # attention kernels installed there and over a window in which In-Place
    # TTT completes a chunk of 1,024 tokens, the same scores and gradients
    # within BF16 rounding. The compiled pass replays the uncompiled one's
    # routes: rounding alone may route a token another way, which changes
    # it by more than rounding
    device = select_device()
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 1280})).to(device).train()
    ids, after = torch.randint(50, (1, 1280)).to(device), torch.randint(50, (1, 1280)).to(device)
    routes = Routes()

    def run(**route):
        model.zero_grad()
        logits, ahead = model(ids, next_tokens=after, **route)
        (logits.logsumexp(-1).mean() + ahead.logsumexp(-1).mean()).backward()
        for layer in model.layers:  # the routed layers' balancing counts
            if hasattr(layer.experts, "histogram"):
                layer.experts.histogram = None
        return logits.detach().float(), {name: p.grad.clone() for name, p in model.named_parameters()}

    scores, grads = run(record=routes)
    model.compile_training()
    scores_again, grads_again = run(replay=routes)
    # The bounds are BF16 rounding's, measured on an NVIDIA GPU with the same routes: the compiled pass rounds
    # elsewhere than the uncompiled one (it keeps fused intermediates in FP32), and the two differ by about 1% in the
    # scores and up to 6% in one parameter's gradient (Engram's tables, the first layers' attention norms), each
    # within the 5% to 7% by which either lies from the same pass in FP32; in FP32, autocast off, they differ by
    # under 1e-4. Per parameter, so that a wrong gradient of a small one (the residual mixes, the TTT conv and
    # target) does not hide behind the embedding's and the head's, the test catches a gradient that is zeroed, of
    # the wrong sign, missing a term worth more than a tenth of it, or scaled by a factor off 1 by more than a tenth; an
    # error of a few percent hides inside BF16 rounding
    assert (scores - scores_again).norm() <= 2e-2 * scores.norm()
    for name, grad in grads.items():
        assert (grad - grads_again[name]).norm() <= 1e-1 * grad.norm() + 1e-6, name


@pytest.mark.skipif(select_device().type != "cuda" or not torch.version.cuda,
                    reason="needs an NVIDIA GPU, where torch.compile writes Triton code")
def test_a_recorded_training_pass_trains_as_the_same_pass_run_as_it_is():
    # the compiled pass over whole
    # windows, recorded as CUDA graphs and replayed, gives what the same
    # compiled pass gives without them, over several windows whose
    # gradients add up in one update, and in the updates after it, which
    # start with no gradients and no balancing counts: the same losses, kept
    # after the later windows' replays, the same balancing counts, and the
    # same gradients within the rounding by which two runs of the sparse
    # layers' backward pass differ (their atomic additions)
    device = select_device()
    torch.manual_seed(0)
    config = ModelConfig(**{**TINY, "block_size": 1280})
    recorded, unrecorded = WPT(config).to(device).train(), WPT(config).to(device).train()
    recorded.compile_training()
    unrecorded.compile_training()
    unrecorded.graphs = None
    generator = torch.Generator().manual_seed(1)
    windows = [torch.randint(50, (2, 2, 1280), generator=generator).to(device) for _ in range(3)]
    for update in range(2):
        unrecorded.load_state_dict(recorded.state_dict())  # the same weights and balancing biases
        losses = {}
        for model in (recorded, unrecorded):
            kept = []
            for x, y in windows:
                first, after = model(x, next_tokens=y, targets=(y, y[:, 1:]))
                ((first + 0.3 * after) / 3).backward()
                kept.append((first.detach(), after.detach()))
            losses[model] = torch.stack([torch.stack(pair) for pair in kept])
        assert torch.allclose(losses[recorded], losses[unrecorded], rtol=1e-3)
        for (name, mine), theirs in zip(recorded.named_parameters(), unrecorded.parameters()):
            assert (mine.grad - theirs.grad).norm() <= 1e-1 * theirs.grad.norm() + 1e-6, (update, name)
        for mine, theirs in zip(recorded.layers, unrecorded.layers):
            if not mine.experts.hashed:
                assert torch.equal(mine.experts.histogram, theirs.experts.histogram)
                assert mine.experts.histogram.sum() == len(windows) * 2 * 1280 * mine.experts.n
        for model in (recorded, unrecorded):
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter -= 1e-2 * parameter.grad
            model.zero_grad(set_to_none=True)
            model.after_update(lambda tensor, op: tensor)
    assert recorded.graphs.key is not None  # the passes did replay recorded graphs


@pytest.mark.skipif(select_device().type != "cuda" or not torch.version.cuda,
                    reason="needs an NVIDIA GPU, where torch.compile writes Triton code")
def test_dropped_graphs_give_their_memory_back_and_the_next_pass_records_them_again():
    # training drops them before it measures the memory of a new stage, so the measure does not count them
    device = select_device()
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 1280})).to(device).train()
    model.compile_training()
    x, y = torch.randint(50, (2, 2, 1280), generator=torch.Generator().manual_seed(1)).to(device)
    first, after = model(x, next_tokens=y, targets=(y, y[:, 1:]))
    first.backward()
    first = first.detach()  # a pass's losses lead back to the graphs that made them, as training's are let go
    del after
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated(device)
    model.graphs.drop()
    assert torch.cuda.memory_allocated(device) < held and model.graphs.key is None
    again, _ = model(x, next_tokens=y, targets=(y, y[:, 1:]))
    assert model.graphs.key is not None and torch.allclose(again, first)


@pytest.mark.skipif(select_device().type != "cuda" or not _fused_loss(),
                    reason="needs a GPU where the fused head and loss imports")
@pytest.mark.parametrize("changes", [{}, {"memory_head": 8}, {"head_facets": 3}])
def test_the_fused_head_and_loss_give_the_checkpointed_form_s_loss_and_gradients(monkeypatch, changes):
    # the summed loss and its gradients, scaled by the incoming gradient
    # as training scales them, are the checkpointed chunks' within BF16 rounding; with a memory head, whose
    # code and table join the head's, and with a mixture of softmaxes
    device = select_device()
    monkeypatch.setattr(model_module, "CHUNK", 8)  # several chunks in a few tokens
    ids = torch.randint(0, 50, (3, 2, 16), generator=torch.Generator().manual_seed(0)).to(device)

    def run(fused):
        torch.manual_seed(0)
        model = WPT(ModelConfig(**{**TINY, **changes})).to(device).train()
        monkeypatch.setattr(model_module, "_fused_loss", _fused_loss if fused else lambda: False)
        next_sum, ahead_sum = model(ids[0], next_tokens=ids[1], targets=(ids[1], ids[2, :, :15]))
        (next_sum / 3 + 0.3 * ahead_sum / 7).backward()
        return next_sum.item(), ahead_sum.item(), {n: p.grad for n, p in model.named_parameters()}

    *losses, grads = run(True)
    *expected, expected_grads = run(False)
    assert losses == pytest.approx(expected, rel=2e-3)
    # the head, the norm before it and the embedding: deeper weights differ between two identical runs
    # already (atomic additions in the kernels), whichever form computes the loss
    extra = {"memory_head": ("memory_head.out.weight", "memory_head.down.weight"),
             "head_facets": ("head.facets.weight", "head.prior.weight")}
    for name in ("head.weight", "final_norm.weight", "embedding.weight", *(n for k in changes for n in extra[k])):
        assert (grads[name] - expected_grads[name]).abs().max() <= 0.05 * expected_grads[name].abs().max(), name


@pytest.mark.skipif(select_device().type != "cuda" or not _fused_loss(),
                    reason="needs a GPU where the fused head and loss imports")
@pytest.mark.parametrize("cap, sigsoftmax", [(0.0, False), (3.0, False), (0.0, True), (3.0, True)])
def test_the_fused_head_and_loss_follow_the_cross_entropy_over_rows_of_several_blocks(cap, sigsoftmax):
    # head_loss.py: a vocabulary of more than one block of the kernel and a part block, and the
    # ignored target -100, give F.cross_entropy's summed loss and gradients within BF16 rounding; with a cap,
    # those of the soft-capped scores, a cap of 3 bending most of these scores; with sigsoftmax, those of the
    # scores read through it
    from wpt_model import head_loss as module
    from wpt_model.model import Head

    device = select_device()
    generator = torch.Generator(device).manual_seed(0)
    V = 2 * module.BLOCK + 1000
    hidden = torch.randn(64, 32, device=device, generator=generator).bfloat16().requires_grad_()
    weight = (torch.randn(V, 32, device=device, generator=generator) * 0.5).bfloat16().requires_grad_()
    targets = torch.randint(0, V, (64,), device=device, generator=generator)
    targets[::7] = -100
    loss = module.head_loss(hidden, targets, weight, cap=cap, sigsoftmax=sigsoftmax)
    (2 * loss).backward()
    hidden_f, weight_f = hidden.detach().float().requires_grad_(), weight.detach().float().requires_grad_()
    head = Head(32, V, cap, sigsoftmax)
    expected = F.cross_entropy(head.shaped(hidden_f @ weight_f.t()), targets, reduction="sum")
    (2 * expected).backward()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-3)
    for got, want in ((hidden.grad, hidden_f.grad), (weight.grad, weight_f.grad)):
        assert (got.float() - want).abs().max() <= 2e-2 * want.abs().max()


@pytest.mark.skipif(select_device().type != "cuda" or not _fused_loss(),
                    reason="needs a GPU where the fused head and loss imports")
def test_the_fused_head_and_loss_in_chunks_is_as_close_to_the_exact_loss_as_the_chunks_under_autocast():
    # head_loss.py: an FP32 weight cast once, its chunks' BF16 gradients added up in one FP32 sum; against
    # the loss in FP64 on the same inputs, the loss and both gradients are within twice the distance of
    # the checkpointed form's math (autocast casting the weight for each chunk, autograd adding the
    # chunks' gradients), plus 1e-3 of the norm: the rounding that form itself makes
    from wpt_model import head_loss as module

    device = select_device()
    generator = torch.Generator(device).manual_seed(0)
    V, chunk = module.BLOCK + 3000, 16
    hidden = torch.randn(70, 64, device=device, generator=generator).bfloat16()
    weight = torch.randn(V, 64, device=device, generator=generator) * 0.3
    targets = torch.randint(0, V, (70,), device=device, generator=generator)

    def gradients(compute):
        h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
        loss = compute(h, w)
        (loss * 0.25).backward()
        return loss.detach().double(), h.grad.double(), w.grad.double(), w.grad.dtype

    def by_autocast(h, w):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return sum(F.cross_entropy(F.linear(h[a:a + chunk], w).float(), targets[a:a + chunk], reduction="sum")
                       for a in range(0, len(targets), chunk))

    fused = gradients(lambda h, w: module.head_loss(h, targets, w, chunk))
    plain = gradients(by_autocast)
    exact = gradients(lambda h, w: F.cross_entropy(h.double() @ w.double().t(), targets, reduction="sum"))
    assert fused[3] == torch.float32
    for got, pytorch, reference in zip(fused[:3], plain[:3], exact[:3]):
        gap = float((got - reference).norm() / reference.norm())
        assert gap <= 2 * float((pytorch - reference).norm() / reference.norm()) + 1e-3


def test_the_same_pass_gives_the_same_gradients_every_time(few_chosen):
    # a resumed run trains exactly as a run never interrupted only if every
    # gradient adds up in a fixed order: the sparse layers' gradients added
    # into the exact layer's keys and values at the tokens they read among
    # them
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 256}))
    ids = torch.randint(50, (2, 257), generator=torch.Generator().manual_seed(0))

    def gradients():
        model.zero_grad()
        scores, ahead = model(ids[:, :-1], next_tokens=ids[:, 1:])
        (scores.float().logsumexp(-1).mean() + ahead.float().logsumexp(-1).mean()).backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    first, second = gradients(), gradients()
    assert first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


def test_every_parameter_belongs_to_exactly_one_named_part():
    # a training step locks the model's parts by these names: a parameter outside them could never be locked, and one in
    # two would be locked by either name
    model = WPT(ModelConfig(**TINY))
    parts = model.parts()
    assert list(parts) == list(PARTS)
    found = [id(parameter) for named in parts.values() for parameter in named]
    assert sorted(found) == sorted(id(parameter) for parameter in model.parameters())  # each once
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    assert sorted(names[id(p)] for p in parts[ROUTERS]) == sorted(
        name for name in names.values() if ".experts.router." in name)
    assert parts[MULTI_TOKEN_PREDICTION] and all(names[id(p)].startswith("mtp") for p in parts[MULTI_TOKEN_PREDICTION])
    assert parts[BALANCING] == []  # the balancing biases are set after each update, never by a gradient


def test_a_failed_import_of_the_fused_head_and_loss_keeps_its_reason(monkeypatch):
    # the reason is what tells a run that the output head and its loss run
    # in checkpointed chunks instead of the fused kernel, and why
    monkeypatch.setattr(model_module, "_fused", None)
    monkeypatch.setitem(sys.modules, "wpt_model.head_loss", None)  # an import of it then fails
    assert _fused_loss() is False
    assert fused_loss_failure() == "ModuleNotFoundError: import of wpt_model.head_loss halted; None in sys.modules"

    monkeypatch.setattr(model_module, "_fused", None)
    loss = types.ModuleType("wpt_model.head_loss")  # the real one needs Triton
    loss.head_loss = object()
    monkeypatch.setitem(sys.modules, "wpt_model.head_loss", loss)
    assert _fused_loss() is loss.head_loss and fused_loss_failure() is None


def test_a_model_with_one_vocabulary_table_reads_its_embeddings_from_the_output_head():
    # tied_tables: the embedding is the output head's rows times a fixed scale, so the model holds one
    # table, in the output head's part, which a loss reaches through both of its uses
    torch.manual_seed(0)
    tied, plain = WPT(ModelConfig(**TINY, tied_tables=True)), WPT(ModelConfig(**TINY))
    assert sum(p.numel() for p in plain.parameters()) - sum(p.numel() for p in tied.parameters()) == 50 * 16
    assert "embedding.weight" not in tied.state_dict() and "head.weight" in tied.state_dict()
    parts = tied.parts()
    assert parts["embedding"] == [] and [id(p) for p in parts["output-head"]] == [id(tied.head.weight)]
    assert [role for name, _, role, _ in tied.optimizer_roles() if name == "head.weight"] == ["vector"]
    ids = torch.randint(50, (2, 16))
    assert torch.equal(tied.embedding(ids), tied.head.weight[ids] * 48 ** 0.5)
    # the layers' input keeps the scale an untied model's embedding has
    assert 0.8 < tied.embedding(torch.arange(50)).std() < 1.2 and 0.8 < plain.embedding.weight.std() < 1.2
    tied.embedding(ids).sum().backward()
    as_input = tied.head.weight.grad.clone()
    assert as_input.abs().sum() > 0
    tied.zero_grad()
    F.cross_entropy(tied(ids).flatten(0, 1), ids.flatten()).backward()
    assert torch.isfinite(tied.head.weight.grad).all() and tied.head.weight.grad.abs().sum() > 0


def situ_by_formula(gate, up):
    return 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * (25 * torch.tanh(up / 25))


@pytest.mark.skipif(select_device().type != "cuda" or importlib.util.find_spec("triton") is None,
                    reason="needs a GPU where Triton runs")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_situ_glu_kernel_is_as_close_to_the_formula_as_the_formula_in_pytorch(dtype):
    # situ_kernels.py: against the formula in FP64 on the same inputs, its output and both gradients are
    # within twice the distance of the formula computed in PyTorch in the same dtype, plus 1e-6 of the
    # norm: the rounding the PyTorch form makes, one rounding per operation, against one at the end
    from wpt_model.situ_kernels import situ_glu as fused

    device = select_device()
    generator = torch.Generator(device).manual_seed(0)
    gate = (torch.randn(77, 300, device=device, generator=generator) * 6).to(dtype)
    up = (torch.randn(77, 300, device=device, generator=generator) * 30).to(dtype)
    direction = torch.randn(77, 300, device=device, generator=generator).to(dtype)

    def run(compute, cast):
        g, u = cast(gate).requires_grad_(), cast(up).requires_grad_()
        out = compute(g, u)
        out.backward(cast(direction))
        return [x.double() for x in (out.detach(), g.grad, u.grad)]

    exact = run(situ_by_formula, lambda x: x.double())
    for got, plain, reference in zip(run(fused, torch.clone), run(situ_by_formula, torch.clone), exact):
        gap = float((got - reference).norm() / reference.norm())
        assert gap <= 2 * float((plain - reference).norm() / reference.norm()) + 1e-6


def test_off_a_gpu_or_without_triton_situ_glu_is_the_formula(monkeypatch):
    # layers.situ_glu: the PyTorch form on the CPU, and on a GPU where the kernel does not import
    from wpt_model import layers

    gate, up = torch.randn(5, 7) * 4, torch.randn(5, 7) * 30
    assert torch.equal(layers.situ_glu(gate, up), situ_by_formula(gate, up))
    monkeypatch.setattr(layers, "_situ", None)
    monkeypatch.setitem(sys.modules, "wpt_model.situ_kernels", None)  # its import fails
    assert layers._fused_situ() is None and layers._situ is False


def test_the_next_token_loss_alone_is_the_first_of_the_two_and_runs_no_multi_token_prediction(monkeypatch):
    # what validation reads: the same sum bit for bit as the first of the
    # two losses, without the multi-token prediction block's work
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 256})).eval()
    ids, after = torch.randint(50, (2, 200)), torch.randint(50, (2, 200))
    with torch.no_grad():
        both = model(ids, next_tokens=after, targets=(after, after[:, 1:]))
        monkeypatch.setattr(model.mtp, "forward", lambda *args, **kwargs: pytest.fail("the block ran"))
        alone = model(ids, targets=(after,))
    assert torch.equal(alone, both[0])


def test_the_passes_compile_only_where_a_cuda_device_triton_and_a_c_compiler_are(monkeypatch):
    # what wpt train checks before it compiles
    import torch._inductor.cpp_builder as builder
    import torch.utils._triton as triton_check
    from wpt_model.model import compile_failure

    assert "this process runs on cpu" in compile_failure(torch.device("cpu"))
    monkeypatch.setattr(triton_check, "has_triton", lambda: False)
    assert "Triton does not import" in compile_failure(torch.device("cuda"))
    monkeypatch.setattr(triton_check, "has_triton", lambda: True)

    def none():
        raise RuntimeError("no g++\nmore")

    monkeypatch.setattr(builder, "get_cpp_compiler", none)
    assert compile_failure(torch.device("cuda")).endswith("none works here (RuntimeError: no g++)")
    monkeypatch.setattr(builder, "get_cpp_compiler", lambda: "g++")
    assert compile_failure(torch.device("cuda")) is None


def test_a_replayed_pass_hands_no_gradient_to_a_parameter_it_did_not_reach():
    # a recorded pass in which no token chose an expert gives that
    # expert's weights no gradient: the hook that copies the replayed
    # gradients passes the missing one on instead of failing
    from wpt_model.model import _kept

    model = types.SimpleNamespace(replayed=True)
    parameter = torch.nn.Parameter(torch.zeros(2))
    assert _kept(model, parameter, None) is None
    grad = torch.ones(2)
    copied = _kept(model, parameter, grad)
    assert torch.equal(copied, grad) and copied is not grad


@pytest.mark.parametrize("changed", [{"engram_layers": []}, {"expert_width": 12}])
def test_a_part_starts_the_same_whatever_other_part_is_added_removed_or_reshaped(changed):
    # two models of one seed, one with a part removed or reshaped: every weight they both have starts equal, so a
    # trial is compared with its reference from the same start where they are the same
    torch.manual_seed(7)
    reference = dict(WPT(ModelConfig(**TINY)).named_parameters())
    torch.manual_seed(7)
    trial = dict(WPT(ModelConfig(**{**TINY, **changed})).named_parameters())
    kept = [name for name in reference if name in trial and reference[name].shape == trial[name].shape]
    assert 0 < len(kept) < len(reference)
    assert all(torch.equal(reference[name], trial[name]) for name in kept)
    torch.manual_seed(8)
    other = dict(WPT(ModelConfig(**TINY)).named_parameters())
    assert not all(torch.equal(reference[name], other[name]) for name in kept)  # the seed still decides


def test_a_value_residual_with_its_weights_at_one_and_zero_is_the_model_without_it(few_chosen):
    # each window and exact layer after the first sums its values and the first layer's with two learned weights,
    # counted by wpt_orders.counts; at (1, 0) every layer's values are its own, so the scores are those of the same
    # weights without the residual, and the weights learn: the first layer's values reach the loss
    from wpt_orders import counts
    torch.manual_seed(0)
    config = {**TINY, "block_size": 300}
    plain, mixed = WPT(ModelConfig(**config)).eval(), WPT(ModelConfig(**config, value_residual=True)).eval()
    for model, numbers in ((plain, config), (mixed, {**config, "value_residual": True})):
        assert counts.parameters(numbers, config["vocab_size"])[1] == sum(p.numel() for p in model.parameters())
    mixes = [name for name, _ in mixed.named_parameters() if name.endswith(".mix")]
    assert mixes == [f"layers.{n}.attention.mix" for n in (1, 2, 3)]  # window, exact, window, exact, sparse
    state = plain.state_dict()
    with torch.no_grad():
        for name in mixes:
            state[name] = torch.tensor([1.0, 0.0])
    mixed.load_state_dict(state)
    ids = torch.randint(50, (2, 300))
    with torch.no_grad():
        assert torch.allclose(plain(ids), mixed(ids), atol=1e-5)
    mixed.train()
    for name, p in mixed.named_parameters():
        if name.endswith(".mix"):
            p.data = torch.tensor([0.5, 0.5])
    mixed(ids).float().logsumexp(-1).mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for n, p in mixed.named_parameters() if n.endswith(".mix"))

    # value_residual also works alongside delta_layers when layer 1 is attention: DeltaNet layers skip mixing
    # while later attention layers still mix layer 1's values
    hyb = {**config, "window_layers": 3, "delta_layers": [2]}
    plain_h = WPT(ModelConfig(**hyb)).eval()
    mixed_h = WPT(ModelConfig(**hyb, value_residual=True)).eval()
    assert counts.parameters({**hyb, "value_residual": True}, hyb["vocab_size"])[1] == sum(
        p.numel() for p in mixed_h.parameters())
    assert "layers.1.attention.mix" not in dict(mixed_h.named_parameters())  # layer 2 (index 1) is GatedDeltaNet
    assert any(n.endswith(".mix") for n, _ in mixed_h.named_parameters())
    with pytest.raises(ValueError, match="layer 1 is in delta_layers"):
        ModelConfig(**{**hyb, "delta_layers": [1], "value_residual": True})


def test_canon_layers_start_as_nothing_and_see_no_later_token(few_chosen):
    # each layer's two Canon convolutions start at zero, so the scores are those of the same weights without them; once
    # they are not zero, a token still never changes the scores before it (test_cache.py reads them through the cache),
    # and the parameters are those wpt_orders.counts counts
    from wpt_orders import counts
    torch.manual_seed(0)
    config = {**TINY, "block_size": 300}
    plain, canon = WPT(ModelConfig(**config)).eval(), WPT(ModelConfig(**config, canon_layers=True)).eval()
    assert counts.parameters({**config, "canon_layers": True}, 50)[1] == sum(p.numel() for p in canon.parameters())
    canon.load_state_dict(plain.state_dict(), strict=False)
    ids = torch.randint(50, (2, 300))
    with torch.no_grad():
        assert torch.allclose(plain(ids), canon(ids), atol=1e-5)
        for name, p in canon.named_parameters():
            if "_canon." in name:
                p.normal_(0, 0.3)
        whole = canon(ids)
        changed = ids.clone()
        changed[:, 150] = (ids[:, 150] + 1) % 50
        after = canon(changed)
        assert torch.allclose(whole[:, :150], after[:, :150], atol=1e-5)
        assert not torch.allclose(whole, plain(ids), atol=1e-3)


def test_a_sigsoftmax_head_gives_each_token_its_exponential_times_its_sigmoid():
    # model.Head: the softmax of z + log σ(z) is exp(z)·σ(z) normalized, which no softmax of z alone equals
    head = Head(16, 50, sigsoftmax=True)
    x = torch.randn(4, 16)
    with torch.no_grad():
        z = F.linear(x, head.weight)
        want = torch.exp(z) * torch.sigmoid(z)
        assert torch.allclose(torch.softmax(head(x), -1), want / want.sum(-1, keepdim=True), atol=1e-6)
        assert not torch.allclose(torch.softmax(head(x), -1), torch.softmax(z, -1), atol=1e-4)


def test_a_capped_head_bends_no_score_past_its_cap_and_leaves_small_ones_nearly_as_they_are():
    # model.Head: cap·tanh(z/cap), the scores every path reads (forward, the cache, the loss); a model whose cap is
    # 0 reads them as they are
    head = Head(16, 50, 2.0)
    with torch.no_grad():
        head.weight.normal_(0, 3.0)
        scores = head(torch.randn(4, 16))
        assert scores.abs().max() <= 2.0 and scores.dtype == torch.float32
        small = torch.tensor([0.01, -0.02])
        assert torch.allclose(head.shaped(small), small, rtol=1e-3)
    torch.manual_seed(0)
    plain = WPT(ModelConfig(**TINY)).eval()
    capped = WPT(ModelConfig(**TINY, logit_cap=1.0)).eval()
    capped.load_state_dict(plain.state_dict())
    ids = torch.randint(50, (1, 16))
    with torch.no_grad():
        assert capped(ids).abs().max() <= 1.0 and not torch.allclose(capped(ids), plain(ids))


@pytest.mark.parametrize("differential", [False, True])
def test_normuon_takes_the_queries_head_by_head_and_the_gate_by_the_heads_it_reads(differential):
    # optimizer.roles: an attention's queries split into its heads, and a window or sparse layer's gate into the
    # heads the output reads, pairs of them with differential attention
    model = WPT(ModelConfig(**{**TINY, "differential": differential}))
    views = {name: view for name, _, role, view in model.optimizer_roles() if role == "matrix"}
    H, c, D = TINY["attention_heads"], TINY["attention_head_dim"], TINY["d_model"]
    read = H // 2 if differential else H
    assert views["layers.0.attention.q.weight"] == (H, c, D)
    assert views["layers.0.attention.gate.weight"] == (read, c, D)


def test_parallax_starts_as_the_model_without_it_then_changes_its_scores_and_learns(few_chosen):
    # with parallax in every kind of layer, each attention's probe starts with its norm's gain at zero: the scores
    # are those of the same weights without it, the parameters are those wpt_orders.counts counts, NorMuon takes
    # W_R head by head, and once the gain is not zero the scores change and an update reaches W_R and the gain
    from wpt_orders import counts
    torch.manual_seed(0)
    kinds = ["window", "exact", "sparse"]
    config = {**TINY, "block_size": 300}
    plain, probed = WPT(ModelConfig(**config)).eval(), WPT(ModelConfig(**config, parallax=kinds)).eval()
    assert counts.parameters({**config, "parallax": kinds}, 50)[1] == sum(p.numel() for p in probed.parameters())
    probes = [name for name, _ in probed.named_parameters() if ".probe." in name]
    assert {name.split(".attention.")[0] for name in probes} == {f"layers.{n}" for n in range(5)} | {"mtp"}
    H, c, D = TINY["attention_heads"], TINY["attention_head_dim"], TINY["d_model"]
    views = {name: view for name, _, role, view in probed.optimizer_roles() if role == "matrix"}
    assert all(views[name] == (H, c, D) for name in probes if name.endswith("weight_r.weight"))
    assert probed.load_state_dict(plain.state_dict(), strict=False).missing_keys == probes
    ids = torch.randint(50, (2, 300))
    with torch.no_grad():
        assert torch.equal(plain(ids), probed(ids))
        for name, p in probed.named_parameters():
            if ".probe.norm." in name:
                p.fill_(0.3)
        assert not torch.allclose(plain(ids), probed(ids), atol=1e-3)
    probed.train()
    probed(ids).float().logsumexp(-1).mean().backward()
    got = {name: p.grad for name, p in probed.named_parameters() if ".probe." in name and not name.startswith("mtp")}
    assert got and all(grad is not None and grad.abs().sum() > 0 for grad in got.values())


def test_parallax_names_kinds_of_layer_and_leaves_loop_kv_out():
    with pytest.raises(ValueError, match="not a kind of layer"):
        ModelConfig(**TINY, parallax=["dense"])
    with pytest.raises(ValueError, match="parallax corrects the weights"):
        ModelConfig(**TINY, parallax=["window"], loops=1, loop_kv=True)


def test_a_model_with_parallax_trains_compiled_without_recording_cuda_graphs():
    # the probe's PyTorch form waits for the GPU, which a recording forbids: its passes run as they come
    probed, plain = WPT(ModelConfig(**TINY, parallax=["exact"])), WPT(ModelConfig(**TINY))
    probed.compile_training()
    plain.compile_training()
    assert probed.compiled and probed.graphs is None and plain.graphs is not None


def test_softpick_keeps_the_parameters_changes_the_scores_and_leaves_a_model_without_it_as_it_was(few_chosen):
    # the same weights with and without Softpick: no parameter more, other scores; off, the config is described
    # as before the option existed and the model gives the same scores as one that never names it
    torch.manual_seed(0)
    config = {**TINY, "block_size": 300}
    plain, picked = WPT(ModelConfig(**config)).eval(), WPT(ModelConfig(**config, softpick=True)).eval()
    picked.load_state_dict(plain.state_dict())
    off = WPT(ModelConfig(**config, softpick=False)).eval()
    off.load_state_dict(plain.state_dict())
    ids = torch.randint(50, (2, 300))
    with torch.no_grad():
        assert torch.equal(plain(ids), off(ids)) and not torch.allclose(plain(ids), picked(ids), atol=1e-3)
    assert "softpick" not in ModelConfig(**config).numbers() and ModelConfig(**config, softpick=True).numbers()[
        "softpick"] is True


def test_a_softpick_model_with_parallax_trains_a_step_and_records_cuda_graphs(few_chosen):
    # Softpick with Parallax in every kind of layer: a step's gradients reach every kind's queries, sinks and
    # probes, finite, and an update changes the scores; Softpick alone waits for nothing on the host, so a
    # compiled training keeps its CUDA graphs
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 300}, softpick=True, parallax=["window", "exact", "sparse"]))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".probe.norm." in name:
                p.fill_(0.3)
    ids = torch.randint(50, (2, 301))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = F.cross_entropy(model(ids[:, :-1]).float().flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()
    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(grad).all() for grad in grads.values())
    for part in ("attention.q.weight", "attention.sink", "attention.probe.weight_r.weight"):
        assert all(grads[f"layers.{n}.{part}"].abs().sum() > 0 for n in range(5) if f"layers.{n}.{part}" in grads)
    assert {n for n in range(5) if grads.get(f"layers.{n}.attention.sink") is not None} == {0, 2, 4}
    optimizer.step()
    with torch.no_grad():
        after = F.cross_entropy(model(ids[:, :-1]).float().flatten(0, 1), ids[:, 1:].flatten())
    assert torch.isfinite(after) and after != loss
    picked = WPT(ModelConfig(**TINY, softpick=True))
    picked.compile_training()
    assert picked.graphs is not None


def test_softpick_leaves_window_memory_out():
    with pytest.raises(ValueError, match="leave softpick out"):
        ModelConfig(**TINY, softpick=True, window_memory=2)


FORGETTING = ["window", "exact", "sparse"]


def test_the_forget_gate_open_gives_the_model_without_it_and_as_drawn_changes_its_scores(few_chosen):
    # with every gate held at f = 1 (its bias far up, its weight at zero), log f is exactly 0, and the scores are
    # those of the same weights without the option, bit for bit; as drawn (b = 0, so f near 1/2) they differ.
    # Off, the config describes the model as before the option existed, and builds no gate; on, its parameters
    # are those wpt_orders.counts counts, the multi-token prediction block's gate among them
    from wpt_orders import counts
    torch.manual_seed(0)
    config = {**TINY, "block_size": 300}
    plain, gated = WPT(ModelConfig(**config)).eval(), WPT(ModelConfig(**config, forget_gate=FORGETTING)).eval()
    assert "forget_gate" not in ModelConfig(**config).numbers()
    assert not any(".forget." in name for name, _ in plain.named_parameters())
    assert counts.parameters({**config, "forget_gate": FORGETTING}, 50)[1] == sum(p.numel() for p in gated.parameters())
    gates = [name for name, _ in gated.named_parameters() if ".forget." in name]
    assert {name.split(".attention.")[0] for name in gates} == {f"layers.{n}" for n in range(5)} | {"mtp"}
    assert gated.load_state_dict(plain.state_dict(), strict=False).missing_keys == gates
    ids = torch.randint(50, (2, 300))
    with torch.no_grad():
        assert not torch.allclose(plain(ids), gated(ids), atol=1e-3)
        for name, p in gated.named_parameters():
            if ".forget." in name:
                p.fill_(1000.0 if name.endswith("bias") else 0.0)
        assert torch.equal(plain(ids), gated(ids))


def test_the_forget_gate_names_kinds_of_layer_and_leaves_out_what_reads_without_it():
    with pytest.raises(ValueError, match="not a kind of layer"):
        ModelConfig(**TINY, forget_gate=["dense"])
    with pytest.raises(ValueError, match="loop_kv"):
        ModelConfig(**TINY, forget_gate=["exact"], loops=1, loop_kv=True)
    with pytest.raises(ValueError, match="latent steps"):
        ModelConfig(**TINY, forget_gate=["window"], latent_steps=2)
    with pytest.raises(ValueError, match="window_memory"):
        ModelConfig(**TINY, forget_gate=["window"], window_memory=2)
    config = ModelConfig(**TINY, forget_gate=FORGETTING, parallax=FORGETTING, attention_start="poisson")
    assert ModelConfig(**config.numbers()) == config


@pytest.mark.skipif(shutil.which("g++") is None, reason="torch.compile needs a C++ compiler on the CPU")
def test_a_training_step_with_the_forget_gate_and_parallax_runs_compiled_as_uncompiled(few_chosen):
    # the gate in every kind of layer, under Parallax's probes and the Poisson start: a compiled training pass gives
    # the uncompiled one's scores and gradients, which reach every gate, and one update of NorMuonAdamW moves them;
    # no CUDA graph is recorded
    from wpt_model.optimizer import NorMuonAdamW
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 256}, forget_gate=FORGETTING, parallax=FORGETTING,
                            attention_start="poisson")).train()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".probe.norm." in name:
                p.fill_(0.3)
    ids, after = torch.randint(50, (2, 160)), torch.randint(50, (2, 160))
    scores, grads, _ = training_pass(model, ids, after)
    model.compile_training()
    assert model.graphs is None
    scores_again, grads_again, _ = training_pass(model, ids, after)
    assert torch.allclose(scores, scores_again, atol=2e-3)
    assert all(torch.allclose(grads[name], grads_again[name], atol=2e-3) for name in grads)
    gates = {name: p for name, p in model.named_parameters() if ".forget." in name}
    assert all(grads[name].abs().sum() > 0 for name in gates)
    before = {name: p.detach().clone() for name, p in gates.items()}
    NorMuonAdamW(model.optimizer_roles(), lr=1e-2, weight_decay=0.0).step()
    assert all(not torch.equal(before[name], p) for name, p in gates.items())


def test_a_mixture_of_softmaxes_gives_log_probabilities_of_a_rank_above_the_width():
    # model.Head with head_facets: the scores are log-probabilities (their exponentials sum to 1), and over many
    # contexts their matrix, centred per context, has a rank above d_model, which one softmax cannot reach
    torch.manual_seed(0)
    config = ModelConfig(**{**TINY, "head_facets": 4})
    head = WPT(config).head
    with torch.no_grad():
        scores = head(torch.randn(400, config.d_model) * 3)
    assert torch.allclose(scores.exp().sum(-1), torch.ones(400), atol=1e-4)
    centred = scores - scores.mean(-1, keepdim=True)
    assert torch.linalg.matrix_rank(centred.double()) > config.d_model + 1


def test_a_memory_head_starts_as_nothing_and_its_scores_follow_the_last_tokens_alone():
    # engram.MemoryHead: W₂ starts at zero, so the scores are the model's without it; once W₂ is not zero, the
    # scores it adds at a place change with the last tokens there and not with a token further back
    torch.manual_seed(0)
    config = ModelConfig(**{**TINY, "memory_head": 8})
    model = WPT(config).eval()
    ids = torch.randint(50, (1, 12))
    with torch.no_grad():
        base = model.head(model.final_norm(model._hidden(ids, None, None, WHOLE, ())[0])).float()
        assert torch.equal(model(ids), base)
        torch.nn.init.normal_(model.memory_head.out.weight)
        changed = ids.clone(); changed[0, 2] = (ids[0, 2] + 1) % 50
        memory = lambda x: model._memory(x, WHOLE)
        assert torch.equal(memory(ids)[0, 6:], memory(changed)[0, 6:])  # order 3: places 5 and on do not read place 2
        assert not torch.equal(memory(ids)[0, 2:5], memory(changed)[0, 2:5])


@pytest.mark.skipif(select_device().type != "cuda" or not _fused_loss(),
                    reason="needs a GPU where the fused head and loss imports")
@pytest.mark.parametrize("cap", [0.0, 3.0])
def test_the_fused_mixture_of_softmaxes_follows_the_head_s_own_scores(cap):
    # head_loss.mixture_loss: the facets' and their log-weights' loss and gradients, over rows of several blocks,
    # in several chunks and with ignored targets, are those of Head's mixture read by F.cross_entropy
    from wpt_model import head_loss as module

    device = select_device()
    torch.manual_seed(0)
    V, D, K, m = 2 * module.BLOCK + 1000, 32, 3, 40
    head = Head(D, V, cap, facets=K).to(device)
    torch.nn.init.normal_(head.weight, std=0.5)
    x = torch.randn(m, D, device=device)
    targets = torch.randint(0, V, (m,), device=device)
    targets[::7] = -100

    def gradients(loss_of):
        head.zero_grad()
        x_ = x.clone().requires_grad_()
        (2 * loss_of(x_)).backward()
        return [x_.grad] + [p.grad.clone() for p in head.parameters()]

    def fused(x_):
        facets, prior = head.mixed(x_)
        return module.mixture_loss(facets.bfloat16(), prior, targets, head.weight, 16, cap)

    got = gradients(fused)
    want = gradients(lambda x_: F.cross_entropy(head(x_), targets, reduction="sum"))
    facets, prior = head.mixed(x)
    assert module.mixture_loss(facets.bfloat16(), prior, targets, head.weight, 16, cap).item() == \
        pytest.approx(F.cross_entropy(head(x), targets, reduction="sum").item(), rel=2e-3)
    for a, b in zip(got, want):
        assert (a.float() - b).abs().max() <= 3e-2 * b.abs().max()


@pytest.mark.parametrize("mode", ["input", "both"])
def test_spelling_starts_as_nothing_and_then_shares_what_tokens_of_common_bytes_learn(mode):
    # spelling.Spelling: its table starts at zero, so the scores are a plain model's; once its rows are not zero,
    # two tokens that share byte n-grams share part of their rows, and with "both" the head's rows are spelled too
    from wpt_model.spelling import spelling_grams

    texts = {0: b"cat", 1: b"cats", 2: b"zq"}
    grams = spelling_grams(lambda ids: texts.get(ids[0], b""), 50, 64)
    torch.manual_seed(0)
    plain = WPT(ModelConfig(**TINY)).eval()
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "spelling": mode, "spelling_buckets": 64})).eval()
    model.set_spelling(grams)
    model.load_state_dict({**plain.state_dict(), **{k: v for k, v in model.state_dict().items()
                                                     if "spelling" in k or "parametrizations" in k}}, strict=False)
    ids = torch.randint(50, (1, 8))
    with torch.no_grad():
        assert torch.allclose(model(ids), plain(ids), atol=1e-6)
        torch.nn.init.normal_(model.spelling.table.weight)
        rows = model.spelling.rows()
        shared = torch.cosine_similarity(rows[0], rows[1], dim=0)
        apart = torch.cosine_similarity(rows[0], rows[2], dim=0)
        assert shared > apart
        if mode == "both":
            assert not torch.equal(model.head.weight, model.head.parametrizations.weight.original)


BANDS = {"tied_tables": True, "table_bands": [0.5], "table_factor": 4}


def test_table_bands_off_build_the_model_without_them():
    # the settings at their values when off change neither the parameters, nor the scores, nor config.json
    torch.manual_seed(0)
    plain = WPT(ModelConfig(**TINY, tied_tables=True)).eval()
    torch.manual_seed(0)
    off = WPT(ModelConfig(**TINY, tied_tables=True, table_bands=[], table_factor=4)).eval()
    assert not torch.nn.utils.parametrize.is_parametrized(off.head)
    assert off.config.numbers() == plain.config.numbers()
    assert plain.state_dict().keys() == off.state_dict().keys()
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), off.state_dict().values()))
    ids = torch.randint(50, (2, 16))
    with torch.no_grad():
        assert torch.equal(plain(ids), off(ids))


def test_table_bands_tie_one_narrow_table_to_the_input_and_the_output_and_count_what_they_save():
    # bands.Banded: ids 25 to 49 hold rows of 16 / 4 numbers, the band's projection P makes their rows of the
    # table, which the embedding reads (times its scale) and the head scores; the scores cover the whole vocabulary
    # in one softmax, the parameters are those wpt_orders.counts counts, fewer than the plain table's by the rows'
    # numbers taken off less P's, and one update reaches band 0, the rows and P
    from wpt_model.optimizer import NorMuonAdamW
    from wpt_orders import counts
    torch.manual_seed(0)
    config = {**TINY, **BANDS}
    model, plain = WPT(ModelConfig(**config)), WPT(ModelConfig(**TINY, tied_tables=True))
    D, V, half = TINY["d_model"], TINY["vocab_size"], 25
    narrow = D // 4
    every = sum(p.numel() for p in model.parameters())
    assert counts.parameters(config, V)[1] == every
    assert sum(p.numel() for p in plain.parameters()) - every == half * (D - narrow) - D * narrow
    assert counts.table_rows(config, V) == half * D + half * narrow
    banded = model.head.parametrizations.weight
    common, (rows,), (projection,) = banded.original, banded[0].rows, banded[0].projections
    assert common.shape == (half, D) and rows.shape == (half, narrow) and projection.shape == (D, narrow)
    table = model.head.weight
    assert table.shape == (V, D) and torch.equal(table[:half], common)
    assert torch.allclose(table[half:], rows @ projection.T)
    assert 0.7 < table[half:].std() / table[:half].std() < 1.4  # a rare row starts with a common one's numbers
    ids = torch.tensor([[3, 40, 7, 49]])
    assert torch.allclose(model.embedding(ids)[0, 1], model.embedding.scale * projection @ rows[40 - half])
    with torch.no_grad():
        scores = model.eval()(ids)
    assert scores.shape == (1, 4, V)
    assert torch.allclose(scores.float().softmax(-1).sum(-1), torch.ones(1, 4))
    roles = {name: role for name, _, role, _ in model.optimizer_roles()}
    assert roles["head.parametrizations.weight.0.rows.0"] == "vector"
    assert roles["head.parametrizations.weight.0.projections.0"] == "matrix"
    before = {name: p.detach().clone() for name, p in model.named_parameters() if name.startswith("head.")}
    model.train()
    optimizer = NorMuonAdamW(model.optimizer_roles(), lr=0.01, weight_decay=0.0)
    model(torch.randint(V, (2, 16)), targets=(torch.randint(half, V, (2, 16)),)).backward()
    optimizer.step()
    assert all(not torch.equal(p, before[name]) for name, p in model.named_parameters() if name in before)


@pytest.mark.parametrize("changes", [{"tied_tables": False}, {"table_bands": [0.6, 0.5]}, {"table_factor": 1},
                                     {"table_factor": 32}, {"table_bands": [], "table_factor": 2},
                                     {"table_bands": [0.01]}])
def test_table_bands_refuse_what_they_cannot_cut(changes):
    with pytest.raises(ValueError, match="table_"):
        ModelConfig(**{**TINY, **BANDS, **changes})


def test_table_bands_leave_the_rows_made_from_their_parts_out():
    # table_parts reads rows of the table's width, and a band's rows are narrower
    with pytest.raises(ValueError, match="table_bands"):
        WPT(ModelConfig(**TINY, **BANDS)).tables()


def test_the_gated_deltanet_chunk_is_larger_for_longer_passes():
    from wpt_model.delta import chunk_for
    assert [chunk_for(t) for t in (150, 256, 512, 1024, 2048, 384, 32768)] == [64, 64, 64, 64, 64, 64, 64]


@pytest.mark.parametrize("T", [150, 1024])
def test_gated_deltanet_by_chunks_follows_its_formula_token_by_token(T):
    # delta.delta_chunks against delta.delta_steps, from a state not zero, on a length that is not whole chunks
    from wpt_model.delta import delta_chunks, delta_steps

    torch.manual_seed(0)
    B, H, c = 2, 3, 8
    q = torch.nn.functional.normalize(torch.randn(B, H, T, c), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, c), dim=-1)
    v, S = torch.randn(B, H, T, c), torch.randn(B, H, c, c)
    b, g = torch.rand(B, H, T), -torch.rand(B, H, T) * 0.3
    o, last = delta_chunks(q, k, v, b, g, S)
    o_ref, last_ref = delta_steps(q, k, v, b, g, S)
    assert torch.allclose(o, o_ref, atol=1e-4) and torch.allclose(last, last_ref, atol=1e-4)


def test_segments_carry_a_gated_deltanet_s_state_and_convolutions():
    # carry.State and the convolutions' tails: segments of any length give what the window gives whole
    from wpt_model.delta import GatedDeltaNet
    from wpt_model.sequence import WHOLE, Carried

    torch.manual_seed(0)
    layer = GatedDeltaNet(ModelConfig(**{**TINY, "delta_layers": [1]}))
    x = torch.randn(2, 150, TINY["d_model"])
    with torch.no_grad():
        expected = layer(x, WHOLE)
        carried, out, start = {}, [], 0
        for size in (5, 70, 1, 64, 10):
            place = Carried(start, carried)
            out.append(layer(x[:, start:start + size], place))
            carried, start = place.passed, start + size
    assert torch.allclose(torch.cat(out, 1), expected, atol=1e-4)


def test_a_log_linear_gated_deltanet_by_chunks_follows_its_formula_token_by_token():
    # loglinear.loglinear_chunks against loglinear_steps, both hierarchies, from states not zero, on a length that is
    # not whole chunks, one row from a place that is not a chunk's start and one past 2^16, where the levels beyond
    # the last merge into it
    from wpt_model.loglinear import LEVELS, loglinear_chunks, loglinear_steps

    torch.manual_seed(0)
    B, H, T, c, L = 2, 3, 150, 8, LEVELS
    q = torch.nn.functional.normalize(torch.randn(B, H, T, c), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, c), dim=-1)
    v, b, g = torch.randn(B, H, T, c), torch.rand(B, H, T), -torch.rand(B, H, T) * 0.3
    lam, mu, eta = torch.rand(B, H, T, L) * 2, torch.rand(B, H, T, L) * 2, torch.rand(B, H, T) * 2
    S, R = torch.randn(B, H, L, c, c) * 0.1, torch.randn(B, H, L, c, c) * 0.1
    positions = torch.stack([torch.arange(T) + 37, torch.arange(T) + 65500])
    found = loglinear_chunks(q, k, v, b, g, lam, S, positions, positions[:, -1], mu, eta, R)
    expected = loglinear_steps(q, k, v, b, g, lam, S, positions, mu, eta, R)
    assert all(torch.allclose(x, y, atol=1e-4) for x, y in zip(found, expected))


def test_a_log_linear_gated_deltanet_starts_as_its_gated_deltanet_and_weighs_each_level_apart():
    # every level's weight starts at 1, where the levels add up to the Gated DeltaNet's one state; a weight of level
    # 3 changes only the tokens that read a token 4 or more places before them in another block of 4
    from wpt_model.delta import GatedDeltaNet
    from wpt_model.loglinear import LEVELS, LogLinearDeltaNet

    config = ModelConfig(**{**TINY, "delta_layers": [1], "loglinear_layers": [1]})
    torch.manual_seed(0)
    plain = GatedDeltaNet(config)
    torch.manual_seed(0)
    layer = LogLinearDeltaNet(config)
    x = torch.randn(2, 150, TINY["d_model"])
    with torch.no_grad():
        start = layer(x)
        assert torch.allclose(start, plain(x), atol=1e-5)
        layer.level.bias.view(-1, LEVELS)[:, 3] += 1.0
        changed = layer(x)
    assert torch.allclose(changed[:, :4], start[:, :4], atol=1e-6)
    assert not torch.allclose(changed[:, 4:], start[:, 4:], atol=1e-3)


def test_a_log_linear_layer_is_a_delta_layer_and_its_mode_needs_one():
    with pytest.raises(ValueError, match="loglinear layer 1 is not one of delta_layers"):
        ModelConfig(**{**TINY, "loglinear_layers": [1]})
    with pytest.raises(ValueError, match="loglinear_mode shapes the loglinear_layers"):
        ModelConfig(**{**TINY, "loglinear_mode": "bilateral"})
    with pytest.raises(ValueError, match="loglinear_mode 'backward'"):
        ModelConfig(**{**TINY, "delta_layers": [1], "loglinear_layers": [1], "loglinear_mode": "backward"})
    assert "loglinear_layers" not in ModelConfig(**TINY).numbers()  # off, config.json is as before


@pytest.mark.parametrize("mode", ["forward", "bilateral"])
def test_segments_carry_a_log_linear_gated_deltanet_s_levels(mode):
    # carry.State holds every level, levelled from the segment's last token: segments of any length give what the
    # window gives whole
    from wpt_model.loglinear import LogLinearDeltaNet
    from wpt_model.sequence import WHOLE, Carried

    torch.manual_seed(0)
    layer = LogLinearDeltaNet(ModelConfig(**{**TINY, "delta_layers": [1], "loglinear_layers": [1],
                                             "loglinear_mode": mode}))
    with torch.no_grad():
        for p in layer.parameters():
            p.add_(torch.randn_like(p) * 0.1)  # the level weights, the write and the mix away from their start
    x = torch.randn(2, 150, TINY["d_model"])
    with torch.no_grad():
        expected = layer(x, WHOLE)
        carried, out, start = {}, [], 0
        for size in (5, 70, 1, 64, 10):
            place = Carried(start, carried)
            out.append(layer(x[:, start:start + size], place))
            carried, start = place.passed, start + size
    assert torch.allclose(torch.cat(out, 1), expected, atol=1e-4)


@pytest.mark.parametrize("hash_layers", [0, 2, 99])
def test_the_layers_hash_layers_names_route_by_the_token_and_the_others_by_a_router(few_chosen, hash_layers):
    # the first hash_layers layers choose their experts by a hash of the token id and hold no router, the others
    # hold one; the parameters are those wpt_orders.counts counts, and an update reaches every router there is
    from wpt_orders import counts
    torch.manual_seed(0)
    config = {**TINY, "block_size": 300, "hash_layers": hash_layers}
    model = WPT(ModelConfig(**config))
    hashed = [layer.experts.hashed for layer in model.layers]
    assert hashed == [number <= hash_layers for number in range(1, len(hashed) + 1)]
    assert counts.parameters(config, config["vocab_size"])[1] == sum(p.numel() for p in model.parameters())
    model(torch.randint(50, (2, 300))).float().logsumexp(-1).mean().backward()
    routers = [p for name, p in model.named_parameters() if ".router" in name]
    assert len(routers) == sum(not h for h in hashed) and all(p.grad is not None for p in routers)


def test_queries_and_keys_that_match_tokens_start_as_the_model_without_them_and_learn(few_chosen):
    # with token_matching, each attention's queries and keys also read the token's row through products that start
    # at zero: the scores are those of the same weights without them, the parameters are those wpt_orders.counts
    # counts, and an update reaches every one of the new products
    from wpt_orders import counts
    torch.manual_seed(0)
    config = {**TINY, "block_size": 300}
    plain, matching = WPT(ModelConfig(**config)).eval(), WPT(ModelConfig(**config, token_matching=True)).eval()
    assert counts.parameters({**config, "token_matching": True}, 50)[1] == sum(p.numel() for p in matching.parameters())
    matching.load_state_dict(plain.state_dict(), strict=False)
    ids = torch.randint(50, (2, 300))
    with torch.no_grad():
        assert torch.allclose(plain(ids), matching(ids), atol=1e-5)
    matching.train()
    matching(ids).float().logsumexp(-1).mean().backward()
    products = [p for name, p in matching.named_parameters() if ".matching." in name]
    assert products and all(p.grad is not None and p.grad.abs().sum() > 0 for p in products)


def test_a_training_loss_read_at_every_layer_adds_each_layers_cross_entropy_and_a_validation_loss_does_not():
    # with layer_losses, the next-token sum a training pass returns is the last layer's plus, at that weight, each
    # earlier layer's, read through the final norm and the output head; a validation pass, targets (tokens,), reads
    # the last layer alone; and wpt_orders.counts counts the head once more for each earlier layer
    from wpt_orders import counts
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY, layer_losses=0.5)).eval()
    ids, y = torch.randint(50, (2, 16)), torch.randint(50, (2, 16))
    with torch.no_grad():
        trained, _ = model(ids, next_tokens=y, targets=(y, y[:, 1:]))
        validated = model(ids, targets=(y,))
        layers = len(model.layers)
        _, found = model(ids, features=tuple(range(1, layers + 1)))
        each = [torch.nn.functional.cross_entropy(model.head(model.final_norm(h)).float().flatten(0, 1), y.flatten(),
                                                  reduction="sum") for h in found.split(TINY["d_model"], -1)]
    assert torch.allclose(validated[0] if isinstance(validated, tuple) else validated, each[-1], rtol=1e-4)
    assert torch.allclose(trained, each[-1] + 0.5 * sum(each[:-1]), rtol=1e-4)
    plain = counts.compute_per_token(ModelConfig(**TINY).numbers(), 50, 16)
    added = counts.compute_per_token(ModelConfig(**TINY, layer_losses=0.5).numbers(), 50, 16) - plain
    assert added == (layers - 1) * 6 * 50 * TINY["d_model"]


ALL_FIVE = {"parallax": FORGETTING, "softpick": True, "forget_gate": FORGETTING, "mixed_activations": 7,
            "tied_tables": True, "table_bands": [0.5], "table_factor": 4}


@pytest.mark.skipif(shutil.which("g++") is None, reason="torch.compile needs a C++ compiler on the CPU")
@pytest.mark.parametrize("options", [{"softpick": True, "forget_gate": FORGETTING}, ALL_FIVE],
                         ids=["softpick+forget", "all five"])
def test_a_training_step_with_softpick_and_the_forget_gate_runs_compiled_as_uncompiled(few_chosen, options):
    # the forget gate's bias under Softpick's weights, in every kind of layer, alone or with Parallax, the mixed
    # activations and the table's bands: a compiled training pass gives the uncompiled one's scores and gradients,
    # finite, which reach every gate, every sink and every probe, and one update of NorMuonAdamW moves the gates
    from wpt_model.optimizer import NorMuonAdamW
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "block_size": 256}, **options)).train()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".probe.norm." in name:
                p.fill_(0.3)
    ids, after = torch.randint(50, (2, 160)), torch.randint(50, (2, 160))
    scores, grads, _ = training_pass(model, ids, after)
    model.compile_training()
    assert model.graphs is None
    scores_again, grads_again, _ = training_pass(model, ids, after)
    assert torch.allclose(scores, scores_again, atol=2e-3)
    assert all(torch.isfinite(grad).all() for grad in grads.values())
    assert all(torch.allclose(grads[name], grads_again[name], atol=2e-3) for name in grads)
    reached = [name for name in grads if ".forget." in name or name.endswith("attention.sink") or ".probe." in name]
    assert any(".forget." in name for name in reached)
    assert all(grads[name].abs().sum() > 0 for name in reached)
    gates = {name: p for name, p in model.named_parameters() if ".forget." in name}
    before = {name: p.detach().clone() for name, p in gates.items()}
    NorMuonAdamW(model.optimizer_roles(), lr=1e-2, weight_decay=0.0).step()
    assert all(not torch.equal(before[name], p) for name, p in gates.items())
