"""A window trained in parts (docs/training.md, "Long windows") gives the
loss and gradients of the whole window at once: in segments on one
process, and split across processes."""

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from wpt_model import WPT, ModelConfig
from wpt_model import attention, ttt
from wpt_model import model as wpt_model
from wpt_model.experts import BINS, HASH_MULTIPLIER, WINDOW, Experts
from wpt_model.ttt import END_OF_DOCUMENT
from wpt_training import Strategy, TextMethod, parts
from wpt_training.launch import launch

# every layer kind: window layers (1 and 3), exact layers (2, 4 and 6; the second half's read the first half's
# output) each choosing 8 tokens per query beyond the window of 128 (TOP_K below), sparse layers (5 and 7), Engram
# (layers 2 and 5), the experts (hash-routed, then routed and balanced), In-Place TTT (layers 1 and 7) in chunks of 96
# tokens (CHUNK below) over texts whose documents end here and there, Attention Residuals in its full form (the
# orders' form), two passes of the loop and the MTP block
MODEL = dict(vocab_size=300, block_size=448, loops=1, window_layers=1, sparse_groups=2, sparse_layers=1, d_model=16,
             attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
             shared_width=16, engram_layers=[2, 5], engram_order=3, engram_heads=2, engram_dim=4,
             engram_table_size=31, residual_groups=14)
TOP_K = 8
PASSES = MODEL["loops"] + 1
CHUNK = 96  # crosses the segments of 128 and the slices of 128 and 256 at other places than their boundaries


def hold_choices(setattr):
    """Sets, through setattr(owner, name, value), every choice the model
    makes by comparing two computed values to a rule no arithmetic moves:
    each exact layer's rows by the query's position, each routed layer's
    experts by the token's id. What the layers compute stays their own: an
    exact layer's output, a router's scores, the experts' weights (the
    scores of the experts the rule names), the balancing counts. In this
    test's windows, some choices are decided by two values a few units of
    FP32 rounding apart, and another processor's arithmetic decides them
    the other way: an exact layer's row moves every later router score by
    up to 5e-4 and the gradients by 1.2e-4 of the largest, a token's experts
    the gradients by 2e-2, past every bound below (docs/training.md,
    "Comparing routing in tests"). Held choices are the same in every
    route, and the rows chosen still cross the segments and slices as the
    exact layers' choices do; test_kernels.py and test_model.py check the
    choices themselves."""
    exact_attention, route = attention.exact_attention, Experts.route

    def exact(q, k, v, positions, scale, top_k, window, own=None):
        # K rows spread evenly over those at least `window` tokens before the query, all of them when fewer, -1 after
        out, chosen = exact_attention(q, k, v, positions, scale, top_k, window, own)
        K = chosen.shape[-1]
        far = (positions.expand(chosen.shape[:2]) - window + 1).clamp(min=0)[..., None]  # rows far enough back
        j = torch.arange(K, device=chosen.device)
        return out, torch.where(j < far, torch.where(far >= K, j * far // K, j), -1)

    def routed(experts, x, ids, collect=True, record=None, replay=None, loop=0):
        # the k = 2 experts named by the token's hash, h and one of the n - 1 others: every pair of the 4 experts occurs
        chosen, weights = route(experts, x, ids, collect, record, replay, loop)  # the scores counted for balancing
        if experts.hashed or replay is not None:
            return chosen, weights
        n = experts.n
        h = ids * HASH_MULTIPLIER % 2**32
        chosen = torch.stack([h % n, (h + 1 + h // n % (n - 1)) % n], 1)[:, :experts.k]
        with torch.autocast(x.device.type, enabled=False):
            weights = torch.sigmoid(experts.router(x.float())).gather(1, chosen)
        return chosen, weights / weights.sum(-1, keepdim=True)

    setattr(attention, "exact_attention", exact)
    setattr(Experts, "route", routed)


@pytest.fixture(autouse=True)
def few_chosen(monkeypatch):
    monkeypatch.setattr(attention, "TOP_K", TOP_K)
    monkeypatch.setattr(ttt, "CHUNK", CHUNK)
    hold_choices(monkeypatch.setattr)


# ROUNDING (2^-14, about 6.1e-5) and ARITHMETIC are the `routing` fixture's (conftest.py; docs/training.md, "Comparing
# routing in tests"). With the choices held (hold_choices), a window split across processes whose CPU kernels differ
# from the whole window's (ATen's AVX-512, AVX2 or plain ones) gives scores within 1.2e-5 of the whole window's and
# gradients within 7.8e-6 of the largest.


LOOP_KV = {"loop_kv": True, "loop_losses": [1, 2]}  # docs/model.md, "Loop KV"


def model_and_window(T, rules=None):
    """rules: other numbers of the model (LOOP_KV), MODEL's alone when None."""
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**MODEL, "block_size": T, **(rules or {})})).train()
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(50, (2, T + 1), generator=generator)
    tokens[0, 150::200] = END_OF_DOCUMENT
    tokens[1, 333::200] = END_OF_DOCUMENT
    return model, tokens[:, :-1], tokens[:, 1:]


@contextlib.contextmanager
def counted_scores():
    """While open, keeps what each routed layer counts for balancing: per
    (Experts module, pass of the loop), one (scores, cutoffs, bias) per
    counted batch, in the order counted (a window's positions in order,
    whole or in parts)."""
    kept, count, route, loop = {}, Experts._count, Experts.route, [0]

    def routing(experts, *args):
        loop[0] = args[-1]
        return route(experts, *args)

    def keep(experts, s, cutoff):
        kept.setdefault((experts, loop[0]), []).append((s.clone(), cutoff.clone(), experts.bias.clone()))
        count(experts, s, cutoff)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Experts, "route", routing)
        patch.setattr(Experts, "_count", keep)
        yield kept


def results(model, loss, kept=None, rows=2):
    """The pass's loss, every gradient, and, with kept (counted_scores),
    each routed layer's scores, cutoffs, bias, k and balancing counts, the
    scores in the order of the passes, then of the window's tokens (rows of
    the batch, then positions)."""
    routed = []
    for experts in [layer.experts for layer in model.layers if not layer.experts.hashed] if kept is not None else []:
        passes = [kept[experts, loop] for loop in range(PASSES)]
        s = torch.cat([torch.cat([s.view(rows, -1, experts.n) for s, _, _ in batches], 1).reshape(-1, experts.n)
                       for batches in passes])
        cutoff = torch.cat([torch.cat([c.view(rows, -1) for _, c, _ in batches], 1).reshape(-1) for batches in passes])
        routed.append((s, cutoff, passes[0][0][2], experts.k, experts.histogram.clone()))
    return float(loss), [p.grad.clone() for p in model.parameters()], routed


def whole_window(T, rules=None):
    model, x, y = model_and_window(T, rules)
    with counted_scores() as kept:
        loss = TextMethod().loss(model, x, y)
        loss.backward()
    return results(model, loss.detach(), kept)


def balancing_counts(bins, n):
    """The counts of each expert's bins, as Experts._count adds them."""
    return torch.bincount((bins + torch.arange(n) * BINS).reshape(-1), minlength=n * BINS).view(n, BINS)


def balancing_bins(s, cutoff, bias):
    """Each (token, expert)'s balancing bin, as Experts._count computes it,
    and how far its offset s_j - alpha lies from the nearest edge between
    two bins, in units of score."""
    place = (s - cutoff[:, None] + bias + WINDOW) * (BINS / (2 * WINDOW))
    edge = place.round().clamp(1, BINS - 1)
    return place.floor().long().clamp(0, BINS - 1), (place - edge).abs() * (2 * WINDOW / BINS)


def assert_routed_alike(got, expected, routing):
    """Two passes over the same tokens give each routed layer the same
    scores within ROUNDING (routing.ROUNDING), and the same routing and
    balancing counts for every token whose choice is clear. That bound on
    the scores is what limits the differences to near ties: a token whose choice is decided by two values
    no farther apart than the passes moved them (the token's own score
    differences, plus ARITHMETIC) may go either way. The rerouting and bin
    checks below document this, by testing it for the scores at hand; they
    do not enforce it. Its experts may differ only when its k-th and
    (k+1)-th biased scores are near a tie, and its count for an expert may
    move only when that offset s_j - alpha is near the edge between two
    bins, and then to the next bin. Each pass's counts are exactly the bins
    of the scores it counted (docs/training.md, "Comparing routing in
    tests")."""
    ROUNDING, ARITHMETIC = routing.ROUNDING, routing.ARITHMETIC
    assert len(got) == len(expected)
    for (s, cutoff, bias, k, counts), (s_w, cutoff_w, bias_w, k_w, counts_w) in zip(got, expected):
        assert s.shape == s_w.shape and k == k_w and torch.equal(bias, bias_w)
        moved_s, moved_cutoff = (s - s_w).abs(), (cutoff - cutoff_w).abs()
        assert moved_s.max() <= ROUNDING and moved_cutoff.max() <= ROUNDING  # the same scores, within rounding
        n = s.shape[1]
        top, top_w = torch.topk(s + bias, k + 1), torch.topk(s_w + bias_w, k + 1)
        near_tie = top_w.values[:, k - 1] - top_w.values[:, k] <= 2 * moved_s.max(-1).values + ARITHMETIC
        rerouted = (top.indices[:, :k].sort(-1).values != top_w.indices[:, :k].sort(-1).values).any(-1)
        assert not (rerouted & ~near_tie).any(), "a token whose routing is clear went to other experts"
        (bins, _), (bins_w, from_edge) = balancing_bins(s, cutoff, bias), balancing_bins(s_w, cutoff_w, bias_w)
        for b, c in ((bins, counts), (bins_w, counts_w)):  # the counts are those tokens' bins, nothing else
            assert torch.equal(balancing_counts(b, n), c)
        near_edge = from_edge <= moved_s + moved_cutoff[:, None] + ARITHMETIC
        assert not ((bins != bins_w) & ~near_edge).any(), "a token far from a bin's edge changed bins"
        assert (bins - bins_w).abs().max() <= 1


# Of the largest gradient, beyond a relative 1e-3: FP32 rounding, which depends on the processor's math path. The
# whole window's own gradients differ by up to 4.2e-5 between two paths of one x86 CPU, and whole and in segments by
# up to 2.3e-5 on one path (ATen's AVX2 kernels); a gradient lost at a segment's boundary moves them by 1.2e-2
# (docs/training.md, "Comparing routing in tests")
GRADIENT_ROUNDING = 1e-4


def assert_same(got, expected, routing):
    (loss, grads, routed), (loss_w, grads_w, routed_w) = got, expected
    assert abs(loss - loss_w) < 1e-5 * abs(loss_w)
    scale = max(g.abs().max().item() for g in grads_w)  # FP32 rounding, measured against the largest gradient
    for g, g_w in zip(grads, grads_w, strict=True):
        assert torch.allclose(g, g_w, rtol=1e-3, atol=GRADIENT_ROUNDING * scale)
    assert_routed_alike(routed, routed_w, routing)


def test_routing_and_balancing_counts_may_differ_only_at_near_ties(routing):
    # two passes whose router scores differ by one unit of FP32 rounding, as
    # another processor's arithmetic gives: token 0's 2nd and 3rd scores are
    # one unit apart, the other way round in each pass, so its experts
    # differ; token 1's offset for expert 0 lies exactly on the edge between
    # two bins in one pass and one unit below it in the other, so its count
    # moves to the bin below; every other score moves by one unit only (each
    # token's (k+1)-th expert, whose offset is 0, sits on an edge in both).
    # The comparison accepts both, and refuses a count moved for a clear token.
    experts = Experts(ModelConfig(**MODEL), hashed=False).train()
    k, bias = experts.k, experts.bias
    generator = torch.Generator().manual_seed(0)
    s_w = 0.05 + 0.9 * torch.rand(64, experts.n, generator=generator)
    half, below = torch.tensor(0.5), lambda t: torch.nextafter(torch.as_tensor(t), torch.tensor(0.0))
    s_w[0] = torch.stack([torch.tensor(0.75), half, below(0.5), torch.tensor(0.25)])
    s_w[1] = torch.tensor([0.875, 0.625, 0.5, 0.25])  # expert 0: s - alpha = 0.375, the edge of bin 3584
    up = torch.rand(s_w.shape, generator=generator) < 0.5
    s = torch.nextafter(s_w, torch.where(up, 1.0, 0.0))
    s[0] = torch.stack([torch.tensor(0.75), below(0.5), half, torch.tensor(0.25)])
    s[1] = s_w[1]
    s[1, 0] = below(0.875)

    def counted(scores):
        cutoff = torch.topk(scores + bias, k + 1).values[:, k]
        experts.histogram = None
        experts._count(scores, cutoff)
        return scores, cutoff, bias.clone(), k, experts.histogram

    got, expected = counted(s), counted(s_w)
    assert not torch.equal(got[4], expected[4])  # the counts differ
    assert set(torch.topk(s[0], k).indices.tolist()) != set(torch.topk(s_w[0], k).indices.tolist())  # and the routing
    assert_routed_alike([got], [expected], routing)

    counts = got[4].clone()  # token 2's offset farthest from a bin's edge: its count moved to the next bin
    bins, from_edge = balancing_bins(*got[:3])
    j = int(from_edge[2].argmax())
    assert from_edge[2, j] > routing.ROUNDING and bins[2, j] < BINS - 1
    counts[j, bins[2, j]] -= 1
    counts[j, bins[2, j] + 1] += 1
    with pytest.raises(AssertionError):
        assert_routed_alike([(*got[:4], counts)], [expected], routing)


def plain_window(T):
    """The loss and gradients of a window with every token's scores held at once: full scores, then the cross-entropies."""
    model, x, y = model_and_window(T)
    logits, ahead = model(x, next_tokens=y)
    B = x.shape[0]
    ce = lambda scores, targets: F.cross_entropy(scores.reshape(-1, scores.shape[-1]), targets.reshape(-1), reduction="sum")
    loss = ce(logits, y) / (B * T) + TextMethod.mtp_weight * ce(ahead[:, :T - 1], y[:, 1:]) / (B * (T - 1))
    loss.backward()
    return float(loss.detach()), [p.grad.clone() for p in model.parameters()]


@pytest.mark.parametrize("segment", [None, 128], ids=["whole", "segments"])
def test_the_loss_in_chunks_is_the_loss_of_all_the_scores(segment, monkeypatch):
    # 2 windows of 448 tokens, chunks of 100 tokens: 896 and 894 tokens (the multi-token prediction's targets) are not
    # multiples of the chunk, and a segment's tokens (256, 256, 256, 128) are not either
    monkeypatch.setattr(wpt_model, "CHUNK", 100)
    expected_loss, expected_grads = plain_window(448)
    model, x, y = model_and_window(448)
    if segment is None:
        loss = TextMethod().loss(model, x, y)
        loss.backward()
    else:
        loss = parts.learn(TextMethod(), model, model, x, y, 1.0, Strategy(torch.device("cpu")), segment,
                                    lambda last: contextlib.nullcontext())
    assert abs(float(loss.detach()) - expected_loss) < 1e-5 * abs(expected_loss)
    scale = max(g.abs().max().item() for g in expected_grads)
    for p, g in zip(model.parameters(), expected_grads, strict=True):
        assert torch.allclose(p.grad, g, rtol=1e-3, atol=GRADIENT_ROUNDING * scale)
    assert model.head.weight.grad.abs().sum() > 0


RECOMPUTE = pytest.mark.parametrize("recompute", [False, True], ids=["kept", "recomputed"])  # --recompute


@RECOMPUTE
@pytest.mark.parametrize("rules", [None, LOOP_KV], ids=["loop", "loop-kv"])
def test_a_window_in_segments_trains_as_the_whole_window(recompute, routing, rules):
    # 448 tokens in segments of 128, 128, 128 and 64: convolution tails,
    # windows, Engram's earlier ids and the exact layers' keys and values
    # (for loop KV, also those made of the pass before's output) cross three
    # boundaries, and every gradient flows back across them, with each
    # layer's activations kept or recomputed in the backward pass
    expected = whole_window(448, rules)
    model, x, y = model_and_window(448, rules)
    model.recompute = recompute
    with counted_scores() as kept:
        loss = parts.learn(TextMethod(), model, model, x, y, 1.0, Strategy(torch.device("cpu")), 128,
                           lambda last: contextlib.nullcontext())
    assert_same(results(model, loss, kept), expected, routing)

    model.eval()  # and the validation loss in segments is the whole window's
    with torch.no_grad():
        assert torch.allclose(parts.validation_loss(TextMethod(), model, model, x, y, Strategy(torch.device("cpu")), 128),
                              TextMethod().validation_loss(model, x, y), rtol=1e-5)


def test_a_tail_handed_on_holds_its_own_steps_alone_and_trains_the_same_to_the_bit(monkeypatch):
    # a segment's tails (window layers' keys and values, Engram's ids and convolution inputs, In-Place TTT's
    # tokens) are tensors of their own: holding one holds neither the segment's values nor the tail before
    # them whole; and the training is the same bit for bit as with a tail kept as a view of their concatenation
    from wpt_model.carry import Tail

    def segments():
        model, x, y = model_and_window(448)
        loss = parts.learn(TextMethod(), model, model, x, y, 1.0, Strategy(torch.device("cpu")), 128,
                           lambda last: contextlib.nullcontext())
        return float(loss), [p.grad.clone() for p in model.parameters()]

    handed = []
    follow = Tail.follow

    def kept(self, earlier, x):
        found = follow(self, earlier, x)
        handed.append(found)
        return found

    monkeypatch.setattr(Tail, "follow", kept)
    loss, grads = segments()
    assert handed and all(t.untyped_storage().nbytes() == t.numel() * t.element_size() for t in handed)
    monkeypatch.setattr(Tail, "follow", lambda self, earlier, x: torch.cat([earlier.to(x.dtype), x], 1)[:, -self.steps:])
    viewed_loss, viewed_grads = segments()
    assert loss == viewed_loss
    assert all(torch.equal(g, g_v) for g, g_v in zip(grads, viewed_grads, strict=True))


@pytest.mark.parametrize("rules", [{}, {"loop_layers": 3}], ids=["every-layer", "first-half"])
def test_each_weighed_pass_s_loss_is_its_mean_cross_entropy_whole_or_in_segments(rules):
    # with loop_losses, what the run's record gives for each pass (Method.pass_losses) is that pass's mean
    # next-token cross-entropy over the update's windows, and over the evaluation's, as the whole window gives it
    # (test_loops.py checks those sums); a window in segments, whose first run of each segment has no gradients,
    # counts each token once, the layers after a loop of the first half run once for each weighed pass
    _, x, y = model_and_window(448)
    weighed = WPT(ModelConfig(**{**MODEL, "block_size": 448, "loop_losses": [1, 2], **rules})).train()
    cpu = Strategy(torch.device("cpu"))
    with torch.no_grad():
        first, last = (weighed(x, targets=(y,), by_pass=True)[1] / y.numel()).tolist()
        assert last == pytest.approx(F.cross_entropy(weighed(x).flatten(0, 1), y.flatten()).item(), rel=1e-5)
    for segment in (None, 128):
        method = TextMethod()
        method.begin(weighed, SimpleNamespace(stage_list=[]), None, segment, cpu)
        parts.learn(method, weighed, weighed, x, y, 1.0, cpu, segment, lambda last: contextlib.nullcontext())
        training = method.pass_losses("training", cpu)
        assert training.keys() == {1, 2}
        assert training[1] == pytest.approx(first, rel=1e-4) and training[2] == pytest.approx(last, rel=1e-4)
        weighed.zero_grad()
        with torch.no_grad():
            validation = parts.validation_loss(method, weighed, weighed, x, y, cpu, segment)
        assert method.pass_losses("validation", cpu) == pytest.approx(training, rel=1e-4)
        assert validation.item() == pytest.approx(last, rel=1e-4)  # what evaluations compare: the last pass's
    assert TextMethod().pass_losses("training", cpu) is None  # one pass weighed: nothing more in the record


def test_the_validation_loss_is_the_mean_cross_entropy_of_every_next_token_score():
    # summed chunk by chunk, as training sums its loss, it is what the whole windows' scores give
    model, x, y = model_and_window(256)
    model.eval()
    with torch.no_grad():
        scores = model(x)
        expected = F.cross_entropy(scores.reshape(-1, scores.size(-1)), y.reshape(-1))
        assert torch.allclose(TextMethod().validation_loss(model, x, y), expected, rtol=1e-5)


WORKER = '''
import json, os, sys, torch
sys.path.insert(0, sys.argv[2])
from test_parts import CHUNK, TOP_K, counted_scores, hold_choices, model_and_window, results
from wpt_model import attention, ttt
from wpt_training import TextMethod, load_strategy, parts
attention.TOP_K, ttt.CHUNK = TOP_K, CHUNK
hold_choices(setattr)
_, strategy = load_strategy("split")
model, x, y = model_and_window(int(sys.argv[3]), json.loads(sys.argv[6]))
segment, model.recompute = int(sys.argv[4]), sys.argv[5] == "1"
with counted_scores() as kept:
    loss = parts.learn(TextMethod(), model, strategy.wrap(model), x, y, 1.0, strategy, segment,
                       lambda last: strategy.no_sync(model))
strategy.synchronize(model)
loss = strategy.mean(float(loss)) * strategy.world_size
found = results(model, loss, kept)
torch.save(found[2], f"{sys.argv[1]}.{strategy.rank}")  # this process's slice: its scores and balancing counts
model.after_update(strategy.reduce)  # the balancing counts, added over the processes
model.eval()
with torch.no_grad():
    validation = strategy.mean(float(parts.validation_loss(TextMethod(), model, model, x, y, strategy, segment)))
if strategy.rank == 0:
    torch.save((found[:2], validation * strategy.world_size), sys.argv[1])
strategy.close()
'''


def positions_of(model, rank, processes, T, segment):
    """The window positions process `rank` trains, in the order it counts them."""
    mine = SimpleNamespace(splits_windows=True, world_size=processes, rank=rank)
    return torch.cat([torch.arange(a, end) for a, end, _ in parts._pieces(model, T, mine, segment)])


def slice_of(model, routed, rank, processes, T, segment):
    """The whole window's routed layers (results) restricted to the tokens
    process `rank` trains, with the balancing counts of those tokens."""
    positions = positions_of(model, rank, processes, T, segment)
    sliced = []
    for s, cutoff, bias, k, _ in routed:
        s = s.view(PASSES, 2, T, -1)[:, :, positions].reshape(-1, s.shape[-1])
        cutoff = cutoff.view(PASSES, 2, T)[:, :, positions].reshape(-1)
        sliced.append((s, cutoff, bias, k, balancing_counts(balancing_bins(s, cutoff, bias)[0], s.shape[-1])))
    return sliced


def assert_counts_add_up(found, model, routed, processes, T, segment, routing):
    """The processes' balancing counts, added, are the whole window's
    counts, up to near ties: the processes' scores put back in the order of
    the window, with the sum of their counts, are compared with the whole
    window's as two passes over the same tokens (assert_routed_alike)."""
    added = []
    for layer, (_, _, bias, k, _) in enumerate(routed):
        s = torch.full_like(routed[layer][0], torch.nan).view(PASSES, 2, T, -1)
        cutoff = torch.full_like(routed[layer][1], torch.nan).view(PASSES, 2, T)
        for rank in range(processes):
            positions = positions_of(model, rank, processes, T, segment)
            s[:, :, positions] = found[rank][layer][0].view(PASSES, 2, len(positions), -1)
            cutoff[:, :, positions] = found[rank][layer][1].view(PASSES, 2, len(positions))
        assert not s.isnan().any() and not cutoff.isnan().any()  # every token trained by one process
        added.append((s.view(-1, s.shape[-1]), cutoff.view(-1), bias, k, sum(part[layer][4] for part in found)))
    assert_routed_alike(added, routed, routing)


def split_runs(tmp_path, recompute, runs, routing, rules=None):
    """Each run (processes, window length, segment) on CPU processes (gloo:
    the caller takes the on_the_cpu fixture) gives the whole window's losses
    and gradients, the gradients summed over the processes, its validation
    loss, and, for each process, the scores and balancing counts of its slice
    of the window. rules: as model_and_window's."""
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8", newline="\n")
    for processes, T, segment in runs:
        model, x, y = model_and_window(T, rules)
        with counted_scores() as kept:
            loss = TextMethod().loss(model, x, y)
            loss.backward()
        loss, grads, routed = results(model, loss.detach(), kept)
        model.after_update(lambda tensor, op: tensor)
        model.eval()
        with torch.no_grad():
            validation = float(TextMethod().validation_loss(model, x, y))
        out = tmp_path / f"{processes}-{T}-{segment}.pt"
        assert launch(processes, [str(script), str(out), str(Path(__file__).parent), str(T), str(segment),
                                  "1" if recompute else "0", json.dumps(rules)]) == 0
        (got_loss, got_grads), got_validation = torch.load(out)
        assert_same((got_loss, got_grads, []), (loss, grads, []), routing)
        found = [torch.load(f"{out}.{rank}") for rank in range(processes)]
        for rank in range(processes):  # each process's counts are those of its tokens, up to near ties
            assert_routed_alike(found[rank], slice_of(model, routed, rank, processes, T, segment), routing)
        assert_counts_add_up(found, model, routed, processes, T, segment, routing)  # and together the whole window's
        assert abs(got_validation - validation) < 1e-5 * abs(validation)


@RECOMPUTE
def test_a_window_split_across_processes_trains_as_the_whole_window(tmp_path, on_the_cpu, recompute, routing):
    # DeepSeek-V4's contextual parallelism on 2 and 4 CPU processes: 512
    # tokens in slices of 256 or 128, the exact layers' keys and values
    # gathered
    split_runs(tmp_path, recompute, [(2, 512, 0), (4, 512, 0)], routing)


@RECOMPUTE
def test_a_window_split_across_processes_in_segments_trains_as_the_whole_window(tmp_path, on_the_cpu, recompute,
                                                                                routing):
    # 768 tokens on 2 processes in segments of 128: three parts of 256
    # tokens, each split in two, so every process trains its slice as three
    # segments and the parts hand on what they pass on, gradients included
    split_runs(tmp_path, recompute, [(2, 768, 128)], routing)


def test_a_loop_kv_window_split_across_processes_trains_as_the_whole_window(tmp_path, on_the_cpu, routing):
    # the keys and values made of the pass before's output cross the slices as their pass's own do: the window
    # layers' last ones handed on, the exact layers' gathered; whole slices, and slices in segments
    split_runs(tmp_path, False, [(2, 512, 0), (2, 768, 128)], routing, LOOP_KV)
