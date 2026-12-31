"""How a stage runs its passes when the run leaves it to the runner: every
activation kept or the layers recomputed, the windows of a pass, whole
windows or segments (wpt_training.memory), on faked memory numbers."""

import gc
import weakref

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_training import memory
from wpt_training.memory import FULL_PASS, HEADROOM, MARGIN, choose, measure

GIB = 2 ** 30
TINY = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)


def test_a_pass_is_kept_whole_only_when_its_foreseen_peak_fits_what_is_left_less_the_headroom():
    # 4 GiB held, 1 GiB of optimizer state to come, 0.5 GiB fixed, 16 KiB per token times 32,768 tokens
    # (0.5 GiB) plus MARGIN; usable is free plus reserved less HEADROOM of the total; recomputing, 0.25 GiB
    # fixed and 4 KiB per token
    kept, recomputed, tokens = (GIB / 2, 16 * 2 ** 10), (GIB / 4, 4 * 2 ** 10), 32768
    foreseen = 4 * GIB + GIB + GIB / 2 + 16 * 2 ** 10 * tokens * (1 + MARGIN)
    total = 8 * GIB
    for free, recompute in ((foreseen + HEADROOM * total - GIB, False), (foreseen + HEADROOM * total - GIB - 1, True)):
        choice = choose(4 * GIB, GIB, kept, recomputed, 1, tokens, free, GIB, total)
        assert choice.recompute is recompute and choice.foreseen == pytest.approx(foreseen)
        assert choice.fits and (choice.windows, choice.segment, choice.pass_tokens) == (1, 0, tokens)
    text = choice.text()
    assert text.startswith("recompute the layers: a pass of 32,768 tokens foreseen at 6.0 GiB without recomputing")
    assert "16 KiB per token measured" in text and "against 6.0 GiB usable" in text
    assert "and at 5.4 GiB recomputing (0.25 GiB plus 4 KiB per token measured)" in text


MIB = 2 ** 20
KEPT, RECOMPUTED = (0.0, 2 * MIB), (0.0, MIB)  # per token, with nothing held and no state to come


def left(tokens, recompute=True):
    """The free memory that holds a pass of that many tokens and no more."""
    return (RECOMPUTED[1] if recompute else KEPT[1]) * tokens * (1 + MARGIN)


def chosen(free, **options):
    """The choice for a share of 8 windows of 1,024 tokens, segments in multiples of 128, as (recompute,
    windows per pass, the rule's segment, fits)."""
    choice = choose(0, 0, KEPT, RECOMPUTED, 8, 1024, free, 0, 0, **{"part": 128, **options})
    return choice.recompute, choice.windows, choice.segment, choice.fits


def test_the_first_way_that_fits_is_chosen_whole_then_recomputed_then_fewer_windows_then_segments():
    # the whole pass of 8,192 tokens with every activation kept
    # (fewer windows kept whole would hold fewer than FULL_PASS tokens); recomputing; the largest number of windows that divides the share of 8; one window in the longest
    # segments of a multiple of 128 tokens shorter than the window; and nothing when even 128 tokens do not fit
    assert chosen(left(8192, recompute=False)) == (False, 8, 0, True)
    assert chosen(left(8192, recompute=False) - 1) == (True, 8, 0, True)
    assert chosen(left(8192)) == (True, 8, 0, True)
    assert chosen(left(8192) - 1) == (True, 4, 0, True)
    assert chosen(left(3 * 1024)) == (True, 2, 0, True)  # 3 does not divide 8
    assert chosen(left(1024)) == (True, 1, 0, True)
    assert chosen(left(1024) - 1) == (True, 1, 896, True)
    assert chosen(left(300)) == (True, 1, 256, True)
    assert chosen(left(128)) == (True, 1, 128, True)
    assert chosen(left(128) - 1) == (True, 1, 128, False)
    assert chosen(left(1024) - 1, part=0) == (True, 1, 0, False)  # windows that cannot run in segments


def test_fewer_windows_that_keep_every_activation_come_before_recomputing_while_a_pass_holds_full_pass_tokens():
    # a share of 8 windows of 4,096 tokens (32,768): 4 windows kept whole (16,384 tokens, FULL_PASS) before
    # the whole pass recomputed; 2 windows kept whole would hold fewer than FULL_PASS tokens, so recomputing
    # comes first then; --micro-batch leaves the windows to the options
    assert FULL_PASS == 16384

    def long(free, **options):
        choice = choose(0, 0, KEPT, RECOMPUTED, 8, 4096, free, 0, 0, **{"part": 128, **options})
        return choice.recompute, choice.windows, choice.segment, choice.fits

    assert long(left(32768, recompute=False)) == (False, 8, 0, True)
    assert long(left(32768, recompute=False) - 1) == (False, 4, 0, True)
    assert long(left(16384, recompute=False)) == (False, 4, 0, True)
    assert long(left(16384, recompute=False) - 1) == (True, 4, 0, True)
    assert long(left(16384)) == (True, 4, 0, True)
    assert long(left(16384, recompute=False), windows=8) == (True, 8, 0, True)
    text = choose(0, 0, KEPT, RECOMPUTED, 8, 4096, left(16384, recompute=False), 0, 0, part=128).text()
    assert text.startswith("every activation kept, 4 windows per pass: a pass of 32,768 tokens foreseen at 67.2 GiB")
    assert text.endswith("; a pass of 16,384 tokens foreseen at 33.6 GiB with every activation kept")


def test_the_options_windows_per_pass_and_segment_are_kept_and_the_rule_chooses_what_is_left():
    # --micro-batch 4: a pass of 4 windows, never fewer, in segments when they do not fit whole; --segment
    # 512: each window brings 512 tokens to a pass, and fewer windows fit; both: nothing is left to choose
    assert chosen(left(4096), windows=4) == (True, 4, 0, True)
    assert chosen(left(2048), windows=4) == (True, 4, 512, True)
    assert chosen(left(4 * 128) - 1, windows=4) == (True, 4, 128, False)
    assert chosen(left(4096), segment=512) == (True, 8, 0, True)
    assert chosen(left(1024), segment=512) == (True, 2, 0, True)
    assert chosen(left(512) - 1, segment=512) == (True, 1, 0, False)
    assert chosen(left(2048), windows=4, segment=512) == (True, 4, 0, True)
    assert chosen(left(2048) - 1, windows=4, segment=512) == (True, 4, 0, False)
    choice = choose(0, 0, KEPT, RECOMPUTED, 8, 1024, left(1024), 0, 0, segment=512)
    assert (choice.tokens, choice.pass_tokens) == (4096, 1024)


def test_the_log_s_words_name_the_chosen_pass_and_a_refusal_names_the_smallest():
    fewer = choose(0, 0, KEPT, RECOMPUTED, 8, 1024, left(2048), 0, 0, part=128).text()
    assert fewer.startswith("recompute the layers, 2 windows per pass: a pass of 8,192 tokens foreseen at 16.8 GiB "
                            "without recomputing")
    assert "and at 8.4 GiB recomputing" in fewer and "against 2.1 GiB usable" in fewer
    assert fewer.endswith("; a pass of 2,048 tokens foreseen at 2.1 GiB recomputing")
    segments = choose(0, 0, KEPT, RECOMPUTED, 8, 1024, left(256), 0, 0, part=128).text()
    assert segments.startswith("recompute the layers, 1 window per pass in segments of 256 tokens: a pass of 8,192")
    assert segments.endswith("; a pass of 256 tokens foreseen at 0.3 GiB recomputing")
    none = choose(0, 0, KEPT, RECOMPUTED, 8, 1024, left(64), 0, 0, part=128).text()
    assert none.startswith("no pass fits the device's memory, down to 1 window per pass in segments of 128 tokens: ")
    assert "against 0.1 GiB usable; a pass of 128 tokens foreseen at 0.1 GiB recomputing" in none
    asked = choose(0, 0, KEPT, RECOMPUTED, 8, 1024, left(64), 0, 0, 8, 1024).text()
    assert asked.startswith("no pass fits the device's memory: a pass of 8,192 tokens") and "; a pass" not in asked


def test_the_probes_give_the_fixed_part_and_the_bytes_per_token_and_the_optimizer_s_state_counts_until_it_exists(
        monkeypatch):
    # probes of 2,048 and 1,024 tokens at 1 GiB + 100 KiB per token, and half of each recomputing; a fresh
    # AdamW has 8 bytes per weight to come, none once it stepped; a window, or the options' segment, shorter
    # than the probe is probed as that many windows of its length and half as many
    model = WPT(ModelConfig(**TINY))
    optimizer = torch.optim.AdamW(model.parameters())
    probed = []

    def probe(model, tokens, found, generator, recompute, windows=1):
        probed.append((tokens, recompute) if windows == 1 else (tokens, windows, recompute))
        return (GIB + 100 * 2 ** 10 * tokens) // (2 if recompute else 1)

    monkeypatch.setattr(memory, "probe", probe)

    class Left:
        def allocated(self):
            return 2 * GIB

        def left(self):
            return 10 * GIB, 3 * GIB, 16 * GIB

    choice = measure(model, optimizer, 2, 32768, Left())
    weights = sum(p.numel() for p in model.parameters())
    # each length once unmeasured first: a kernel's first pass at a shape may tune it; last, the trial of the
    # chosen pass, the whole share of 2 windows with every activation kept
    assert probed[:2] == [(1024, False), (2048, False)]
    assert sorted(probed[2:6]) == [(1024, False), (1024, True), (2048, False), (2048, True)]
    assert probed[6:] == [(65536, 2, False)] and not choice.tried
    assert choice.fixed == pytest.approx(GIB) and choice.per_token == pytest.approx(100 * 2 ** 10)
    assert choice.recomputed_fixed == pytest.approx(GIB / 2)
    assert choice.recomputed_per_token == pytest.approx(50 * 2 ** 10)
    assert choice.state == 8 * weights and choice.tokens == 65536
    assert choice.usable == pytest.approx(13 * GIB - HEADROOM * 16 * GIB)
    ids = torch.zeros(1, 8, dtype=torch.long)
    sum(model(ids, next_tokens=ids, targets=(ids, ids))).backward()
    optimizer.step()
    probed.clear()
    assert measure(model, optimizer, 2, 32, Left()).state == 0
    assert sorted(set(probed)) == [(64, 2, False), (1024, 32, False), (1024, 32, True), (2048, 64, False),
                                   (2048, 64, True)]
    probed.clear()
    assert measure(model, optimizer, 2, 32, Left(), segment=16).tokens == 32
    assert sorted(set(probed)) == [(32, 2, False), (1024, 64, False), (1024, 64, True), (2048, 128, False),
                                   (2048, 128, True)]


def test_the_try_of_whole_windows_runs_as_training_runs_them_and_counts_what_the_graphed_pass_adds(monkeypatch):
    # a share of 8 windows of 1,024 tokens, the whole pass foreseen to fit with every activation kept; its try
    # runs through the compiled pass and the recorded graphs (whole), which hold 1 GiB more than the probes'
    # uncompiled passes: the try does not fit, and the stage recomputes. Where the stage's passes are not whole
    # windows (in segments, or split between processes) nothing changes. The probes never run whole
    graphed, ways = GIB, []

    def probe(model, tokens, found, generator, recompute, windows=1, whole=False):
        ways.append((tokens, recompute, whole))
        return (RECOMPUTED if recompute else KEPT)[1] * tokens + (graphed if whole and not recompute else 0)

    monkeypatch.setattr(memory, "probe", probe)
    free = left(8192, recompute=False)
    plain = measure(None, NO_OPTIMIZER, 8, 1024, Faked(free), part=128)
    assert (plain.recompute, plain.windows, plain.tried) == (False, 8, ())
    ways.clear()
    graphs = measure(None, NO_OPTIMIZER, 8, 1024, Faked(free), part=128, whole=True)
    assert (graphs.recompute, graphs.windows, graphs.fits) == (True, 8, True)
    assert graphs.tried == ((8192, False, KEPT[1] * 8192 + graphed),)
    assert {way for way in ways if way[2]} == {(8192, False, True), (8192, True, True)}
    assert all(not whole for tokens, _, whole in ways if tokens < 8192)


def test_a_pass_that_ran_out_of_memory_in_training_is_not_chosen_again_nor_any_foreseen_larger(monkeypatch):
    # 8 windows of 1,024 tokens, whole with every activation kept fitting: given up (the runner's pass that
    # ran out of memory), the rule chooses the next pass foreseen smaller, here the layers recomputed, and says
    # the pass that failed is one that ran out of memory
    monkeypatch.setattr(memory, "probe", lambda model, tokens, found, generator, recompute, windows=1, **_: (
        (RECOMPUTED if recompute else KEPT)[1] * tokens))
    free = left(8192, recompute=False)
    assert measure(None, NO_OPTIMIZER, 8, 1024, Faked(free), part=128).recompute is False
    choice = measure(None, NO_OPTIMIZER, 8, 1024, Faked(free), part=128, given_up=((8192, False),))
    assert (choice.recompute, choice.windows, choice.fits) == (True, 8, True)
    assert choice.tried == ((8192, False, None),)
    assert "tried before: a pass of 8,192 tokens with every activation kept, which ran out of memory" in choice.text()
    smaller = measure(None, NO_OPTIMIZER, 8, 1024, Faked(free), part=128, given_up=((8192, False), (8192, True)))
    assert smaller.recompute and smaller.pass_tokens < 8192 and smaller.fits


@pytest.mark.parametrize("recompute", [False, True], ids=["kept", "recomputed"])
def test_a_probe_leaves_the_weights_their_gradients_the_statistics_and_the_random_streams_as_they_were(recompute):
    torch.manual_seed(0)
    model = WPT(ModelConfig(**{**TINY, "dropout": 0.1} if "dropout" in ModelConfig.__dataclass_fields__ else TINY))
    model.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    stream = torch.get_rng_state()

    class Nothing:
        def allocated(self):
            return 0

        def start(self):
            pass

        def peak(self):
            return 0

    assert memory.probe(model, 32, Nothing(), torch.Generator().manual_seed(0), recompute) == 0
    letting = []
    model.graphs = type("Graphs", (), {"drop": lambda self: letting.append(True)})()
    assert memory.probe(model, 32, Nothing(), torch.Generator().manual_seed(0), recompute, whole=True) == 0
    assert letting == [True]  # a whole pass lets its recorded graphs go
    model.graphs = None
    assert model.recompute is False
    assert torch.equal(torch.get_rng_state(), stream)
    assert all(p.grad is None for p in model.parameters())
    assert all(getattr(module, "histogram", None) is None for module in model.modules())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_a_way_the_run_asks_for_is_kept_and_the_rule_chooses_the_windows_and_segments_left():
    # --recompute: a pass recomputes even where every activation fits, and takes fewer windows when the whole
    # share does not fit recomputing; --no-recompute: every activation kept, fewer windows per pass down to one
    # (fewer than FULL_PASS tokens), then segments
    assert chosen(left(8192, recompute=False), recompute=True) == (True, 8, 0, True)
    assert chosen(left(8192) - 1, recompute=True) == (True, 4, 0, True)
    assert chosen(left(1024) - 1, recompute=True) == (True, 1, 896, True)
    assert chosen(left(8192, recompute=False) - 1, recompute=False) == (False, 4, 0, True)
    assert chosen(left(1024, recompute=False), recompute=False) == (False, 1, 0, True)
    assert chosen(left(1024, recompute=False) - 1, recompute=False) == (False, 1, 896, True)
    assert chosen(left(128, recompute=False) - 1, recompute=False) == (False, 1, 128, False)


class Faked:
    """A device's memory: nothing held, `free` left of no reserved or total memory."""

    def __init__(self, free):
        self.free = free

    def allocated(self):
        return 0

    def left(self):
        return self.free, 0, 0


NO_OPTIMIZER = type("NoOptimizer", (), {"param_groups": [], "state": {}})()


def test_a_chosen_pass_that_runs_out_of_memory_is_given_up_for_the_next_one_foreseen_smaller(monkeypatch):
    # --recompute, a share of 8 windows of 1,024 tokens foreseen to fit whole recomputing: its trial runs out
    # of memory (the cap of wpt_utils.device.keep_to_gpu_memory raises it), so the stage takes 4 windows per
    # pass, whose trial fits; the log says what was tried
    tried = []

    def probe(model, tokens, found, generator, recompute, windows=1):
        if tokens > 2048:
            tried.append((tokens, windows, recompute))
        if recompute and tokens > 4096:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return (RECOMPUTED if recompute else KEPT)[1] * tokens

    monkeypatch.setattr(memory, "probe", probe)
    choice = measure(None, NO_OPTIMIZER, 8, 1024, Faked(left(8192)), part=128, recompute=True)
    assert (choice.recompute, choice.windows, choice.segment, choice.fits) == (True, 4, 0, True)
    assert tried == [(8192, 8, True), (4096, 4, True)] and choice.tried == ((8192, True, None),)
    assert choice.text().endswith("; tried before: a pass of 8,192 tokens recomputing, which ran out of memory")


def test_a_trial_whose_peak_passes_what_is_usable_twice_is_given_up_and_a_probe_out_of_memory_leaves_its_way_out(
        monkeypatch):
    # the trial of the whole pass recomputing peaks at twice what was foreseen, twice (the second time: its
    # first pass may have tuned a kernel), so the stage takes 4 windows per pass; every probe that keeps every
    # activation runs out of memory, so nothing is foreseen to fit that way
    def probe(model, tokens, found, generator, recompute, windows=1):
        if not recompute:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return RECOMPUTED[1] * tokens * (2 if tokens == 8192 else 1)

    monkeypatch.setattr(memory, "probe", probe)
    choice = measure(None, NO_OPTIMIZER, 8, 1024, Faked(left(8192)), part=128)
    assert (choice.recompute, choice.windows, choice.fits) == (True, 4, True)
    assert choice.per_token == float("inf") and choice.tried == ((8192, True, 2 * RECOMPUTED[1] * 8192),)
    assert choice.text().startswith("recompute the layers, 4 windows per pass: a pass of 8,192 tokens without "
                                    "recomputing, whose probes ran out of memory (")
    assert "which reached 16.0 GiB with the optimizer's state" in choice.text()


def test_the_memory_left_is_what_the_allocator_s_cap_leaves_it(monkeypatch):
    # 10 GiB free of 16, 3 GiB reserved by this process: with no cap (a fraction of 1) all 10 GiB are left;
    # capped at half the device, 8 GiB, only 5 GiB more may be reserved
    device = torch.device("cuda", 0)
    fraction = [1.0]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (10 * GIB, 16 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 3 * GIB)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: fraction[0])
    assert memory.DeviceMemory(device).left() == (10 * GIB, 3 * GIB, 16 * GIB)
    fraction[0] = 0.5
    assert memory.DeviceMemory(device).left() == (5 * GIB, 3 * GIB, 16 * GIB)
    fraction[0] = 0.1
    assert memory.DeviceMemory(device).left()[0] == 0


@pytest.mark.parametrize("failing", [10, 45], ids=["forward", "backward"])
def test_a_recomputing_probe_that_runs_out_of_memory_lets_go_of_every_tensor_it_made(monkeypatch, failing):
    # a probe that recomputes its layers runs out of memory at a norm's 10th run (in its forward pass) or 45th
    # (in its backward pass's recomputation); every tensor it made is freed, so the passes tried after it see
    # the memory it held
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY))
    model.train()
    runs, norm = [0], torch.nn.RMSNorm.forward

    def failing_norm(self, x):
        runs[0] += 1
        if runs[0] == failing:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return norm(self, x)

    class Nothing:
        def allocated(self):
            return 0

        def start(self):
            pass

        def peak(self):
            return 0

    def tensors():
        gc.collect()
        return sum(1 for found in gc.get_objects() if torch.is_tensor(found))

    before = tensors()
    monkeypatch.setattr(torch.nn.RMSNorm, "forward", failing_norm)
    assert memory._peak(model, 128, Nothing(), torch.Generator().manual_seed(0), True, 2) is None
    assert runs[0] == failing and tensors() == before


def test_the_frames_are_found_past_a_weak_proxy_whose_object_is_gone():
    class Gone:
        pass

    target = Gone()
    proxy = weakref.proxy(target)
    del target
    memory._frames()  # raised ReferenceError on the dead proxy
    del proxy


def test_a_whole_probe_leaves_loop_own_router_histograms_untouched():
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY, loops=1, loop_from=1, loop_layers=2, loop_own_router=True, hash_layers=1))
    model.train()

    class Nothing:
        def allocated(self):
            return 0

        def start(self):
            pass

        def peak(self):
            return 0

    assert memory.probe(model, 32, Nothing(), torch.Generator().manual_seed(0), False, windows=2, whole=True) == 0
    assert all(layer.experts.histogram is None for layer in model.every_layer() if not layer.experts.hashed)
