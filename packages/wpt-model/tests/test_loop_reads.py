"""How the passes of a loop read each other (loop_reads.py): each setting is
off unless the config sets it, and off it leaves the model as it was; on,
each keeps its own promise. loop_reads: closed at the start, the model is
the model without them, and each looped sublayer reads the pass before by
its formula. loop_blocks: the pass before is read as its block sums.
loop_normed: what a gate reads carries no scale. loop_draw: training runs
the drawn number of passes, evaluation loops + 1. loop_anchor: every pass
starts from h0 with no scale, and one gate serves every pass. loop_history:
each reader mixes the block sums of every earlier pass, not the pass before's
alone."""

import dataclasses
import hashlib

import pytest
import torch
import torch.nn.functional as F

from wpt_model import WPT, ModelConfig
from wpt_model import attention, ttt
from wpt_model.loop_reads import LoopRead, Passes, Reader, draw, joined, normed, scheduled
from wpt_model.model import RESIDUALS, part_of
from wpt_model.sequence import WHOLE

CONFIG = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
              attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
              shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
              residual_groups=10)
# a loop in the middle: layer 1 once, layers 2 and 3 on every pass, layers 4 and 5 once; at the full form of
# Attention Residuals, each of the loop's 4 sublayers is a block of its own
MIDDLE = dict(loops=2, loop_from=1, loop_layers=2)
EVERY = dict(loop_reads=4, loop_blocks=True, loop_normed=True)


def fresh(**rules):
    torch.manual_seed(0)
    return WPT(ModelConfig(**{**CONFIG, **rules}))


def opened(**rules):
    """A model whose parameters that start at zero (gates, queries, sinks) are drawn, so every part counts."""
    found = fresh(**rules).eval()
    with torch.no_grad():
        for p in found.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    return found


def text(T=90):
    ids = torch.randint(256, (2, T), generator=torch.Generator().manual_seed(1))
    ids[:, 70] = ttt.END_OF_DOCUMENT
    return ids


# the outputs, loss and gradients of models with none of the settings, on the CPU in one thread, hashed before they
# existed (hill-climb at 123f6d0ecc): they hold bit for bit
BEFORE = {"loops": (dict(loops=2), "d03afe59fd3a4f5e"),
          "message": (dict(loops=2, loop_from=1, loop_layers=2, loop_message=4, loop_own_mix=True), "bf5d27a2140247ab"),
          "decay": (dict(loops=2, loop_layers=3, loop_decay=0.25, decay_last_pass=True), "b25293ea4346667b"),
          "streams": (dict(loops=1, residual_streams=2, residual_groups=10), "4501bfdcc2cb142b"),
          # hashed on the hill-climb commit before loop_history (b664693d3b)
          "reads": (dict(MIDDLE, **EVERY), "3e70159742276344"),
          "anchor": (dict(MIDDLE, loop_message=4, loop_reads=4, loop_blocks=True, loop_anchor=True),
                     "9a777e2b417c946d")}


@pytest.mark.parametrize("name", BEFORE)
def test_with_the_settings_off_a_looping_model_computes_bit_for_bit_what_it_did_before_them(name):
    rules, expected = BEFORE[name]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = opened(**rules)
        ids = torch.randint(256, (2, 90), generator=torch.Generator().manual_seed(1))
        x, y = ids[:, :-1], ids[:, 1:]
        model.train()
        loss = model(x, targets=(y,))
        loss = loss[0] if isinstance(loss, tuple) else loss
        loss.backward()
        model.eval()
        with torch.no_grad():
            scores = model(x)
    finally:
        torch.set_num_threads(threads)
    digest = hashlib.sha256(scores.numpy().tobytes())
    digest.update(loss.detach().numpy().tobytes())
    for p in model.parameters():
        if p.grad is not None:
            digest.update(p.grad.numpy().tobytes())
    assert digest.hexdigest()[:16] == expected


def test_the_settings_off_are_left_out_of_the_config_and_add_nothing():
    plain = ModelConfig(**CONFIG, loops=2)
    assert not {"loop_reads", "loop_blocks", "loop_normed", "loop_draw", "loop_anchor"} & set(plain.numbers())
    assert set(fresh(loops=2).state_dict()) == set(fresh(loops=2, loop_draw=None, loop_reads=0).state_dict())


def test_a_reader_mixes_the_block_sums_by_its_query_or_reads_the_output_alone():
    before = torch.randn(3, 2, 5, 16)
    alone = Reader(16, blocks=False, normed=False)
    assert torch.equal(alone(before[:1]), before[0]) and not list(alone.parameters())
    assert torch.allclose(Reader(16, blocks=False, normed=True)(before[:1]), normed(before[0]))
    mixer = Reader(16, blocks=True, normed=True)
    assert torch.allclose(mixer(before), normed(before).mean(0), atol=1e-6)  # its query at zero: a plain average
    with torch.no_grad():
        mixer.query.normal_()
    unit = normed(before)
    weights = (torch.einsum("nbtd,d->nbt", unit, mixer.query) / 4).softmax(0)  # / sqrt(16)
    assert torch.allclose(mixer(before), torch.einsum("nbt,nbtd->btd", weights, unit), atol=1e-6)
    raw = Reader(16, blocks=True, normed=False)
    raw.load_state_dict(mixer.state_dict())  # the same choice of blocks, of the blocks as they are
    assert torch.allclose(raw(before), torch.einsum("nbt,nbtd->btd", weights, before), atol=1e-5)


def test_a_normed_message_carries_no_scale_and_a_raw_one_does():
    before = torch.randn(4, 2, 5, 16)
    for blocks in (False, True):
        reader = Reader(16, blocks=blocks, normed=True)
        sources = before if blocks else before[:1]
        assert torch.allclose(reader(sources), reader(1000 * sources), atol=1e-5)
        raw = Reader(16, blocks=blocks, normed=False)
        assert torch.allclose(raw(1000 * sources) / 1000, raw(sources), atol=1e-5)
    # joined to what it is mixed into, a normed message takes that one's scale
    x, m = 7 * torch.randn(2, 5, 16), normed(torch.randn(2, 5, 16))
    assert torch.allclose(joined(m, x, True).square().mean(-1), x.square().mean(-1), rtol=1e-4)
    assert joined(m, x, False) is m


def test_passes_sum_each_block_of_a_pass_and_the_first_pass_reads_nothing():
    reads = torch.nn.ModuleList(LoopRead(16, 4, blocks=True, normed=True) for _ in range(4))
    passes = Passes(reads, (False, True, True, True), blocks=True)
    h, outs = torch.randn(2, 5, 16), [torch.randn(2, 5, 16) for _ in range(4)]
    assert passes.read(0, h) is h  # the first pass: no pass before
    for j, out in enumerate(outs):
        passes.output(j, out)
    sources = passes.turn(torch.randn(2, 5, 16))
    assert torch.equal(sources, torch.stack([outs[0] + outs[1], outs[2], outs[3]]))
    assert torch.equal(passes.read(1, h), h)  # closed, a read gives its input itself
    only = Passes(None, (True,) * 4, blocks=False)
    out = torch.randn(2, 5, 16)
    assert torch.equal(only.turn(out), out[None]) and only.read(0, h) is h


@pytest.mark.parametrize("shape", [MIDDLE, dict(loops=2, residual_streams=2)])
@pytest.mark.parametrize("rules", [dict(loop_reads=4), EVERY])
def test_closed_at_the_start_the_reads_leave_the_model_as_it_is_without_them(shape, rules):
    # every gate closed: each looped sublayer reads its input as it would without the reads, so the model gives
    # what it gives without them, under Attention Residuals or Multi-Gate Residuals; the reads hold their own
    # parameters only, of the residuals' part
    without, reading = fresh(**shape).eval(), fresh(**shape, **rules).eval()
    missing, unexpected = reading.load_state_dict(without.state_dict(), strict=False)
    assert not unexpected and missing and all(name.startswith("loop_reads.") for name in missing)
    assert {part_of(name) for name in missing} == {RESIDUALS}
    ids = text()
    with torch.no_grad():
        assert torch.allclose(reading(ids), without(ids), atol=1e-4)
        for read in reading.loop_reads:
            read.gate.g.weight.normal_(std=0.3)
        assert not torch.allclose(reading(ids), without(ids), atol=1e-3)


def test_closed_at_the_start_a_message_of_block_sums_leaves_each_pass_reading_h0():
    message = fresh(**MIDDLE, loop_message=4).eval()
    blocks = fresh(**MIDDLE, loop_message=4, loop_blocks=True, loop_normed=True).eval()
    blocks.load_state_dict(message.state_dict(), strict=False)
    ids = text()
    with torch.no_grad():
        assert torch.equal(blocks(ids), message(ids))
    assert len(blocks.loop_readers) == 2 and all(r.query is not None for r in blocks.loop_readers)


def test_each_looped_sublayer_reads_the_pass_before_s_block_sums_through_its_gate():
    # layer 3's attention (the loop's third sublayer; layer 2's adds Engram to its input) reads in the passes after the first only, from the pass
    # before's 4 block sums, and its sublayer reads what its gate gives: gate(h, reader(blocks) at h's RMS)
    found = opened(**MIDDLE, **EVERY)
    reads, given = [], []
    hooks = [found.loop_reads[2].register_forward_hook(lambda _, args, out: reads.append((args, out))),
             found.layers[2].attention_norm.register_forward_pre_hook(lambda _, args: given.append(args[0]))]
    with torch.no_grad():
        found(text())
    for hook in hooks:
        hook.remove()
    assert len(reads) == 2 and len(given) == 3
    read = found.loop_reads[2]
    with torch.no_grad():
        for ((h, before), out), sublayer_input in zip(reads, given[1:]):
            assert before.shape[0] == 4
            assert torch.allclose(out, read.gate(h, joined(read.read(before), h, True)), atol=1e-6)
            assert torch.equal(sublayer_input, out)


def test_the_anchor_starts_every_pass_from_h0_without_its_scale():
    # FERN: what the loop starts from is normalized, so the scale of h0 (here what the layers read in place of the
    # embeddings) reaches nothing of the loop
    anchored = opened(loops=2, loop_message=4, loop_anchor=True)
    free = opened(loops=2, loop_message=4)
    free.load_state_dict(anchored.state_dict(), strict=False)
    ids = text()
    with torch.no_grad():
        source = anchored._embed(ids)
        found = [anchored._hidden(ids, None, None, WHOLE, (), source=scale * source)[0] for scale in (1, 10)]
        assert torch.allclose(found[0], found[1], atol=1e-4)
        loose = [free._hidden(ids, None, None, WHOLE, (), source=scale * source)[0] for scale in (1, 10)]
        assert not torch.allclose(loose[0], loose[1], atol=1e-3)
    # nothing of the loop knows its pass: one gate for every pass
    assert len(anchored.loop_gates) == 1 and len(free.loop_gates) == 2


def test_with_the_anchor_and_reads_alone_each_pass_starts_from_h0_and_reads_the_one_before():
    found = opened(**MIDDLE, loop_reads=4, loop_anchor=True)
    ids = text()
    with torch.no_grad():
        out = found(ids)
        for read in found.loop_reads:  # the reads closed: every pass computes the first again
            torch.nn.init.zeros_(read.gate.f.weight)
            torch.nn.init.zeros_(read.gate.g.weight)
        closed = found(ids)
    assert not torch.allclose(out, closed, atol=1e-3)


def test_the_draw_gives_only_the_counts_it_weighs_and_the_same_for_the_same_update():
    weights = (0, 1, 0, 3)
    drawn = [draw(weights, update) for update in range(400)]
    assert set(drawn) == {2, 4} and drawn == [draw(weights, update) for update in range(400)]
    assert 0.65 < drawn.count(4) / len(drawn) < 0.85


def test_training_runs_the_drawn_passes_and_evaluation_loops_plus_one():
    found = fresh(**MIDDLE, loop_draw=(1, 1, 0, 0, 1), loop_message=4, loop_own_mix=True)
    assert len(found.loop_gates) == 4 and len(found.pass_residuals) == 4  # gates and sums for 5 passes
    runs = []
    hook = found.layers[1].experts.register_forward_hook(lambda *_: runs.append(1))
    ids = text()[:, :66]
    found.eval()
    with torch.no_grad():
        found(ids)
    assert len(runs) == 3  # loops + 1
    found.train()
    for update in range(6):
        runs.clear()
        loss = F.cross_entropy(found(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
        assert len(runs) == draw((1, 1, 0, 0, 1), update) and len(runs) in (1, 2, 5)
        found.after_update(lambda tensor, _: tensor)
    assert found.loop_updates.item() == 6 and "loop_updates" in found.state_dict()
    hook.remove()


def test_a_schedule_gives_each_update_its_pairs_passes_and_the_last_pairs_after_them():
    schedule = ((1, 2), (3, 1), (2, 3))
    assert [scheduled(schedule, update) for update in range(9)] == [1, 1, 3, 2, 2, 2, 2, 2, 2]


def test_training_runs_the_scheduled_passes_and_evaluation_loops_plus_one():
    schedule = ((1, 2), (3, 1), (2, 2))
    found = fresh(**MIDDLE, loop_schedule=schedule, loop_message=4, loop_own_mix=True, loop_reads=4, loop_blocks=True)
    assert len(found.loop_gates) == 2 and len(found.pass_residuals) == 2  # gates and sums for loops + 1 = 3 passes
    runs = []
    hook = found.layers[1].experts.register_forward_hook(lambda *_: runs.append(1))
    ids = text()[:, :66]
    found.eval()
    with torch.no_grad():
        found(ids)
    assert len(runs) == 3  # loops + 1
    found.train()
    for update in range(6):
        runs.clear()
        loss = F.cross_entropy(found(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
        assert len(runs) == [1, 1, 3, 2, 2, 2][update]
        found.after_update(lambda tensor, _: tensor)
    assert found.loop_updates.item() == 6 and "loop_updates" in found.state_dict()
    hook.remove()


def test_a_schedule_is_refused_where_the_passes_must_be_fixed_or_drawn_or_do_not_loop():
    for rules in (dict(loop_draw=(1, 1, 1)), dict(loop_losses=(1, 1, 1)), dict(loop_kv=True)):
        with pytest.raises(ValueError, match="loop_schedule|loop_kv"):
            ModelConfig(**CONFIG, **MIDDLE, loop_schedule=((1, 2), (3, 2)), **rules)
    for schedule in ((), ((0, 2),), ((2, 0),)):
        with pytest.raises(ValueError, match="loop_schedule"):
            ModelConfig(**CONFIG, **MIDDLE, loop_schedule=schedule)
    with pytest.raises(ValueError, match="loops is 0"):
        ModelConfig(**CONFIG, loop_schedule=((1, 2),))
    assert ModelConfig(**CONFIG, **MIDDLE, loop_schedule=[[1, 2], [3, 2]]).numbers()["loop_schedule"] == ((1, 2), (3, 2))


@pytest.mark.parametrize("rules", [dict(loop_reads=4), EVERY, dict(loop_message=4, loop_blocks=True),
                                   dict(loop_message=4, loop_normed=True, loop_anchor=True),
                                   dict(EVERY, loop_anchor=True, loop_message=4),
                                   dict(loop_message=4, loop_draw=(1, 2, 1))])
def test_a_text_read_through_the_cache_in_pieces_gives_the_forward_pass(monkeypatch, rules):
    monkeypatch.setattr(attention, "TOP_K", 16)
    monkeypatch.setattr(ttt, "CHUNK", 32)
    found = opened(**MIDDLE, **rules)
    ids = text(150)
    with torch.no_grad():
        whole = found(ids)
        cache = found.new_cache(2)
        pieces = torch.cat([found.extend(ids[:, a:b], cache)[0] for a, b in ((0, 100), (100, 101), (101, 150))], 1)
    assert torch.allclose(pieces, whole, atol=1e-4)


@pytest.mark.parametrize("rules", [dict(loop_reads=4), EVERY, dict(loop_message=4, loop_blocks=True, loop_normed=True),
                                   dict(EVERY, loop_anchor=True), dict(loop_message=4, loop_draw=(1, 2, 1)),
                                   dict(EVERY, loop_message=4, loop_anchor=True, loop_draw=(1, 1, 3)),
                                   dict(EVERY, loop_message=4, loop_own_mix=True, loop_schedule=((1, 4), (3, 4), (2, 4))),
                                   dict(EVERY, loop_message=4, loop_anchor=True, loop_schedule=((3, 6), (1, 6)))])
def test_a_looping_model_with_its_reads_learns(rules):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**CONFIG, **MIDDLE, **rules)).train()
    optimizer = torch.optim.AdamW(found.parameters(), lr=3e-3)
    ids = torch.randint(256, (4, 66), generator=torch.Generator().manual_seed(2))
    losses = []
    for _ in range(12):
        loss = F.cross_entropy(found(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        found.after_update(lambda tensor, _: tensor)
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.1


def test_the_reads_get_a_gradient_from_the_start():
    found = fresh(**MIDDLE, **EVERY).train()
    ids = text()[:, :66]
    F.cross_entropy(found(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten()).backward()
    assert all(read.gate.g.weight.grad.abs().max() > 0 for read in found.loop_reads)


@pytest.mark.parametrize("rules, problem", [
    (dict(loops=0, loop_reads=4), "loop_reads shapes the passes of a loop, and loops is 0"),
    (dict(loops=0, loop_draw=[1, 1]), "loop_draw shapes the passes of a loop, and loops is 0"),
    (dict(loops=1, loop_reads=-1), "loop_reads is the bottleneck width"),
    (dict(loops=1, loop_blocks=True), "loop_blocks and loop_normed shape what the loop's gates read, and there is "
                                      "none"),
    (dict(loops=1, loop_normed=True), "and there is none"),
    (dict(loops=1, loop_reads=4, loop_kv=True), "leave loop_kv out"),
    (dict(loops=1, loop_draw=[1, 1], loop_kv=True), "leave loop_kv out"),
    (dict(loops=1, loop_draw=[0, 0]), "above 0 in all"),
    (dict(loops=1, loop_draw=[1, -1]), "at least 0 each"),
    (dict(loops=1, loop_draw=[1, 1], loop_losses=[1, 1]), "leave one of them out"),
    (dict(loops=1, loop_anchor=True), "no pass would read the one before"),
    (dict(loops=1, loop_anchor=True, loop_reads=4, loop_decay=0.25), "leave loop_decay out"),
    (dict(loops=1, loop_anchor=True, loop_reads=4, loop_own_mix=True), "leave loop_own_mix out"),
])
def test_settings_of_the_reads_that_cannot_hold_are_refused(rules, problem):
    with pytest.raises(ValueError, match=problem):
        ModelConfig(**CONFIG, **rules)


def test_a_config_with_the_settings_is_saved_and_loaded_as_it_is(tmp_path):
    config = ModelConfig(**CONFIG, **MIDDLE, **EVERY, loop_message=4, loop_anchor=True, loop_draw=(1, 2, 1))
    config.save(tmp_path / "config.json")
    assert ModelConfig.load(tmp_path / "config.json") == config


HISTORY = dict(loop_message=4, loop_reads=4, loop_blocks=True, loop_normed=True)


def test_passes_with_history_hand_on_the_sources_of_every_pass_so_far_oldest_first():
    passes = Passes(None, (False, True, True, True), blocks=True, history=True)
    once = Passes(None, (False, True, True, True), blocks=True)
    seen = []
    for _ in range(3):
        outs = [torch.randn(2, 5, 16) for _ in range(4)]
        for j, out in enumerate(outs):
            passes.output(j, out)
            once.output(j, out)
        seen.append(once.turn(outs[-1]))
        assert torch.equal(passes.turn(outs[-1]), torch.cat(seen))
    assert passes.before.shape[0] == 3 * 3 and once.before.shape[0] == 3


def test_with_history_the_pass_after_the_second_reads_the_sources_of_both_passes_before_it():
    # closed at the start every pass computes what it would without the history, so its sources are the same, and
    # the third pass's reader (the second reader of loop_message) is given the first pass's and the second's
    plain = fresh(**MIDDLE, **HISTORY).eval()
    history = fresh(**MIDDLE, **HISTORY, loop_history=True).eval()
    assert history.load_state_dict(plain.state_dict()) is not None
    given = {}
    for name, found in (("plain", plain), ("history", history)):
        given[name] = []
        for reader in found.loop_readers:
            reader.register_forward_pre_hook(lambda _, args, into=given[name]: into.append(args[0].clone()))
    with torch.no_grad():
        assert torch.equal(history(text()), plain(text()))
    assert len(given["plain"]) == len(given["history"]) == 2
    first, second = given["plain"]
    assert first.shape[0] == second.shape[0] == 4 and torch.equal(given["history"][0], first)
    assert given["history"][1].shape[0] == 8
    assert torch.equal(given["history"][1], torch.cat([first, second]))


@pytest.mark.parametrize("rules", [HISTORY, dict(loop_reads=4, loop_blocks=True), dict(loop_message=4, loop_blocks=True)])
def test_with_two_passes_a_model_with_history_is_the_model_without_it(rules):
    # one pass only comes before the second, so the history is that pass's sources; at 3 passes the two differ
    two = dict(MIDDLE, loops=1)
    plain = opened(**two, **rules)
    history = fresh(**two, **rules, loop_history=True).eval()
    history.load_state_dict(plain.state_dict())
    ids = text()
    with torch.no_grad():
        assert torch.equal(history(ids), plain(ids))
    third = opened(**MIDDLE, **rules)
    longer = fresh(**MIDDLE, **rules, loop_history=True).eval()
    longer.load_state_dict(third.state_dict())
    with torch.no_grad():
        assert not torch.allclose(longer(ids), third(ids), atol=1e-4)


def test_a_reader_mixes_what_it_is_given_whatever_the_number_of_passes_and_history_adds_no_parameter():
    plain = fresh(**MIDDLE, **HISTORY, loop_anchor=True)
    history = fresh(**MIDDLE, **HISTORY, loop_anchor=True, loop_history=True)
    assert {k: v.shape for k, v in plain.state_dict().items()} == {k: v.shape for k, v in history.state_dict().items()}
    # built for 3 passes, run at 2, 5 and 7 with the same weights
    ids = text()
    for loops in (1, 4, 6):
        other = WPT(dataclasses.replace(history.config, loops=loops)).eval()
        other.load_state_dict(history.state_dict())
        with torch.no_grad():
            assert other(ids).shape == (2, 90, 300)


@pytest.mark.parametrize("rules", [dict(HISTORY, loop_anchor=True),
                                   dict(HISTORY, loop_draw=(1, 2, 1)),
                                   dict(loop_reads=4, loop_blocks=True),
                                   dict(loop_message=4, loop_blocks=True, loop_streams=True, residual_streams=2)])
def test_a_looping_model_with_history_learns_and_every_read_gets_a_gradient(rules):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**CONFIG, **dict(MIDDLE, loops=3), **rules, loop_history=True)).train()
    optimizer = torch.optim.AdamW(found.parameters(), lr=3e-3)
    ids = torch.randint(256, (4, 66), generator=torch.Generator().manual_seed(2))
    losses = []
    for step in range(12):
        loss = F.cross_entropy(found(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        if step == 0 and "loop_draw" not in rules:  # a draw leaves the readers of passes it does not run
            assert all(p.grad is not None for n, p in found.named_parameters() if n.startswith("loop_"))
        optimizer.step()
        found.after_update(lambda tensor, _: tensor)
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.1


@pytest.mark.parametrize("rules, problem", [
    (dict(loops=2, loop_history=True), "loop_history gives each reader"),
    (dict(loops=2, loop_history=True, loop_message=4), "set loop_blocks"),
    (dict(loops=2, loop_history=True, loop_reads=4, loop_normed=True), "set loop_blocks"),
    (dict(loops=2, loop_history=True, loop_blocks=True), "and there is none"),
    (dict(loops=2, loop_history=True, loop_reads=4, loop_kv=True), "leave loop_kv out"),
    (dict(loops=0, loop_history=True), "loops is 0"),
])
def test_a_history_with_no_reader_to_mix_it_is_refused(rules, problem):
    with pytest.raises(ValueError, match=problem):
        ModelConfig(**CONFIG, **rules)
