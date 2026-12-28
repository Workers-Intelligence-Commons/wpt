"""The generation cache: reading tokens
through it gives the scores the whole text gives without it, within
rounding, for each kind of layer and the whole model, past block_size; and
so do a prompt shared by several rows, rows read together at different
places, and undoing rejected draft tokens."""

import dataclasses

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model import attention
from wpt_model.attention import ExactAttention, SparseAttention, WindowAttention
from wpt_model.cache import Rows
from wpt_model.engram import Engram
from wpt_model.sequence import WHOLE, Carried
from wpt_utils.device import select_device

CONFIG = ModelConfig(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=2, d_model=32,
                     attention_heads=4, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
                     shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4,
                     engram_table_size=31, residual_groups=3)
# a prompt, single tokens, a few, a long piece and the rest: 300 tokens, past block_size (16) and the window
# (128), with pieces that end inside and across the window's blocks
PIECES = [37, 1, 1, 5, 100, 1, 155]


@pytest.fixture(autouse=True)
def few_chosen(monkeypatch):
    """Exact layers pick 16 tokens instead of 1,024, so that the choice
    matters within these 300 tokens."""
    monkeypatch.setattr(attention, "TOP_K", 16)


def close(got, expected, share=1e-3):
    """Equal within share of the expected values' largest magnitude: the
    same computation in another order."""
    return (got - expected).abs().max() <= share * expected.abs().max()


def in_pieces(read, x, pieces=PIECES):
    """read(piece, start, reading) over x (B, T, ...) piece by piece, each
    piece read through a cache's rows (cache.Reading); the outputs joined."""
    rows, out, start = Rows(x.shape[0], x.device), [], 0
    for size in pieces:
        reading = rows.reading(torch.full((x.shape[0],), size, device=x.device), undoable=False)
        out.append(read(x[:, start:start + size], start, reading))
        reading.finish()
        start += size
    assert start == x.shape[1]
    return torch.cat(out, 1)


def randomized(module):
    """module with its zero-started parameters (sinks, Engram's convolution) made to count."""
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.5)
    return module


# on a GPU, through the attention's form there, in BF16, within a wider share
DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(select_device().type != "cuda", reason="needs a GPU"))]


def on(device):
    """(the device, the share of rounding expected there, autocast as the model runs there)."""
    if device == "cpu":
        return torch.device("cpu"), 1e-3, torch.autocast("cpu", enabled=False)
    return select_device(), 3e-2, torch.autocast("cuda", dtype=torch.bfloat16)


# with the forget gate in every kind of layer, which a GPU's Triton kernels add to the scores themselves
GATED = [False, True]


def gated(on):
    """CONFIG, with the forget gate in every kind of layer when on."""
    return dataclasses.replace(CONFIG, forget_gate=("window", "exact", "sparse")) if on else CONFIG


@pytest.mark.parametrize("forget", GATED, ids=["", "forget"])
@pytest.mark.parametrize("device", DEVICES)
def test_a_window_layer_reads_through_its_last_keys_and_values_as_through_the_whole_text(device, forget):
    device, share, autocast = on(device)
    torch.manual_seed(0)
    layer = randomized(WindowAttention(gated(forget))).eval().to(device)
    x = torch.randn(2, 300, CONFIG.d_model, device=device)
    with torch.no_grad(), autocast:
        got = in_pieces(lambda piece, _, reading: layer(piece, reading), x)
        assert close(got.float(), layer(x).float(), share)


@pytest.mark.parametrize("forget", GATED, ids=["", "forget"])
@pytest.mark.parametrize("device", DEVICES)
def test_exact_and_sparse_layers_read_through_the_exact_layer_s_keys_and_values_as_through_the_whole_text(device,
                                                                                                            forget):
    # the exact layer keeps every token's key and value; the sparse layer
    # reads them, at the tokens the exact layer chose and its last 128,
    # and keeps nothing of its own
    device, share, autocast = on(device)
    torch.manual_seed(0)
    exact, sparse = (randomized(kind(gated(forget))).eval().to(device) for kind in (ExactAttention, SparseAttention))
    x = torch.randn(2, 300, CONFIG.d_model, device=device)

    def both(piece, place):
        out, handoff = exact(piece, piece, place)
        return torch.cat([out, sparse(piece, handoff, place)], -1)

    with torch.no_grad(), autocast:
        got = in_pieces(lambda piece, _, reading: both(piece, reading), x)
        assert close(got.float(), both(x, WHOLE).float(), share)


@pytest.mark.parametrize("word", [0, 5])
def test_engram_reads_through_its_last_ids_and_convolution_inputs_as_through_the_whole_text(word):
    torch.manual_seed(0)
    engram = randomized(Engram(dataclasses.replace(CONFIG, engram_word=word))).eval()
    if word:
        engram.starts.copy_(torch.arange(51) % 3 == 0)
    hidden = torch.randn(2, 300, CONFIG.d_model)
    canonical = torch.randint(50, (2, 300))
    with torch.no_grad():
        got = in_pieces(lambda piece, start, reading: engram(piece, canonical[:, start:start + piece.shape[1]],
                                                             reading), hidden)
        assert close(got, engram(hidden, canonical, WHOLE))


def model(**changes):
    torch.manual_seed(0)
    return randomized(WPT(dataclasses.replace(CONFIG, **changes))).eval()


@pytest.mark.parametrize("changes", [{}, {"canon_layers": True}, {"value_residual": True}, {"differential": True}, {"shared_capacity": 0.5}, {"engram_word": 4}, {"head_facets": 3}, {"memory_head": 8}, {"context_routing": True}, {"key_memory_layers": [1], "key_memory_rows": 256}, {"spelling": "input", "spelling_buckets": 64}, {"spelling": "both", "spelling_buckets": 64},
                                     {"expert_pool": 3}, {"delta_layers": [1]}, {"token_matching": True},
                                     {"hash_layers": 0}, {"rebalance": True}, {"multipliers": "vector"},
                                     {"residual_streams": 4, "residual_groups": 12},
                                     {"attention_start": "poisson"}, {"parallax": ["window", "exact", "sparse"]},
                                     {"softpick": True, "parallax": ["window", "exact", "sparse"]},
                                     {"forget_gate": ["window", "exact", "sparse"]},
                                     {"forget_gate": ["window", "exact", "sparse"], "attention_start": "poisson",
                                      "parallax": ["window", "exact", "sparse"]},
                                     {"delta_layers": [1], "loglinear_layers": [1], "loglinear_mode": "bilateral"},
                                     {"tied_tables": True, "table_bands": [0.3, 0.6], "table_factor": 2},
                                     {"softpick": True, "forget_gate": ["window", "exact", "sparse"]},
                                     {"parallax": ["window", "exact", "sparse"], "softpick": True,
                                      "forget_gate": ["window", "exact", "sparse"], "mixed_activations": 7,
                                      "tied_tables": True, "table_bands": [0.5], "table_factor": 4}])
def test_the_model_reads_through_its_cache_as_through_the_whole_text_past_block_size(routing, changes):
    # with the multi-token prediction block's window, which reads the
    # (hidden state, next token) pairs as they come. On a GPU, BF16's
    # rounding sends some tokens of this random model to other experts, so
    # the whole model is compared on the CPU only. On the CPU, the cache's
    # routes differ from the whole text's at near ties only, and a row's scores are compared before the
    # first position that went to other experts; with Canon layers, whose convolutions read the tokens before
    wpt = model(**changes)
    ids = torch.randint(50, (2, 301), generator=torch.Generator().manual_seed(0))
    cache = wpt.new_cache(2, routes=True)
    with torch.no_grad():
        scores, ahead = wpt(ids[:, :300], next_tokens=ids[:, 1:])
        got, got_ahead, start = [], [], 0
        for size in PIECES:
            piece, hidden = wpt.extend(ids[:, start:start + size], cache)
            got.append(piece)
            got_ahead.append(wpt.extend_mtp(hidden, ids[:, start + 1:start + size + 1], cache))
            start += size
    got, got_ahead = torch.cat(got, 1), torch.cat(got_ahead, 1)
    for row in range(2):
        first = routing.first_difference(wpt, ids[row, :300].tolist(), cache.routes[row])
        n = 300 if first is None else first
        assert close(got[row, :n], scores[row, :n]) and close(got_ahead[row, :n], ahead[row, :n])
    assert cache.lengths.tolist() == [300, 300] and cache.mtp.lengths.tolist() == [300, 300]


def test_segments_and_the_cache_carry_exactly_what_each_module_says_it_passes_on():
    # one description per module
    # (passes_on, carry.py) of what it passes on to later tokens; a segment
    # of a window and the generation cache carry those values and no other
    wpt = model()
    described = {(id(module), name) for module in wpt.modules() if hasattr(module, "passes_on")
                 for name in module.passes_on()}
    assert {name for module in wpt.modules() if hasattr(module, "passes_on") for name in module.passes_on()} == {
        "inputs", "ids", "window", "entries", "tokens", "state"}
    ids = torch.randint(50, (2, 41), generator=torch.Generator().manual_seed(0))
    segment = Carried(0, {})
    with torch.no_grad():
        wpt(ids[:, :40], next_tokens=ids[:, 1:], sequence=segment)
    assert set(segment.passed) | set(segment.added) == {(*key, 0) for key in described}  # its one pass's
    cache = wpt.new_cache(2)
    with torch.no_grad():
        _, hidden = wpt.extend(ids[:, :40], cache)
        wpt.extend_mtp(hidden, ids[:, 1:], cache)
    assert set(cache.text.values) | set(cache.mtp.values) == {(*key, 0) for key in described}  # its one pass's


def by_itself(wpt, ids):
    """The scores of one text, read whole without a cache."""
    with torch.no_grad():
        return wpt(torch.tensor([ids]))[0]


def test_a_shared_prompt_and_rows_read_together_give_each_row_s_own_scores(routing):
    # one prompt read once and copied into 3 rows; then the rows go on with
    # their own tokens, in one batch, each its own number per call (the
    # rest of its row padding), so they end up at different places; each
    # row's scores are compared before the first position whose routes
    # differ from the whole text's (at near ties only)
    wpt = model()
    generator = torch.Generator().manual_seed(0)
    prompt = torch.randint(50, (140,), generator=generator).tolist()
    texts = [prompt + torch.randint(50, (n,), generator=generator).tolist() for n in (170, 10, 61)]
    shared = wpt.new_cache(1, routes=True)
    with torch.no_grad():
        wpt.extend(torch.tensor([prompt]), shared)
        cache = shared.select([0, 0, 0])
        got = [[] for _ in texts]
        place = [len(prompt)] * 3
        for counts in ([1, 1, 1], [40, 0, 7], [3, 8, 1], [126, 1, 52]):
            width = max(counts)
            ids = torch.zeros(3, width, dtype=torch.long)
            for row, count in enumerate(counts):
                ids[row, :count] = torch.tensor(texts[row][place[row]:place[row] + count])
            scores, _ = wpt.extend(ids, cache, counts)
            for row, count in enumerate(counts):
                got[row].append(scores[row, :count])
                place[row] += count
    assert place == [len(text) for text in texts]
    for row, text in enumerate(texts):
        first = routing.first_difference(wpt, text, cache.routes[row])
        n = len(text) if first is None else first
        assert n > len(prompt) and close(torch.cat(got[row])[:n - len(prompt)], by_itself(wpt, text)[len(prompt):n])
    assert shared.lengths.tolist() == [len(prompt)]  # the copies changed apart from it


def test_undoing_rejected_draft_tokens_leaves_the_cache_as_if_only_the_kept_ones_were_read(routing):
    # each round, every row reads 4 draft tokens and keeps a different
    # number of them; the kept ones are the text's own, so every score
    # (each round's reads what the undone rounds left) must be the text's
    # read whole, and the routes recorded those of the kept tokens alone;
    # the scores are compared before the first position whose routes differ
    # from the whole text's (at near ties only)
    wpt = model()
    generator = torch.Generator().manual_seed(0)
    texts = [torch.randint(50, (330,), generator=generator).tolist() for _ in range(2)]
    cache = wpt.new_cache(2, routes=True)
    with torch.no_grad():
        wpt.extend(torch.tensor([text[:120] for text in texts]), cache)
        place, got = [120, 120], [[], []]
        for kept in ([4, 0], [1, 4], [0, 2], [3, 3], [2, 1], [4, 4], [0, 0], [1, 3]) * 3:
            ids = torch.tensor([texts[row][place[row]:place[row] + 4] for row in range(2)])
            drafts = ids.clone()
            for row in range(2):  # past the kept ones, drafts the text does not hold
                drafts[row, kept[row]:] = (ids[row, kept[row]:] + 1 + row) % 50
            scores, _ = wpt.extend(drafts, cache, undoable=True)
            wpt.undo(cache, kept)
            for row in range(2):
                got[row].append(scores[row, :kept[row]])
                place[row] += kept[row]
        assert cache.lengths.tolist() == place
        for row in range(2):
            whole = by_itself(wpt, texts[row][:place[row]])
            first = routing.first_difference(wpt, texts[row][:place[row]], cache.routes[row])
            n = place[row] if first is None else first
            assert n > 120 and close(torch.cat(got[row])[:n - 120], whole[120:n])
            routed = wpt(torch.tensor([texts[row][:place[row]]]), replay=cache.routes[row])
            assert close(routed[0, :n], whole[:n])
            assert all(len(chosen) == place[row] for chosen in cache.routes[row].chosen.values())


def test_a_pass_undone_whole_leaves_a_gated_deltanet_as_if_it_was_never_read():
    # a matrix state cannot be taken back to an earlier token, but a pass
    # undone whole gives back the state before it (the pass times wpt eval
    # measures do this)
    wpt = model(delta_layers=[1])
    generator = torch.Generator().manual_seed(0)
    text = torch.randint(50, (1, 40), generator=generator)
    with torch.no_grad():
        cache = wpt.new_cache(1)
        wpt.extend(text[:, :30], cache)
        wpt.extend(torch.randint(50, (1, 4), generator=generator), cache, undoable=True)
        assert cache.can_undo([0]) and cache.can_undo([4]) and not cache.can_undo([2])
        wpt.undo(cache, [0])
        scores, _ = wpt.extend(text[:, 30:], cache)
    assert close(scores[0], by_itself(wpt, text[0].tolist())[30:])


def test_gated_deltanet_with_one_by_one_feedback_undoes_partway():
    # extend(feedback="token") reads one token at a time and keeps every token's State,
    # so undoing partway restores the exact state after kept[b] tokens
    wpt = model(delta_layers=[1], feedback=True)
    generator = torch.Generator().manual_seed(2)
    text = torch.randint(50, (1, 14), generator=generator)
    with torch.no_grad():
        cache = wpt.new_cache(1)
        wpt.extend(text[:, :6], cache, feedback="prompt")
        wpt.extend(text[:, 6:10], cache, undoable=True, feedback="token")
        assert cache.can_undo([2])
        wpt.undo(cache, [2])
        scores, _ = wpt.extend(text[:, 8:12], cache, feedback="token")
        ref = wpt.new_cache(1)
        wpt.extend(text[:, :6], ref, feedback="prompt")
        wpt.extend(text[:, 6:8], ref, feedback="token")
        expected, _ = wpt.extend(text[:, 8:12], ref, feedback="token")
    assert close(scores, expected)


def test_engram_reads_the_word_so_far_from_its_start_and_nothing_before():
    """The word gram's row depends on the tokens since the last that starts a word, at most engram_word of them."""
    engram = Engram(dataclasses.replace(CONFIG, engram_word=3))
    engram.starts.copy_(torch.arange(51) >= 40)  # ids 40 and above start a word
    word_rows = lambda ids: engram.lookup(torch.tensor([ids]), torch.full((1, engram.reach), 50))[0, :, -2 * 4:]
    one, other = word_rows([1, 2, 40, 5, 6]), word_rows([7, 8, 40, 5, 6])
    assert torch.equal(one[2:], other[2:])  # what came before the word start is not read
    assert not torch.equal(one[:2], other[:2])
    longer, shorter = word_rows([40, 1, 2, 3, 4]), word_rows([40, 9, 2, 3, 4])
    assert torch.equal(longer[4:], shorter[4:])  # at most 3 tokens of the word
    assert not torch.equal(longer[1:4], shorter[1:4])


@pytest.mark.parametrize("changes", [{}, {"loglinear_layers": [1], "loglinear_mode": "bilateral"}])
def test_a_gated_deltanet_reads_rows_of_different_lengths_in_one_pass(changes):
    # wpt eval reads texts of different lengths together, padded to the longest; a log-linear one levels each row's
    # state from its own last token
    wpt = model(delta_layers=[1], **changes)
    generator = torch.Generator().manual_seed(0)
    texts = torch.randint(50, (2, 40), generator=generator)
    with torch.no_grad():
        cache = wpt.new_cache(2)
        wpt.extend(texts[:, :20], cache, counts=[20, 9])
        scores, _ = wpt.extend(torch.stack([texts[0, 20:30], texts[1, 9:19]]), cache)
    assert close(scores[0], by_itself(wpt, texts[0, :30].tolist())[20:])
    assert close(scores[1], by_itself(wpt, texts[1, :19].tolist())[9:])
