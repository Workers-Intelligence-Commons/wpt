"""The window memory (ModelConfig.window_memory, window_memory.py): off,
nothing of it is built; on, a window layer reads chunks kept from before
its window, the generation cache gives what the forward pass gives, and
the scorer learns from the next-token loss in either phase."""

import pytest
import torch
import torch.nn.functional as F

from wpt_model import WPT, ModelConfig
from wpt_model.sequence import Carried
from wpt_model.window_memory import Phase, phase

CONFIG = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
              attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
              shared_width=16, engram_layers=[], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
              residual_groups=10)


def model(slots):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**CONFIG, window_memory=slots)).eval()
    with torch.no_grad():  # the parameters that start at zero (sinks, slot keys) made to count
        for p in found.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    return found


def text(T=220):
    return torch.randint(256, (2, T), generator=torch.Generator().manual_seed(1))


def test_off_builds_nothing_of_the_memory():
    plain = WPT(ModelConfig(**CONFIG))
    assert plain.memory_scorer is None
    assert not any("slot_keys" in name or "memory_scorer" in name for name, _ in plain.named_parameters())


def first_window_layer(found, ids):
    """The first window layer's attention output, which reads the embedding alone."""
    seen = []
    hook = found.layers[0].attention.register_forward_hook(lambda module, args, out: seen.append(out))
    with torch.no_grad():
        found(ids)
    hook.remove()
    return seen[0]


@pytest.mark.parametrize("slots", [0, 8])
def test_a_window_layer_reads_a_kept_chunk_from_before_its_window(slots):
    found, ids = model(slots), text()
    changed = ids.clone()
    changed[:, 0] = (ids[:, 0] + 1) % 256  # token 0, 200 tokens before the query read: outside its window of 128
    before, after = first_window_layer(found, ids)[:, 200], first_window_layer(found, changed)[:, 200]
    # the 8 slots are not full by token 200, so chunk 0 stays; without them, token 0 is out of reach
    assert (not torch.allclose(before, after)) == bool(slots)


def test_a_text_read_through_the_cache_gives_the_forward_pass_scores():
    found, ids = model(3), text(300)  # 3 slots: chunks evicted, readings that cross chunks and windows
    with torch.no_grad():
        whole = found(ids)
        cache, read, at = found.new_cache(2), [], 0
        for n in (37, 1, 1, 5, 100, 1, 155):
            read.append(found.extend(ids[:, at:at + n], cache)[0])
            at += n
    assert torch.allclose(whole, torch.cat(read, 1), atol=1e-4)


def test_a_segment_that_starts_the_window_with_nothing_carried_is_the_whole_window():
    # the place a measure of memory's probe gives its pass (wpt_training's memory.py)
    found, ids = model(3).train(), text(300)
    torch.manual_seed(2)
    whole = found(ids)
    torch.manual_seed(2)
    assert torch.equal(found(ids, sequence=Carried(0, {})), whole)


@pytest.mark.parametrize("soft", [True, False])
def test_the_scorer_learns_from_the_next_token_loss(soft):
    found = model(3).train()
    found.memory_phase = Phase(soft=True, lam=0.5, tau=0.5) if soft else Phase()
    ids = text(300)
    torch.manual_seed(2)
    F.cross_entropy(found(ids)[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
    assert found.memory_scorer.head.weight.grad.abs().sum() > 0


def test_the_soft_phase_ends_and_the_hard_one_cools():
    assert phase(4, 2) == Phase(soft=True, lam=0.5, tau=0.05 ** 0.5)
    assert phase(4, 4).tau == pytest.approx(0.05) and phase(4, 4).lam == 1
    assert phase(4, 5) == Phase() and phase(0, 128).temperature == 1  # 128 hard updates at 1, then 0.99
    assert phase(0, 129).temperature == pytest.approx(0.99)


def test_segments_and_loop_kv_are_refused():
    found = model(3).train()
    with pytest.raises(ValueError, match="whole windows"):
        found(text(128), sequence=Carried(128, {}))
    with pytest.raises(ValueError, match="loop_kv"):
        ModelConfig(**CONFIG, window_memory=3, loops=1, loop_kv=True)
    with pytest.raises(ValueError, match="multiple of 8"):
        ModelConfig(**{**CONFIG, "d_model": 20}, window_memory=3)
