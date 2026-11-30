"""Loop KV (docs/model.md, "Loop KV"; Mixture-of-Loops Transformer, arXiv
2611.34923, its Eqs. 2 to 5 and Appendix B): every pass after the first
starts from the embedding, and its window and exact layers read the earlier
tokens through keys and values made of the pass before's output, and their
own key and value at the token itself. Read through the cache, each token
costs one pass, and token t gets what an unrolled loop of at least t + 2
passes gives it; the cache holds what a model without loop holds."""

import pytest
import torch

from wpt_model import (WPT, Drafter, DrafterConfig, ModelConfig, load_model, save_drafter, save_model,
                       tokenizer_identity, weight_hashes)
from wpt_model import attention, ttt
from wpt_model.attention import ROPE_DIMS, ExactAttention, SparseAttention, WindowAttention
from wpt_model.model import part_of

CONFIG = dict(vocab_size=300, block_size=64, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
              attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
              shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
              residual_groups=10)
LAYERS = ModelConfig(**{**CONFIG, "d_model": 32, "attention_heads": 4, "attention_head_dim": 80}, loops=1,
                     loop_kv=True)


@pytest.fixture(autouse=True)
def few_chosen(monkeypatch):
    """Exact layers pick 16 tokens, and In-Place TTT's chunks hold 32, so
    that both matter within the texts here."""
    monkeypatch.setattr(attention, "TOP_K", 16)
    monkeypatch.setattr(ttt, "CHUNK", 32)


def model(loops, **rules):
    torch.manual_seed(0)
    found = WPT(ModelConfig(**CONFIG, loops=loops, **rules)).eval()
    with torch.no_grad():  # the parameters that start at zero (sinks, convolutions, queries) made to count
        for p in found.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    return found


def text(T=150):
    ids = torch.randint(256, (2, T), generator=torch.Generator().manual_seed(1))
    ids[:, 70] = ttt.END_OF_DOCUMENT
    return ids


# the attention of a pass after the first, against the paper's formulas one token at a time, in FP64


def rms(x, weight):
    return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() * weight


def rope(x, position):
    rest, turning = x[..., :-ROPE_DIMS], x[..., -ROPE_DIMS:]
    pairs = torch.arange(ROPE_DIMS // 2, dtype=x.dtype)
    angle = position / 10000 ** (2 * pairs / ROPE_DIMS)
    even, odd = turning[..., 0::2], turning[..., 1::2]
    turned = torch.stack([even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos()], -1)
    return torch.cat([rest, turned.flatten(-2)], -1)


def heads(layer, x):
    return rms((layer.q.weight @ x).view(layer.heads, layer.head_dim), layer.q_norm.weight)


def attend(q, keys, values, sink, scale):
    z = (q @ keys.T) * scale
    denominator = z.exp().sum(-1) + (0 if sink is None else sink.exp())
    return (z.exp() / denominator[:, None]) @ values


def gated_output(layer, o, x):
    return layer.out.weight @ (o.flatten() * torch.sigmoid(layer.gate.weight @ x))


def randomized(layer):
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if name == "sink" or name.endswith("norm.weight"):
                p.normal_(mean=1 if name.endswith("norm.weight") else 0, std=0.5)
    return layer.double()


def close(got, expected):
    """Equal within 1e-5 of the expected values' largest magnitude: the
    model computes the rotary angles and the exact and sparse layers'
    attention in FP32, whatever its inputs' dtype."""
    return (got - expected).abs().max() <= 1e-5 * expected.abs().max()


def gradients(run, *inputs):
    """run's output, and the gradients of its sum against a fixed direction
    for every input and parameter it reads."""
    leaves = [x.clone().requires_grad_() for x in inputs]
    out = run(*leaves)
    out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(3), dtype=out.dtype))
    return out.detach(), [x.grad for x in leaves]


def test_a_window_layer_reads_the_memory_of_the_tokens_before_and_its_own_key_and_value():
    # Eq. 4 and 5: at token t, the keys and values its Memory makes of the pass before's output z at the 127 tokens
    # before t (rotated at their positions, the key through a norm of its own), and in place of row t the key and
    # value the layer makes of its own input at t; one softmax with the sink, then the gate. 200 tokens, so the
    # window crosses its blocks of 128
    layer = randomized(WindowAttention(LAYERS))
    x, z = (torch.randn(1, 200, LAYERS.d_model, generator=torch.Generator().manual_seed(s), dtype=torch.float64)
            for s in (4, 5))
    scale = layer.head_dim ** -0.5

    def formula(x, z):
        memory = layer.memory
        keys = [rope(rms(memory.k.weight @ z[0, j], memory.k_norm.weight), j) for j in range(200)]
        values = [memory.v.weight @ z[0, j] for j in range(200)]
        found = []
        for t in range(200):
            own_k, own_v = rope(rms(layer.k.weight @ x[0, t], layer.k_norm.weight), t), layer.v.weight @ x[0, t]
            seen = range(max(0, t - 127), t)
            o = attend(rope(heads(layer, x[0, t]), t), torch.stack([keys[j] for j in seen] + [own_k]),
                       torch.stack([values[j] for j in seen] + [own_v]), layer.sink, scale)
            found.append(gated_output(layer, o, x[0, t]))
        return torch.stack(found)[None]

    expected, expected_grads = gradients(formula, x, z)
    expected_params = [p.grad.clone() for p in layer.parameters()]
    layer.zero_grad()
    got, got_grads = gradients(lambda x, z: layer(x, memory=z), x, z)
    assert close(got, expected)
    assert all(close(g, e) for g, e in zip(got_grads, expected_grads))
    assert all(close(p.grad, e) for p, e in zip(layer.parameters(), expected_params))


def test_exact_and_sparse_layers_read_the_memory_of_the_tokens_before_and_the_exact_layer_s_own(monkeypatch):
    # the exact layer reads at token t its Memory's keys and values of z at every token before t, and its own key
    # and value at t, made of its source; it picks the tokens it weighs most among those at least the window back.
    # The sparse layer reads the exact layer's at those tokens and at the window's tokens before t, and the exact
    # layer's own at t. Forward and every gradient of their written-out backward passes, against autograd through
    # the formula. A window of 8 and 4 picks, so that 40 tokens exercise the choice
    monkeypatch.setattr(attention, "WINDOW", 8)
    monkeypatch.setattr(attention, "TOP_K", 4)
    torch.manual_seed(0)
    exact, sparse = randomized(ExactAttention(LAYERS)), randomized(SparseAttention(LAYERS))
    x, source, z, later = (torch.randn(1, 40, LAYERS.d_model, generator=torch.Generator().manual_seed(s),
                                       dtype=torch.float64) for s in range(4))
    scale = exact.head_dim ** -0.5

    def formula(x, source, z, later):
        memory = exact.memory
        keys = torch.stack([rms(memory.k.weight @ z[0, j], memory.k_norm.weight) for j in range(40)])
        values = (memory.v.weight @ z[0].T).T
        found_exact, found_sparse = [], []
        for t in range(40):
            own_k, own_v = rms(exact.k.weight @ source[0, t], exact.k_norm.weight), exact.v.weight @ source[0, t]
            q = heads(exact, x[0, t])
            k_t, v_t = torch.cat([keys[:t], own_k[None]]), torch.cat([values[:t], own_v[None]])
            found_exact.append(exact.out.weight @ attend(q, k_t, v_t, None, scale).flatten())
            weights = torch.softmax((q @ k_t.T) * scale, -1).amax(0)[:t]
            far = weights[:max(0, t + 1 - 8)].detach()
            rows = sorted(set(far.topk(min(4, len(far))).indices.tolist()) | set(range(max(0, t - 7), t)))
            o = attend(heads(sparse, later[0, t]), torch.cat([keys[rows], own_k[None]]),
                       torch.cat([values[rows], own_v[None]]), sparse.sink, scale)
            found_sparse.append(gated_output(sparse, o, later[0, t]))
        return torch.cat([torch.stack(found_exact), torch.stack(found_sparse)], -1)[None]

    def layers(x, source, z, later):
        out, handoff = exact(x, source, memory=z)
        return torch.cat([out, sparse(later, handoff)], -1)

    inputs = (x, source, z, later)
    expected, expected_grads = gradients(formula, *inputs)
    expected_params = [p.grad.clone() for p in [*exact.parameters(), *sparse.parameters()]]
    exact.zero_grad()
    sparse.zero_grad()
    got, got_grads = gradients(layers, *inputs)
    assert close(got, expected)
    assert all(close(g, e) for g, e in zip(got_grads, expected_grads))
    assert all(close(p.grad, e) for p, e in zip([*exact.parameters(), *sparse.parameters()], expected_params))


# the model


def test_the_first_pass_of_a_loop_kv_model_is_the_model_without_loop():
    # the first pass reads the earlier tokens through its own keys and values, as a model without loop does: with
    # the weights of a model without loop, a loss on each pass gives the first pass's the loss of that model, to
    # the bit, and the second pass another. A config of 0 loops with loop_kv is refused, as every rule of the loop
    # is: at 0 loops nothing of loop KV would be left
    plain, kv = model(0), model(1, loop_kv=True, loop_losses=[1, 1])
    missing = kv.load_state_dict(plain.state_dict(), strict=False).missing_keys
    assert missing and all(".attention.memory." in name for name in missing)
    ids = text()[:, :90]
    x, y = ids[:, :-1], ids[:, 1:]
    with torch.no_grad():
        alone = plain(x, targets=(y,))
        _, by_pass = kv(x, targets=(y,), by_pass=True)
        assert torch.equal(by_pass[0], alone)
        assert not torch.equal(by_pass[1], alone)
    with pytest.raises(ValueError, match="loop_kv shapes the passes of a loop, and loops is 0"):
        ModelConfig(**CONFIG, loops=0, loop_kv=True)


@pytest.mark.parametrize("loop_kv", [False, True])
def test_a_model_without_loop_kv_has_the_weights_and_the_config_it_had(loop_kv, tmp_path):
    # loop KV adds a Memory (two projections and a norm) to each window and exact layer, in the part attention,
    # and nothing to a model that does not set it, whose config.json does not name it
    plain, kv = model(1), model(1, loop_kv=loop_kv)
    added = set(kv.state_dict()) - set(plain.state_dict())
    windows_and_exacts = sum(layer.kind != "sparse" for layer in plain.layers)
    assert len(added) == (3 * windows_and_exacts if loop_kv else 0)
    assert {part_of(name) for name in added} <= {"attention"}
    kv.config.save(tmp_path / "config.json")
    assert ("loop_kv" in (tmp_path / "config.json").read_text()) == loop_kv


def test_reading_one_pass_per_token_gives_what_an_unrolled_loop_of_t_plus_2_passes_gives():
    # Appendix B, Corollary 1: read through the cache from an empty one, token t costs one pass and gets the scores
    # of the forward pass of the same weights with at least t + 1 loops (t + 2 passes), whatever the number of
    # loops it was given; so the whole text, of 150 tokens, matches 151 loops, and a loop of 5 matches the first 5
    # tokens. In any number of calls, the same. Two passes, as trained, give another result past the first tokens
    ids = text()
    two = model(1, loop_kv=True)
    with torch.no_grad():
        one_by_one = two.extend(ids, two.new_cache(2))[0]
        cache = two.new_cache(2)
        pieces = [two.extend(ids[:, a:b], cache)[0] for a, b in ((0, 37), (37, 38), (38, 100), (100, 150))]
        assert torch.equal(torch.cat(pieces, 1), one_by_one)
        for loops, matched in ((150, 150), (5, 5)):
            unrolled = model(loops, loop_kv=True)
            unrolled.load_state_dict(two.state_dict())
            forward = unrolled(ids)
            assert torch.allclose(one_by_one[:, :matched], forward[:, :matched], atol=1e-4)
        assert not torch.allclose(one_by_one, two(ids), atol=1e-2)


def kept(cache):
    """The sizes of what a cache keeps, by what keeps it (each module's name), in order."""
    return sorted((name, tuple(value.shape)) for (_, name, _), value in cache.text.values.items())


def test_the_cache_of_a_loop_kv_model_holds_one_pass_as_a_model_without_loop_does():
    # one pass per token keeps, for each window layer, the last 127 keys and values made of the pass's outputs in
    # place of its own, and for each exact layer one key and value per token: as many values as the same layers
    # without loop keep, against one set per pass for a plain loop. Each reads the text a token at a time, so that
    # their tables of entries grow alike
    ids = text()
    plain, kv, looped = model(0), model(2, loop_kv=True), model(2)
    with torch.no_grad():
        caches = [found.new_cache(2) for found in (plain, kv, looped)]
        for found, cache in zip((plain, kv, looped), caches):
            for t in range(ids.shape[1]):
                found.extend(ids[:, t:t + 1], cache)
    renamed = [(("window" if name == "memory" and shape[1] == 127 else "entries" if name == "memory" else name), shape)
               for name, shape in kept(caches[1])]
    assert sorted(renamed) == kept(caches[0])
    total = [sum(value.numel() for value in cache.text.values.values()) for cache in caches]
    assert total[1] == total[0] and total[2] == 3 * total[0]


def test_a_prompt_read_with_every_pass_gives_the_trained_scores_then_one_pass_per_token():
    # Mixture-of-Loops' MoL-Hybrid decoding: on an empty cache, every_pass reads a prompt with the trained passes
    # at once (its scores are forward's) and keeps one pass's values; the tokens after it cost one pass each, read
    # in any number of calls
    ids = text()
    kv = model(1, loop_kv=True)
    with torch.no_grad():
        cache = kv.new_cache(2)
        prompt = kv.extend(ids[:, :100], cache, every_pass=True)[0]
        assert torch.allclose(prompt, kv(ids[:, :100]), atol=1e-5)
        assert {loop for _, _, loop in cache.text.values} == {1}
        shared = cache.select([0, 1])
        after = kv.extend(ids[:, 100:], cache)[0]
        pieces = [kv.extend(ids[:, a:b], shared)[0] for a, b in ((100, 101), (101, 150))]
        assert torch.equal(torch.cat(pieces, 1), after)
        with pytest.raises(ValueError, match="empty cache"):
            kv.extend(ids[:, :5], cache, every_pass=True)


def test_undoing_tokens_read_one_pass_each_leaves_the_cache_as_if_only_the_kept_ones_were_read():
    # rejected draft tokens: each row keeps its own number of the call's tokens, and the next tokens read as they
    # would have without the others, the windows' memory, Engram's and In-Place TTT's tails included (a chunk of
    # In-Place TTT ends inside the call)
    ids = text(120)
    kv = model(1, loop_kv=True)
    with torch.no_grad():
        cache = kv.new_cache(2)
        kv.extend(ids[:, :60], cache)
        drafts = ids[:, 60:66].clone()
        drafts[0, 3:] = 7  # the rejected tokens differ from the text
        drafts[1, 5:] = 7
        kv.extend(drafts, cache, undoable=True)
        kv.undo(cache, [3, 5])
        assert cache.lengths.tolist() == [63, 65]
        for b, start in ((0, 63), (1, 65)):
            read = kv.new_cache(1)
            kv.extend(ids[b:b + 1, :start], read)
            assert torch.allclose(kv.extend(ids[b:b + 1, start:start + 20], cache.select([b]))[0],
                                  kv.extend(ids[b:b + 1, start:start + 20], read)[0], atol=1e-4)


def test_a_loop_kv_model_refuses_to_record_routes():
    # R3 replays in training's passes the routes generation recorded, and training runs no pass per token
    with pytest.raises(ValueError, match="routes cannot be replayed"):
        model(1, loop_kv=True).new_cache(1, routes=True)


@pytest.mark.parametrize("rules, problem", [
    (dict(loop_decay=0.25), "leave loop_decay out"),
    (dict(loop_layers=3), "loop_kv loops every layer"),
])
def test_rules_loop_kv_cannot_go_with_are_refused(rules, problem):
    with pytest.raises(ValueError, match=problem):
        ModelConfig(**CONFIG, loops=1, loop_kv=True, **rules)


def train(found, optimizer, ids, updates):
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    losses = []
    for _ in range(updates):
        next_sum, ahead_sum = found(x, next_tokens=y, targets=(y, after))
        loss = next_sum / y.numel() + 0.3 * ahead_sum / after.numel()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def test_a_loop_kv_model_learns_and_resumes_from_its_checkpoint_to_the_bit(tmp_path):
    # with a loss on each pass (loop forcing), as the paper trains it; the weights and the optimizer's state saved
    # after 6 updates and loaded into a new model and optimizer give the 6 next updates of an unbroken run, and a
    # model saved as a model folder reads a text as the one saved
    def fresh():
        torch.manual_seed(0)
        found = WPT(ModelConfig(**CONFIG, loops=1, loop_kv=True, loop_losses=[1, 1])).train()
        return found, torch.optim.AdamW(found.parameters(), lr=3e-3)

    ids = torch.randint(256, (4, 66), generator=torch.Generator().manual_seed(2))
    found, optimizer = fresh()
    unbroken = train(found, optimizer, ids, 12)
    assert unbroken[-1] < unbroken[0] - 0.1

    found, optimizer = fresh()
    first = train(found, optimizer, ids, 6)
    torch.save({"model": found.state_dict(), "optimizer": optimizer.state_dict()}, tmp_path / "checkpoint.pt")
    found, optimizer = fresh()
    state = torch.load(tmp_path / "checkpoint.pt")
    found.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    assert first + train(found, optimizer, ids, 6) == unbroken

    folder = tmp_path / "model"
    save_model(found.eval(), folder, b'{"format":"wpt-bpe","merges":[]}\n', "test")
    save_drafter(Drafter(found.config, DrafterConfig.for_model(found.config)), folder, *tokenizer_identity(folder),
                 provenance={"target": {"weights": weight_hashes(folder)}})
    loaded = load_model(folder)
    assert loaded.config == found.config
    with torch.no_grad():
        assert torch.equal(loaded.extend(ids[:, :20], loaded.new_cache(4))[0],
                           found.extend(ids[:, :20], found.new_cache(4))[0])


def test_a_loop_kv_window_in_segments_gives_the_whole_window_s_loss_and_gradients():
    # a window trained as segments carries each pass's keys and values made of the pass before (the window layers'
    # last 127, the exact layers' every one) across the boundaries, gradients included
    torch.manual_seed(0)
    found = WPT(ModelConfig(**CONFIG, loops=1, loop_kv=True, loop_losses=[1, 2])).train()
    ids = text(320)
    x, y = ids[:, :-1], ids[:, 1:]

    def loss_and_grads(segments):
        found.zero_grad()
        total, carried, offset = 0, {}, 0
        for a, b in segments:
            place = WPT.carried(a, carried)
            total = total + found(x[:, a:b], targets=(y[:, a:b],), sequence=place)
            carried = {**place.passed, **{key: torch.cat([carried[key], new], 1) if key in carried else new
                                          for key, new in place.added.items()}}
            offset = b
        assert offset == x.shape[1]
        total.backward()
        return total.detach(), [p.grad.clone() for p in found.parameters() if p.grad is not None]

    whole, whole_grads = loss_and_grads([(0, 319)])
    parts, parts_grads = loss_and_grads([(0, 128), (128, 256), (256, 319)])
    assert torch.allclose(parts, whole, rtol=1e-5)
    scale = max(g.abs().max() for g in whole_grads)
    assert all(torch.allclose(g, w, rtol=1e-3, atol=2e-5 * scale) for g, w in zip(parts_grads, whole_grads))
