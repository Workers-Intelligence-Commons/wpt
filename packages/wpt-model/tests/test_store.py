"""The store of counted N-grams (wpt_model.store): the keys numpy builds and
torch reads agree, a model with a store mixes its scores with the counts of
the longest context it holds, the generation cache reads it as a whole pass
does, and the store saves into its own file in the folder and loads back."""

import math

import numpy as np
import torch

from wpt_model import WPT, ModelConfig, load_model, save_model, weight_hashes
from wpt_model.checkpoint import weight_files
from wpt_model.store import FILE, build, context_hashes, _numpy_keys

VOCABULARY = b'{"format":"wpt-bpe","merges":[],"tokenizer_version":"0.2.0"}\n'
TINY = dict(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)


def stored_model(stream, orders=3, min_count=1, weight=0.5):
    """A tiny model with a store built from stream, every weight of the mix at weight."""
    found = build(stream, orders, min_count)
    config = ModelConfig(**TINY, store_orders=orders, store_contexts=len(found["keys"]),
                         store_entries=len(found["next_tokens"]))
    torch.manual_seed(0)
    model = WPT(config).eval()
    for name, value in found.items():
        getattr(model.store, name).copy_(torch.from_numpy(value))
    model.store.lambdas.fill_(weight)
    return model


def test_the_keys_numpy_builds_are_the_keys_torch_reads():
    stream = np.random.default_rng(0).integers(0, 50, 200)
    known = torch.cat([torch.full((1, 3), -1), torch.from_numpy(stream)[None]], 1)
    for k, (keys, inside) in enumerate(context_hashes(known, 4), 1):
        expected = _numpy_keys(stream.astype(np.uint64), k).view(np.int64)
        assert torch.equal(keys[0, k - 1:], torch.from_numpy(expected[k - 1:]))
        assert not inside[0, :k - 1].any() and inside[0, k - 1:].all()


def test_scores_mix_the_model_with_the_counts_of_the_longest_context_held_and_the_cache_reads_the_same():
    # a text that repeats a few patterns, so that contexts of 1 to 3 tokens are held with several continuations
    rng = np.random.default_rng(1)
    stream = np.concatenate([rng.choice([[1, 2, 3], [1, 2, 4], [5, 2, 3], [7, 8, 9]]) for _ in range(300)])
    model = stored_model(stream, orders=3, min_count=2)
    ids = torch.tensor([[7, 1, 2, 3, 5, 2, 40, 41, 8]])
    torch.manual_seed(0)
    without = WPT(ModelConfig(**TINY)).eval()  # the same weights: the store draws nothing
    with torch.no_grad():
        mixed, plain = model(ids), torch.log_softmax(without(ids).float(), -1)
    text = ids[0].tolist()
    for t in range(len(text)):
        counts = None
        for k in (3, 2, 1):  # the longest context held, from the text's tokens only
            if t - k + 1 < 0:
                continue
            context = tuple(text[t - k + 1:t + 1])
            following = [stream[i + k] for i in range(len(stream) - k) if tuple(stream[i:i + k]) == context]
            seen = {token: following.count(token) for token in set(following)}
            seen = {token: n for token, n in seen.items() if n >= 2}
            if seen:
                counts = seen
                break
        p = plain[0, t].exp()
        if counts is None:
            expected = p
        else:
            q = torch.zeros(50)
            for token, n in counts.items():
                q[token] = n / sum(counts.values())
            expected = 0.5 * p + 0.5 * q
        assert torch.allclose(mixed[0, t].exp(), expected, atol=1e-5), t
    # the generation cache, three tokens a call, carries the last two tokens from one call to the next
    cache, parts = model.new_cache(1), []
    with torch.no_grad():
        for start in range(0, ids.shape[1], 3):
            parts.append(model.extend(ids[:, start:start + 3], cache)[0])
    assert torch.allclose(torch.cat(parts, 1), mixed, atol=1e-4)


def test_a_store_saves_into_its_own_file_and_loads_back(tmp_path):
    model = stored_model(np.arange(60) % 7, orders=2)
    save_model(model, tmp_path, VOCABULARY, "test version 1")
    (tmp_path / "provenance.json").write_text('{"options": {"drafter": false}}', encoding="utf-8")  # no drafter
    assert (tmp_path / FILE).exists() and FILE in weight_files(tmp_path) and FILE in weight_hashes(tmp_path)
    loaded = load_model(tmp_path)
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        assert torch.allclose(loaded(ids), model(ids))
    # saved again without a store, the folder keeps no store file
    save_model(WPT(ModelConfig(**TINY)), tmp_path, VOCABULARY, "test version 1")
    assert not (tmp_path / FILE).exists()
    assert math.isfinite(float(load_model(tmp_path)(ids).sum()))
