"""Latent feedback (the Full-bandwidth transformer, arXiv 2608.08888): a
pass after the first reads at every token the top state the pass before
gave the token before it, gated by the token's embedding; generation reads
each token once, from the state of the token before it, which the cache
keeps. Off, the model is the one without it."""

import pytest
import torch

from wpt_model import WPT, ModelConfig
from wpt_model.config import FEEDBACK
from wpt_model.model import FEEDBACK as FEEDBACK_PART, part_of

TINY = dict(vocab_size=300, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)


def model(**rules):
    torch.manual_seed(0)
    return WPT(ModelConfig(**TINY, **rules)).eval()


def text(rows=2, length=12):
    return torch.randint(300, (rows, length), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("parametrization", ["standard", "complete"])
def test_one_pass_of_a_model_with_feedback_is_the_model_without_it(parametrization):
    plain, fed = model(parametrization=parametrization), model(parametrization=parametrization, feedback=True)
    assert not set(FEEDBACK) & set(plain.config.numbers()) and fed.config.numbers()["feedback"] is True
    extra = {name for name, _ in fed.named_parameters()} - {name for name, _ in plain.named_parameters()}
    assert extra == {"feedback.up.weight", "feedback.gate.weight", "feedback.embedding_norm.weight",
                     "feedback.norm.weight"}
    assert {part_of(name) for name in extra} == {FEEDBACK_PART}
    shared = fed.state_dict()
    assert all(torch.equal(value, shared[name]) for name, value in plain.state_dict().items())  # the same start
    x = text()
    with torch.no_grad():
        assert torch.equal(plain(x), fed(x)) and torch.equal(fed(x), fed(x, feedback_passes=1))
        c, d = plain.new_cache(2), fed.new_cache(2)
        assert torch.equal(plain.extend(x, c)[0], fed.extend(x, d)[0])


def test_each_pass_after_the_first_reads_the_top_state_of_the_token_before():
    fed, x = model(feedback=True), text()
    with torch.no_grad():
        one, two, three = (fed(x, feedback_passes=k) for k in (1, 2, 3))
        # the first token reads its plain embedding in every pass; each pass reaches one token further
        assert torch.equal(one[:, 0], two[:, 0]) and not torch.allclose(one[:, 1:], two[:, 1:])
        assert torch.allclose(two[:, :2], three[:, :2], atol=1e-5) and not torch.allclose(two[:, 2:], three[:, 2:])
        # a row's plain prefix reads as the first pass does there
        mixed = fed(x, feedback_passes=2, prefixes=torch.tensor([[5, 1]]))
        assert torch.allclose(mixed[0, :5], one[0, :5], atol=1e-5) and torch.allclose(mixed[1], two[1], atol=1e-5)


@pytest.mark.parametrize("parametrization", ["standard", "complete"])
def test_generation_reads_each_token_from_the_state_of_the_token_before(parametrization):
    fed, x = model(feedback=True, parametrization=parametrization), text()
    with torch.no_grad():
        # one token at a time is the recurrence, which as many passes as tokens give in parallel
        exact, plain = fed(x, feedback_passes=x.shape[1]), fed(x)
        cache = fed.new_cache(2)
        read, _ = fed.extend(x, cache, feedback="token")
        # within rounding, which grows along the recurrence: far below what feedback changes
        assert (read - exact).abs().max() < 1e-3 * (exact - plain).abs().max()
        cache = fed.new_cache(2)
        parts = [fed.extend(x[:, a:b], cache, feedback="token")[0] for a, b in ((0, 5), (5, 6), (6, 12))]
        assert torch.allclose(torch.cat(parts, 1), read, atol=1e-5)
        # the prompt's extra reading is the second pass; the tokens after it read the cache's states
        cache = fed.new_cache(2)
        prompt, _ = fed.extend(x[:, :8], cache, feedback="prompt")
        assert torch.allclose(prompt, fed(x[:, :8], feedback_passes=2), rtol=1e-4, atol=1e-4)
        after, _ = fed.extend(x[:, 8:], cache, feedback="token")
        assert not torch.allclose(after, fed.extend(x[:, 8:], fed.new_cache(2))[0][:, :4])
        # taking tokens back takes their states back
        cache = fed.new_cache(2)
        fed.extend(x[:, :6], cache)
        kept, _ = fed.extend(x[:, 6:9], cache, undoable=True, feedback="token")
        fed.undo(cache, [1, 1])
        again, _ = fed.extend(x[:, 7:9], cache, feedback="token")
        assert torch.allclose(again, kept[:, 1:], atol=1e-5)


def test_the_loss_is_the_first_pass_s_plus_the_mean_of_the_later_ones_and_every_pass_learns():
    fed, x, y = model(feedback=True).train(), text(), text(length=12).roll(1)
    after = y[:, 1:]
    nxt, ahead, each = fed(x, next_tokens=y, targets=(y, after), by_pass=True, feedback_passes=3, jitter=0.02,
                           prefixes=torch.tensor([[2, 3], [1, 4]]))
    assert each.shape == (3,) and torch.allclose(nxt.detach(), each[0] + (each[1] + each[2]) / 2)
    (nxt + ahead).backward()
    assert fed.feedback.up.weight.grad.abs().sum() > 0 and fed.feedback.gate.weight.grad.abs().sum() > 0
    fed.zero_grad()
    one, _ = fed(x, next_tokens=y, targets=(y, after))
    one.backward()
    assert fed.feedback.up.weight.grad is None  # one pass never reads it


def test_feedback_refuses_what_it_cannot_read():
    with pytest.raises(ValueError, match="leave loops out"):
        ModelConfig(**TINY, feedback=True, loops=1)
    with pytest.raises(ValueError, match="layer_losses"):
        ModelConfig(**TINY, feedback=True, layer_losses=0.1)
    plain, fed, x = model(), model(feedback=True), text()
    with pytest.raises(ValueError, match="no latent feedback"):
        plain(x, feedback_passes=2)
    with pytest.raises(ValueError, match="no latent feedback"):
        plain.extend(x, plain.new_cache(2), feedback="token")
    with pytest.raises(ValueError, match="whole windows"):
        fed(x[:, 8:], feedback_passes=2, sequence=fed.carried(8, {}))  # a later segment
    with pytest.raises(ValueError, match="no routes"):
        fed.extend(x, fed.new_cache(2, routes=True), feedback="token")


def test_asymmetric_feedback_later_loss_and_parallel_kv_cache():
    # Recurloop horizontal (arXiv 2612.03907): two initial Attention Residuals sources [e_t, e_t + 0.3 a_t],
    # loss on passes k >= 2 only, and parallel KV cache extend matching forward(ids, feedback_passes=K)
    torch.manual_seed(0)
    fed = model(feedback=True, feedback_mode="asymmetric", feedback_loss="later").train()
    assert fed.config.numbers()["feedback_mode"] == "asymmetric"
    assert fed.config.numbers()["feedback_loss"] == "later"
    x, y = text(), text(length=12).roll(1)
    nxt, each = fed(x, targets=(y,), by_pass=True, feedback_passes=3)
    assert each.shape == (3,)
    # Pass 1 is excluded from the loss: nxt == (each[1] + each[2]) / 2
    torch.testing.assert_close(nxt.detach(), (each[1] + each[2]) / 2, atol=1e-4, rtol=1e-4)
    nxt.backward()
    assert fed.feedback.up.weight.grad.abs().sum() > 0 and fed.feedback.gate.weight.grad.abs().sum() > 0
    # Evaluation and parallel KV cache generation: chunked extend matches forward(x, feedback_passes=K)
    fed.eval()
    with torch.no_grad():
        for K in (2, 3):
            expected = fed(x, feedback_passes=K)
            cache = fed.new_cache(2)
            p1, _ = fed.extend(x[:, :5], cache, feedback="parallel", feedback_passes=K)
            p2, _ = fed.extend(x[:, 5:9], cache, feedback="parallel", feedback_passes=K)
            p3, _ = fed.extend(x[:, 9:], cache, feedback="parallel", feedback_passes=K)
            torch.testing.assert_close(torch.cat([p1, p2, p3], 1), expected, atol=1e-4, rtol=1e-4)
        # Undo works on parallel feedback extend
        cache = fed.new_cache(2)
        fed.extend(x[:, :5], cache, feedback="parallel", feedback_passes=2)
        kept, _ = fed.extend(x[:, 5:9], cache, undoable=True, feedback="parallel", feedback_passes=2)
        fed.undo(cache, [2, 2])
        again, _ = fed.extend(x[:, 7:9], cache, feedback="parallel", feedback_passes=2)
        torch.testing.assert_close(again, kept[:, 2:], atol=1e-4, rtol=1e-4)
