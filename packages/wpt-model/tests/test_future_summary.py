"""Future Summary Prediction's head (ModelConfig.future_summary): its loss is
the binary cross-entropy of the bag of the tokens 2 to tau places after
each token, and a model without it is the model it was before."""

import pytest
import torch
import torch.nn.functional as F

from wpt_model import MULTI_TOKEN_PREDICTION, WPT, ModelConfig
from wpt_model.bag import bags
from wpt_model.sequence import WHOLE

TINY = dict(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
TAU = 5


def test_the_summary_loss_is_the_cross_entropy_of_each_place_s_bag_of_the_tokens_2_to_tau_places_later():
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY, future_summary=TAU))
    ids = torch.randint(50, (2, 17))
    ids[0, 5:9] = 7  # a token twice in a bag counts once
    x, y = ids[:, :16], ids[:, 1:]
    found = model(x, next_tokens=y, targets=(y, y[:, 1:], bags(y[:, 1:], TAU - 1, 16)))
    hidden, _, _ = model._hidden(x, None, None, WHOLE, ())
    scores = F.linear(model.future(hidden), model.head.weight) + model.future.bias
    expected = 0
    for b in range(2):
        for t in range(16 - TAU + 1):  # the places whose tokens t + 2 .. t + tau are all in the window
            target = torch.zeros(50)
            target[ids[b, t + 2:t + TAU + 1]] = 1
            expected = expected + F.binary_cross_entropy_with_logits(scores[b, t], target, reduction="sum")
    assert len(found) == 3 and torch.allclose(found[2], expected, rtol=1e-5)
    found[2].backward()
    assert model.future.bias.grad.abs().sum() > 0 and model.layers[0].attention.q.weight.grad.abs().sum() > 0


def test_the_summary_weights_weigh_each_token_s_term():
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY, future_summary=TAU, future_summary_idf=True))
    ids = torch.randint(50, (2, 17))
    x, y = ids[:, :16], ids[:, 1:]
    targets = (y, y[:, 1:], bags(y[:, 1:], TAU - 1, 16))
    with torch.no_grad():
        plain = model(x, next_tokens=y, targets=targets)[2]  # weights of 1 until training sets them
        model.set_summary_weights(torch.full((50,), 2.0))
        doubled = model(x, next_tokens=y, targets=targets)[2]
    assert torch.allclose(doubled, 2 * plain) and bool(model.summary_weighed)


def test_a_model_without_the_head_is_the_model_it_was():
    # future_summary 0: no parameter, no buffer, and a config.json without its settings; with the head, every
    # other parameter starts as it did
    plain = ModelConfig(**TINY)
    assert not any(key.startswith("future_summary") for key in plain.numbers())
    torch.manual_seed(0)
    without = WPT(plain)
    assert not hasattr(without, "future") and not any("summary" in name for name in without.state_dict())
    torch.manual_seed(0)
    summing = WPT(ModelConfig(**TINY, future_summary=TAU))
    theirs = dict(without.named_parameters())
    for name, p in summing.named_parameters():
        assert torch.equal(p, theirs[name]) if not name.startswith("future.") else name not in theirs
    held = {id(p) for p in summing.parts()[MULTI_TOKEN_PREDICTION]}  # locked and left unreached with the block's
    assert all(id(p) in held for p in summing.future.parameters())


@pytest.mark.parametrize("changes, problem", [({"future_summary": 1}, "from 2"), ({"future_summary": 17}, "from 2"),
                                              ({"future_summary_weight": 2.0}, "only with future_summary"),
                                              ({"future_summary_idf": True}, "only with future_summary")])
def test_settings_that_cannot_be_are_refused(changes, problem):
    with pytest.raises(ValueError, match=problem):
        ModelConfig(**TINY, **changes)
