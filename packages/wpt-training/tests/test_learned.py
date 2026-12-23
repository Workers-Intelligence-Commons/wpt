"""The methods that learn the assistant's tokens score only those tokens, a
chunk at a time (wpt_training.learned), and learn what the scores of every
token would teach."""

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from wpt_model import PARTS, WPT, ModelConfig
from wpt_training import learned, load_step
from wpt_training.plugins import _load

TINY = dict(vocab_size=300, block_size=32, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
            attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
            shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4, engram_table_size=31,
            residual_groups=3)
SINGLE = SimpleNamespace(world_size=1)
INPUTS = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 0, 0, 0]])
TARGETS = torch.tensor([[-100, -100, 4, 5, 6, -100, 8, 9], [-100, 11, 12, 13, -100, -100, -100, -100]])


def quiet(final):
    return contextlib.nullcontext()


def full_scores_loss(name, model, inputs, targets):
    """The summed loss as the method computed it from the scores of every token."""
    scores = model(inputs).float().reshape(-1, TINY["vocab_size"])
    if name == "assistant-tokens-dft":
        log_p = -F.cross_entropy(scores, targets.reshape(-1), reduction="none")
        return (-log_p.detach().exp() * log_p).sum()
    return F.cross_entropy(scores, targets.reshape(-1), reduction="sum")


def learned_by(name, method, inputs, targets, count, old):
    """(the share, each parameter's gradient) of one pass of the method, the same model and noise each time;
    with old, from the scores of every token."""
    torch.manual_seed(0)
    model = WPT(ModelConfig(**TINY)).train()
    model.mtp.requires_grad_(False)  # unreached by these methods, as the runner leaves it
    torch.manual_seed(1)
    if not old:
        share = method.learn(model, model, (inputs, targets, count), 1, SINGLE, None, quiet)
    else:
        hook = None
        if name == "assistant-tokens-neftune":
            noisy = _load("methods", "assistant-tokens-neftune").module.noisy
            hook = model.embedding.register_forward_hook(noisy(method.alpha))
        share = full_scores_loss(name, model, inputs, targets) / count
        share.backward()
        if hook is not None:
            hook.remove()
    return share.detach(), {name: p.grad for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("name", ["assistant-tokens", "assistant-tokens-dft", "assistant-tokens-neftune"])
@pytest.mark.parametrize("nothing", [False, True], ids=["learned", "nothing-learned"])
def test_the_loss_and_gradients_are_those_of_the_scores_of_every_token(monkeypatch, name, nothing):
    # 3 tokens per chunk: the 8 tokens learned take 3 chunks; a pass that learns nothing still gives every
    # weight its gradient, of 0, so that every process exchanges its gradients
    monkeypatch.setattr(learned, "SCORES", 3 * TINY["vocab_size"])
    step = load_step({"step": "answer-as-assistant", "method": name}, PARTS)
    method = step.method.module.start(step.method_settings)
    targets = torch.full_like(TARGETS, -100) if nothing else TARGETS
    count = int((TARGETS != -100).sum())
    new_share, new = learned_by(name, method, INPUTS, targets, count, old=False)
    old_share, old = learned_by(name, method, INPUTS, targets, count, old=True)
    torch.testing.assert_close(new_share, old_share)
    assert new.keys() == old.keys() and new
    largest = max(gradient.abs().max().item() for gradient in old.values())
    for parameter, gradient in old.items():  # within FP32 rounding: the chunks add up in another order
        torch.testing.assert_close(new[parameter], gradient, rtol=1e-4, atol=1e-5 * largest)
    if nothing:
        assert new_share.item() == 0 and not any(gradient.any() for gradient in new.values())
