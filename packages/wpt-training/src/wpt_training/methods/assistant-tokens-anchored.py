"""Learning to write the assistant's tokens of conversations by Anchored
Learning (Wang
et al., "Stabilizing LLM Supervised Fine-Tuning via Explicit Distributional
Control", arXiv 2605.04468).

The step's updates fall into 1 + `rounds` parts of equal length. The first
part trains with the loss of assistant-tokens: the next-token loss of the
tokens the assistant wrote. Its result is the reference, kept frozen. The
weights then go back to those the step started from, and each round
distills the model toward an anchor: before the round, the model as it is
then is kept frozen too, and at each token the assistant wrote the anchor
mixes the two frozen models' predictions with weight `alpha` on the
reference, in `space`:

    logits         softmax((1 - alpha) * z_round + alpha * z_reference)
    probabilities  (1 - alpha) * p_round + alpha * p_reference

The loss is KL(anchor || model) at each such token, summed over every such
token of the update's conversations, on every process, divided by their
number, as assistant-tokens reduces it, only those tokens scored
(wpt_training.learned). The anchor takes no gradient. The
two frozen models run in evaluation mode, without gradients, before each
training pass; the step holds them on the model's device from the first
round on. The weights the step starts from wait in the host's memory until
the first part ends. All three are part of the method's state, so a resumed
step goes on in the part it stopped in. The FLOPs it counts (compute) are
a pass's training, plus in the rounds the two frozen models' forward
passes. The multi-token prediction block is
not used, so it does not change.

A loss that is not finite stops the step (StepFailed): lower the
optimizer's lr.
"""

import copy
import math

import torch
import torch.nn.functional as F

from wpt_model import MULTI_TOKEN_PREDICTION
from wpt_training import Method, StepFailed
from wpt_training.learned import learned_hidden, next_token_loss, pass_compute, summed

READS = "conversations"
SETTINGS = {"rounds": 5, "alpha": 0.5, "space": "logits"}
SPACES = ("logits", "probabilities")
IGNORED = -100  # the target of a token the model does not learn, as the conversations environment gives it


def check(settings):
    """ValueError for settings the method cannot train with."""
    if settings["rounds"] < 1:
        raise ValueError("rounds: at least 1")
    if not 0 < settings["alpha"] < 1:
        raise ValueError("alpha: between 0 and 1, both left out")
    if settings["space"] not in SPACES:
        raise ValueError(f"space {settings['space']!r}: one of {', '.join(SPACES)}")
    # the step's settings, its environment's among them: epochs of conversations fall into its parts
    if "epochs" in settings and settings["epochs"] % (settings["rounds"] + 1):
        raise ValueError(f"epochs {settings['epochs']}: a multiple of rounds + 1 ({settings['rounds'] + 1}), so that "
                         "the plain part and every round read the conversations as many times")


def anchor_log_probabilities(current, reference, alpha, space):
    """(N, V) log-probabilities of the anchor from the two frozen models'
    (N, V) scores: the round's model (current) and the reference."""
    current, reference = current.float(), reference.float()
    if space == "logits":
        return F.log_softmax((1 - alpha) * current + alpha * reference, -1)
    return torch.logaddexp(math.log(1 - alpha) + F.log_softmax(current, -1),
                           math.log(alpha) + F.log_softmax(reference, -1))


def frozen(model):
    """A copy of model that no gradient trains, in evaluation mode."""
    found = copy.deepcopy(model).eval()
    found.requires_grad_(False)
    return found


class AssistantTokensAnchored(Method):
    unreached = (MULTI_TOKEN_PREDICTION,)

    def __init__(self, rounds, alpha, space):
        self.rounds, self.alpha, self.space = rounds, alpha, space
        self.part = 0  # 0: the plain part; then the round running, from 1
        self.base = self.reference = self.anchor = None

    def begin(self, model, environment, run, segment, strategy):
        super().begin(model, environment, run, segment, strategy)
        if run.steps % (self.rounds + 1):
            raise ValueError(f"{run.steps:,} updates do not fall into {self.rounds + 1} parts of equal length: the "
                             f"step's epochs must be a multiple of rounds + 1 ({self.rounds + 1})")
        self.model, self.log, self.updates = model, run.log, run.steps
        self.per_part = run.steps // (self.rounds + 1)
        self.part, self.reference, self.anchor = 0, None, None
        # the weights the step starts from, which the first round starts from again
        self.base = {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()}

    def learn(self, model, wrapped, examples, passes, strategy, segment, quiet):
        """examples: (inputs, targets, learned), as assistant-tokens reads them."""
        inputs, targets, learned = examples
        if self.part == 0:
            with quiet(True):
                share = next_token_loss(model, wrapped, inputs, targets) / learned
                # the processes' gradients are averaged: each process's share counts world_size times
                (share * strategy.world_size).backward()
            return share.detach()
        chosen = targets != IGNORED
        frozen_hidden = ()
        if chosen.any():  # a pass that learns nothing needs no anchor
            with torch.no_grad():
                frozen_hidden = (self.anchor(inputs, head_input=True)[chosen],
                                 self.reference(inputs, head_input=True)[chosen])
        with quiet(True):
            hidden, _ = learned_hidden(wrapped, inputs, targets)
            # with nothing learned, 0 through the graph, so every process exchanges its gradients
            share = summed(model, hidden, self._distilled, *frozen_hidden) / learned
            (share * strategy.world_size).backward()
        return share.detach()

    def compute(self, model, examples):
        """The pass's training, and in a round each frozen model's forward
        pass when the pass learns something."""
        inputs, targets, _ = examples
        found = pass_compute(model, inputs, targets)
        if self.part and (targets != IGNORED).any():
            found += 2 * pass_compute(model, inputs, targets, forward_only=True)
        return found

    def _distilled(self, scores, current, reference):
        """KL(anchor || model) summed over a chunk of the tokens learned: the
        model's FP32 scores (N, V), and the hidden states the two frozen
        models' heads read at the same tokens (N, d_model)."""
        with torch.no_grad():
            anchor = anchor_log_probabilities(self.anchor.scores(current), self.reference.scores(reference),
                                              self.alpha, self.space)
        return (anchor.exp() * (anchor - F.log_softmax(scores, -1))).sum()

    def update_loss(self, losses, strategy):
        loss = super().update_loss(losses, strategy)
        if not math.isfinite(loss):  # the same in every process, which all stop
            raise StepFailed(f"the loss is {loss}; lower the optimizer's lr")
        return loss

    def after_update(self, step):
        if step < self.updates and step // self.per_part > self.part:
            self._next_round()

    def _next_round(self):
        """The part just ended: the first one leaves the reference and puts
        the weights back to the step's start; every one then keeps the model
        as it is as the next round's frozen model."""
        if self.part == 0:
            self.reference = frozen(self.model)
            self.model.load_state_dict(self.base)  # in place: the optimizer's parameters stay the same tensors
            self.base = None
            self.anchor = frozen(self.model)
        else:
            self.anchor.load_state_dict(self.model.state_dict())
        self.part += 1
        self.log(f"Anchored Learning: round {self.part} of {self.rounds}"
                 + (", from the weights the step started from" if self.part == 1 else ""))

    def state_dict(self):
        if self.part == 0:
            return {"part": 0, "per_part": self.per_part, "base": self.base}
        return {"part": self.part, "per_part": self.per_part, "reference": self.reference.state_dict(),
                "anchor": self.anchor.state_dict()}

    def load_state_dict(self, state):
        if state["per_part"] != self.per_part:
            raise ValueError(f"the state's parts are {state['per_part']:,} updates long, and this step's "
                             f"{self.per_part:,}")
        self.part = state["part"]
        if self.part == 0:
            self.base, self.reference, self.anchor = dict(state["base"]), None, None
            return
        self.base = None
        self.reference, self.anchor = frozen(self.model), frozen(self.model)
        self.reference.load_state_dict(state["reference"])
        self.anchor.load_state_dict(state["anchor"])


def start(settings):
    check(settings)
    return AssistantTokensAnchored(settings["rounds"], settings["alpha"], settings["space"])
