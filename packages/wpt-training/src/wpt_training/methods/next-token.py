"""Next-token prediction on text windows.

The loss of a window is the next-token loss of every position, plus the
multi-token prediction loss (the token after next) at mtp_weight, then at
mtp_late_weight after mtp_switch of the step's updates (DeepSeek-V3: after
10T of 14.8T tokens) (wpt_training.TextMethod). Evaluations
compare the next-token loss alone. Windows longer than --segment, or split
across processes, train in parts with the same loss (parts.py).

grow_at: for a model grown in depth (ModelConfig.grow_from), the share of
the step's updates it trains on its shallow layers; after that many
updates (rounded half up, at least 1) it grows (WPT.grow) and every later
update trains the whole model. 0: no growth, refused for a model with
grow_from; a model without it, or grown already, ignores it.
"""

import math

from wpt_training import WINDOWS, StepFailed, TextMethod

READS = WINDOWS
SETTINGS = {"mtp_weight": 0.3, "mtp_late_weight": 0.1, "mtp_switch": 0.676, "grow_at": 0.0}


class NextToken(TextMethod):
    def __init__(self, settings):
        self.settings, self.steps, self.next_step = settings, 1, 1
        self._weigh_mtp()

    def begin(self, model, environment, run, segment, strategy):
        super().begin(model, environment, run, segment, strategy)
        self.steps, self.model = run.steps, model
        self._weigh_mtp()
        share = self.settings["grow_at"]
        if not 0 <= share < 1:
            raise StepFailed(f"grow_at {share}: a share of the updates, from 0 to less than 1")
        if not share and not getattr(model, "grown", True):
            raise StepFailed("the model has grow_from and grow_at is 0: it would train its shallow layers alone "
                             "to the end; give grow_at the share of the updates before it grows")

    def _grows_after(self):
        """The update after which the model grows, or None."""
        share = self.settings["grow_at"]
        return max(1, math.floor(share * self.steps + 0.5)) if share else None

    def after_update(self, step):
        self.next_step = step + 1
        self._weigh_mtp()
        if step == self._grows_after() and not self.model.grown:
            self.model.grow()

    def _weigh_mtp(self):
        s = self.settings
        self.mtp_weight = s["mtp_weight"] if self.next_step <= s["mtp_switch"] * self.steps else s["mtp_late_weight"]

    def state_dict(self):
        return {"next_step": self.next_step}

    def load_state_dict(self, state):
        self.next_step = state["next_step"]
        self._weigh_mtp()
        grows = self._grows_after()
        if grows is not None and self.next_step > grows and not self.model.grown:
            self.model.set_grown()  # the checkpoint's weights are the grown model's


def start(settings):
    return NextToken(settings)
