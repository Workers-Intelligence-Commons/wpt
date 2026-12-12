"""Next-token prediction on text windows.

The loss of a window is the next-token loss of every position, plus the
multi-token prediction loss (the token after next) at mtp_weight, then at
mtp_late_weight after mtp_switch of the step's updates (DeepSeek-V3: after
10T of 14.8T tokens) (wpt_training.TextMethod). Evaluations
compare the next-token loss alone. Windows longer than --segment, or split
across processes, train in parts with the same loss (parts.py).

through_store, above 0, trains through a store of counted N-grams of 1 to
that many tokens, counted from the step's own training tokens, the
continuations seen at least through_store_min_count times
(wpt_training.through_store): each place's next-token loss is the model's
mixed with the store's, each place reading the store without itself, the
mixing weights following the model by expectation-maximization. The
multi-token prediction loss and the evaluations stay the model's own.
"""

import torch

from wpt_training import WINDOWS, TextMethod
from wpt_training.plugins import PluginError

READS = WINDOWS
SETTINGS = {"mtp_weight": 0.3, "mtp_late_weight": 0.1, "mtp_switch": 0.676, "through_store": 0,
            "through_store_min_count": 2}


def check(settings):
    if settings["through_store"] < 0:
        raise ValueError(f"through_store {settings['through_store']}: the longest context of the store, 0 for none")
    if settings["through_store_min_count"] < 1:
        raise ValueError("through_store_min_count: at least 1")


class NextToken(TextMethod):
    def __init__(self, settings):
        self.settings, self.steps, self.next_step = settings, 1, 1
        self.store, self.pass_mix, self.strategy = None, None, None
        self._weigh_mtp()

    def begin(self, model, environment, run, segment, strategy):
        super().begin(model, environment, run, segment, strategy)
        self.steps = run.steps
        self._weigh_mtp()
        orders = self.settings["through_store"]
        if orders and self.store is None:
            from wpt_training.through_store import ThroughStore
            tokens = getattr(environment, "train_tokens", None)
            if tokens is None or not hasattr(tokens, "__getitem__") or hasattr(tokens, "ends"):
                raise PluginError("through_store counts the step's training tokens, which only a step that holds "
                                  "them whole reads (not with --stream)")
            run.log(f"through_store: counting the contexts of 1 to {orders} tokens of {len(tokens):,} training tokens")
            self.store = ThroughStore(tokens[:], orders, self.settings["through_store_min_count"])
            run.log(f"through_store: {len(self.store.keys):,} contexts, {len(self.store.pairs):,} continuations")
        self.strategy = strategy

    def learn(self, model, wrapped, examples, passes, strategy, segment, quiet):
        if self.store is None:
            return super().learn(model, wrapped, examples, passes, strategy, segment, quiet)
        x, y = examples
        cell, share = self.store.lookup(x, y)
        table = self.store.table(x.device, True)
        self.pass_mix = (x, cell.to(x.device), share.float().to(x.device), table)
        try:
            found = super().learn(model, wrapped, examples, passes, strategy, segment, quiet)
        finally:
            self.pass_mix = None
        self.store.seen(cell, table, passes * x.shape[0] * x.shape[1])
        return found

    def _mix(self, x, y):
        """The (weights, shares) of windows x, y (B, t): the pass's, sliced
        to the part x is of its windows (x a view of them, as parts.py cuts
        them), or looked up here for windows given whole outside a pass."""
        if self.pass_mix is not None and x.untyped_storage().data_ptr() == self.pass_mix[0].untyped_storage().data_ptr():
            whole, cell, share, table = self.pass_mix
            start = (x.storage_offset() - whole.storage_offset()) % whole.stride(0)
            cell, share = cell[:, start:start + x.shape[1]], share[:, start:start + x.shape[1]]
        else:
            cell, share = self.store.lookup(x, y)
            cell, share, table = cell.to(x.device), share.float().to(x.device), self.store.table(x.device, False)
        # cell 0, no context, weighs 0 without reaching the table, whose gradient log(0) would make undefined
        weights = torch.where(cell == 0, torch.zeros_like(share), table[cell])
        return weights, share

    def part_loss(self, model, x, y, following, window):
        if self.store is None:
            return super().part_loss(model, x, y, following, window)
        B, t = y.shape
        targets = y[:, 1:] if following is None else torch.cat([y[:, 1:], following], 1)  # the token after next
        mix = self._mix(x, y)
        if self.passes:
            next_sum, ahead_sum, each = model(x, next_tokens=y, targets=(y, targets), by_pass=True, mix=mix)
            if torch.is_grad_enabled():
                self._add("training", each, B * t)
        else:
            next_sum, ahead_sum = model(x, next_tokens=y, targets=(y, targets), mix=mix)
        return next_sum / (B * window) + self.mtp_weight * ahead_sum / (B * (window - 1))

    def after_update(self, step):
        self.next_step = step + 1
        self._weigh_mtp()
        if self.store is not None:
            strategy = self.strategy
            self.store.update(lambda sums: strategy.reduce(sums.to(strategy.device)).cpu())

    def _weigh_mtp(self):
        s = self.settings
        self.mtp_weight = s["mtp_weight"] if self.next_step <= s["mtp_switch"] * self.steps else s["mtp_late_weight"]

    def state_dict(self):
        return {"next_step": self.next_step, **({"store": self.store.state_dict()} if self.store is not None else {})}

    def load_state_dict(self, state):
        self.next_step = state["next_step"]
        if self.store is not None and "store" in state:
            self.store.load_state_dict(state["store"])
        self._weigh_mtp()


def start(settings):
    return NextToken(settings)
