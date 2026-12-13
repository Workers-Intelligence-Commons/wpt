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
mixing weights following the model by expectation-maximization. With
through_store_split, the tokens are counted in two halves split between
documents, and each place reads the store of the half it is not in. The
multi-token prediction loss and the evaluations stay the model's own.

The vocabulary's rows can learn from their parts (wpt_model.table_parts),
each setting off at its default:

- parts_start: at the step's first update, each learned row of the
  vocabulary's tables starts turned toward the rows of the two tokens its
  merge joins (the model's start_table_from_parts).
- parts_rows, above 0: until parts_free of the step's updates are made, the
  rows from parts_rows on are made from the first parts_rows (the model's
  tie_table), so the first rows learn from every token made of them; then
  every row is free, each later one starting from its parts' trained rows.
  The windows, their tokens and the text read are the same as without it:
  only which rows are free changes. A step resumed in that span ties the
  rows again; one resumed after it leaves them free.

grow_at: for a model grown in depth (ModelConfig.grow_from), the share of
the step's updates it trains on its shallow layers; after that many
updates (rounded half up, at least 1) it grows (WPT.grow) and every later
update trains the whole model. 0: no growth, refused for a model with
grow_from; a model without it, or grown already, ignores it.

Latent feedback (wpt_model's ModelConfig.feedback, the Full-bandwidth
transformer, arXiv 2608.08888) trains through passes of the whole model,
each after the first reading at every token the top state the pass before
gave the token before it (the model's feedback_passes):

- feedback_passes: the share of the updates that run 1, 2, 3, ... passes,
  in that order, summing to 1; [1], every update one pass, as without
  feedback. The paper's 1B runs: [0.75, 0.22, 0.03], 1.28 passes per
  update on average. Every window of an update runs the same passes, the
  number chosen by the update alone: update u runs the passes whose span
  of the shares, laid end to end from 0 to 1, holds the fractional part of
  u times the golden ratio's inverse, so the shares hold over any run of
  updates without a draw. The loss is the first pass's next-token loss
  plus the mean of the later passes' (the paper's Eq. 12), plus the
  multi-token prediction loss of the last pass; the FLOPs counted are
  those of every pass (wpt_orders.counts.compute_per_token's passes).
- feedback_jitter: uniform noise in [-jitter, jitter] on each top state
  before it is fused, in training passes (the paper's Eq. 13, 0.02).
- feedback_mixin: in each pass after the first, each window reads its
  first p tokens with their plain embeddings, p drawn from 1 to the
  window's length less one (the paper's prefix mixin, which gives no law
  for p: uniform here), so the model learns the switch from a prompt read
  plain to generated tokens read with feedback; false, the first token
  alone.

With more than one pass, evaluations run as many passes as the deepest
share and record each pass's validation loss (val_loss_pass_k); the
validation loss compared is the first pass's, the model read without
feedback, as a model without it is. Windows train whole: feedback passes
refuse --segment shorter than a window and windows split across processes.
"""

import math

import torch

from wpt_orders import counts

from wpt_training import WINDOWS, StepFailed, TextMethod
from wpt_training.plugins import PluginError

READS = WINDOWS
SETTINGS = {"mtp_weight": 0.3, "mtp_late_weight": 0.1, "mtp_switch": 0.676, "through_store": 0,
            "through_store_min_count": 2, "through_store_split": False, "parts_start": False, "parts_rows": 0, "parts_free": 0.3,
            "grow_at": 0.0, "feedback_passes": [1], "feedback_jitter": 0.02, "feedback_mixin": True}
GOLDEN = (math.sqrt(5) - 1) / 2  # the golden ratio's inverse: u times it, modulo 1, spreads the updates evenly


def check(settings):
    """ValueError on settings that cannot be: through_store below 0,
    through_store_min_count below 1, parts_start not a boolean, parts_rows
    neither 0 nor a whole number from 513, parts_free outside 0 to 1."""
    if settings["through_store"] < 0:
        raise ValueError(f"through_store {settings['through_store']}: the longest context of the store, 0 for none")
    if settings["through_store_min_count"] < 1:
        raise ValueError("through_store_min_count: at least 1")
    if type(settings["through_store_split"]) is not bool:
        raise ValueError(f"through_store_split {settings['through_store_split']!r}: true or false")
    if type(settings["parts_start"]) is not bool:
        raise ValueError(f"parts_start {settings['parts_start']!r}: true or false")
    rows = settings["parts_rows"]
    if type(rows) is not int or (rows != 0 and rows < 513):
        raise ValueError(f"parts_rows {rows!r}: 0 (off) or the free rows, from the 513 no merge makes")
    if type(settings["parts_free"]) not in (int, float) or not 0 <= settings["parts_free"] <= 1:
        raise ValueError(f"parts_free {settings['parts_free']!r}: the share of the step's updates after which "
                         "every row is free, from 0 to 1")
    shares = settings["feedback_passes"]
    if (not isinstance(shares, list) or not shares
            or any(type(share) not in (int, float) or share < 0 for share in shares) or abs(sum(shares) - 1) > 1e-9):
        raise ValueError(f"feedback_passes {shares!r}: the shares of the updates that run 1, 2, 3, ... passes, at "
                         "least 0 each and summing to 1")
    if type(settings["feedback_jitter"]) not in (int, float) or settings["feedback_jitter"] < 0:
        raise ValueError(f"feedback_jitter {settings['feedback_jitter']!r}: at least 0")
    if type(settings["feedback_mixin"]) is not bool:
        raise ValueError(f"feedback_mixin {settings['feedback_mixin']!r}: true or false")


def feedback_passes(shares, update):
    """The passes update u runs (from 1): those whose span of the shares,
    laid end to end from 0 to 1, holds the fractional part of u times
    GOLDEN; the last with a share when rounding leaves it past them."""
    point, end = math.fmod(update * GOLDEN, 1.0), 0.0
    for passes, share in enumerate(shares, 1):
        end += share
        if share and point < end:
            return passes
    return max(passes for passes, share in enumerate(shares, 1) if share)


class NextToken(TextMethod):
    def __init__(self, settings):
        self.settings, self.steps, self.next_step = settings, 1, 1
        self.store, self.pass_mix, self.strategy = None, None, None
        self.model, self._started = None, False
        shares = settings["feedback_passes"]
        self.deepest = max(passes for passes, share in enumerate(shares, 1) if share)  # the most passes an update runs
        self.fed = 1  # the passes of the update being made
        self._weigh_mtp()

    def begin(self, model, environment, run, segment, strategy):
        super().begin(model, environment, run, segment, strategy)
        self.steps, self.model, self._started = run.steps, model, False
        self._weigh_mtp()
        share = self.settings["grow_at"]
        if not 0 <= share < 1:
            raise StepFailed(f"grow_at {share}: a share of the updates, from 0 to less than 1")
        if not share and not getattr(model, "grown", True):
            raise StepFailed("the model has grow_from and grow_at is 0: it would train its shallow layers alone "
                             "to the end; give grow_at the share of the updates before it grows")
        orders = self.settings["through_store"]
        if orders and self.store is None:
            from wpt_training.through_store import ThroughStore
            tokens = getattr(environment, "train_tokens", None)
            if tokens is None or not hasattr(tokens, "__getitem__") or hasattr(tokens, "ends"):
                raise PluginError("through_store counts the step's training tokens, which only a step that holds "
                                  "them whole reads (not with --stream)")
            run.log(f"through_store: counting the contexts of 1 to {orders} tokens of {len(tokens):,} training tokens")
            split = self.settings["through_store_split"]
            self.store = ThroughStore(tokens[:], orders, self.settings["through_store_min_count"], split)
            if split:
                run.log(f"through_store: split at token {self.store.middle:,}, each half read through the other's")
            self.environment, self.pass_index = environment, 0
            run.log(f"through_store: {len(self.store.keys):,} contexts, {len(self.store.pairs):,} continuations")
        self.strategy = strategy
        if self.deepest > 1:  # windows in parts are refused by TextMethod's begin (parts.check)
            if getattr(model, "feedback", None) is None:
                raise StepFailed("feedback_passes asks for more than one pass, and the model has no latent feedback "
                                 "(its config's feedback)")
            self.passes = tuple(range(self.deepest))  # each pass's validation loss is recorded

    def learn(self, model, wrapped, examples, passes, strategy, segment, quiet):
        if not self._started:  # the first update this step makes, fresh or resumed (next_step is loaded by then)
            self._start(model)
        self.fed = feedback_passes(self.settings["feedback_passes"], self.next_step)
        if self.store is None:
            return super().learn(model, wrapped, examples, passes, strategy, segment, quiet)
        x, y = examples
        places = None
        if self.store.split:  # where each target sits in the tokens, which picks the store it reads
            starts = getattr(self.environment, "pass_starts", None)
            if starts is None:
                raise StepFailed("through_store_split needs the places of the windows in the tokens, which "
                                 "this environment does not give")
            places = starts[self.pass_index][:, None] + 1 + torch.arange(x.shape[1])
            self.pass_index += 1
        cell, share = self.store.lookup(x, y, places)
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

    def _fed_options(self, x):
        """forward's options of latent feedback for windows x in training:
        the update's passes, the jitter, and with the mixin each later
        pass's plain tokens of each window, drawn from torch's generator
        (which the runner seeds for each pass); none for one pass."""
        if self.fed == 1:
            return {}
        B, T = x.shape
        prefixes = torch.randint(1, max(T, 2), (self.fed - 1, B)) if self.settings["feedback_mixin"] else None
        return {"feedback_passes": self.fed, "jitter": float(self.settings["feedback_jitter"]), "prefixes": prefixes}

    def part_loss(self, model, x, y, following, window):
        if self.store is None and self.deepest == 1:
            return super().part_loss(model, x, y, following, window)
        B, t = y.shape
        targets = y[:, 1:] if following is None else torch.cat([y[:, 1:], following], 1)  # the token after next
        options = self._fed_options(x) if torch.is_grad_enabled() else {}
        if self.deepest > 1:  # each pass's training loss is not recorded: the updates run different passes
            mix = None if self.store is None else self._mix(x, y)
            next_sum, ahead_sum = model(x, next_tokens=y, targets=(y, targets), mix=mix, **options)
            return next_sum / (B * window) + self.mtp_weight * ahead_sum / (B * (window - 1))
        mix = self._mix(x, y)
        if self.passes:
            next_sum, ahead_sum, each = model(x, next_tokens=y, targets=(y, targets), by_pass=True, mix=mix)
            if torch.is_grad_enabled():
                self._add("training", each, B * t)
        else:
            next_sum, ahead_sum = model(x, next_tokens=y, targets=(y, targets), mix=mix)
        return next_sum / (B * window) + self.mtp_weight * ahead_sum / (B * (window - 1))

    def validation_loss(self, model, x, y):
        """With feedback passes, every pass of the deepest update's, each
        pass's loss recorded, and the first pass's compared (the module's
        docstring)."""
        if self.deepest == 1:
            return super().validation_loss(model, x, y)
        _, each = model(x, targets=(y,), by_pass=True, feedback_passes=self.deepest)
        self._add("validation", each, y.numel())
        return each[0] / y.numel()

    def pass_losses(self, kind, strategy):
        if self.deepest > 1 and kind == "training":
            return None
        return super().pass_losses(kind, strategy)

    def compute(self, model, examples):
        """TextMethod's, through every pass of the update."""
        if self.fed == 1:
            return super().compute(model, examples)
        x, _ = examples
        rows, width = x.shape
        numbers = model.running_numbers()
        return (rows * width * counts.compute_per_token(numbers, model.config.vocab_size, width, self.fed)
                // self._shares)

    def _start(self, model):
        self._started = True
        if self.settings["parts_start"] and self.next_step == 1:
            model.start_table_from_parts()
        if self.settings["parts_rows"] and self.next_step <= self._tied_until():
            model.tie_table(self.settings["parts_rows"])

    def _tied_until(self):
        """The last update with rows made from their parts."""
        return round(self.settings["parts_free"] * self.steps)

    def _grows_after(self):
        """The update after which the model grows, or None."""
        share = self.settings["grow_at"]
        return max(1, math.floor(share * self.steps + 0.5)) if share else None

    def after_update(self, step):
        self.next_step = step + 1
        self._weigh_mtp()
        self.pass_index = 0
        if self.store is not None:
            strategy = self.strategy
            self.store.update(lambda sums: strategy.reduce(sums.to(strategy.device)).cpu())
        if self.model is not None and getattr(self.model, "tied_rows", None) is not None and step >= self._tied_until():
            self.model.free_table()
        if step == self._grows_after() and not self.model.grown:
            self.model.grow()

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
        grows = self._grows_after()
        if grows is not None and self.next_step > grows and not self.model.grown:
            self.model.set_grown()  # the checkpoint's weights are the grown model's


def start(settings):
    return NextToken(settings)
