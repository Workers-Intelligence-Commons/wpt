"""Next-token prediction on text windows.

The loss of a window is the next-token loss of every position, plus the
multi-token prediction loss (the token after next) at mtp_weight, then at
mtp_late_weight after mtp_switch of the step's updates (DeepSeek-V3: after
10T of 14.8T tokens) (wpt_training.TextMethod). Evaluations
compare the next-token loss alone. Windows longer than --segment, or split
across processes, train in parts with the same loss (parts.py).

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
"""

from wpt_training import WINDOWS, TextMethod

READS = WINDOWS
SETTINGS = {"mtp_weight": 0.3, "mtp_late_weight": 0.1, "mtp_switch": 0.676,
            "parts_start": False, "parts_rows": 0, "parts_free": 0.3}


def check(settings):
    """ValueError on parts settings that cannot be: parts_start not a
    boolean, parts_rows neither 0 nor a whole number from 513, parts_free
    outside 0 to 1."""
    if type(settings["parts_start"]) is not bool:
        raise ValueError(f"parts_start {settings['parts_start']!r}: true or false")
    rows = settings["parts_rows"]
    if type(rows) is not int or (rows != 0 and rows < 513):
        raise ValueError(f"parts_rows {rows!r}: 0 (off) or the free rows, from the 513 no merge makes")
    if type(settings["parts_free"]) not in (int, float) or not 0 <= settings["parts_free"] <= 1:
        raise ValueError(f"parts_free {settings['parts_free']!r}: the share of the step's updates after which "
                         "every row is free, from 0 to 1")


class NextToken(TextMethod):
    def __init__(self, settings):
        self.settings, self.steps, self.next_step = settings, 1, 1
        self.model, self._started = None, False
        self._weigh_mtp()

    def begin(self, model, environment, run, segment, strategy):
        super().begin(model, environment, run, segment, strategy)
        self.steps, self.model, self._started = run.steps, model, False
        self._weigh_mtp()

    def learn(self, model, wrapped, examples, passes, strategy, segment, quiet):
        if not self._started:  # the first update this step makes, fresh or resumed (next_step is loaded by then)
            self._start(model)
        return super().learn(model, wrapped, examples, passes, strategy, segment, quiet)

    def _start(self, model):
        self._started = True
        if self.settings["parts_start"] and self.next_step == 1:
            model.start_table_from_parts()
        if self.settings["parts_rows"] and self.next_step <= self._tied_until():
            model.tie_table(self.settings["parts_rows"])

    def _tied_until(self):
        """The last update with rows made from their parts."""
        return round(self.settings["parts_free"] * self.steps)

    def after_update(self, step):
        self.next_step = step + 1
        self._weigh_mtp()
        if self.model is not None and getattr(self.model, "tied_rows", None) is not None and step >= self._tied_until():
            self.model.free_table()

    def _weigh_mtp(self):
        s = self.settings
        self.mtp_weight = s["mtp_weight"] if self.next_step <= s["mtp_switch"] * self.steps else s["mtp_late_weight"]

    def state_dict(self):
        return {"next_step": self.next_step}

    def load_state_dict(self, state):
        self.next_step = state["next_step"]
        self._weigh_mtp()


def start(settings):
    return NextToken(settings)
