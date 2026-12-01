# Does writing with a drafter change what a model writes?

This file asks one question: when a small model proposes tokens and the
model checks them, under which rule the text keeps the model's own
distribution, and what may change the speed without changing the text's
distribution.

## Answer

- Keeping each drafted token with probability min(1, p/q), `p` the
  model's probability and `q` the drafter's, and replacing the first
  rejected one with a draw from max(0, p − q), normalized, gives every
  token the model's own distribution, whatever the drafter. **proved**
- When the choice of how many drafts to check depends only on what is
  known before the drafts are checked, such as the drafter's confidences
  and a table of the pass's times, and never on whether the drafts are
  right, that choice changes the speed and never the distribution. Times
  that are wrong for the machine make writing slower and nothing else.
  **proved**, under the rule above
- A seeded generator may still draw other tokens from one run to another
  when the times differ, since another number of drafts checked uses the
  random draws in another order; the distribution stays the same.
  **proved**, by the same argument

## Evidence

- The rule of keeping and replacing drafts is the acceptance rule of
  speculative sampling; its proof that the output follows `p` needs no
  property of the drafter. *DSpark* (2026, arXiv 2607.05147) uses it.
- *DSpark* (2026, arXiv 2607.05147), Algorithm 1 (its Hardware-Aware
  Prefix Scheduler). A draft is checked while the expected tokens per
  second of the model's pass grow, from the product of the confidences up
  to it and a table of the pass's times; the first draft that does not pay
  stops the admission, so admitting a draft never depends on the draft
  itself. The paper calls this lossless.

## Open

- **How many drafts a small model keeps.** No drafter is measured here on
  a trained model. A measure trains a drafter against one trained order
  and gives the drafts kept per round and the tokens per second against
  writing with the model alone, on the same prompts.
- **A drafter on a model that loops.** In loop KV, checking drafts saves
  no pass ([experts-and-loops.md](experts-and-loops.md)); whether a model
  that passes each pass's output on gains from a drafter is not measured.
