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
- Under that rule, a drafted token is kept with probability Σ min(p, q)
  over the vocabulary, which is 1 minus the total variation distance
  between the two distributions (half the sum of their absolute
  differences). The speed then rests on how close the drafter's
  distribution is to the model's, and never on the drafter's size as
  such. **proved**
- If each drafted token is kept with the same probability α,
  independently of the others, one check of k drafts writes on average
  (1 − α^(k+1)) / (1 − α) tokens. The i-th draft adds α^i of a token, a
  share that falls geometrically, so the tokens per check never exceed
  1 / (1 − α) however many drafts are checked: 2 at α = 0.5, 10 at
  α = 0.9. **proved**, under that independence. Real drafts are kept in
  runs, the easy passages together, so the formula is an approximation
  whose error is not measured here
- Checking k + 1 tokens in one pass of the model reads each weight once,
  as writing one token does, and does k + 1 times the operations. While
  the model writes for few sequences at once, a pass does about 2
  operations per weight read, far below the operations per byte a
  device sustains, so the pass waits on memory and checking a few more
  tokens costs nearly no time. Past the point where (k + 1) times the
  operations per byte reaches the device's ratio, the pass's time grows
  in proportion to k + 1. A drafter therefore gains most when few
  sequences are written at once and less as they grow, since a large
  batch already raises the operations per byte. **proved**, under the
  roofline model, where a pass takes the longer of its bytes over the
  memory's bandwidth and its operations over the device's rate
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
  speculative sampling: *Fast Inference from Transformers via
  Speculative Decoding* (2022, arXiv 2211.17192) and *Accelerating Large
  Language Model Decoding with Speculative Sampling* (2023, arXiv
  2302.01318), **unchecked**. Its proof that the output follows `p`
  needs no property of the drafter. *DSpark* (2026, arXiv 2607.05147)
  uses it.
- The probability of keeping a draft follows from the rule: a token x is
  drafted with probability q(x) and kept with min(1, p(x)/q(x)), so the
  draft is kept with Σ q(x) min(1, p(x)/q(x)) = Σ min(q(x), p(x)). Since
  Σ p = Σ q = 1, Σ min(p, q) = 1 − ½ Σ |p − q|.
- The tokens per check: the i-th draft is written from the drafter only
  if the i drafts before it and itself are kept, and one more token is
  always written, the replacement of the first rejected draft or, when
  all k are kept, one the model draws after them. With independent
  acceptances the mean is 1 + α + … + α^k = (1 − α^(k+1)) / (1 − α).
- The time of a pass: writing one token reads each weight once and does
  2 operations with it, a multiply and an add. Checking k + 1 tokens
  multiplies the operations by k + 1 and leaves the bytes of the
  weights the same, so it multiplies the operations per byte by k + 1.
- *DSpark* (2026, arXiv 2607.05147), Algorithm 1 (its Hardware-Aware
  Prefix Scheduler). A draft is checked while the expected tokens per
  second of the model's pass grow, from the product of the confidences up
  to it and a table of the pass's times; the first draft that does not pay
  stops the admission, so admitting a draft never depends on the draft
  itself. The paper calls this lossless. The product of the confidences
  is the chance that every draft up to that one is kept, the term α^i
  above with each draft's own α, and the table of times stands for the
  roofline's turn from flat to proportional, which differs by device.

## Open

- **How many drafts a small model keeps.** No drafter is measured here on
  a trained model. A measure trains a drafter against one trained model
  and gives the drafts kept per round and the tokens per second against
  writing with the model alone, on the same prompts. It would also say
  how far the measured tokens per check lie from (1 − α^(k+1)) / (1 − α)
  with α the mean share of drafts kept, which is how much the runs of
  kept drafts matter.
- **The drafter's gain against the batch.** The same measure at 1, 8 and
  64 sequences written at once would show the gain shrinking as the
  batch grows, as the roofline predicts, and where it reaches none.
- **A drafter on a model that loops.** In loop KV, checking drafts saves
  no pass ([experts-and-loops.md](experts-and-loops.md)); whether a model
  that passes each pass's output on gains from a drafter is not measured.
