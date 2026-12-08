# What learning rate does a small model need?

This file asks one question: what peak learning rate a language model
under 10M parameters trains best at, how far it lies from the rates
larger models use, and how it moves with the size.

## Answer

- A model of 2.9M parameters with NorMuon on its matrices and AdamW on
  its tables, trained on 107M tokens in 864 updates, trains best at a
  peak rate near 0.026 to 0.032, eight times the 0.004 it inherited from
  a model 4 to 16 times wider. At 0.032 its bits per byte fall by 0.070
  on hand-written texts it never read, with a standard error of 0.007,
  and by 0.078 on the held-out part of its corpus, error 0.003, over
  three seeds. **measured here**, three seeds at the best rate, one at
  each other rate
- The loss against the logarithm of the rate is a shallow bowl: each
  doubling from 0.004 gains less, 0.033, then 0.020, then 0.007 bits per
  byte, and the next doubling, to 0.064, loses 0.028. A parabola through
  the last three rates puts the bottom near 0.026. **measured here**, one
  seed per rate
- So a rate taken from a larger model can leave a small one far from its
  best: the gain of setting it, about 3% of the bits per byte, is larger
  than any change of architecture tried at that size. **measured here**,
  at one size
- Why the best rate is so high is a **hypothesis**: with few updates, the
  distance the weights must travel from their start is covered only by
  large steps, and NorMuon's normalized updates keep a large rate from
  diverging. The hypothesis predicts that the best rate falls as the
  number of updates grows at a fixed size.
- How the best rate moves with the width is open: trials at 5.9M and
  9.2M are running.

## Evidence

Cobaye family (`data/orders/cobaye.json`): width 64, 11 layers, one
query head of 128, 32 routed experts with 4 per token, a tied vocabulary
table of 16,384 entries, 2.9M parameters, 106.95M tokens in updates of
131,072 tokens, warm-up 4%, a rate held then dropped to 31.6% at 80% of
the updates and to 10% at 90%, an average of the last ten states, weight
decay 0.1 (branch `hill-climb`, commits 26cf82b8b9 to d327fd8965, RTX
5080 Laptop GPU, one process).

- At the family's seed, rates 0.004, 0.008, 0.016, 0.032 and 0.064 give
  2.3746, 2.3414, 2.3219, 2.3151 and 2.3427 bits per byte on the
  hand-written texts: the bowl and its bottom.
- At seeds 1 and 2, the rate 0.032 gains 0.083 and 0.068 on the
  hand-written texts and 0.084 and 0.073 on the held-out part against
  the rate 0.004 at the same seed; with the family's seed, 0.060 and
  0.078. The spread of one run between seeds at this size is 0.003 on
  the hand-written texts and 0.017 on the held-out part at the rate
  0.004, and about 0.0125 on the hand-written texts at the rates 0.032
  and 0.064: the spread grows with the rate, so each gap here is read
  against the spread of its noisier side
  ([run-to-run-spread.md](run-to-run-spread.md)).
- Doubt: the references at seeds 1 and 2 were trained at an earlier
  commit, whose weights differ bit for bit from the current code's at
  the same seed; that difference moves bits per byte by 0.005, a tenth
  of the gap.

## Open

- **The best rate at 5.9M and 9.2M.** Rates 0.016 and 0.032 at each say
  whether the bottom stays at one rate as the width doubles, as
  normalized updates suggest, or falls as one over the width.
- **The best rate against the number of updates.** The same size at
  updates four times smaller (32,768 tokens) is running; if the
  hypothesis above holds, its best rate is lower than 0.032.
- **The tables' rate apart from the matrices'.** The two share one rate
  here; moving only one would say which needs the high rate.
