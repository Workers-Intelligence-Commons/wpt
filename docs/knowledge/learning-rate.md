# What learning rate does a small model need?

This file asks one question: what peak learning rate a language model
under 10M parameters trains best at, how far it lies from the rates
larger models use, and how it moves with the size.

## Answer

- A model of 2.9M parameters with NorMuon on its matrices and AdamW on
  its tables, trained on 107M tokens in 864 updates, trains best at a
  peak rate near 0.026 to 0.032, eight times the 0.004 taken from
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
- **From width 128 to 256 the best rate held, at 5 tokens per
  parameter.** Under a parametrization that scales each matrix's rate
  with the width, with NorMuon, the best nominal rate is 0.016 at width
  128 and the loss is flat from 0.008 to 0.016 at width 256. **measured
  here**, one seed per rate. So it bounds the drift to a factor of 2 over
  one doubling of width, under the floor of width the published work
  gives for transfer
  ([settings-that-transfer.md](settings-that-transfer.md)). At 20 tokens
  per parameter the transfer across width is not measured. How the best
  rate moves with the width without such a parametrization is open.
- **A transfer law for Muon under CompleteP across width and training
  length.** Tarlton (arXiv 2612.32809, 2026) fits, on 1,242 GPT-style
  models of 1.5M-59M parameters on FineWeb-edu over 1k-11k steps,
  `log2(lr*) = a + b t + q t^2 + (d + s t) log2 m` with `t = log2(steps/1000)`
  and `m = width/128`. For a Kimi-scaled Muon/AdamW hybrid under
  CompleteP, the Muon-paper `1/m` width rule transfers across width at
  1k steps (drift +0.03 octaves per doubling; the spectral `1/sqrt(m)`
  rule drifts -0.35 there), while at 8k-11k steps the spectral rule
  catches up and is slightly ahead within noise. Depth transfers with
  CompleteP's `alpha=1` and no depth factor on Muon's rate. The optimal
  rate falls about 0.86 octaves per doubling of steps early on, slowing
  at longer runs; fitted coefficients are `(-1.02, 0.049, 0.05, 0.015)`
  for the `1/m` rule and `(-1.13, 0.071, -0.35, 0.096)` for the spectral
  rule. The law is calibrated on small GPT-style text models; on an
  out-of-domain tabular test, 3 of 8 predictions held. **published, one
  source**, **unchecked** for WPT's shape and optimizer.
- **The published joint laws disagree on the token horizon.** Bjorck et
  al. (arXiv 2409.19913) fit `lr* = C N^-0.23 D^-0.32` on 760M-2.7B
  GPT-3-style AdamW models, with the rate falling as tokens grow; Shen
  et al. (Step Law, arXiv 2503.04715) fit `eta = 1.79 N^-0.713 D^0.307`
  on dense and MoE AdamW models to 1B parameters and 100B tokens, with
  the rate rising as tokens grow. The two cannot both be the general
  law; ours at width 128 falls by half from 5 to 20 tokens per
  parameter (below), favouring the negative exponent. **published, one
  source** each.
- **The best rate falls as the tokens read grow.** At width 128 (11
  layers, 7.1M parameters outside the tables) the best nominal rate is
  0.016 at 5 tokens per parameter and 0.008 at 20, with 0.004 worse on
  the other side. **measured here**, one seed per rate. A factor of 2
  over 4 times the tokens is inside a published fall of D^(−0.32) to
  D^(−0.70) with the tokens D, which predicts 1.6 to 2.6
  ([settings-that-transfer.md](settings-that-transfer.md)). Doubt: at 20
  tokens per parameter the bowl is shallow, 0.004, 0.008 and 0.016 lie
  within 0.015 bits per byte, and the seeds at that length deviate by
  about 0.02 at width 64, so the halving is not resolved. Three seeds at those rates
  would settle it.
- **Far above the best rate, training diverges.** The nominal rate 0.128,
  8 times the best at 5 tokens per parameter and 16 times the best at 20,
  diverges at width 128 at both lengths. **measured here**, one run each.
  At width 256 the same rate trains at 5 tokens per parameter and loses
  0.9 bits per byte. **measured here**, one run
- **A reference far below its best rate confounds every gain.** A change
  that enlarges the effective step then shows part of the rate's gain,
  0.07 bits per byte at 2.9M parameters and 37 tokens per parameter, as
  its own. **hypothesis** for the size of the confound; the rate's gain
  is **measured here**. So set the reference at the bottom of its bowl
  before reading changes of architecture, or train candidate and
  reference at both rates and read the interaction. The same holds for a
  change of shape: a head of 64 in place of one of 128 lost 0.035 bits
  per byte at the rate 0.004 and width 32, and 0.012 at 0.032 and width
  64, one seed each; the sizes differ along with the rate, so how much
  of the fall is the rate's is not shown. The price of the best rate can
  be a wider spread between seeds, 2.5 to 5 times wider in one model of
  2.9M parameters, so more seeds. Doubt: another model of the same size
  and regime (37 tokens per parameter) spread 1.8 to 20 times less at
  0.032 than at 0.004, so the spread is measured at the rate used, not
  predicted from it ([run-to-run-spread.md](run-to-run-spread.md)).
  **measured here**
- Under an optimizer that orthogonalizes each matrix's update and scales
  it to a fixed size, as Muon and NorMuon do, every matrix moves per
  update by about the rate times its own scale, whatever its gradient.
  So equal relative motion across the layers follows from the optimizer
  and says nothing of how much signal each layer gets; that needs the
  gradients' norms before the orthogonalization. **proved**, from the
  update's definition. Measured, it holds: at 2.9M parameters, 37 tokens
  per parameter and the rate 0.032, every layer's matrices changed by
  0.28 to 0.33 of their norm per 50 updates under the peak rate, the
  last layers as fast as the first. **measured here**, one run.
- At that best rate the peak phase ends before the weights settle: they
  still change by about 30% of their norm every 50 updates when the rate
  first drops, then by 0.11 after the first drop and 0.04 after the
  second. So the drops of the rate do the settling, which agrees with
  the hypothesis above that large steps cover the distance and smaller
  ones finish it. **measured here**, one run.
- **The high rate's gain belongs to the matrices.** At 2.9M parameters
  and 37 tokens per parameter, the NorMuon matrices at 0.032 with the
  AdamW parts (tied table, norms, attention sinks) left at 0.004 end
  within one seed's noise of everything at 0.032 (-0.004 bits per byte
  on hand-written texts, against a one-seed noise of about 0.032 at that
  rate); the matrices at 0.004 with the AdamW parts at 0.032 end 0.120
  worse than everything at 0.032, worse even than everything at 0.004.
  **measured here**, one seed each, both gaps read against that noise.
  Mechanism, a **hypothesis**: NorMuon's update has a root mean square
  of about 0.18 times the rate per entry, so at 0.004 a matrix entry
  moves about 0.0007 per update and cannot travel far in 864 updates,
  while Adam's per-entry step of about the rate already lets the table
  move. Why the table at a high rate with slow matrices loses more than
  the reference is not measured.
- **The rate's gain is not the weight decay's.** Decay applied as rate
  times decay ties the two: raising the rate eight times also cut the
  decay's timescale, 1/(rate·decay), from about 2.9 runs to 0.36 of a
  run. At the rate 0.032, a decay giving the old timescale (0.0125) and
  one giving half the new (0.2, 0.18 of a run) end within 0.005 of
  decay 0.1. **measured here**, one seed each, inside one seed's noise.
  So in this regime a timescale of the decay anywhere from about a fifth
  of the run to three runs moves the loss by less than one run's
  spread, and the bowl above is the rate's.
- **A change of shape at one footprint did not move the best rate.** A
  model of the same footprint made wider and shallower (width 80, 8
  layers, 20 experts) also trains best at 0.032: half the rate loses
  0.049 and twice the rate 0.026 bits per byte. **measured here**, one
  seed per rate. This agrees with normalized updates, whose step per
  entry does not depend on the width; one shape is not a law of width.
- **At the next size of the family the rate gains far less.** At 4.7M of
  usage footprint (width 96, 46 tokens per parameter), the rate 0.032
  against 0.004 lowers bits per byte on the corpus's held-out part by
  0.017, shown (spread 0.002 over three seeds), and on hand-written
  texts by 0.009, not shown, against 0.078 and 0.070 at 2.9M. **measured
  here**, three seeds each. Predicted: 0.032 gains 0.03 to 0.06 bits per
  byte at 4.7M, as at 2.9M; found 0.017 and 0.009. So what normalized updates
  make free of the width is the step per entry, not the gain of a given
  rate. Either the best rate lies lower at the larger width, or the
  bowl's bottom is flatter there; a run at 0.016 and that size decides
  between them. The rate 0.004 was taken from a model 4 to 16 times
  wider, and the gap to it shrinking as the width grows toward that
  model's agrees with a best rate that falls with the width, a
  **hypothesis**.
- **The high rate may cost copying.** At 2.9M parameters and 37 tokens
  per parameter, the rate eight times higher, judged on the whole
  pretraining battery, gained on every measure of bits per byte and on
  the loss against the length of the context, and lost on two scores of
  copying a sequence from the context and on the greedy continuation of
  code. **measured here**, one run against a spread from four runs of
  the reference; a copying test moves by many points between seeds, so
  whether the losses are the rate's is not shown. Two seeds of the high
  rate on the same tests would say.
- **At 5 tokens per parameter, under a parametrization that scales the
  rate with width, the best rate is lower and the bowl steeper above
  it.** At width 128 (7.1M parameters outside the table, half the base
  width of 256, so hidden matrices take √2 times the nominal rate), the
  nominal rates 0.008, 0.016, 0.032 and 0.064 read hand-written texts at
  +0.014, best, +0.055 and +0.406 bits per byte from the best (held-out
  +0.041, best, +0.082, +0.387). **measured here**, one seed per rate.
  So at few tokens per parameter one doubling above the best costs four
  times what one halving below it costs, and two doublings cost thirty
  times: a rate chosen high is the riskier error there. This point
  changes the parametrization, the width and the tokens per parameter
  at once against the bowl at 2.9M above, so the two bowls together say
  nothing of how the best rate moves with any one of them; the statements
  on the width and on the tokens above vary one at a time.

## Evidence

Cobaye family (`data/orders/cobaye.json`): width 64, 11 layers, one
query head of 128, 32 routed experts with 4 per token, a tied vocabulary
table of 16,384 entries, 2.9M parameters, 106.95M tokens in updates of
131,072 tokens, warm-up 4%, a rate held then dropped to 31.6% at 80% of
the updates and to 10% at 90%, an average of the last ten states, weight
decay 0.1 (RTX
5080 Laptop GPU, one process).

- Tarlton, "Hyperparameter Transfer for Muon under CompleteP: Width,
  Depth, and Training Length at Small Scale" (2026, arXiv 2612.32809):
  1,242 runs of 1.5M-59M GPT-style models on FineWeb-edu; width
  128-1024, depth 4-32, 1k-11k steps, fp32 T4; the `1/m` rule drifts
  +0.03 octaves per width doubling at 1k steps and -0.06 to +0.12 at
  4k-8k, the spectral rule from -0.35 at 1k to -0.11 at 4k; at width
  128 the optimal log2 base rate falls from -5.35 at 1k to -7.29 at 4k,
  -7.93 at 8k and -8.37 at 11k; out-of-domain tests on synthetic
  credit-card transactions held in 3 of 8 registered predictions.
- Shen et al., "Predictable Scale: Part I, Step Law -- Optimal
  Hyperparameter Scaling Law in Large Language Model Pretraining"
  (2025, arXiv 2503.04715): over 3,700 runs to 100T tokens on dense and
  MoE AdamW models, `eta(N,D) = 1.79 N^-0.713 D^0.307` and
  `B(D) = 0.58 D^0.571`, N and D in raw counts; the predicted optima
  lie within 0.094% of the exhaustive-search loss on the held-out 1B,
  100B point. **unchecked**, and the positive D exponent conflicts with
  the study above.
- The bowl and its bottom: at the family's seed, rates 0.004, 0.008, 0.016, 0.032 and 0.064 give
  2.3746, 2.3414, 2.3219, 2.3151 and 2.3427 bits per byte on the
  hand-written texts.
- At seeds 1 and 2, the rate 0.032 gains 0.083 and 0.068 on the
  hand-written texts and 0.084 and 0.073 on the held-out part against
  the rate 0.004 at the same seed; with the family's seed, 0.060 and
  0.078. The spread of one run between seeds at this size is 0.003 on
  the hand-written texts and 0.017 on the held-out part at the rate
  0.004, and about 0.0125 on the hand-written texts at the rates 0.032
  and 0.064: the spread grows with the rate, so each gap here is read
  against the spread of its noisier side
  ([run-to-run-spread.md](run-to-run-spread.md)).
- Which parts need the rate (one seed each, at the family's seed):
  matrices at 0.032 with the AdamW parts at 0.004, 2.3109 against
  2.3151 for everything at 0.032; matrices at 0.004 with the AdamW parts
  at 0.032, 2.4350. Weight decay at the rate 0.032: 0.0125 gives 2.3102
  and 0.2 gives 2.3153.
- One change of shape at one footprint: the wider shape of
  [width-and-vocabulary.md](width-and-vocabulary.md) at rates 0.016,
  0.032 and 0.064: 2.3169, 2.2677 and 2.2941, one seed.
- Size 96 (cobaye 96, 4.7M of usage footprint, 214M tokens), rate 0.032
  against 0.004, at seeds 195936478, 1 and 2: hand-written gaps -0.0143,
  -0.0134, +0.0009; held-out -0.0157, -0.0157, -0.0187.
- Doubt: the references at seeds 1 and 2 were trained at an earlier
  commit, whose weights differ bit for bit from the current code's at
  the same seed; that difference moves bits per byte by 0.005, a tenth
  of the gap.
- The motion of the layers (`cobaye:64-lr3.2e-2` at seed 4, run `0306`,
  its weights kept every 50 updates): the relative
  change |ΔW|/|W| of each layer's attention and expert matrices between
  kept points was 1.1 to 1.3 over updates 50 to 100, 0.28 to 0.33 per 50
  updates from 400 to 650, 0.11 after the first drop and 0.04 after the
  second, close across the eleven layers at every point. The tied
  table's mean square grew from 0.23 at update 50 to 0.56 at 650 and
  fell back to 0.54 as the rate dropped.
- The sweep under the "complete" parametrization (orders
  `cobaye:128-c5-lrR`, width 128, 11 layers, base width 256, about 36M
  tokens, 5 tokens per parameter of the body, one seed each): hand-written texts 2.9733, 2.9590, 3.0140 and 3.3647 bits
  per byte at 0.008, 0.016, 0.032 and 0.064; held-out 2.1964, 2.1556,
  2.2374, 2.5424. The rate 0.128 diverged.
- The same at 20 tokens per parameter (orders `cobaye:128-c20-lrR`, about
  143M tokens, one seed each): hand-written texts
  2.1075, 2.0964, 2.1115, 2.1191 and 2.3718 at 0.004, 0.008, 0.016, 0.032
  and 0.064. The rate 0.128 diverged.
- Width 256 at 5 tokens per parameter (orders `cobaye:256-c5-lrR`, one
  seed each): hand-written texts 1.997, 2.002, 2.030,
  2.589 and 2.905 at 0.008 to 0.128.
- A head of 64: orders `cobaye:32-head64` at 0.004 and
  `cobaye:64-head64-lr3.2e-2` at 0.032, one run each.

## Open

- **The best rate at widths 96 and 128 without a parametrization by
  width.** Rates 0.016 and 0.032 at widths 96 and 128 say whether the
  bottom stays at one rate as the width grows, as normalized updates
  suggest, or falls as one over the width. Only 0.032 against 0.004 is
  measured at width 96.
- **Whether 0.008 still holds at twice the width at 20 tokens per
  parameter.** The transfer from width 128 to 256 is measured at 5 tokens
  per parameter only.
- **Whether the best rate falls as the square root of the tokens in an
  update.** **hypothesis**. Rates 0.008 to 0.064 at updates of 32,768
  tokens against updates of 131,072 would show it.
- **The best rate against the number of updates.** If the hypothesis
  above holds, updates four times smaller (32,768 tokens) train best
  under 0.032. At 0.016 they lost 0.134 bits per byte to the reference
  at 0.032, one seed ([batch-and-updates.md](batch-and-updates.md)), so
  the rate at those updates is still to bracket from above.
- **Whether a bound on the scores lets a small model train at a higher
  rate.** QK normalization, a cap on the scores or a z-loss may steady a
  rate above the best one: one source trains models of 2.4M parameters up
  to a rate of 0.1 with normalized queries and keys (arXiv 2309.14322,
  **published, one source**, **unchecked**). Here a cap on the output
  scores alone, at the best rate 0.032, gained nothing shown (−0.004 bits
  per byte, three seeds, [layer-changes.md](layer-changes.md)). A sweep
  of rates with the bound on, against the same without it, would show it.
- **How much of the small model's optimizer is the orthogonalization.**
  The matrices under AdamW in place of an orthogonalized update, each at
  its own best rate, at a few million parameters, would say.
- **How much signal each layer gets.** The motion of the weights cannot
  tell under an orthogonalizing optimizer (Answer). The norms of the
  gradients before the orthogonalization, per layer and along training,
  would, and decide whether a rate per layer or per part has anything to
  set.
- **Whether the rate relative to a table's norm should be held.** A table
  exempt from weight decay grows during pretraining, so a fixed rate is a
  step that shrinks relative to it (*Selective Weight Decay Opens Two
  Mismatches Between a Language Model and its Embedding Table*, 2026,
  arXiv 2611.40743, read in its abstract only, **unchecked**). Here a tied
  table under decay grew 2.4 times in mean square under the peak rate and
  fell slightly at the drops, one run. **hypothesis**
- **The tables' own best rate with the matrices at 0.032.** The matrices
  need the high rate (Answer, one seed). Where the tables' best lies
  between 0.004 and 0.032 is not known: one seed's noise at this rate
  cannot resolve it.
