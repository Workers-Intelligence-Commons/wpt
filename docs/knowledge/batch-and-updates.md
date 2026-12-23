# With the same tokens, does a small model gain from more, smaller updates?

This file asks one question: for a fixed number of training tokens, how
many tokens one update should read, and whether fewer tokens per update,
so more updates, bring a lower loss or earlier abilities.

## Answer

The question is open: the sources agree on a critical size of update and
on how it grows with the training tokens, and dispute whether the
smallest update or a middle one is the best.

In this file, B is the number of tokens one update reads, D the number of
training tokens and N the number of parameters.

- An update's gradient is a mean over its B tokens, so its noise falls as
  1/B. While that noise dominates, doubling B does the work of two
  updates, and the tokens needed to reach a loss do not change. Past a
  noise scale B_noise, the noise of one token's gradient measured against
  the mean gradient, a larger B no longer shortens training. The tokens
  needed grow as 1 + B/B_noise and the updates needed as 1 + B_noise/B.
  **proved**, for steps along a noisy gradient on a loss that is close to
  quadratic over one step, with the step size chosen for each B. That
  tokens are wasted above a critical size is **published, agreed**.
- By that relation, a critical size defined as the update that costs 20%
  more tokens than the smallest one is a fifth of B_noise, and it takes 6
  times the fewest updates. **proved**, under the same assumptions.
- The critical size grows about as the square root of the training
  tokens, as D^0.47 to D^0.5. **published, agreed**. At a fixed number of
  tokens it grows as N^0.087, a factor 1.26 over a range of 14 in size.
  **published, one source**, from 85M to 1.2B parameters.
- So at a fixed number of tokens per parameter the critical size grows
  about as N^0.5 to N^0.56: a model 10 times larger wants about 3.2 to 3.6
  times the tokens per update. At the critical size the number of updates,
  D/B, grows about as the square root of D. **proved** from the exponents
  above.
- Why the critical size grows with the tokens is a **hypothesis**: as the
  loss falls, the mean gradient shrinks faster than the noise of one
  token's gradient, so B_noise rises, and a longer training reaches a
  lower loss. *Doubt*: this reading predicts that a larger model, which
  reaches a lower loss on the same tokens, wants larger updates, and the
  exponent of the size is only 0.087. A measure of B_noise along runs of
  two sizes on the same tokens would settle whether the loss reached or
  the tokens read sets it.
- The best update for the loss at a fixed number of tokens grows as D^0.4
  in one source and as D^0.566 in another, which gives 0.667·D^0.566
  tokens, about 90,000 for 1.18B training tokens. Each doubling of the
  tokens multiplies it by 1.32 to 1.48. **published, one source** each.
  *Doubt*: the two exponents disagree, and nothing in this file says
  whether their ranges of tokens or their definitions of the best differ.
  Comparing the two papers' setups would settle it.
- Copying from the context comes sooner in tokens with smaller updates.
  At a fixed window length, the tokens until the copying heads form grow
  as the number of windows per update to the power 0.63, so the updates
  until then fall as its power -0.37. 8 times fewer tokens per update
  bring copying 3.7 times sooner in tokens, and after 2.2 times more
  updates. **published, one source**, over 500 to 2M tokens per update
  and 50M to 350M parameters. Copying thus sits between a fixed number of
  tokens, an exponent of 0, and a fixed number of updates, an exponent
  of 1.
- Whether the smallest update is the best for the loss, or a middle one,
  is disputed. The noise relation above predicts the smallest, since a
  token does the most work as B goes to zero, provided the step size is
  chosen for each B. One source finds the smallest best for every
  optimizer once the decay of Adam's second moment is raised as B falls.
  The fit that finds a middle best tried no update under 32,000 tokens,
  so below about 190M training tokens its best lies under its smallest
  trial and is an extrapolation.
- An optimizer's running averages each cover about 1/(1 - beta) updates,
  beta being their decay, so at a fixed beta they cover fewer tokens as B
  falls, and their estimate gets noisier. Keeping 1 - beta proportional to
  B keeps the tokens they cover constant, which would explain why the
  smallest update wins only with a raised decay. **hypothesis**
- Smaller updates cost time even at equal tokens. The optimizer reads and
  writes every parameter and its state once per update, so its work per
  token falls as 1/B, and a step that orthogonalizes each matrix adds
  work of the order of the width cubed per matrix and per update.
  **proved**
- Where a model has not learnt to copy yet, an update 4 times smaller
  brings copying about 2.4 times sooner in tokens (4^0.63). What it costs
  in final loss is not measured. **hypothesis**
- **Four times smaller updates at half the rate lose, at 2.9M
  parameters.** With 37 tokens per parameter and NorMuon on the
  matrices, updates of 32,768 tokens (four times as many updates) at a
  peak rate of 0.016 end 0.134 bits per byte worse on hand-written texts
  than updates of 131,072 tokens at 0.032, the reference's best rate,
  about four times one seed's noise at that rate. **measured here**, one
  seed. Confound: the rate and the update's size change together. So a
  rate that falls as the square root of the update, with a predicted gain
  of up to 0.03, is refuted for this pair of settings. Whether smaller
  updates lose at their own best rate, or the square-root rule sets their
  rate too low for an optimizer whose step per entry is normalized, is
  open.

## Evidence

All figures from published sources in this section are **unchecked**: they
were read through an automatic reader of the papers' pages. Each source
exists under the id or address given.

- The noise relation. Near the current weights, take the loss as
  quadratic, with mean gradient G and Hessian H, and let one token's
  gradient have the covariance S. A step of size e along the mean of B
  tokens' gradients lowers the loss on average by
  e·|G|² - ½e²·(GᵀHG + tr(HS)/B). The best e gives a fall of
  F/(1 + B_noise/B), where F is the fall with an exact gradient and
  B_noise = tr(HS)/(GᵀHG). Per update the fall grows as B/(B + B_noise),
  so the updates to reach a loss are S_min·(1 + B_noise/B) and the tokens,
  updates times B, are E_min·(1 + B/B_noise). 20% more tokens than E_min
  means B = 0.2·B_noise, where the updates are 6·S_min. This is the model
  of *An Empirical Model of Large-Batch Training* (2018, arXiv
  1812.06162); the derivation above does not rest on its figures.
- arXiv 2507.07101 (2025). 30M on 600M tokens and 124M on 2.5B. Every
  optimizer does best at the smallest update, down to one window of 512 to
  1,024 tokens, when the optimizer's second-moment decay is raised with it
  (0.9999 at one window).
- arXiv 2410.21676 (2024). 85M to 1.2B, windows of 512. The largest update
  that costs 20% more tokens: about 742 windows at 85M, about 380,000
  tokens, and about 2,477 at 1.2B. At fixed data it grows as the model's
  size to the power 0.087, and as the data to the power 0.47. *Doubt*: the
  two figures differ by 3.3 for a size 14.1 times larger. The size alone
  at fixed data gives 14.1^0.087 = 1.26, and data grown in proportion to
  the size gives 14.1^0.47 = 3.5, so the runs behind the two figures
  likely read tokens in proportion to their size. This file does not say
  how many tokens each read; the paper's text would settle it.
- *Power Lines* (2025, arXiv 2505.13738). The best update grows as the data
  to the power 0.4, the critical one to the power 0.5, both whatever the
  model's size.
- arXiv 2607.01487 (2026). 50M to 1B. The best update is 0.667 times the
  data to the power 0.566, in tokens; only updates of 32,000 tokens and
  more were tried. The fit equals 32,000 at 186M training tokens, and gives
  90,950 at 1.18B, by this file's arithmetic.
- *Predicting the Emergence of Induction Heads* (2025, arXiv 2511.16893).
  50M to 350M, 1B tokens. The tokens until the copying heads form grow as
  the update's windows to the power 0.63 times the window's length to the
  power 0.38, over 500 to 2M tokens per update.
  *Doubt*: the source has two readings. One, used in
  [batch-and-updates.md](batch-and-updates.md) and
  [size-and-tokens.md](size-and-tokens.md), gives the tokens until the
  heads form, as the windows per update to the power 0.63 times the
  window's length to the power 0.38; the other gives the updates until
  they form, as the square root of the batch times the context. Both
  cannot hold: with the
  first, smaller updates bring the heads sooner in tokens and after more
  updates; with the second, sooner in both. Neither file quotes the
  paper's own words, so its statement of the law would settle which
  quantity it gives, and with it every figure of copying by the size of
  an update in this folder.
- arXiv 2610.08975 (2026). A loss of 3.27 at 256,000 tokens per update
  against 3.38 at 2M, which agrees with tokens wasted above a critical
  size. *Doubt*: this file gives neither the model's size nor its tokens,
  so the gap cannot be placed against the critical size. The paper's text
  would give them.
- The orders of the optimizer's work follow from its definition: a step
  of AdamW reads each parameter, its gradient and its two moments once,
  and an orthogonalizing step such as Muon's runs a fixed number of
  products of a d by d matrix, each of order d³.
- Cobaye family at size 64 (`data/orders/cobaye.json`, row
  `64-b32k-lr1.6e-2`): 2.9M parameters, 107M tokens, warm-up 4%, rate held
  then dropped in steps, seed 195936478: 2.4494 bits per byte on
  hand-written texts against 2.3151 for `64-lr3.2e-2`. The spread of one
  run at that rate is about 0.0125
  ([run-to-run-spread.md](run-to-run-spread.md)). The fit of arXiv
  2607.01487 above, taken outside the sizes it was made on, puts the best
  update for these 107M tokens near 23,500, closer to 32,768 than to
  131,072; the measure goes the other way, under the confound of the rate.

## Open

- **Do four times smaller updates lose at their own best rate?** The
  updates of 32,768 tokens at a peak rate of 0.032, against 131,072 at
  0.032, tell a loss from the update's size apart from a rate set too
  low by the square-root rule.
- **A sweep of the update's size on one corpus.** A measure trains one
  small shape on the same tokens with 32,768, 131,072 and 524,288 tokens
  per update, the learning rate chosen for each, and compares the loss,
  the copying test at equal tokens, and the time. The noise relation
  predicts the smallest best for the loss once the step size and the
  decays are chosen for each B.
- **The decay of the optimizer's averages by update size.** If the
  hypothesis above holds, a sweep with 1 - beta proportional to B finds
  the smallest update best, and one with beta fixed finds a middle one.
  This is to be tried for AdamW and for optimizers on whole matrices such
  as NorMuon.
- **B_noise along a run.** Measuring the gradient's variance against its
  mean at several points of one run, at two sizes, tells whether the
  critical size follows the loss reached or the tokens read.
- **Which binds at few updates: their number, or the windows in each.** At
  2.9M parameters, 37 tokens per parameter and about 800 updates, where
  windows grow by stages and an update of the longest stage holds 4
  windows, a measure trains a quarter and four times the tokens per update
  at the reference's rate. Two rival hypotheses. If the number of updates
  binds, the large update loses 0.05 bits per byte or more, and the small
  one gains up to 0.03. If the windows per update bind, where a small
  update holds 1 window of the longest stage, the small update loses and
  the large one does not. Both losing puts the reference near the best,
  and both within 0.022 says the update's size changes nothing here.
- Whether long windows count as large updates for this question: the
  copying law has the window's length in it, with a smaller exponent than
  the number of windows.
