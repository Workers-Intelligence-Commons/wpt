# How far does a law fitted on small models predict a larger one?

This file asks one question: when the loss of a few small models is fitted
by a law of their training compute, how well that law gives the loss of a
model trained with far more, and what the fit can then be used for.

## Answer

- A power law of loss against training compute, fitted on three models
  of one recipe, gave the loss of a fourth trained with 360 times more
  compute within 1%. **published, one source**, **unchecked**. Doubt: one
  model, no spread between seeds, and the form of the fit, its three
  sizes and whether it holds a floor are not known here. The regime: a mixture
  of experts read at 37 tokens for each parameter, on text from outside
  the corpus.
- The law predicts only on text the models have not seen. On held-out
  parts of the training corpus the same large model fell far below it
  ([held-out-text.md](held-out-text.md)). **published, one source**,
  **unchecked**. So a large model that beats its law has either a better
  recipe than the small ones or a test it partly knows, and the two are
  told apart by a text from outside the corpus.
- A law that predicted a model held out of its fit can be used three
  ways, which the source names: to forecast a model before it is
  trained, to measure a change to the recipe, and to compare models
  trained with different compute. **published, one source**
- A change to the recipe is measured as a **compute multiplier** m: the
  changed recipe at compute C reaches the loss the reference recipe
  reaches at m·C. With L(C) = E + A·C^(−α) fitted on the reference, a
  loss L measured at compute C gives m = ((L − E)/A)^(−1/α) / C.
  **proved**, by solving the law for the compute. A multiplier has no
  unit and does not shrink as the loss nears its floor, so it compares a
  change across sizes where a gap in loss cannot
  ([layer-changes.md](layer-changes.md)).
- A small error on the loss is a large error on the multiplier: a
  relative error ε on L − E, the loss above its floor, moves m by the
  factor (1 + ε)^(−1/α). **proved**, from the same formula. With α = 0.1,
  1% on the loss above the floor is 10% on the multiplier. A multiplier
  is therefore given with the spread between two runs carried through
  this formula, and a multiplier near 1 is not shown.
- One multiplier describes a change only if the changed recipe follows a
  law of the same exponent as the reference. A change that alters the
  exponent or the floor has a multiplier that moves with the compute, and
  is described by its own law. **proved**, from the form of the law. The
  source reports one changed recipe as worth 20% to 25% at every size of
  its ladder, which is what a constant multiplier looks like.
  **published, one source**, **unchecked**
- **A floor fitted on as many points as the law has free numbers says
  nothing.** The law L = E + B/D^β, in the training tokens D, passes
  exactly through any three lengths that lie on such a curve, with no
  error left to judge it by. A fit on three
  lengths that puts the floor at 1.969 bits per byte is passed below by
  a fourth length. **measured
  here**, one model. So a ceiling is fitted only with more points than
  numbers.
- **A change that grows the model is compared on a fitted curve.** The
  loss of reference runs is fitted against their parameters and the
  tokens they read, and each change is read as its distance below that
  curve at its own footprint, so that what it gains by being larger is
  taken off. With as many references as the curve has free numbers, the
  fit carries no error of its own to judge the distance by. **proved**,
  by the definition of a fit
- **A cheap screen predicts the gains that last only if it reads enough
  tokens.** A screen read far from trained picks what speeds the first
  updates: at 5 tokens per parameter and 272 updates, changes that gained
  about 0.4 bits per byte were level with the reference once a model read
  100 tokens per parameter (multi-gate residuals 2.504 against 2.505,
  delta layers 0.004 behind). **measured here**, one run per arm. A screen
  meant to find a lower floor reads models at many tokens per parameter
  and tries ideas that carry a mechanism for what the model can
  represent, not for how fast it learns. **hypothesis**. A screen's
  losses mostly held: of four changes it rejected, three lost as much or
  more at 100 tokens per parameter and one went from 0.06 behind to
  level, so a rejection does not close a method whose gain needs long
  training. **measured here**, one run per arm. Confound: the screen ran
  at width 128 and the retest at width 32, so width moved with the tokens
  per parameter. Doubt: the gain of multi-gate residuals at 20 tokens per
  parameter is 0.32 bits per byte at width 64 and 0.02 at width 128
  ([layer-changes.md](layer-changes.md)), so its fading at width 32 and
  100 tokens per parameter may not hold at other widths.

## Evidence

- *Pretraining Beam 2* (2026, https://reflection.ai/blog/pretraining-beam2),
  a laboratory's account of one model's pretraining, read through a
  summary and not word for word. A power law fitted on the three smaller
  models of its ladder predicts 0.3784 bits per byte for the model held
  out of the fit, and 0.3823 is measured: 1% apart, across 360.9 times
  the training compute. The score is the equal-weight mean of three test
  sets from outside the corpus. Against the previous model of the same
  laboratory, the recipe as a whole is given as worth 2.03 times the
  compute. The source fits a second law, across the model's size and the
  tokens read for each parameter, to set a threshold of its training
  ([training-recipe.md](training-recipe.md)).
- The derivation. L = E + A·C^(−α) gives C = ((L − E)/A)^(−1/α): the
  compute at which the reference reaches L. Divided by the compute the
  changed model used, it is m. Replacing L − E by (1 + ε)(L − E)
  multiplies that compute by (1 + ε)^(−1/α).
- The floor on three lengths: cobaye 96 (width 96, 4.7M parameters of
  usage footprint) at 107M, 214M and 428M tokens reads 2.1910, 2.0746 and
  2.0192 bits per byte on written texts, fitted with β ≈ 1.07 and E ≈
  1.969; at 856M it reads 1.9638. Orders `cobaye:96`, one seed each.
- The screen: orders `cobaye:128-c5-lr016-*` at width 128 and 5 tokens
  per parameter against `cobaye:32-t100-*` at width 32 and 100 tokens per
  parameter; at 100 tokens per
  parameter the reference reads 2.5047 bits per byte, multi-gate
  2.5043, superposition 2.794, MuonGS 2.545, branches 2.568 and latent
  feedback 2.517.

## Open

- **Which cheap measure predicts which costly one.** A screen and its
  retest at one width, at two numbers of tokens per parameter, would say
  which gains and losses keep their sign and size, apart from the width.
- **Whether a law fitted on the smallest models of a recipe predicts the
  largest one already trained.** A fit with no new training where three
  sizes or more of one recipe are trained: fit on all but the largest,
  predict the largest, and compare the error with the spread between two
  runs. It says whether small models can stand for large ones in this
  recipe, on which every other statement of size here rests.
- **Which axis the law should take.** The source fits against training
  compute, with the tokens for each parameter moving along the ladder in
  a way that is not known here. A law of two variables, the parameters and the
  tokens read, separates what a larger model gives from what more
  reading gives ([size-and-tokens.md](size-and-tokens.md)), and a
  multiplier can then be given in either.
- **Whether a change's multiplier is constant across the regime.** One
  change measured at three sizes or more, each with its reference: a
  multiplier that moves with the size by more than its error says the
  change alters the exponent, and names the regime where it pays.
