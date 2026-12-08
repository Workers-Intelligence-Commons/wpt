# How far does a law fitted on small models predict a larger one?

This file asks one question: when the loss of a few small models is fitted
by a law of their training compute, how well that law gives the loss of a
model trained with far more, and what the fit can then be used for.

## Answer

- A power law of loss against training compute, fitted on three models
  of one recipe, gave the loss of a fourth trained with 360 times more
  compute within 1%. **published, one source**, **unchecked**. Doubt: one
  model, no spread between seeds, and the form of the fit, its three
  sizes and whether it holds a floor were not read. The regime: a mixture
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

## Open

- **Whether a law fitted on the smallest models of a recipe predicts the
  largest one already trained.** A fit with no new training where three
  sizes or more of one recipe exist: fit on all but the largest, predict
  the largest, and compare the error with the spread between two runs.
  It says whether small models can stand for large ones in this recipe,
  on which every other statement of size here rests.
- **Which axis the law should take.** The source fits against training
  compute, with the tokens for each parameter moving along the ladder in
  a way that was not read. A law of two variables, the parameters and the
  tokens read, separates what a larger model gives from what more
  reading gives ([size-and-tokens.md](size-and-tokens.md)), and a
  multiplier can then be given in either.
- **Whether a change's multiplier is constant across the regime.** One
  change measured at three sizes or more, each with its reference: a
  multiplier that moves with the size by more than its error says the
  change alters the exponent, and names the regime where it pays.
