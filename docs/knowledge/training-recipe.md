# With the same model and text, what in the training changes the result?

This file asks one question: which choices of loss, optimizer, schedule
and number of passes over the text change what a small model reaches, the
model and the text staying the same. The size of an update is in
[batch-and-updates.md](batch-and-updates.md), and learning from another
model in [teachers-and-specialists.md](teachers-and-specialists.md).

## Answer

### Methods that lose early in training, at 5 tokens per parameter

In a model of 7M parameters outside its tables that reads 5 tokens per
parameter, with the rate tuned for the reference, these lose on texts
outside the corpus against a spread between seeds of 0.015 bits per
byte. **measured here**, one seed each; a loss here does not say the
method loses once the model is trained, nor at the sizes where its
source measured it.

- Training on bags of 16 tokens for the first 30% of the updates (Token
  Superposition): +0.22. Its source gains compute at equal data; a model
  that reads few tokens per parameter is short of data, not compute, and
  the bags spend 30% of the token-level reading.
- Rebalancing each pair of matrices' scales: +0.23. Its source claims
  settings that carry across widths at the quality of a tuned reference;
  this reference is tuned at its width, so there was nothing to win.
- Removing the radial step of each matrix update (MuonGS): +0.04.
- Latent feedback, 1 to 3 passes each reading the top state of the token
  before: +0.06, for 1.26 times the compute.
- Two branches of middle layers side by side, fused before the shared
  layers: +0.07, for 18% more parameters.

Why each may lose here, and the regime where it could help. Each is a
**hypothesis**, with the measure that would test it in Open; none of
these losses says the method is useless at other sizes.

Predictions made before measuring, from sources that measure models
of 100M parameters and more, were wrong by an order of magnitude: seven
methods measured together, each predicted within 0.04 bits per byte of
the reference, moved it by 0.2 to 0.4, some up and some down
([layer-changes.md](layer-changes.md)). So a source's effect at a large
size does not give the size, or the sign, of its effect early in a small
model's training. **measured here**, one seed each.

- **Token Superposition** trades token-level reading for compute: its
  bags cost less per token read. The first hypothesis, that it costs only
  where data binds, is **refuted**: at 100 tokens per parameter it loses
  +0.29 at a width of 32, as much as at 5. **measured here**, one run.
  A second **hypothesis**: the phase on bags trains the embedding and the first
  layers toward an average of 16 tokens, a target the token-level phase
  must then undo, and a narrow model has too little room to hold both;
  its source gains at 270M parameters and more. Predicts a loss that
  shrinks with the width, at any tokens per parameter, and a smaller loss
  with a shorter bag phase.
- **Rebalancing** keeps the settings tuned at one width right at
  another. At the width where the rate was tuned it has nothing to fix,
  and moving scale between two matrices changes the step each one takes
  under an optimizer that sets the norm of each update (NorMuon), so it
  detunes a tuned rate. Predicts a gain only at a width far from the
  tuned one, run with the tuned width's settings, and a larger loss the
  better tuned the reference is.
- **MuonGS** stops the weights' norm from growing along the updates. The
  norm grows little in 272 updates, so there is little to stop, while
  its decay is turned off. Its source gains in long runs, past many
  tokens per parameter. Predicts a gain that appears with the length of
  training, not with the width. **Refuted at 100 tokens per parameter**:
  +0.04 at a width of 32, the same loss as at 5. **measured here**, one
  run. Ten times the tokens are still short of where the norm's growth
  binds, or the radial step helps NorMuon in this regime; a run at a few
  hundred tokens per parameter tells them apart.
- **Latent feedback** gives more serial depth through passes that read
  the state of the token before, an expressivity that only pays once the
  model has learned what to send back; with 272 updates and 75% of them
  in one pass, the feedback path is barely trained. Predicts a gain with
  the length of training and with the size, where the source measured
  it. **Supported**: its loss shrinks from +0.06 to +0.012 at 100 tokens
  per parameter, at a width of 32. **measured here**, one run each.
- **Branches** add 18% parameters to a model already short of data (4.2
  tokens per parameter of its own body). Parameters that are not trained
  cost loss. Predicts a gain where compute is plenty for each parameter,
  that is at many tokens per parameter, and a gain that grows with the
  depth the branches replace. **Refuted at 100 tokens per parameter**:
  +0.063 at a width of 32, a loss as large as at 5. **measured here**,
  one run. A second **hypothesis**: side-by-side branches split a layer's width,
  each branch reads a narrower stream, and width binds before depth in a
  narrow model. Predicts a loss that shrinks as the width grows, and a
  gain only once a model is deep for its width.
- **Future Summary Prediction** (a head predicting the bag of the coming
  tokens beside the next one): +0.42, the largest loss. **measured here**,
  one run. Its bag loss is about ten times the token loss in size, so at
  its weight it takes most of the gradient of a model that has not yet
  learned the next token. Predicts a smaller loss with the bag's weight
  scaled to the token loss, and a gain only once the next token is
  learned, late in a long run.
- **Latent steps before each token's scores** (a halting router choosing
  how many extra passes): +0.13. **measured here**, one run. The router
  and the extra passes start untrained and take updates from the main
  path; in 272 updates they cost more than their depth gives. Predicts
  the loss to shrink with the length of training, as latent feedback's
  did. Each latent step is one more position that attention reads, so k
  steps per token make step k's attention count k times over windows k
  times longer: where attention holds most of the compute, at windows of
  32,768 tokens, 3 steps cost 8 times the training FLOPs. **proved** by
  counting.
- **State Space Attention** (window layers reading chunks a scorer keeps
  from beyond the window): +0.03. **measured here**, one run. Early in
  training the loss falls through the few tokens before each place, and
  a memory of far chunks has nothing to give yet. Predicts no loss and
  possibly a gain at long windows once the model is trained.

### Other findings

- A learning rate that falls in a straight line to zero gives a lower loss
  than one that stops at a tenth of its peak, and its gain grows with the
  tokens per parameter: 1.6% at 111M parameters and 200 tokens per
  parameter, 0.77% at 610M and 20, and a loss higher than the tenth's at
  2. **published, one source**, **unchecked**. The size changes along
  with the tokens per parameter between the first two figures, a
  confound. Near the end of a run, the weights wander around where they
  are heading by an amount that grows with the learning rate, and a decay
  to zero removes that wandering; the lower average rate also travels
  less far from the start. A long run has the distance behind it and
  gains from the first effect, and a short one needs the distance and
  loses from the second. **hypothesis**
- Momentum, warm-up and Adam's second-moment decay are not measured at few
  updates: the measures of our own in this file hold them, with the
  optimizers that orthogonalize each update, at a momentum of 0.95, a
  warm-up of 4% of the updates and a second-moment decay of 0.95 (Open).
  **hypothesis**: with under 1,000 updates, a momentum that averages over about
  20 updates is near the best, and updates of a set size need little
  warm-up even at a high rate.
- At 2.9M parameters and 37 tokens per parameter, with NorMuon on the
  matrices, a rate falling in a straight line to zero from a peak of
  0.064 ends where steps from a peak of 0.032 end: their gap over three
  seeds is -0.0007 bits per byte on hand-written texts, standard error
  0.006. **measured here**, three seeds each. A schedule that falls to
  zero spends a lower mean rate, so it needs a higher peak to match one
  that ends at a tenth: at one seed, the straight fall at 0.032 is 0.008
  worse than at 0.064 (and 0.004 better than the steps at 0.032), and at
  0.128 it loses 0.034. **measured here**, one seed per peak.
- A rate held at its peak for half the updates, then falling in a
  straight line to zero, ends 0.011 bits per byte under the steps
  schedule at the same peak of 0.032, over three seeds (-0.015, -0.011,
  -0.008), at 2.9M parameters and 37 tokens per parameter. Against the
  spread of one run, 0.0125, that is not shown; the two schedules share
  their first half, so their paired gaps vary less (0.004 between
  seeds), which makes a real gain likely without proving it.
  **measured here**, three seeds. Holding the peak longer loses: held
  for 80% of the updates, the fall over the last 20% ends 0.024 worse
  than held for half, so too short a fall leaves part of the wandering.
  A higher held peak, 0.064, ends 0.010 worse than 0.032. **measured
  here**, one seed each, inside one seed's noise of 0.032; so the best
  hold lies near half the run or less, and a held peak does not move the
  best rate up as a fall from the start does. **hypothesis** for both
  readings.
- An average of the last states adds nothing visible at 2.9M parameters
  and 37 tokens per parameter, after either schedule: removed, it moves
  hand-written texts by +0.001 after steps to a tenth and +0.006 after a
  straight fall to zero. **measured here**, one seed each, inside one
  seed's noise. A longer average, about the last 20% of the updates in
  place of 10%, loses 0.008 over three seeds and does not shrink the
  spread between them (0.016 against 0.0125): the wandering an average
  removes is not where the spread between seeds comes from. **measured
  here**, three seeds, refuting the hypothesis that it was.
  Without the average, the run keeps the weights of the lowest
  validation loss of its last stage, not its last weights: the average
  is compared with that early stop, and against the last weights it is
  not measured.
- **An average taken while a task's answers jump from chance to exact can
  lose what the last weights had learned.** On a task of chains of hops,
  scored by the deepest hop answered exactly, the last weights answered 4
  hops (0.99) and the average of the last states only 3. **measured
  here**, one run. The average mixes states that have the circuit for the
  last hop with states that do not yet (**hypothesis**), so on such a
  task both are read.
- **Nine stages of windows against six.** Six stages, windows from 128
  to 2,048 tokens then 32,768, each a sixth of the tokens, in place of
  nine doubling from 128 to 32,768, at 2.9M parameters: +0.025 bits per
  byte on hand-written texts, under one seed's noise of 0.032, for 9%
  less compute. **measured here**, one seed. So dropping the windows of
  4,096 to 16,384 does not show a gain at this size; it leans toward a
  loss. The reason to expect a gain was that a model this small uses
  little context past a few thousand tokens, so that tokens spent on long
  windows teach it less than short windows, whose updates mix more
  documents; this one run leans against it. **hypothesis**
- **A token that the context dictates is a small share of the loss.** At
  2.9M parameters, the tokens that the three tokens before them had
  always been followed by are 4.9% of the text and 0.7% of the loss;
  tokens whose context never appeared are 92.4% of the loss. **measured
  here**, one model. If long windows serve mostly to copy, removing them
  costs little at this size (**hypothesis**, Open).
- An average of a model's last checkpoints raises the mean benchmark score
  of a 430M model from 0.560 to 0.574. **published, one source**,
  **unchecked**. An average of weights that wander around one point
  removes part of the wandering, as a decay of the learning rate does, so
  the two may share their gain. **hypothesis**
- A learning rate held at its peak, then dropped in steps (to 31.6% after
  80% of the tokens and to 10% after 90%), ends as well as a cosine decay.
  A run can be extended by going on from a checkpoint taken before the
  first drop. **published, one source**, **unchecked**
- Optimizers that work on whole matrices reach a loss with fewer tokens
  than a well tuned AdamW, and their saving falls as the model grows: 1.4
  times fewer tokens at 130M, about 1.3 up to 520M, 1.1 at 1.2B.
  **published, agreed**, **unchecked**. Whether it keeps growing below
  130M is not measured.
- How well the baseline is tuned is a confound of every such comparison:
  against an AdamW whose learning rate alone was tuned, the saving looks
  up to 2 times. **published, one source**, **unchecked**
- One source finds a much larger saving: Muon reaching AdamW's quality
  with about 52% of the compute, about 1.9 times. The figures above and
  this one do not agree, and neither is preferred here. **published, one
  source**, **unchecked**. Doubt: 1.9 times is close to the saving
  against a weakly tuned AdamW, and that source's size, tokens and tuning
  of AdamW were not read. Reading them would say whether the two measure
  the same thing.
- NorMuon with cautious weight decay, where an entry decays only where its
  update and its weight have the same sign, lowers the loss of a 70M model
  from 3.250 to 3.125, 3.8% less, for about 3% more time. **published,
  one source**, **unchecked**. Doubt: what it is compared with was not
  read, so the gain cannot yet be given to NorMuon or to the cautious
  decay.
- Holding every weight matrix at a fixed norm while an optimizer on
  whole matrices updates it, with the rows of the input and output
  tables held at a fixed norm under Adam, removes the spikes of a
  training: on one 5.6B model, 63 spikes of the loss and 25 of the
  gradient's norm become 0 and 1. The source then trains with a batch
  2.7 times larger, which it gives to that stability. **published, one
  source**, **unchecked**. A weight held at a fixed norm has no weight
  decay to set, and the size of an update relative to its weight is the
  learning rate itself, so two settings become one. **proved**, from the
  constraint. That this is why it is stable, the relative update no
  longer drifting as the weights grow, is a **hypothesis**.
- A threshold for clipping the gradient at the activations can be set by
  a law of two variables, the model's size and the tokens it reads for
  each parameter, fitted on small models, in place of a search at each
  size. **published, one source**, **unchecked**; the law's form and its
  values were not read.
- When text is scarce, a weight decay tuned with the number of passes
  gains: 0.8 and 16 passes at 150M parameters on 200M tokens. How many
  passes, and the weight decay with them, are in
  [reading-scarce-text.md](reading-scarce-text.md), whose figures are
  checked. **published, one source**
- A model trained to fill masked tokens keeps learning from the same text
  for about 100 passes, where a model trained on the next token stops
  after about 4; with one pass the next-token model wins.
  **published, one source**, **unchecked**. Giving the next-token model
  16 orders of the same tokens nearly closes the gap, which points to the
  cause: each pass of masking asks new questions of the same text, while
  each pass of the next token asks the same ones again. The next token's
  inductive bias, that each token follows from the ones before it in one
  order, makes a single pass go further, and the same bias leaves less to
  learn from a second pass. **hypothesis**
- A loss that mixes the next token with masked tokens won a contest of
  small models on 10M and 100M words, on tests of grammar; its gain on
  the loss of the next token is not given. **published, one source**,
  **unchecked**. The winner and the baselines differ by more than the
  loss, a confound, so the gain is not the loss's alone.
- Predicting the model's own next state beside the next token leaves the
  loss of a 57M model unchanged for 12% to 50% more time. **published,
  one source**, **unchecked**
- Dropout, an order of the text from easy to hard, and losses built on
  linguistic rules do not help in the sources read. **published, agreed**,
  **unchecked**. In the contest that measured the last two, the score
  follows the compute spent, so a method's result there is confounded
  with its compute.
- Dropout's value may depend on how many times the text is read: it
  raises the loss at 160M and 1.4B in one source, and recovers part of
  the loss of T5 models reading their text 256 times in another
  ([reading-scarce-text.md](reading-scarce-text.md)). Dropout fights
  fitting the text itself, which few readings leave no time for, and it
  costs each update part of its signal. **hypothesis**: the two sources
  differ in their model, their loss and their size as well as in the
  readings. Doubt: how many times the first source reads its text was not
  read, and the hypothesis rests on it being few.
- Training windows cut from a stream of documents at any place almost
  never start on a document's first token, so a model trained only on
  them never learns to read a text that opens its context, the case
  every text it is given at use and every evaluation that reads a text
  from its start meet. A model can then score well on its validation
  windows and badly on texts read from their start: at 2.9M and 5.9M
  parameters with the first layer's values mixed into every later
  layer's, two of three seeds at 5.9M lose 0.20 and 0.24 bits per byte
  on hand-written texts read from their start, and one seed of five at
  2.9M loses 0.065, while the same weights read with another text before
  win 0.05 nats per token, and the validation loss matches the
  reference's. **measured here**, probes on 5 models. A plain model
  reads both ways within 0.03 nats. Why some changes are hurt and not
  others is a **hypothesis**: a change that gives every layer the first
  positions' values directly lets a token that never sat there in
  training reach every layer. The average of the last states, which is
  not a state the model passed through, is not the cause, a suspicion
  **refuted**: without it the break grew, from 0.06 to 0.13 bits per byte
  at 2.9M and to 0.81 at width 96. **measured here**, one seed each. Opening every
  training window with END ended the break at 2.9M: no seed of three
  loses to its reference, and a plain model moves by -0.014 over the
  same three seeds, within one run's spread. **measured here**, three
  seeds each.
- **A mean over languages can hide a break of one script.** In a run
  broken this way, of 2.9M parameters with the first layer's values in
  every later layer, the texts in Latin script lost 0.07 to 0.18 bits per
  byte while the texts in Arabic, Korean and Chinese gained 0.04 to 0.14,
  and the validation loss ended below the reference's. A surprising gap is
  read per language, and on texts read from their start. **measured
  here**, one seed.
- The opposite fails too: a model whose every training window opens on
  END leans on it, as on an attention sink, and a window that starts
  inside a text, as a reader gives it past the training windows' length,
  costs it far more than it costs a model that never read END first. On
  4,096 tokens read from token 32,768 of long texts, starting inside the
  text against starting on END: +1.80 nats per token at 5.9M parameters,
  +0.26 at 2.9M, and within 0.01 for the same models trained without END
  first. **measured here**, one seed at each size. The lean grows with
  the size, so a larger model is hurt more. Opening a share of the
  windows with END and the rest inside a text, drawn window by window,
  is meant to teach both places; that it does is a **hypothesis** until
  a model trained so reads both within the spread. On texts read from
  their start, half the windows opened by END puts the model between the
  two: 2.3054 bits per byte on hand-written texts at 2.9M parameters,
  against 2.3151 never opened by END and 2.2832 always. **measured
  here**, one seed each, so the gaps of 0.010 and 0.022 sit within about
  one and two seed spreads; the reading inside a text is not measured
  for it.

  *Doubt*, at a width of 96: opening every window with END also moved the
  held-out part by +0.0185 bits per byte, six times the 0.003 spread of
  three seeds, while the hand-written texts moved by -0.008. One seed.
  Whether this is the same lean, on held-out texts longer than a window,
  or the seed is not measured; two more seeds, and the held-out texts
  read by their position, would say.

- **Weighting the loss toward the tokens whose loss stands above a
  reference's (*Rho-1*, 2024, arXiv 2404.07965) needs a reference that
  knows something the model does not.** Its selection works because its
  reference was trained on text chosen for its quality, so the excess
  loss marks what that text teaches. A model's own average of recent
  weights follows the model within a few hundred updates, so its excess
  loss is mostly noise, for one more forward pass per update, about a
  third more compute. **hypothesis**, set aside without a trial; it
  predicts that a self-reference selects no better than chance, and that
  the method returns only with a reference trained on the kind of text
  the model is judged on.

- **A next-token loss at every layer, at full weight, costs a small model
  far more than it gives.** Read through the final norm and the tied head
  at each of the 10 layers before the last, each at the last layer's
  weight, it raised the bits per byte of hand-written texts by 0.41 (2.91
  against 2.50) and of held-out text by 0.45, at about 1M parameters,
  width 32, 11 layers and 100 tokens per parameter. **measured here**, one
  seed, a gap of 17 seed spreads. Mechanism, a **hypothesis**: the tied
  head reads every layer's state as a finished prediction, so every layer
  is pulled toward the vocabulary's directions and none keeps room for
  the intermediate features later layers build on; with a width of 32
  there is no spare room to hold both. Published early-exit training
  weighs the layers' losses lightly and finds the last layer level or
  slightly worse (*LayerSkip*, 2024, arXiv 2404.16710, from its
  abstract), so the harm grows with the weight given to early layers;
  the weight at which it vanishes is not measured.

- **Three parts of the recipe each do nothing visible at about 1M
  parameters and 100 tokens per parameter**, each removed from the
  reference once: In-Place TTT (+0.003 bits per byte on hand-written
  texts), NorMuon's row normalization (+0.004), weight decay only where
  it agrees with the update (+0.004), each predicted within ±0.02; and
  two cost something: the rate held constant with the last states
  averaged in place of the drops (+0.055, predicted +0.02 to +0.06), and
  one residual group in place of the reference's 22 (+0.031, predicted
  +0.01 to +0.05). **measured here**, one seed each, every gap under
  three seed spreads of a difference. None of the three saves enough
  footprint or compute for its removal to show on the cost-adjusted
  score, so their worth is not settled here and is left to sizes where
  their published gains were measured. Removing the learned residual mix
  (Attention Residuals) at half the depth (6 layers), with every layer's
  experts chosen by hash, costs 0.035 bits per byte (0.081 against the
  half depth's 0.046 over the reference), so two measures at 6 and 11
  layers agree on about 0.03. **measured here**, one seed each; the one at
  6 layers also changed the routers, a confound.

### Published methods not tried here, or tried only early

All **published, one source**, **unchecked**.

- *Token Superposition*: a first phase trains on bags of contiguous
  tokens, then training goes on token by token. Up to 2.5 times less
  pretraining time for the same loss on a mixture of experts of 10B
  parameters, 1B active. The bag's size, the phase's share and how the
  gain moves with the size were not read.
- *Future Summary Prediction*: an extra head, removed at use, predicts a
  summary of the next tokens, either their bag or the state of a model
  that reads in reverse (about twice the training compute). At 8B and 1T
  tokens it beats predicting several next tokens; at 3B predicting
  several next tokens is stronger on most tasks. Its bag is the same
  target as Token Superposition's: both gain by asking for the set of
  coming tokens and not their order, so they may be one mechanism used
  twice. **hypothesis**
- *Latent feedback* (the full-bandwidth transformer): the first layer
  also reads the top state of the token before. At 1B the gain over a
  plain transformer at equal tokens halves or more as the tokens double,
  from 200B to 400B: a gain of speed and not of floor, at several times
  the compute of one pass where all its passes run. No comparison at
  equal compute.
- *Weight Scale Rebalancing*: between paired matrices, scale is moved so
  that each shared direction keeps unit norm on one side. One set of
  settings then carries across sizes to 1.3B and matches a baseline tuned
  at each size.
- *MuonGS*: Muon without the part of each update that lies along the
  weights, and without decay: 7% to 15% fewer tokens for the same loss
  at 160M and 400M, extrapolated from a fitted curve. At about 1M
  parameters, 10% fewer tokens is worth under 0.01 bits per byte, under
  the spread of one seed, so only a larger model can test it.
- *Learning Less Is More*: the query and key matrices of the upper half of
  the layers trained at a quarter of the rate early on: 13% fewer tokens
  at 270M. The gain falls from 2.2% to 0.7% of perplexity at 0.7B and is
  mostly gone with gated feed-forward layers.
- *IMU-1*: its gains in sample efficiency come from normalized queries and
  keys, a normalized value residual, NorMuon and cautious weight decay.

## Evidence

All figures from published sources in this section are **unchecked**: they
were read through an automatic reader of the papers' pages. Each source
exists under the id or address given.

### Schedule and optimizer

- arXiv 2502.15938 (2025). At 111M and 200 tokens per parameter, 1.6% less
  loss with a decay to zero than to 10%; 0.77% at 610M and 20 tokens per
  parameter; worse at 2 tokens per parameter.
- arXiv 2509.02046 (2025). The best gain over a tuned AdamW: 1.4 times at
  130M, about 1.3 up to 520M, 1.1 at 1.2B. Tuning only the learning rate
  of a weak AdamW gives up to 2 times.
- arXiv 2505.02222 (2025). Muon needs 10% to 15% fewer tokens, from 100M.
- *Moonlight: Muon at scale* (2025, arXiv 2502.16982). Muon reaches
  AdamW's quality with about 52% of the compute. The size and the tokens
  of the comparison were not read. Against arXiv 2509.02046 and arXiv
  2505.02222 above, which find 1.1 to 1.4 times and 10% to 15%.
- *IMU-1* (2026, arXiv 2602.02522). At 70M, NorMuon with cautious weight
  decay lowers the loss from 3.250 to 3.125, for about 3% more time. The
  baseline it is compared with was not read.
- *Pretraining Beam 2* (2026, https://reflection.ai/blog/pretraining-beam2), a laboratory's account read through a summary and not word for
  word. MuonH, Muon's update with the norm constraint of *Fantastic
  Pretraining Optimizers and Where to Find Them II: Hyperball
  Optimization* (2026, arXiv 2606.16899, not read), on every matrix, the
  router's included; Adam with fixed row norms on the tables. It replaces
  AdamC. On a 5.6B model, spikes of the loss from 63 to 0 and of the
  gradient's norm from 25 to 1. Batch of 134M tokens against 50M. The
  clipping threshold comes from a law fitted across the size and the
  tokens for each parameter. No spread between seeds, and no loss at an
  equal batch.
- arXiv 2505.24788 (2025). No dropout gives a lower loss than dropout at
  160M and 1.4B.
- *IMU-1* (2026, arXiv 2602.02522). Averaging the last checkpoints of a
  430M model: mean benchmark score 0.560 without, 0.574 with. How many
  checkpoints it averages, and how far apart, was not read.
- *DeepSeek LLM* (2024, arXiv 2401.02954). The schedule by steps above
  gives final results that match cosine decay; *mHC* (2025, arXiv
  2512.24880) uses it too. The sizes and the gap were not read.

### Measures of our own

- The share of the loss on tokens the context dictates: a count over the
  held-out texts scored by a model of width 64 (cobaye family).

- The average and the last weights on chains of hops: 4,000 updates, seed
  1, three passes of the middle layers without the draw of their number.

- Schedules, averages and stages of windows: cobaye family, size 64
  (`data/orders/cobaye.json`, one RTX 5080 Laptop GPU), 2.9M parameters,
  107M tokens in 864 updates of 131,072 tokens, warm-up 4%, NorMuon on
  matrices and AdamW on vectors, an average of the last ten states, seeds
  195936478 (the family's seed), 1 and 2. In bits per byte on
  hand-written texts, steps at a peak of 0.032 give 2.3151, 2.2907 and
  2.3089 at the three seeds, and a straight fall from 0.064 gives 2.3026,
  2.2926 and 2.3174. The other schedules were measured at the family's
  seed, except the hold for half at 0.032, which against the steps gives
  -0.0107 and -0.0075 at seeds 1 and 2. The average over 20 states at 0.9
  in place of 10 at 0.8, steps at 0.032, gives +0.0063, +0.0031 and
  +0.0142 against the ten-state average at the same seed. The six stages
  of windows are row `64-short-lr3.2e-2`, at the family's seed.

- Cobaye family at sizes 64 and 96 with the value residual: 12 French
  hand-written texts read three ways by plain forward. The model of size 64 at seed 2 reads them bare
  at 5.003 nats per token against its reference's 5.048, after END at
  5.827 against 5.082, and after another text and END at 4.861 against
  4.908; size 96 at the family's seed reads them after another text and
  END at 4.303 against 4.359, while the battery, which opens every text
  with END, gives it 0.24 bits per byte more than its reference on 707
  hand-written texts.
- Cobaye family at sizes 64 and 96 with every training window opened
  by END: the 23 fixed depot texts longer than 32,768 tokens, 4,096 tokens from token
  32,768, nats per token starting inside the text and on END: size 96
  with END first 6.430 and 4.632, without 4.635 and 4.645; size 64 with
  5.331 and 5.070, without 5.110 and 5.119.

### Scarce text

- arXiv 2509.14786 (2025). 200M tokens, 150M to 1.4B parameters. The best
  weight decay is 0.8 at 150M; the best number of passes 16
  ([reading-scarce-text.md](reading-scarce-text.md)).
- arXiv 2507.15857 (2025). 7M to 2.5B parameters, 25M to 100M tokens. On
  100M tokens trained long: loss 3.55 for the masked model against 3.71.
  With one pass: 10.65 against 7.07. Giving the next-token model 16
  orders of the tokens nearly closes the gap.

### Other losses

- *GPT or BERT: why not both?* (2024, arXiv 2410.24159), with the contest's
  report (arXiv 2412.05149). 30M on 10M words: 81.2 on a grammar test
  against 69.8 for the contest's best baseline; 119M on 100M words: 86.1
  against 69.2. The baselines differ by more than the loss.
- arXiv 2511.05963 (2025). Predicting the model's own next state beside
  the next token, 57M: the same loss, 12% to 50% more time.
- The contest's reports (arXiv 2504.08165, arXiv 2412.05149). An order of
  the text from easy to hard mostly failed; methods built on linguistic
  rules lost; the score follows the compute spent.
- *Efficient Pre-Training with Token Superposition* (2026, arXiv
  2605.06546), abstract only: a mixture of experts of 10B parameters, 1B
  active; also evaluated at 270M and 600M and validated at 3B.
- *Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries*
  (2025, revised 2026, arXiv 2510.14751), sections 1 to 3 not read. At 8B
  and 1T tokens, against multi-token prediction: ARC-Easy 76.6% against
  73.6%, GSM8K 70.5% against 67.8%.
- The full-bandwidth transformer (2026, arXiv 2608.08888): 75% of the
  updates with one pass, 22% two, 3% three. At 1B the mean gain falls from
  about 4.3 to 4.8 points at 200B tokens to 1.1 to 2.4 at 400B.
- *Weight Scale Rebalancing: Transferable Training Recipes for
  Transformers* (arXiv 2611.32866), up to 1.3B.
- MuonGS (2026, arXiv 2610.37647), read from a note on it.
- *Learning Less Is More: Premature Upper-Layer Attention Specialization
  Hurts Language Model Pretraining* (2026, arXiv 2605.10504).
- *IMU-1: Sample-Efficient Pre-training of Small Language Models* (2026,
  arXiv 2602.02522).

- **A loss at every layer** (cobaye `32-t100-layerloss`, order `0316`,
  seed 0, against order `0309`; RTX 5080 Laptop; its commit in the model
  folder's provenance): hand-written texts 2.9115 against 2.5047, held-out
  2.262 against 1.810, end of text 2.861 against 2.768. The head is read
  11 times per token in training.

- The removals are cobaye `32-t100-nottt`, `-muon`, `-plaindecay`,
  `-constant` and `-oneresidual`, orders `0317` to `0321`, one seed each,
  each against the 2.5047 bits per byte of order `0309` on hand-written
  texts.

- The screen of the methods that lose early (cobaye rows
  `128-c5-lr016-*`, width 128, parametrization complete, rate 0.016, 35.7M
  tokens, one seed each): the reference reads 2.959, 2.928 and 2.945 bits
  per byte on hand-written texts at seeds 0 to 2.
- Predicted against the reference before the screen and then found, in
  bits per byte: Token Superposition predicted +0.02, found +0.22;
  rebalancing predicted within 0.02, found +0.23; MuonGS within 0.02,
  found +0.04; latent feedback -0.015, found +0.06; branches -0.03, found
  +0.07; Future Summary Prediction +0.01, found +0.42; latent steps -0.03,
  found +0.13; multi-gate residuals within 0.02, found -0.41; a Poisson
  start of attention -0.015, found -0.40; delta layers -0.005, found
  -0.38; multipliers -0.01, found -0.27.
- END at a width of 96: cobaye order `0144` against order `0036`, at the
  family's seed.

## Open

- **The decay to zero at 20 tokens per parameter under 100M.** The source
  measures it at 200 and at 2, with opposite signs, and it gains at 37
  here. If its gain comes from removing the wandering of the last
  updates, it changes sign somewhere between 2 and 20 tokens per
  parameter at every size, and a measure of one size at 2, 5, 10 and 20
  would place that point.
- **How long to hold the peak before the fall to zero.** Half the updates
  leans better than none and than 80% at 2.9M (Answer), on one to three
  seeds; holds of a quarter and of half, at five seeds each, would
  place the best hold and show whether half beats steps beyond the
  spread.
- **Whether an average of the last weights gains after a decay to zero.**
  At one seed each, it gains nothing visible after either decay at 2.9M
  (Answer); a gain smaller than one seed's noise of 0.032
  stays possible, and only more seeds, or a size with a smaller spread,
  would show it.
- **Whether a fall to zero or a held peak still beats the steps as the
  model widens.** A straight fall from twice the best peak of the steps
  ends level with them at 2.9M (mean gap -0.0007 over three seeds), and a
  peak held for half the run then falling ends 0.011 under them. Neither
  is measured at a width of 96 or 128. A measure trains the three schedules
  there, each at its best peak, on three seeds.
- **Momentum, warm-up and Adam's second-moment decay at few updates**, at
  about 3M parameters and 860 updates, on three seeds: a momentum of 0.9 and of 0.98
  against 0.95 for NorMuon; a warm-up of 1% and of 10% of the updates
  against 4%, where the hypothesis (Answer) predicts no loss at 1% and a
  loss of up to 0.015 bits per byte at 10%; and a second-moment decay of
  0.99 against 0.95 for the tables and norms. One source finds 0.99 best
  below about 200M parameters (*Resolving Discrepancies in Compute-Optimal
  Scaling*, 2024, arXiv 2406.19146, **published, one source**,
  **unchecked**). Hypothesis: a longer memory of the second moment
  steadies the tables' rare rows.
- **Schedule-free optimization** (2024, arXiv 2405.15668, abstract only,
  **unchecked**): the model read at any point of a run is a mix of the
  averaged and the current weights, so no end of the run is set in
  advance. Its published results put it level with a hold-then-fall
  schedule, so the expected gain is under one seed's spread at about 3M
  parameters (**hypothesis**). Not measured here.
- **Width in training only.** Each matrix trained as a product of two with
  a wider inner width, multiplied back into one for use (*ExpandNets*,
  arXiv 1811.10495, **unchecked**): the same footprint, about four times
  the layers' training compute. The published gains are on image models
  trained with SGD. An optimizer that orthogonalizes each update may
  remove the acceleration a product gives, so the predicted gain is within
  the seed spread (**hypothesis**).
- **Whether a long pretraining loses plasticity**, the ability to go on
  learning, in its own loss. One source finds that weight decay keeps a
  model able to adapt after pretraining (*Weight Decay Improves Language
  Model Plasticity*, 2026, arXiv 2602.11137, abstract only,
  **unchecked**); it does not measure the pretraining loss. It cannot be
  seen on short runs.
- **A denoising objective on windows of text** (*Language Denoising
  Objectives Extend the Value of Limited Data*, arXiv 2612.16107,
  **unchecked**) is meant to gain where the text is read several times. At
  5 tokens per parameter nothing repeats, so that regime cannot measure
  it. A measure needs a corpus read several times, at 20 tokens per parameter or
  more, with and without denoising.
- **The weight of a loss at every layer below which it stops harming**, at
  about 1M parameters: the loss at weights of 0.03, 0.1 and 0.3 against
  none. The layers' matrices move alike in the model without it, so no
  layer looks short of signal, and the measure is of low priority.
- **One stage of windows, at both extremes**: all the tokens at windows of
  2,048, and all at 32,768, against the nine stages. **hypothesis**: the
  short one ends within 0.03 bits per byte for several times less training
  compute, since the tokens the context dictates are a small share of the
  loss (Answer).
- **The saving of optimizers on whole matrices below 130M.** It falls from
  1.4 to 1.1 between 130M and 1.2B; one order under 30M trained with each,
  each tuned, would say whether it keeps growing as the model shrinks.
- **Weights held at a fixed norm, against weight decay.** One order
  trained both ways, twice each, at one batch: the loss, and the number
  of spikes. Then the largest batch each still trains at. If the
  hypothesis above holds, the fixed norm keeps its loss as the batch
  grows where weight decay loses it, and its best learning rate moves
  less from one size to the next, which a second size would show.
- **Settings given by a law of the size and the tokens for each
  parameter.** Any setting searched again at each size is a candidate:
  fitted on three sizes, the law is tested on a fourth held out of the
  fit ([predicting-a-larger-model.md](predicting-a-larger-model.md)).
- **Masked tokens in the loss, at 1B tokens and more.** The sources train
  on 100M words at most. A measure trains one order with and without a
  share of masked tokens and compares the loss of the next token and the
  copying test of `wpt eval`.
- **Many passes over less text against one pass over more**, at an equal
  number of updates, under 100M parameters: the measure is written in
  [reading-scarce-text.md](reading-scarce-text.md).
- **How many stages of growing windows, and their shares of the tokens.**
  No source read measures the number of stages or their shares: DeepSeek-V4
  names its window lengths (4K, 16K, 64K, 1M) and states no tokens per
  stage. A measure trains the same models, under 30M parameters, on the
  same tokens in two ways: nine stages of windows doubling from 128 to
  32,768 tokens, each an equal share of the tokens, against three stages
  (2,048, 8,192 and 32,768 tokens). It compares the bits per byte on one
  held-out text read in windows of 32,768 tokens, and the copying test.
  A gap larger than the spread between two runs at every size, of one
  sign, closes the question for these sizes. One point is measured: six
  stages in place of nine at 2.9M, one seed, +0.025, not shown (Answer).
- **Rebalancing at another width.** More tokens per parameter, the test
  of the other methods that lose early (Answer), does not test it. It needs
  another: a width twice the tuned one, run at the tuned width's
  rate, with and without it.
