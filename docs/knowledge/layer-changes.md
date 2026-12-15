# Which changes to a layer lower the loss at an equal number of parameters?

This file asks one question: which changes to the attention, to the
feed-forward part or to the paths between layers make a small model better
without adding parameters, and which are shown only on large models.

## Answer

Few changes are measured under 200M parameters, and one is measured there
by two sources.

### Measured early in training, at 5 tokens per parameter

In a model of 7M parameters outside its tables that reads 5 tokens per
parameter, far from trained (validation loss 5.2 nats at its end), four
changes lower the loss on texts outside the corpus by far more than the
spread between seeds (0.015 bits per byte). **measured here**, one seed
each, two more seeds queued; whether the gains last once the model is
trained is open.

- Multi-gate residuals over 4 streams, in place of paths from every
  earlier layer: -0.41 bits per byte; a second seed ends at the same
  validation loss (4.116 against 4.096). At 100 tokens per parameter,
  at a width of 32, it gains nothing (2.5043 against 2.5047): a gain of
  **speed**, which fades as training goes on. **measured here**, one
  run at each length.
- Window attention started from Poisson kernels, so each head starts by
  weighting near tokens most: -0.40.
- Two of the window layers made Gated DeltaNets: -0.38. At 100 tokens per
  parameter the same change gains nothing (+0.004), and at a width of 96
  its lead of 0.34 nats at update 192 ended level: for this change the
  gain is one of **speed**, which fades as training goes on.
  **measured here**, one run at each length.
- Learnable multipliers per row and column of each matrix: -0.27.

A mechanism for the speed, common to the first three: early in training
the loss falls first through the statistics of the few tokens before
each place. A part that starts biased toward near tokens (Poisson
kernels), that carries a running summary of the past (a state-keeping
layer), or that lets each sublayer's output reach the output without
being averaged with every other (gated streams) finds those statistics
in fewer updates than attention that starts near uniform over its
window. Such a bias moves how fast the loss falls, not its floor.
**hypothesis**; it predicts that the gains fade at many tokens per
parameter, which Open says how to test.

What the gains share, from the trials that followed. **measured here**:

- They hold on fresh seeds: multi-gate, Poisson and delta each gain 0.39
  to 0.46 on two more seeds, at the same width and tokens per parameter.
- They do not add: the three together gain 0.445, no more than
  multi-gate alone (0.455 and 0.464 on its seeds), and loglinear
  attention on top changes nothing (0.42). One run each. Changes that
  all speed early learning through the same path share one gain.
- A fifth change of how a position reads others, Parallax's probe on
  each pair's attention weight, gains the same (0.39), while eight
  changes of the optimizer, the objective or the schedule all lose.
- Part of it is the windows' growth. The reference's validation loss
  rises when its windows pass 1,024 tokens (stage 5 of 9) while its
  training loss still falls, and the same reference kept to windows of
  1,024 at most gains 0.16, a third of the winners' gain. Confound: that
  run is scored with 1,024 tokens of context at most.
- At a width of 256, same tokens per parameter, four times the updates,
  the reference has no such rise. Whether the gain is one of updates
  (it fades as their number grows, at any width) or of small width is
  open; a run at width 256 is queued.

Each part's own reason, from its construction:

- **Poisson start.** With rotary positions and normalized queries and
  keys, attention that scores by position alone starts at a saddle, where
  the gradient toward any positional pattern is zero, so heads find
  "look k tokens back" only after the content has pushed them off it.
  Biases set so that head h scores a key Δ tokens back as a Poisson
  kernel τ_h / (τ_h² + Δ²), τ_h from 1 token to the window, start every
  head on a distinct lookback. **proved** for the saddle, from the
  construction (arXiv 2612.12933); the size of the speed-up it buys is
  **measured here**, one seed.
- **Multi-gate residuals.** The embedding stays a stream of its own, and
  each later sublayer overwrites a stream only through a gate that starts
  near 0.05; the output head starts by averaging the streams. So the
  token's own identity reaches the output almost undiluted from the first
  update, where paths that weight every earlier sublayer near 1/L give it
  a share near 1/L. The statistics of the next token given the current
  one, the first a model learns, are then one linear map away.
  **hypothesis**; it predicts the largest gain at the first updates and
  on the loss of frequent pairs of tokens.

### How to compare gains across sizes

- A change worth a fixed factor k in parameters, the same at every size,
  lowers a loss that follows L(N) = E + A·N^(−α) by A·N^(−α)·(1 − k^(−α))
  at N parameters. Its gain in nats then shrinks as the model grows, at
  the speed of the loss that training can still remove. **proved**,
  derived in the Evidence. So a gain in nats that falls with the size does
  not by itself show that a change matters less on large models; a gain
  given as parameters or tokens saved can be compared across sizes.

### Measured under 200M

- Adding the values of the first layer's attention to the values of every
  later layer lowers the loss by 0.013 to 0.034 at 70M to 82M parameters.
  At 82M it reaches the same loss with 16% fewer parameters, and at 468M
  with 20% fewer tokens. **published, agreed**, two sources, **unchecked**
- Only the first layer's values help: values carried from later layers
  add nothing or hurt, and one set of values shared by every layer loses.
  **published, one source**, **unchecked**
- A mechanism for it: the first layer's values are a few operations away
  from the token embeddings, so they give every later attention the
  tokens' identity directly, which the path through the layers has mixed
  by then. **hypothesis**; Open says what would test it.
- Layers that keep a state from token to token, in place of attention, do
  not beat attention at an equal number of parameters in any source read
  under 200M. Mixed with attention they gain from 300M. **published,
  agreed**, **unchecked**
- A model with no feed-forward part loses 0.02 nats at an equal number of
  parameters from 6M to 87M, for twice the compute per token, and recalls
  fewer facts. **published, one source**, **unchecked**
- Matrices of low rank, or matrices that share their numbers, lose to
  whole matrices at an equal number of parameters. **published, agreed**,
  **unchecked**. A mixture of experts inside each matrix is worth 5.3
  times the compute of a whole one, from 120K to 76M parameters.
  **published, one source**, **unchecked**. Doubt: at 60M a matrix written as a sparse one plus one of
  low rank comes within 0.3% of the whole model's perplexity with 24%
  fewer parameters, which may be a win at equal parameters; a whole model
  of 44M on the same tokens would settle it. At 130M it is 6.9% behind
  with 28% fewer, so its cost grows with the size from 60M to 130M.
- A matrix of d by d written as a product of rank r holds 2·d·r numbers,
  so it saves parameters only when r is under d/2. **proved**, by
  counting

- At 4.7M parameters, 11 layers and windows of attention of a few hundred
  tokens beside layers that read chosen earlier tokens, moving 3 or 4 of
  the 5 layers that read far into layers that read near changes bits per
  byte by under 0.006, inside a fiftieth of what one size step gains: the
  balance of near and far reading is not where such a model is short.
  **measured here**, one run of each (cobaye 96 on 214M tokens, seed
  195936478, branch hill-climb, commit 3696a70925: 2.0693 and 2.0716
  bits per byte on the hand-written texts against 2.0746)

### Measured here at 2.9M parameters

At 2.9M parameters, width 64, 37 tokens per parameter, a tied table of
256 entries per dimension of width and the best rate of
[learning-rate.md](learning-rate.md), where one seed shows a gap only past
about 0.032 bits per byte on hand-written texts and three seeds past
about 0.019:

- **The first layer's values in every later layer lean toward a gain,
  not shown.** With every training window opening on the end-of-text
  token, they lower bits per byte on hand-written texts by 0.054, 0.003
  and 0.053 at three seeds, a mean of 0.037 with a standard error of
  0.017 (2.2 errors), about a quarter of what one step of size gives;
  held-out 0.030, error 0.014. **measured here**, three seeds. The
  seed that gains nothing also lost without that fix, so its failure
  follows the seed and not chance. Its validation loss led by 0.14 at
  update 480 of 864, as at a good seed, then lost the lead while the
  rate fell (0.027 at the end, against 0.135 kept at a good seed), and
  its learned mixing weights ended like the good seeds'. Mechanism of
  that failure, a **hypothesis**: the mixed values make a direction that
  the falling rate does not hold from some starts or orders of data.
  Without the fix, the same change broke on texts read from their
  start at some seeds ([training-recipe.md](training-recipe.md)).
- **A convolution over the last 4 tokens** before every attention and
  every feed-forward part (Canon layers), paid for by a slightly
  narrower shared expert: -0.009. **measured here**, one seed, not
  shown.
- **The heads.** One head of 64 in place of one of 128: +0.012; the
  same with the parameters saved spent on two more layers: -0.010; two
  heads of 64 in place of one of 128: -0.030 then +0.036 at a second
  seed, a mean of +0.003. **measured here**, one or two seeds, none
  shown. So at this width neither the head's width nor the number of
  heads is where the model is short; the width of the table is
  ([width-and-vocabulary.md](width-and-vocabulary.md)).
- **The token-after-next loss, removed** (weight 0.3, then 0.1 for the
  last fifth, set to 0, the block kept so the footprint stays): -0.006.
  **measured here**, one seed, not shown. The published threshold
  under which predicting further tokens hurts lies between 0.3B and
  1.3B (below); at 2.9M its harm, if any, is under one seed's noise.
- **A soft cap on the output scores**, each score z read as
  15·tanh(z/15): -0.004 over three seeds (-0.011, +0.002, -0.004).
  **measured here**, three seeds, not shown.
- **A second exact attention layer** choosing the tokens the next
  sparse layers read, two groups of one exact and two sparse layers in
  place of one exact and five sparse: +0.002 over three seeds, error
  0.015, after a first seed at -0.024. **measured here**, three seeds;
  no gain. A poor choice by the one exact layer is not where the model
  is short.

Every change here that alters what a layer computes stays within the
spread. Of the two that give a layer something already computed, the
first layer's values lean toward a gain and the convolution over recent
tokens stays within noise. That neither supports nor refutes the
working assumption below: the noise is too large to rank them.

### State-keeping layers against attention

- A state-keeping layer holds a state of fixed size whatever the length
  of the text, while attention keeps the keys and values of every earlier
  token. Its cost per token stays the same as the text grows, where
  attention's grows with the length, and its state holds a fixed number of
  bits, so it cannot recall exactly more of the context than that state
  holds. Its inductive bias, what it assumes of the data, is that what
  matters is recent or can be summed up in a fixed size. **proved**, by
  counting
- From 400M, state-keeping layers alone have a lower perplexity than
  attention alone, in two sources: 10.70 against 11.14 at 421M, and 16.42
  against 18.53. **published, agreed**, **unchecked**
- The best mix is 3 to 6 state-keeping layers for one of attention, at
  340M and 1.3B. **published, one source**, **unchecked**
- Two of a small model's layers that read a window of 128 tokens, made
  Gated DeltaNets (a matrix state per head that reads every earlier
  token at a fixed cost), change nothing visible at about 1M parameters,
  width 32 and 100 tokens per parameter: hand-written texts +0.004 bits
  per byte, cost-adjusted +0.001, against a prediction of -0.01 to
  -0.04. **measured here**, one seed. It agrees with the published floor
  of about 300M for such hybrids. Mechanism, a **hypothesis**: the
  state's capacity to recall beyond the window shows only when the loss
  is bound by what the context holds, and a model this small is bound by
  what its weights hold.
- At 4.7M parameters of usage footprint, width 96, the same change (two
  of four window layers made Gated DeltaNets) leads early and how far its
  lead lasts follows the tokens read: at 46 tokens per footprint
  parameter it led by 0.34 nats of validation loss after an eighth of
  training and ended level (+0.003); at 92 it still led by 0.032 nats at
  its end. **measured here**, one run at each length; the bits per byte
  of neither were read, both runs failing after training in the
  generation cache. A lead that grows with the tokens is the opposite
  of faster learning alone, which fades as the data term shrinks
  ([size-and-tokens.md](size-and-tokens.md)), so the state may lower
  the ceiling once the model has read enough. **hypothesis**, to test
  with bits per byte at two lengths and several seeds.

### Measured on larger models only

- Paths from every earlier layer to each layer, weighted for each
  position, lower the perplexity by 7.8% at 405M for 0.23% more
  parameters. Fixed weights alone give 2.1%, so three quarters of the gain
  comes from weights that change with the position. Nothing under 400M.
  **published, one source**, **unchecked**
- Such paths add little compute, but each of their operations reads
  memory. Layer l reads l
  earlier outputs of width d for each token, so L layers read about
  L²·d/2 numbers per token and do one multiply-add per number read, while
  the layers' matrices do about 12·L·d² multiply-adds. The share of
  compute is about L/(24·d), and the arithmetic intensity of the paths,
  the operations per byte read, stays near one whatever the batch.
  **proved**, by counting. That this low intensity is why they run 4% to
  16% slower and take 20% to 30% more memory is a **hypothesis**: the
  slowdown should grow with the depth over the width.
- Each layer reading every earlier sublayer's output through a softmax
  over depth (Attention Residuals) scores slightly above Manifold-
  Constrained Hyper-Connections (mHC) from 194M to 528M active parameters;
  its grouped form, which reads sums of consecutive groups, matches mHC.
  **published, one source**, **unchecked**. Doubt: the scores were not
  read, so the gap cannot be weighed against the spread between seeds.
- Removing from the attention's output the part along the token's own
  value gains more the larger the model, from 0.26 point at 0.7B to 1.36
  at 2.7B. **published, one source**, **unchecked**. Doubt: the Evidence
  read from the source says the gain shrinks with the model, against its
  own figures; the source's text would settle it.
- Predicting several tokens from one position hurts at 0.3B and helps
  from 1.3B; the threshold lies between. **published, one source**,
  **unchecked**
- The same weights run on P changed copies of the input act as more
  parameters, a number that grows with the logarithm of P, for P times the
  compute: each doubling of P adds the same gain and costs twice the
  compute. Nothing under 0.5B. **published, one source**, **unchecked**
- Learned pause tokens in the training text gain on 6 tests of 9 at 130M
  and 8 of 9 at 1B. **published, one source**, **unchecked**
- A head that drafts several tokens by running one layer again for each
  further token loses quality past the number of steps it was trained
  at, when each step starts from the step before alone. Three changes
  keep it over hundreds of steps: every step starts again from the
  model's final state, the step before is added through a learned
  projection, and the attention reads keys and values fixed at the first
  step. Trained at two steps, it writes 30% to 50% faster with little
  loss of accepted drafts. **published, one source**, **unchecked**.
  Whether a draft changes what is written is in
  [speculative-decoding.md](speculative-decoding.md).
- Normalizing every vector of a model to one length (nGPT) reaches its
  loss in 4 to 20 times fewer updates, each 60% to 80% slower, so in 2.2
  to 12.5 times less time, at 0.5B and 1B. **published, one source**,
  **unchecked**; the time is **proved**, by dividing the two
- Several residual streams whose vectors are held at one length: four
  streams, each token's vector in each kept at a fixed L2 norm, every
  layer reading a learned mix of the four and writing back as a
  rotation. It is given as worth 1.20 to 1.25 times the compute at every
  size of its source's ladder, for under 0.1% more parameters, and it
  replaces both a scaling of each layer's output by the depth and a
  normalization on both sides of each layer. In the model it replaces,
  the stream's norm grows about 100 times from the first layer to the
  last; here it stays at one through 60 layers. **published, one
  source**, **unchecked**. Doubt: no spread between seeds, and the sizes
  of the ladder were not read beyond one of 5.6B. A mechanism: a stream
  whose norm grows with the depth makes each later layer's write a
  smaller share of what the next one reads, so late layers change the
  stream little; a fixed norm keeps every layer's write the same share.
  **hypothesis**, ours. It predicts a gain that grows with the depth.
- A gated feed-forward part whose gate and whose other branch are each
  passed through a scaled tanh, so that neither grows without bound,
  removes the extreme values that the product of two unbounded branches
  can give. Its source adopts it for what those values cost when the
  weights and activations are stored in few bits, and gives no gain in
  loss. **published, one source**, **unchecked**
- A convolution over the last 4 tokens before the attention and before the
  feed-forward part gives 2 to 4 times deeper reasoning on built tasks for
  under 0.5% more parameters. **published, one source**, **unchecked**.
  Doubt: the same source's runs on text move by 2% to 4% between seeds, so
  a gain on text of that size is not shown.
- Attention that subtracts two maps of attention scores (Differential
  Transformer) lowers the loss by 0.025 at 1.4B. Nothing under 830M.
  **published, one source**, **unchecked**

### The working assumption

- The changes that pay at small sizes are those that give a layer
  something already computed, such as the first layer's values, the
  earlier layers' outputs or the last few tokens, and not those that
  change what a layer computes. **hypothesis**
- In the one source that measures both at 70M, the first layer's values
  lower the loss by 0.013 and a gate after the attention, which changes
  what the layer computes, by 0.002. **published, one source**,
  **unchecked**

## Evidence

All figures from published sources in this section are **unchecked**: they
were read through an automatic reader of the papers' pages. Each source
exists under the id or address given.

### Measured under 200M

- *Value Residual Learning* (2024, arXiv 2410.17897). 82M to 468M, about
  20B tokens. At 82M with 8 layers: loss 2.739 to 2.705. The same loss
  with 16.1% fewer parameters, or with 20.3% fewer tokens at 468M. Only
  the first layer's values help; values from later layers add nothing or
  hurt. Sharing one set of values between all layers loses.
- arXiv 2602.02522 (2026). At 70M: 0.013 less loss with the first layer's
  values, 0.002 with a gate after the attention.
- arXiv 2607.18363 (2026). 6M to 87M. No feed-forward part: 0.02 nats
  worse at equal parameters, about twice the compute per token, and worse
  recall of facts.
- *Hymba* (2024, arXiv 2411.13676). Attention and a state-keeping layer
  side by side. At 300M and 100B tokens: perplexity 28.5 against 30.0. A
  model of 125M exists with no comparison at that size.
- *RWKV-7* (2025, arXiv 2503.14456). 0.1B: a mean score of 50.5 against
  51.0 for a model of attention of 135M trained on other text. Confound:
  the two models differ in parameters and in training text as well as in
  their layers.

### Measures of our own at 2.9M parameters

Cobaye family at size 64 (`data/orders/cobaye.json`, branch
`hill-climb`, 2026-12-04 and 05): width 64, 11 layers, one query head of
128, 32 routed experts with 4 per token, tied table of 16,384 entries,
107M tokens, peak rate 0.032 held then dropped in steps, against
`64-lr3.2e-2` at the same seed; one seed shows a gap past about 0.032
at this rate ([run-to-run-spread.md](run-to-run-spread.md)).

- `64-vres-lr3.2e-2`, ResFormer's learnable form (two weights per layer
  starting at 0.5), every training window opening on END (commit
  `54ee0b6c22`): 2.2300, 2.2535 and 2.2805 bits per byte on hand-written
  texts at seeds 195936478, 1 and 2, against 2.2832, 2.3075 and 2.2836.
  The validation loss's lead at seed 2: 0.14 at update 480, 0.08 at
  656, 0.027 at 816; at the first seed 0.17 and 0.135 at the end.
- Gaps on hand-written texts at the first seed: `64-canon-lr3.2e-2`
  -0.0093 (shared width 62 to pay for 5,632 parameters);
  `64-head64-lr3.2e-2` +0.0117; `64-head64-deep-lr3.2e-2` -0.0099;
  `64-h2x64-lr3.2e-2` -0.0296, then +0.0357 at seed 1;
  `64-nomtp-lr3.2e-2` -0.0058. `64-cap15-lr3.2e-2` at three seeds:
  -0.0109, +0.0023, -0.0043. `64-groups2-lr3.2e-2` at three seeds:
  -0.0242, +0.0293, +0.0005 (shared width 60, a small confound).

### Measured on larger models only

- *MUDDFormer* (2025, arXiv 2502.12170). 405M, 7B tokens: perplexity 11.68
  to 10.77; fixed weights alone 11.44. 0.23% more parameters, 4% to 16%
  slower, 20% to 30% more memory. Sparse paths lose.
- *Attention Residuals* (2026, arXiv 2603.15031). 194M to 528M active
  parameters: the full form slightly above *mHC* (2025, arXiv 2512.24880),
  the grouped form equal to it. The scores and the token budget were not
  read.
- arXiv 2512.17351 (2025). A convolution over 4 tokens before the
  attention and before the feed-forward part: 2 to 4 times deeper
  reasoning on built tasks for under 0.5% more parameters. Its runs on text
  move by 2% to 4% between seeds.
- arXiv 2603.09078 (2026). Removing from the attention's output the part
  along the token's own value: +0.26 point at 0.7B, +1.03 at 1.3B, +1.36 at
  2.7B. The gain shrinks with the model, as read; the figures grow.
- *Samba* (2024, arXiv 2406.07522). 421M, 20B tokens: perplexity 10.06
  for state-keeping layers with attention over a short window, 11.14 for
  attention alone, 10.70 for state-keeping layers alone.
- arXiv 2507.06457 (2025). 340M and 1.3B. The best mix is 3 to 6
  state-keeping layers for one of attention.
- Gated DeltaNet in window layers 2 and 5 (cobaye `32-t100-delta2`,
  order `0322`, one seed): +0.004 bits per byte on hand-written texts
  against `0309`'s 2.5047, cost-adjusted +0.001. Its
  first two evaluations failed on the layer's state, which could not be
  undone after a timed pass nor kept per row when rows differ in length.
- Gated DeltaNet in window layers 2 and 5 at width 96 (cobaye
  `96-delta2`, `cobaye-0248`, 214M tokens, and `96x4-delta2`,
  `cobaye-0252`, 428M tokens, seed 195936478, branch hill-climb):
  validation loss 3.1896 against the reference's 3.1862 at the last
  update of the first, after 4.944 against 5.282 at update 192; 3.0176
  against 3.0491 at the last update of the second. Four DeltaNet layers
  (`96-delta4`) were stopped before they could be read.
- *Gated Delta Networks* (2024, arXiv 2412.06464). From 400M: perplexity
  16.42 against 18.53 for attention.
- *nGPT* (2024, arXiv 2410.01131). 0.5B and 1B: 4 to 20 times fewer
  updates, each 60% to 80% slower. 4/1.8 = 2.2 and 20/1.6 = 12.5.
- *Differential Transformer* (2024, arXiv 2410.05258). 1.4B: loss 3.087 to
  3.062. Nothing under 830M.

- *Pretraining Beam 2* (2026, https://reflection.ai/blog/pretraining-beam2), a laboratory's account read through a summary and not word for
  word. 839B parameters, 39B active for a token, 60 layers, 37 tokens
  read for each parameter. Four residual streams of fixed L2 norm, named
  an adaptation of *mHC* (2025, arXiv 2512.24880) after *nGPT* (2024,
  arXiv 2410.01131), written back in 32-bit floats: 20% to 25% of
  compute across its ladder for under 0.1% more parameters. The stream's
  norm in the model before it goes from about 2 to about 200 across the
  layers. The feed-forward part caps its gate and its other branch with
  a scaled tanh, in place of SwiGLU, for storing in few bits.

### Matrices of fewer numbers

- arXiv 2410.02117 (2024). 120K to 76M parameters. The matrices that scale
  best share no number and have full rank; a mixture of experts inside
  each matrix is worth 5.3 times the compute of a dense one.
- *SLTrain* (2024, arXiv 2406.02214). A matrix written as a sparse one plus
  one of low rank. 60M on 1.1B tokens: perplexity 34.15 with 44M
  parameters against 34.06 with 58M. 130M on 2.2B: 26.04 with 97M against
  24.36 with 134M.
- arXiv 2406.06248 (2024). Matrices built as products of smaller ones lose
  to dense ones.

### More than one token at a time

- *Better and Faster Large Language Models via Multi-token Prediction*
  (2024, arXiv 2404.19737). Worse than next-token training at 0.3B, better
  from 1.3B.
- *ParScale* (2025, arXiv 2505.10475). The same weights run on P changed
  copies of the input act like the logarithm of P times the parameters,
  for P times the compute: +1.6 point with 8 copies at 0.5B. Nothing under
  0.5B.
- *Think before you speak* (2023, arXiv 2310.02226). Learned pause tokens
  placed in the training text: better on 6 tests of 9 at 130M, 8 of 9 at
  1B.

- *Pretraining Beam 2* (2026, https://reflection.ai/blog/pretraining-beam2). A drafting head of one layer run once for each token drafted,
  trained at two steps with the cross-entropy on the first and a total
  variation loss toward the model's own distribution: 30% to 50% faster
  writing, little loss of accepted drafts over hundreds of steps.

### Derivations

- A gain worth a factor k in parameters. The changed model behaves as a
  model of k·N parameters, so its loss is E + A·(k·N)^(−α), and the gain is
  A·N^(−α)·(1 − k^(−α)). The bracket does not depend on N, so the gain falls
  with N as A·N^(−α) does.
- Paths from every earlier layer. Layer l mixes l vectors of width d per
  token: l·d numbers read and l·d multiply-adds. Summed over L layers,
  about L²·d/2 of each. The attention's and feed-forward part's matrices
  hold about 12·d² numbers per layer, one multiply-add each per token, so
  12·L·d² in all; the ratio is L/(24·d). A matrix's numbers are read once
  per batch and used for every token in it, so its intensity grows with
  the batch, while the earlier outputs are different for every token and
  are used once.

- Screen of 13/12 (cobaye rows `128-c5-lr016-*`, width 128, parametrization
  complete, rate 0.016, 35.7M tokens, one seed each, commits 75e6f289ec
  and e1f146fdb8, branch hill-climb): hand-written texts 2.531
  (multigate), 2.541 (poissonstart), 2.567 (delta), 2.683 (multipliers)
  against the base's 2.959, 2.928 and 2.945 at seeds 0 to 2.

## Open

- **The first layer's values, with what a model already carries between
  layers.** A measure trains one order with and without them, twice each
  with different seeds, and compares the loss; at 2.9M three seeds lean
  toward a gain at 2.2 errors (Answer), so two more seeds there, and
  three at the next sizes, would show it or not. If the mechanism above
  holds, the gain grows with the depth and shrinks when the input and
  output share one table, and it is largest on a test of copying.
- **Paths from every earlier layer, under 100M.** The same measure with
  weighted paths, beside the time per update.
- **State-keeping layers in place of the layers that read a short
  window**, at an equal number of parameters, with the copying test of
  `wpt eval` beside the loss: the sources find such layers weaker at
  recalling what the context states.
- The share of a small model's parameters that should go to attention and
  to the feed-forward part: no controlled measure found near 100M.
- **Residual streams of fixed norm, in a shallow model.** The mechanism
  above predicts a gain that grows with the depth, so little in a model
  of few layers. A measure trains one order with and without them at two
  depths, twice each, and reads beside the loss the stream's norm at
  each layer of the model without them: a norm that already stays flat
  there predicts no gain. If the source's constant multiplier holds
  instead, the gain is the same at both depths.
- **Fixed-norm streams beside paths from every earlier layer.** Both
  change what a layer reads of the layers before it. Whether their gains
  add is an interaction nothing read measures: one order with neither,
  each alone, and both.
- **Why the gain of removing the token's own value grows with the size**,
  unlike the gains that a fixed factor of parameters gives: nothing in
  this file explains it.
- **Speed or ceiling, for the changes that gain early.** Each of the four
  changes above, at 100 tokens per parameter against a reference with its
  seeds: a gain that stays past the spread lowers the floor; one that
  fades is a gain of speed, which still pays for the models that read few
  tokens per parameter. Queued at width 32 (`32-t100-*`) on 14/12.
- **Whether the early gains add.** One order with the changes that keep
  a gain, together, against each alone.
