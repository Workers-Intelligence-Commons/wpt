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
each, and on two more seeds below. The three also trained at 100 tokens
per parameter gain nothing there (gains of speed), and how they move with
width is open.

- Multi-gate residuals over 4 streams, in place of paths from every
  earlier layer: -0.41 bits per byte; a second seed ends at the same
  validation loss (4.116 against 4.096). At 100 tokens per parameter,
  at a width of 32, it gains nothing (2.5043 against 2.5047): a gain of
  **speed**, which fades as training goes on. **measured here**, one
  run at each length.
- Window attention started from Poisson kernels, so each head starts by
  weighting near tokens most: -0.40. At 100 tokens per parameter, width
  32: 2.5141 against 2.5047, no gain. Predicted to keep a gain there,
  found none: breaking a saddle at the start is itself a matter of speed.
  **measured here**, one run.
- Two of the window layers made Gated DeltaNets: -0.38. At 100 tokens per
  parameter the same change gains nothing (+0.004), and at a width of 96
  its lead of 0.34 nats at update 192 ended level: for this change the
  gain is one of **speed**, which fades as training goes on.
  **measured here**, one run at each length.
- Learnable multipliers per row and column of each matrix: -0.27. It rests
  on one run at this length, with no repeat on another seed. At 100 tokens
  per parameter, width 32, it leans worse (2.5409 against 2.5047, +0.036,
  inside the noise of one run). **measured here**, one run at each length.
  Published as about 1.1 to 1.2 points of mean benchmark score over a
  tuned 0.5B model, under Adam and Muon alike (*Learnable Multipliers*,
  2026, arXiv 2601.04890). **published, one source**, **unchecked**

A mechanism for the speed, common to the first three: early in training
the loss falls first through the statistics of the few tokens before
each place. A part that starts biased toward near tokens (Poisson
kernels), that carries a running summary of the past (a state-keeping
layer), or that lets each sublayer's output reach the output without
being averaged with every other (gated streams) finds those statistics
in fewer updates than attention that starts near uniform over its
window. Such a bias moves how fast the loss falls, not its floor.
**hypothesis**; it predicts that the gains fade at many tokens per
parameter, as the runs at 100 tokens per parameter found.

What the gains share. **measured here**:

- They hold on fresh seeds: multi-gate, Poisson and delta each gain 0.39
  to 0.46 on two more seeds, at the same width and tokens per parameter.
- They do not add: the three together gain 0.445, no more than
  multi-gate alone (0.455 and 0.464 on its seeds), and loglinear
  attention on top changes nothing (0.42). One run each. Changes that
  all speed early learning through the same path share one gain.
- A log-linear (hierarchical) Gated DeltaNet in the same two window
  layers gains what the flat one gains: 2.587 bits per byte against 2.536
  to 2.573 (arXiv 2506.04761, bilateral form arXiv 2611.18974). Here the
  hierarchy adds nothing over a flat state; its published gain is recall
  far back in long texts, which this measure hardly weighs. One run; not
  tested at many tokens per parameter.
- A fifth change of how a position reads others, Parallax's probe on each
  pair's attention weight, gains the same (0.39). The changes of the
  optimizer, the objective or the schedule tried at the same setting all
  lost, as did State Space Attention in the window layers (0.03 to 0.07
  worse, one run).
- Part of it is the windows' growth. The reference's validation loss rises
  when its windows pass 1,024 tokens (stage 5 of 9) while its training
  loss still falls, and the same reference kept to windows of 1,024 at
  most gains 0.16, a third of the winners' gain. Confound: that run is
  scored with 1,024 tokens of context at most. The rise repeats on a
  second training of the reference at later code (validation loss 5.5802
  at update 128 in both, then the same rise at stage 5), so it belongs to
  the model and not to one build. **measured here**, two runs.
- At a width of 256, same tokens per parameter, four times the updates,
  the reference has no such rise. Whether the gain is one of updates (it
  fades as their number grows, at any width) or of small width is open. At
  width 256 multi-gate gains 0.040 on the written texts and 0.038 on the
  held-out texts, against two reference seeds 0.009 apart: a tenth of the
  gain at width 128, and real; it does not choose between the two
  readings, since width and updates both changed. **measured here**, one
  seed. At 20 tokens per parameter the same change gains 0.32 at width 64
  and 0.017 at width 128 ([storage-and-flow.md](storage-and-flow.md)).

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

### Measured early in training, at 20 tokens per parameter

Five changes crossed in one half factorial of 16 points at about 1M
parameters outside the tables (width 64), 20 tokens per parameter, in a
training of 288 updates whose plain reference stalls when windows reach
2,048 tokens. Gaps are main effects in bits per byte, on hand-written
texts and then on held-out texts; negative is better. **measured here**,
one seed per point. All of them are readings at the stage where windows
grow, so of speed in a very short training; no ceiling is measured.

- **A forget gate inside attention** (each query head can lower what
  tokens already passed weigh; *Forgetting Transformer*, arXiv
  2503.02130): -0.265 and -0.270, the largest effect. Its inductive bias
  is that what was read can go stale. Mechanism, a **hypothesis**: it
  lets attention stop reading stale tokens as windows lengthen. At width
  128 the gain is gone: +0.041 and +0.058, of which only +0.002 and
  +0.006 without Softpick, the rest an interaction with it
  ([storage-and-flow.md](storage-and-flow.md)). The wider reference does
  not stall when windows grow, so the gain at width 64 may repair that
  stall.
- **A learned probe that corrects each pair's attention weight**
  (Parallax, arXiv 2605.29157): -0.057 and -0.093, for about 1.8 times
  the training compute. Its gain and the forget gate's do not fully add
  (interaction +0.03 to +0.04), so they act in part on the same limit.
  At width 128: +0.011 and +0.012, the gain gone.
- **Softpick** in place of the softmax (rectified weights that may sum to
  less than 1, so a head can read nothing; arXiv 2504.20966): +0.052 and
  +0.036, worse, where its published audit finds a gain under 0.5% at
  1.2B (below). At width 128: +0.029 and +0.042, but a gain of 0.010
  without the forget gate; the two together cost 0.08 to 0.11. Why is
  not measured; its sign may change with the size or the length of
  training, a **hypothesis**.
- **Each token mixing 7 activations in the feed-forward part** by sigmoid
  gates (Mixture of Activations, arXiv 2605.26647), for 0.4% to 0.8% more
  parameters outside the tables: +0.006 and +0.011, nothing. Predicted a
  gain of 0.01 to 0.04 at the smaller width, found none. At width 128
  -0.003 and -0.005, still about nothing.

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
  Confound: in a model whose layers already read the embedding through
  learned weights over earlier layers (Attention Residuals), part of what
  these values give may already be there, so gains published on plain
  residual stacks need not carry. **hypothesis**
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

- At 4.7M of usage footprint, 11 layers and windows of attention of a few
  hundred tokens beside layers that read chosen earlier tokens, moving 3
  or 4 of the 5 layers that read far into layers that read near changes
  bits per byte by under 0.006, inside a fiftieth of what one size step
  gains: the balance of near and far reading is not where such a model is
  short. **measured here**, one run of each

### Measured here at 2.9M parameters

At 2.9M parameters, width 64, 37 tokens per parameter, a tied table of
256 entries per dimension of width and the best rate of
[learning-rate.md](learning-rate.md), where one seed shows a gap only past
about 0.032 bits per byte on hand-written texts and three seeds past
about 0.019:

- **The first layer's values in every later layer lean toward a gain, not
  shown.** With every training window opening on the end-of-text token,
  they lower bits per byte on hand-written texts by 0.054, 0.003 and 0.053
  at three seeds, a mean of 0.037 with a standard error of 0.017 (2.2
  errors), about a quarter of what one step of size gives; held-out 0.030,
  error 0.014. **measured here**, three seeds. The seed that gains nothing
  also lost without that opening token, so its failure follows the seed
  and not chance. Its validation loss led by 0.14 at update 480 of 864, as
  at a good seed, then lost the lead while the rate fell (0.027 at the
  end, against 0.135 kept at a good seed), and its learned mixing weights
  ended like the good seeds'. Mechanism of that failure, a **hypothesis**:
  the mixed values make a direction that the falling rate does not hold
  from some starts or orders of data. Without that opening token, the same
  change broke on texts read from their start at some seeds
  ([training-recipe.md](training-recipe.md)).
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
- At 4.7M parameters of usage footprint, width 96, the same change (two of
  four window layers made Gated DeltaNets) leads early and how far its
  lead lasts follows the tokens read: at 46 tokens per footprint parameter
  it led by 0.34 nats of validation loss after an eighth of training and
  ended level (+0.003); at 92 it still led by 0.032 nats at its end.
  **measured here**, one run at each length, on validation loss alone:
  neither has bits per byte. A lead that grows with the tokens is the
  opposite of faster learning alone, which fades as the data term shrinks
  ([size-and-tokens.md](size-and-tokens.md)), so the state may lower the
  ceiling once the model has read enough. **hypothesis**, to test with
  bits per byte at two lengths and several seeds.
- Small models released in 2026 take the same shape: Gated DeltaNet
  beside attention, about 4 to 1, from 275M to 2.7B (Olmicro), and gated
  delta with gated attention (the small Qwen3.5). **published**,
  **unchecked**. It agrees with the floor of about 300M.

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
- Multi-gate residuals (*Multi-Gate Residuals*, 2026, arXiv 2605.23259)
  over 8 streams lower the validation loss by 0.036 to 0.042 nats against
  plain residual paths from 0.12B to 0.77B, and by 0.004 to 0.006 against
  full Attention Residuals, on about 10B tokens. No seeds are given, so
  the second gap is not weighed. **published, one source**, **unchecked**
- Of 20 changes of architecture published since 2021, audited at 1.2B
  and 3B under equal compute, only Softpick and QK-norm lower the
  validation loss at 1.2B, each by under 0.5%, about 0.01 nats. On the
  downstream score only Softpick and HybridNorm pass, and HybridNorm
  diverges at 3B. **published, one source**; that no other change lowers
  the loss is **unchecked**. So a change of how attention or a layer
  computes rarely moves the loss by more than a 3-seed verdict can tell
  at these sizes. **hypothesis**
- Each token's last-layer state fed back as an extra position after it, a
  latent thought that attention can read again, trained in parallel
  (PonderLM-2, arXiv 2509.23184): +4.3 points of zero-shot score at 410M
  and +4.4 at 1.4B at equal parameters. A router that gives each token
  from none to several such steps spends compute on the hard tokens
  (arXiv 2602.08220): at 1.4B, 53.1 against 47.7 for the plain model, at
  3.4 times its training compute, above PonderLM-2's 52.3 at under half
  PonderLM-2's compute. **published, one source** each, **unchecked**. No
  comparison of losses at equal compute was read. Three such steps for
  every token lost 0.13 bits per byte at 7M parameters and 5 tokens per
  parameter (**measured here**, one run, at about 8 times the compute).
- A learned probe on each pair's attention weight (Parallax, 2026, arXiv
  2605.29157) costs about twice the attention's operations and the same
  memory at generation. At 0.6B (78.6B tokens) and 1.7B (157.2B), under
  Muon, LAMBADA perplexity goes from 22.15 to 18.56 and from 13.07 to
  10.80, WikiText from 23.43 to 22.25 and from 18.11 to 17.08; a plain
  model given the same compute does not close the gap; under AdamW the
  gain is negligible or absent. **published, one source**, **unchecked**.
  Doubt: like attention that subtracts two maps, it changes the weights
  over every pair, which may answer only the noise of a full softmax,
  noise that layers reading a chosen subset of tokens already cut. The
  gain measured here at 7M, in a model with such layers, is early in
  training; its value at many tokens per parameter would settle it.
  **hypothesis**
- Removing from the attention's output the part along the token's own
  value gains more the larger the model, from 0.26 point at 0.7B to 1.36
  at 2.7B. **published, one source**, **unchecked**. Doubt: the source, as
  read, says the gain shrinks with the model, against its own figures; the
  source's text would settle it.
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
  Transformer) lowers the loss by 0.025 at 1.4B, and is given as reaching
  the same loss with about 62% of the parameters from 830M to 13B, a
  constant factor. Nothing under 830M. **published, one source**,
  **unchecked**. It answers the noise of one softmax over every earlier
  token; a model whose later layers attend only to a chosen set already
  cuts that noise, so the gain published on full attention may not carry.
  **hypothesis**
- Each token mixing several activation functions in its feed-forward
  part by sigmoid gates, a gain of expressivity at nearly no parameter
  (Mixture of Activations, arXiv 2605.26647), lowers the loss at the end
  of training from 0.12B parameters up. **published, one source**.
  Measured here it changes nothing at about 1M parameters outside the
  tables, so a gain, if it holds, starts between the two. **hypothesis**

### The working assumption

- The changes that pay at small sizes are those that give a layer
  something already computed, such as the first layer's values, the
  earlier layers' outputs or the last few tokens, and not those that
  change what a layer computes. **hypothesis**
  Doubt: the forget gate and Parallax change what a layer computes and
  gain at about 1M and 7M parameters. Both gains are measured early in a
  very short training, so they bear on speed; whether either lowers the
  ceiling would settle it.
- In the one source that measures both at 70M, the first layer's values
  lower the loss by 0.013 and a gate after the attention, which changes
  what the layer computes, by 0.002. **published, one source**,
  **unchecked**
- **Value Residual Learning (`value_residual`) degrades a 26-layer
  hybrid that already uses Full Attention Residuals and Gated
  DeltaNet.** At 60.5M body parameters and 20 tokens per parameter
  (windows 128 to 4,096, `seed 0`), mixing layer 1's attention values
  into all later non-DeltaNet attention layers (`256-26l-4k-c20-vres`)
  worsens every metric against the identical 26-layer anchor:
  validation loss +0.0136 nats (2.3604 vs 2.3468), held-out +0.0062
  bpb (0.9837 vs 0.9775), fixed depot +0.0078 bpb (1.3606 vs 1.3528),
  fixed written +0.0092 bpb (1.6651 vs 1.6559), `distant_fact` 10.5 vs
  11.7 of 12 (41% vs 81% at level 12), `said_once_recall` 3.0 vs 4.8,
  `contradiction` 3.1 vs 3.6, `hidden_keys` 2.3 vs 2.6, and
  `language_fidelity` 0.7 vs 1.5. **measured here**, one seed
  (`seed 0`, commit `d50ae1a7e1`). **hypothesis**: Full Attention
  Residuals (52 groups) already give every layer direct learned access
  to the embedding and first layer's representations, so a separate
  value-mixing skip across alternating Gated DeltaNet and attention
  layers adds interference rather than recovering lost token identity.
- **Linear Depth Memory (LDM) replaces the growing depth cache of
  Attention Residuals with a fixed-size associative matrix along depth.**
  Maintaining a residual stream $x_l$ alongside a grouped linear memory
  $M_l \in \mathbb{R}^{G \times D_v \times D_k}$ updated sequentially
  from sublayer outputs $v_l = \delta_l$ via either the online delta rule
  (`LDM-Delta`, retaining 91-93% of the gain with no covariance matrix)
  or exact Sherman-Morrison recursive least squares (`LDM-RLS`, $\alpha=1$)
  keeps per-layer depth state constant in depth and matches or beats both
  Full and Block Attention Residuals at 400M (50B tokens) and 1.5B (100B
  tokens, ~1.09x token efficiency over Block AttnRes and ~1.22x over
  PreLN). Fixed forgetting ($\lambda=1$) and fixed write weight ($\omega=1$)
  match or beat learned gates in ablation (*Depth Memory*, 2026, arXiv
  2610.18809). **published, one source**.
- **Measured here at 20 tokens per parameter (width 256, 26-layer hybrid
  with Gated DeltaNet and In-Place TTT, windows 128 to 4,096): Linear
  Depth Memory slightly beats Full Attention Residuals while Block
  Attention Residuals (8 groups) loses sharply.** Against Full Attention
  Residuals (`residual_groups=52`):
  - **Block Attention Residuals** (`residual_groups=8`) degrades
    validation loss by +0.051 to +0.057 nats across every stage (2.9251
    vs 2.8712 at update 4,618; 2.8089 vs 2.7522 at 5,376; 2.7841 at
    6,156, worse even than a 26-layer model without Gated DeltaNet or
    TTT at 2.7683). **measured here**, one seed (`seed 0`). Grouping
    depth residuals into 8 blocks loses too much depth resolution in a
    26-layer hybrid where attention, Gated DeltaNet and MoE sublayers
    alternate.
  - **Linear Depth Memory** beats Full Attention Residuals slightly in
    both delta-rule (`ldm-delta`, -0.0070 nats at update 4,618 in Wave
    1: 2.8642 vs 2.8712; 2.7484 at 5,120) and exact Sherman-Morrison
    RLS forms (`ldm-rls`, -0.0046 nats at 4,618: 2.8666), with the
    simpler delta-rule form ahead of RLS. Re-tested in Wave 3 with its
    fused forward/backward Triton kernel (`depth_memory_kernels.py`,
    commit `ef2d2b991d`, `WPT_REPEAT=0`, `seed 0`, up to budget stop at
    update 8,595), `ldm-delta` cuts wall-time overhead from ~2x to +39%
    (still forced to 4 micro-passes of 32k tokens on 80 GiB by per-layer
    depth-memory activations), trails Full Attention Residuals by
    +0.004 to +0.011 nats on shorter windows (stages 1 to 4, 128 to
    1,024 tokens), and crosses ahead on long windows (stages 5 and 6,
    2,048 and 4,096 tokens: -0.0051 to -0.0079 nats from update 7,168
    to 8,448, reaching 2.3681 vs 2.3746 at 8,448). **measured here**,
    one seed (`seed 0`, two builds); the gain remains near one
    inter-seed spread (0.0075 nats) while paying +39% wall-clock time.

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
- *Olmicro* (Ai2), the small *Qwen3.5* models and *Gemma 4* E2B (2026,
  releases, read in summaries): the first two mix Gated DeltaNet and
  attention; the last keeps per-layer embeddings off the accelerator.
- *RWKV-7* (2025, arXiv 2503.14456). 0.1B: a mean score of 50.5 against
  51.0 for a model of attention of 135M trained on other text. Confound:
  the two models differ in parameters and in training text as well as in
  their layers.

### Measures of our own at 2.9M parameters

Cobaye family at size 64 (`data/orders/cobaye.json`): width 64, 11 layers,
one query head of 128, 32 routed experts with 4 per token, tied table of
16,384 entries, 107M tokens, peak rate 0.032 held then dropped in steps,
against `64-lr3.2e-2` at the same seed; one seed shows a gap past about
0.032 at this rate ([run-to-run-spread.md](run-to-run-spread.md)).

- `64-vres-lr3.2e-2`, ResFormer's learnable form (two weights per layer
  starting at 0.5), every training window opening on END: 2.2300, 2.2535 and 2.2805 bits per byte on hand-written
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

### Near and far reading at 4.7M of usage footprint

- Cobaye 96 on 214M tokens, seed 195936478: with 3 or 4 of the far-reading
  layers made near-reading ones, 2.0693 and 2.0716 bits per byte on the
  hand-written texts, against 2.0746.

### Measured at 20 tokens per parameter (width 256, 26-layer hybrid, commit `d93789601f`)

- `cobaye:256-26l-4k-c20*` (60.50M body parameters, vocab 16,384,
  windows 128 to 4,096, `seed 0`, A100-80GB-SXM, commit `d93789601f`,
  one run each; compared at matched updates before budget caps). Full
  Attention Residuals anchor (`256-26l-4k-c20`, `residual_groups=52`):
  val loss 3.4650 at 1,540, 3.0813 at 3,080, 2.8712 at 4,618, 2.7522 at
  5,376. `ldm-delta` (`depth_memory="delta"`): 3.4629 at 1,540, 3.0760
  at 3,080, 2.8642 at 4,618, 2.7484 at 5,120 (~2x slower, 4
  micro-passes). `ldm-rls` (`depth_memory="rls"`): 3.4618 at 1,540,
  3.0787 at 3,080, 2.8666 at 4,618. Block Attention Residuals (`blk8`,
  `residual_groups=8`): 3.5159 at 1,540, 3.1352 at 3,080, 2.9251 at
  4,618, 2.8089 at 5,376, 2.7841 at 6,156.
- Wave-3 `cobaye:256-26l-4k-c20` layer trials (60.5M body, 1.21B
  tokens, windows 128 to 4,096, `seed 195936478`, A100-80GB-SXM,
  `WPT_DRAFTER=0`, `WPT_REPEAT=0`): `256-26l-4k-c20-vres`
  (`value_residual=True`, skipping `delta_layers`, commit `d50ae1a7e1`)
  finished in 12,483 s (13% faster than Wave-2 `Ancre A` thanks to
  `WPT_REPEAT=0` and the Triton `solve_unit_lower` kernel) with val
  loss 3.4691 at 1,540, 3.0867 at 3,080, 2.8771 at 4,618, 2.7416 at
  6,156, 2.4958 at 7,694, and final 2.3604 at 9,232 (vs 2.3468 for the
  anchor), held-out 0.9837 ± 0.0197 bpb, fixed depot 1.3606 ± 0.0319
  bpb, fixed written 1.6651 ± 0.0154 bpb, `distant_fact` 10.5 ± 0.2
  (90%, 41% at level 12, written 88%), `said_once_recall` 3.0 ± 0.4,
  `contradiction` 3.1 ± 0.2, `hidden_keys` 2.3 ± 0.4, and
  `language_fidelity` 0.7 ± 0.1. `256-26l-4k-c20-ldm-delta` with its
  fused Triton kernel (`depth_memory_kernels.py`, commit `ef2d2b991d`,
  32,768 tokens/pass) reached val loss 3.4763 at 1,540, 3.0872 at
  3,080, 2.8761 at 4,618, 2.7448 at 5,632, 2.6091 at 7,168 (vs 2.6142
  anchor), 2.4769 at 7,694 (vs 2.4832), 2.3985 at 8,192 (vs 2.4064),
  and 2.3681 at 8,448 (vs 2.3746) before stopping at its budget cap on
  update 8,595 (18,165 s at 8,448 vs 12,988 s anchor, +39.9%).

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
- Gated DeltaNet in window layers 2 and 5 (cobaye `32-t100-delta2`, order
  `0322`, one seed): +0.004 bits per byte on hand-written texts against
  `0309`'s 2.5047, cost-adjusted +0.001. Generating with such a layer asks
  more of a cache than attention's keys and values do: its state must be
  saved to undo a pass, such as one run only to time it, and kept per row
  when the rows of a batch differ in length.
- Gated DeltaNet in window layers 2 and 5 at width 96 (cobaye `96-delta2`,
  `cobaye-0248`, 214M tokens, and `96x4-delta2`, `cobaye-0252`, 428M
  tokens, seed 195936478): validation loss 3.1896 against the reference's
  3.1862 at the last update of the first, after 4.944 against 5.282 at
  update 192; 3.0176 against 3.0491 at the last update of the second.
- *Gated Delta Networks* (2024, arXiv 2412.06464). From 400M: perplexity
  16.42 against 18.53 for attention.
- *nGPT* (2024, arXiv 2410.01131). 0.5B and 1B: 4 to 20 times fewer
  updates, each 60% to 80% slower. 4/1.8 = 2.2 and 20/1.6 = 12.5.
- *Differential Transformer* (2024, arXiv 2410.05258). 1.4B: loss 3.087 to
  3.062. Nothing under 830M.
- A 2026 audit, arXiv 2605.20798: 20 changes of architecture published
  since 2021, retrained at 1.2B and 3B parameters under equal compute.
  Its table at 1.2B: validation loss 2.4890 for the baseline, 2.4814
  with Softpick, 2.4771 with QK-norm. Only Softpick and HybridNorm pass
  on the downstream score, and HybridNorm diverges at 3B on all
  three of its seeds. Read in parts.
- Mixture of Activations (2026, arXiv 2605.26647): a lower terminal loss
  than tuned baselines, on dense models and mixtures of experts from
  0.12B to 2B parameters. Its abstract read in summary.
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

- The changes at 5 tokens per parameter (cobaye rows `128-c5-lr016-*`,
  width 128, parametrization complete, rate 0.016, 35.7M tokens, one seed
  each): hand-written texts 2.531 (multigate), 2.541 (poissonstart), 2.567
  (delta), 2.683 (multipliers) against the base's 2.959, 2.928 and 2.945
  at seeds 0 to 2. At seeds 1 and 2: multi-gate 2.504 and 2.495, Poisson
  2.529 and 2.546, delta 2.536 and 2.573. Beside them: log-linear 2.587,
  Parallax 2.566, State Space Attention 2.992, three latent steps 3.093,
  the reference kept to windows of 1,024 at most 2.803. The reference
  trained again (`128-c5-lr016-r2`) repeats its curve over every update it
  reached.
- The same changes at width 32 and 100 tokens per parameter (cobaye rows
  `32-t100-multigate`, `-poissonstart`, `-multipliers`, one seed each,
  against order `0309` and its seeds): 2.5043, 2.5141 and 2.5409 bits per
  byte on hand-written texts against 2.5047.
- The half factorial at 20 tokens per parameter (cobaye rows
  `64-c20-lr008-fABCDE`, a 2^(5-1) design of resolution V, one seed each, three commits whose numerics differ like a seed):
  A Parallax, B Softpick, C forget gate, D mixed activations, E rarer half
  of the table's rows at a quarter of the width. Error of a main effect
  about 0.011, from three seeds of the reference. The four points that
  ended at width 128 (against one reference seed):
  from 0.03 below to 0.11 above it.
- *Depth Memory: Linear Associative Memory along Depth* (2026, arXiv
  2610.18809, directly audited): 400M on 50B FineWeb-Edu tokens ($H=32$,
  $G=16$, $D_k=8$, $\alpha=1$) reaches 20.70 Lambada PPL and 50.46 avg
  acc vs Block AttnRes 20.86 / 50.61 and Full AttnRes 21.46 / 49.98;
  1.5B on 100B tokens ($H=64$) saves ~9% tokens over Block AttnRes and
  ~22% over PreLN; `LDM-Delta` (no $P_l$) keeps 91-93% of `LDM-RLS`'s
  gain.

## Open

- **The first layer's values, with what a model already carries between
  layers.** A measure trains one order with and without them, twice each
  with different seeds, and compares the loss; at 2.9M three seeds lean
  toward a gain at 2.2 errors (Answer), so two more seeds there, and
  three at the next sizes, would show it or not. A decisive test takes
  three seeds no earlier choice used, predicted 0.035 bits per byte lower,
  and refuted above -0.015 or if more than one seed in three fails. It
  would also say whether the seed that lost its lead is one in three or a
  rare draw. If the mechanism above holds, the gain grows with the depth
  and shrinks when the input and output share one table, and it is largest
  on a test of copying.
- **The first layer's values at 4.7M of usage footprint and above**, every
  window opening on the end-of-text token: predicted within 0.02 of the
  loss curve of the size, three seeds at two widths. Whether a seed fails
  there too is not known. On half the tokens (order
  `cobaye:96h-vres-lr3.2e-2`), the prediction is within 0.02 bits per byte
  of that curve, not measured.
- **Whether the first layer's values move the best learning rate, and
  whether they add** with a second exact attention layer. Their gain was
  read at one rate only. A trial reads it at half and twice that rate, and
  beside two groups of exact and sparse layers; predicted additive, and
  refuted if both together gain less than the values alone.
- **Paths from every earlier layer, under 100M.** The same measure with
  weighted paths, beside the time per update.
- **State-keeping layers in place of the layers that read a short
  window**, at an equal number of parameters, with the copying test of
  `wpt eval` beside the loss: the sources find such layers weaker at
  recalling what the context states.
- **All four window layers made Gated DeltaNets, against two.** Predicted
  about level for four (the window's exact reading of nearby tokens is
  lost) against a small gain for two. It says whether a window layer's
  exact local reading is worth more than reaching every earlier token.
  Four layers (`96-delta4`) have no result.
- **The Gated DeltaNet where its capacity can show**: bits per byte at two
  lengths of training and several seeds, at equal footprint. Its second
  version (*Gated DeltaNet-2*, and *Flash-GDN2*, arXiv 2612.14177, on its
  stability and kernels, unchecked) is worth building only where the first
  one gains.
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
- **Linear Depth Memory (`ldm-delta`) activation footprint and second
  seed.** Even with its fused forward/backward Triton kernel
  (`depth_memory_kernels.py`), `ldm-delta` stays +39% slower than Full
  Attention Residuals on 80 GiB because per-layer depth-memory
  activations halve the micro-batch size (32k vs 64k tokens), while its
  long-window edge (-0.0065 to -0.0079 nats at 2k and 4k up to update
  8,595) stays near one inter-seed spread (0.0075 nats). Worth a full
  two-seed test only if activation recomputation or checkpointing inside
  `DepthMemory` closes the +39% speed gap.
- **Why the gain of removing the token's own value grows with the size**,
  unlike the gains that a fixed factor of parameters gives: nothing in
  this file explains it.
- **Speed or ceiling, for the forget gate and Parallax.** The early
  winners also trained at 100 tokens per parameter were gains of speed
  (Answer). The forget gate and Parallax are not measured there: the same
  test at 100 tokens per parameter would tell, against a reference that
  does not stall when windows grow.
- **Whether their gains fall with width or with the smaller reference's
  stall.** From width 64 to 128 at 20 tokens per parameter the forget
  gate's and Parallax's gains vanish, as predicted, but the wider
  reference also trains 4 times the updates and does not stall; the
  smaller width trained as long would separate the two
  ([storage-and-flow.md](storage-and-flow.md)).
- **Changes over every pair's weight beside sparse attention** (attention
  that subtracts two maps, Parallax): whether layers that read a chosen
  subset already cut the noise they answer. A trial for the difference of
  maps compares, at equal query width and footprint, one pair of heads
  with and two plain heads without it, which isolates the difference from
  the change of heads; four heads in two pairs against one wide head are
  the second reading. Never read under 830M.
- **Queries and keys that also read the token's own row of the table.**
  Matching an earlier occurrence of a token needs its identity, which a
  few layers mix into the stream; the first layer's values give it back
  for what is read, and this would give it for where to look. Products
  starting at zero make the model start as the plain one. Where the heads
  are twice as wide as the stream it costs about 5% more parameters (4.8%
  at width 64, heads of 128, by counting). Predicted: about 0.015 bits per
  byte, under what one seed shows, gained on copying and on text read
  beyond 128 tokens of context and little on the first 16 tokens; refuted
  if the gain is spread evenly or absent on copying. Not measured.
  **hypothesis**
- **Head shapes beyond width 64.** One head of 128 against two of 64 was
  read at width 64 only; at widths 96 and 128, where one head of 128 is as
  wide as the model or wider, it is not measured.
- **Spending compute where tokens are hard**: each layer's parts run for
  only part of the tokens, the compute saved spent on width or depth
  (Mixture-of-Depths, arXiv 2404.02258), judged at equal compute. Not
  measured here. Latent steps given per token are the same idea for extra
  positions, also to be compared at equal compute. **hypothesis**
- **Each matrix trained as a product of two** with an inner width four
  times larger, multiplied back into one for use (linear
  over-parameterization, *ExpandNets*, arXiv 1811.10495): the same
  footprint for about 4 times the layers' training compute. Its published
  gains are on image models under plain gradient descent; an optimizer
  that orthogonalizes each update may remove the acceleration a product
  gives, so predicted within the spread between seeds. Not measured.
  **hypothesis**
- **The audited small gains together** (Softpick, squared ReLU in the
  experts, a normalization on both sides of each layer) as one change:
  predicted 0.01 to 0.03 bits per byte lower; under 0.02 would say the
  published effects do not reach models of a few million parameters.
  Softpick alone lost 0.05 at width 64.
- **Which new parts can be stacked at once.** Eight stacked from the start
  (scale rebalancing, row and column multipliers, multi-gate residuals,
  future-summary prediction, latent steps, Poisson start, latent feedback,
  MuonGS) diverged (loss 60, then not a number), which says nothing of any
  one of them. One fault of the stack is known: latent feedback was paid
  for and ignored by the latent steps. A combination is worth training
  only of parts that each still gain at the length it targets.
- **Whether shallow routed experts starve in a small model.** In a sparse
  mixture of experts, attention that starts at the positional saddle passes
  the first layers' experts single tokens and they stop learning; starting
  it from Poisson kernels reaches the loss of step 20,000 with 39% fewer
  tokens at 5B, 8 of 512 experts per token (*Poisson-Kernel Attention
  Initialization*, arXiv 2612.12933, **published, one source**,
  **unchecked**). With routed experts in every layer, their weights, use
  and attention distance on a trained model would tell
  (`scripts/expert_starvation.py`; [expert-load.md](expert-load.md)): per layer, each routed expert's
  weight norm over its norm at the start (starving experts fall below
  1), the share of routed choices each expert receives over a few texts
  (experts never chosen, the largest share over the even share k/n, and
  the effective number exp(entropy)/n), and the attention's mean distance
  in tokens between a query and the keys it reads, weighed by its
  attention, with the sink's share left apart. A layer that passes each
  token alone to its experts reads at distance near 0.
- **Multi-gate residuals over 8 streams**, the published setting; only 4
  were measured here.
- **Whether learned scales per row and column replace part of what a
  parametrization sets by rule** across sizes.
- **Papers not read**, or read only as far as their abstract, to read
  before building on their subject: *Progressive Residual Warmup for
  Language Model Pretraining* (arXiv 2603.05369), *What Layers When:
  Learning to Skip Compute with Residual Gates* (arXiv 2510.13876),
  *Data-Constrained Language Model Pretraining: Improved Regularization and
  Scaling Laws* (arXiv 2606.06888), *Revisiting the 16x Pretraining Compute
  Gap between Diffusion and Autoregressive Language Models* (arXiv
  2610.17590), seen in search results only; and, abstracts only,
  *Thoughtful Prediction for Data-Efficient Pretraining* (arXiv 2612.05253,
  reinforcement learning), *DepthGraft* (arXiv 2611.03142, keys and values
  shared across layers), *MuonGS* (arXiv 2610.37647, control of Muon's
  norms, near cautious weight decay), *Bilateral Log-Linear Attention*
  (arXiv 2611.18974, recall in long texts), *State Space Attention* (arXiv
  2611.33625, bounded memory), *Manifold Pretraining Engineering* (arXiv
  2611.38504, concept priors with targets that carry the answer).
