# How should parameters be split between depth and width?

This file answers one question: at a fixed number of parameters, how many
layers and what width (`d_model`) a language model should have.

## Answer

- At a fixed number of parameters N, the body holds about k·L·d², L the
  layers, d the width and k a constant of the layer's design (12 for a
  plain dense layer). So the width follows the depth as
  d = √(N / (k·L)): 4 times the layers, half the width. **proved**, by
  counting
- Each of the two has a floor. Above both floors the split matters little:
  the loss moves by a few percent while the ratio of width to depth
  changes 40 times. **published, agreed**
- The depth below which the loss falls off rises with the size: under 2
  layers in one source, near the best depth of 5 at 40M parameters in
  another, and under 10 at about 1B in a third. **published, agreed**
  that very shallow models lose; the rise with size is a **hypothesis**
  read across sources that differ in more than size. The floor of width is
  the subject of [width-and-vocabulary.md](width-and-vocabulary.md).
- The best depth rises with the size of the model: about 5 layers at 40M
  parameters, 12 at 130M, 24 at 370M, which a power law through the
  first and last points, met by the middle one, puts at a depth
  proportional to N^0.71. **published,
  one source**, the study trading depth against the feed-forward part's
  width alone.
- With a vocabulary of 256 bytes, the best depth follows
  5.3 × (N / 1M)^0.46, from 0.3M to 50M parameters: about 29 layers at
  40M, six times the source above. **published, one source**. With
  d = √(N / (k·L)), that law makes the best width grow only as N^0.27, so
  as a model grows it deepens faster than it widens. **proved** from the
  law. A doubt: the two laws disagree by a factor of six at 40M. A
  vocabulary of 256 leaves nearly every parameter in the body, which
  favours depth at an equal total; that this explains the gap is a
  **hypothesis**, and a sweep of depths at one size with a subword
  vocabulary, the parameters counted without the tables, would test it.
- Depth pays only up to a number of layers that grows with the logarithm
  of the width: each doubling of the width adds about 12.5 layers, about
  22 at a width of 512 and 29 at 768. **published, one source**,
  measured with a vocabulary of 2,000 and windows of 128 tokens.
- Past 20 to 30 layers a plain transformer gains little or loses. A model
  whose layers read the earlier layers' outputs through learned weights,
  instead of one running sum, keeps gaining with depth (Attention
  Residuals). **published, one source** for the measure; a second source
  reports the same direction without figures read here, **unchecked**. A
  doubt: at about 400M parameters and 32 layers, a plain layer has a
  width near 1,000, where the threshold above gives about 34 layers, yet
  the plain model is already worse at 32 layers than at 16. The two
  sources differ in vocabulary, windows and tokens; their texts would say
  whether the threshold was measured on the loss.
- Training time grows about linearly with depth at a fixed size.
  **published, one source**. At a fixed N the operations per token do not
  change with the split, so the time comes from elsewhere. A matrix
  product of n tokens by a d × d matrix does about d / 2 operations per
  number read once n is much larger than d, so its arithmetic intensity
  falls as 1/√L at a fixed N; the norms and additions read about L·d
  numbers per token, which grows as √L; and each layer adds fixed costs
  that grow as L. **proved**, by counting. Which of the three gives the
  linear growth is a **hypothesis**: the fixed costs, on a device whose
  matrix products stay above the intensity it sustains.
- At a width far below what a device's matrix units are built for, the
  time of a training update is set by fixed costs per update and per
  kernel, not by the operations: a model of width 32 and 11 layers took
  the same time per update whether its windows held 128 or 1,024 tokens,
  for a model compute about a twentieth of what the device sustains, and
  no kernel took more than about a quarter of the GPU's time; the many
  small kernels of the layers and the optimizer's step per matrix took
  most of it. **measured here**, one size, one profiled update and the
  times of four stages. So at such widths a change that adds operations
  per token costs little time, and one that adds kernels or matrices
  costs more than its operations say. **hypothesis**, from that one size.
- The keys and values a model keeps per token grow as L·d when the width
  of the keys follows the width, so at a fixed N as √L: a model 4 times
  deeper keeps twice the cache per token. **proved**, by counting
- A learning rate found at one depth does not carry to another depth, so a
  series of sizes that shares its settings keeps one depth. **published,
  one source**. A mechanism: the residual stream adds one term per layer,
  so at a fixed learning rate one update moves the output by an amount
  that grows with the number of layers. **hypothesis**. It predicts that
  the best learning rate falls as the depth grows, and that scaling each
  layer's output down with the depth makes it carry.

- **Growing a model in depth after the first ninth of training gives
  neither gain nor loss at 100 tokens per parameter.** Six layers trained
  for 1/9 of the updates then stacked to eleven (G_stack, *Stacking your
  transformers*, 2024, arXiv 2405.15319): hand-written texts +0.012,
  +0.016, -0.045 bits per byte on three seeds, mean -0.006. **measured
  here**, at about 1M parameters. Growth saves compute early, a speed
  gain, and at 100 tokens per parameter the run is long enough to wash it
  out; it should count where a model reads few tokens per parameter.
  **hypothesis**

## Evidence

All figures from published sources in this section are **unchecked**.

### The optimum is flat, and very shallow loses

- *Scaling Laws for Neural Language Models* (2020, arXiv 2001.08361). At a
  fixed count of parameters without the embeddings, the loss varies by a few
  percent while the ratio of width to depth changes 40 times: 6 layers of
  width 4,288 are within 3% of 48 layers of width 1,600. Models under 2
  layers fall off. Counting the embeddings makes depth look more important
  than it is.
- *The Impact of Depth on Compositional Generalization* (2023, arXiv
  2310.19956). Three sizes, 41M, 134M and 374M parameters, 1 to 32 layers,
  131B tokens. Best perplexity at 5, 12 and 24 layers. One layer is 1.6 to
  2 times worse. Gains on generalization saturate by 2 to 6 layers. The
  study trades depth against the width of the feed-forward part only, and
  perplexity worsens once that width falls below the model's. A power law
  through the first and last points, depth = 5 × (N / 41M)^0.71, gives
  11.6 at 134M, against 12 measured.
- *The Model Shape Behind Scaling Laws* (2026, arXiv 2605.27989). Byte-level
  models of 0.3M to 50M parameters, 254 runs. At 50M: 40 layers 0.9659, 64
  layers 0.9679, 1 layer 1.2411. Its fit, depth ≈ 5.3 × (parameters /
  1M)^0.46, holds for a vocabulary of 256, which favours depth. With
  L ∝ N^0.46 and N ∝ L·d², d ∝ N^((1 − 0.46) / 2) = N^0.27.

### Sources that favour depth

- *MobileLLM* (2024, arXiv 2402.14905). 19 shapes at about 125M and 350M
  parameters, scored on zero-shot tasks. At 125M: 4 layers 43.3, 12 layers
  43.9, 30 layers 44.8, 62 layers 44.7. Single runs, gaps often under one
  point, a token budget far from data-limited.
- *The Depth-to-Width Interplay in Self-Attention* (2020, arXiv 2006.12467).
  Depth pays only up to a threshold that grows with the logarithm of the
  width. The fit of its measures, ln(width) = 5.039 + 0.0555 × layers, gives
  about 22 layers at width 512 and 29 at 768, and ln 2 / 0.0555 ≈ 12.5
  more layers per doubling of the width. Measured with a vocabulary of
  2,000 and windows of 128 tokens.
- *Attention Residuals* (2026, arXiv 2603.15031). The design prefers more,
  narrower layers, from 194M to 528M active parameters. No shape or figure
  was read.
- *PanGu-π Pro* (2024, arXiv 2402.02791). At about 1B parameters: 40 layers
  42.02, 20 layers 41.19, 15 layers 37.57, 9 layers 35.46, on three tasks.

### Sources that favour width

- *DepthBench* (2026, arXiv 2609.32534). About 400M parameters, 7 shapes
  from 16 to 70 layers, 8B tokens, learning rate tuned per shape. A plain
  pre-norm transformer gets worse with depth (16 layers 2.759, 32 layers
  2.782). Designs with richer residual connections reverse it: full
  Attention Residuals go from 2.751 to 2.718 as depth grows. At 32 layers
  and k = 12, √(400M / (12 × 32)) ≈ 1,020, if the layers hold most of the
  400M.

### Why the sources disagree

Each source changes, along with the shape, something that is a confound
of the comparison:

- **The measure.** Sources that favour depth score tasks; sources that find
  the split unimportant score the loss.
- **The token budget.** The source that favours width trains on 20 tokens
  per parameter, the main one that favours depth on far more.
- **The count.** A narrow model spends less on its vocabulary tables,
  2·V·d, so a comparison at equal total parameters gives it a larger body.
- **The vocabulary.** The byte-level source, whose best depths are six
  times the others', has almost no tables.
- **The residual design**, as *DepthBench* shows.

### Depth costs training time

- *The Impact of Depth*: training time grows about linearly with depth at a
  fixed size.
- The counts behind the mechanism: a product of an n × d matrix by a d × d
  one does 2·n·d² operations and reads n·d + d² + n·d numbers, so about
  d / 2 operations per number when n ≫ d; with d = √(N / (k·L)), that is
  proportional to 1/√L. The norms and additions between layers read and
  write about L·d numbers per token, proportional to √(N·L / k).
  **proved**
- Measured with WPT (`cobaye:32-t100`, width 32, 11 layers, 1.1M
  parameters, 131,072 tokens per update; branch hill-climb, record of
  2026-12-12, RTX 5080 Laptop GPU): stages 1 to 4, windows of 128 to
  1,024 tokens, took about 75 s each for the same 12.6M tokens, about
  1 TFLOP/s of model compute on a device that sustains tens. One
  profiled update: GPU busy about 80% of it, the forward and backward
  passes as recorded graphs, the table's ordered gradient about 23% of
  the GPU's time, the optimizer 15%, the fused head and loss 7%, the
  rest small kernels of the layers.

## Open

- **A shape for each size of a series.** Whether 11 layers at 124M
  parameters lose to 21 layers at the same count, in a model with
  Attention Residuals: one run of each on the same tokens, compared by
  loss and by what the models do.
- A sweep of shapes at equal parameters without the tables, scored by loss
  and by tasks, over several token budgets, with several seeds. No source
  has all four.
- The best shape under 50M parameters with a subword vocabulary: the
  evidence there is byte-level or uses a very small vocabulary, and the
  two power laws above disagree by six times at 40M.
- The best learning rate at 6, 12 and 24 layers, with and without each
  layer's output scaled down with the depth, to test the mechanism above.
- How the best shape moves with the length of the context.
