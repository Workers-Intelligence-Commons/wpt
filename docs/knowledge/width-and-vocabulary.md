# How wide must a model be for its vocabulary?

This file answers one question: below which width (`d_model`) does a
language model stop learning, and what sets that floor.

## Answer

- A model has a floor of width, and the floor rises with the size of the
  vocabulary. **published, agreed**
- The matrix of the log-probabilities a model gives every token in every
  context has a rank of at most the width plus one. **proved**
- That limit bars distributions spread over many tokens in ways
  independent of each other, not putting one token on top: a head of any
  width can make any single token the likeliest. **proved**. So a narrow
  model that does not copy a token from its context fails to learn it,
  not to express it.
- One update can move the scores of the vocabulary in at most twice the
  width directions, out of the vocabulary's size minus one, so the share
  of the scores' directions one update reaches falls as 2d / V: 0.8% at a
  width of 256 with 65,536 entries. **published, one source**, with the
  ratio **proved** from it. That this slower learning is what sets the
  floor is a **hypothesis**: it predicts that copying appears after more
  updates as V / d grows, and that more training lifts a model that sits
  just under the floor.
- No published formula gives the floor, and no one number of vocabulary
  entries per dimension of width fits the evidence: a width of 256 copies
  at 256 entries per dimension, a width of 512 does not at 128 after 1.9
  tokens per parameter and does at 19, and a published test of repetition
  fails at 114 after 41M tokens of training. The tokens read move the
  floor as much as the ratio does. **hypothesis**
- With a vocabulary of 65,536, a width of 256 copies a repeated sequence
  in four runs of three designs, at 43% to 95% of its tokens, after 15.8
  to 26.3 tokens per parameter; a width of 128 copies nothing after 39.
  The floor for copying lies between the two at this vocabulary.
  **measured here**, one run at a width of 128 and four at 256. A doubt,
  the same in [size-and-tokens.md](size-and-tokens.md): the model of
  width 128 also had 21 layers instead of 11, 3,000 updates instead of
  8,990, and 3 times the tokens per update, so its failure has two
  readings, a floor of width or its training. Under the reading of arXiv
  2511.16893 used in this folder, updates 3 times larger put copying
  3^0.63 = 2.0 times later in tokens, and that reading is itself in doubt
  ([batch-and-updates.md](batch-and-updates.md)). The extra depth should
  help copying, not hinder it. The published onset, about 1,000 updates
  at 2.1M tokens per update, is measured at widths of 512 and more, so it
  does not say whether 3,000 were enough here. A run of width 128 and 11
  layers with 8,990 updates of 131,072 tokens would separate the floor
  from the training.
- A width of 512 copies with that vocabulary once it has read 19 tokens
  per parameter, 89% of a repeated sequence's tokens, where at 1.9 tokens
  per parameter it wrote none. **measured here**, one run of each; the
  two models also differ by a loop and by one vocabulary table instead of
  two ([size-and-tokens.md](size-and-tokens.md)).
- Full quality of the output asks for a width of about 1,000 or more with a
  vocabulary of 30,000 to 50,000, at any size from 14M to 410M parameters.
  **published, one source**
- The best number of vocabulary parameters grows as the other parameters
  to the power 0.83, from a width of 512 up. **published, one source**.
  At a fixed depth the other parameters grow with the square of the width
  and the vocabulary's with its first power, so the best vocabulary grows
  as about the width to the power 0.66: twice the width, about 1.6 times
  the vocabulary. **proved** from that law
- A model that must be narrow takes a small vocabulary: every narrow model
  that works has one. **published, agreed**
- Whether a model copies a token from its context is the test of the floor,
  not the loss: a model under the floor still writes grammatical text.
  **measured here**, one run
- At a fixed budget of parameters, a narrow model with a large
  vocabulary gains from trading depth and experts for width: at 2.9M
  parameters and 16,384 entries (256 per dimension), a width of 80 with
  8 layers and 20 experts gives 0.024 fewer bits per byte on
  hand-written texts than a width of 64 with 11 layers and 32 experts,
  at the same footprint and tokens, over five seeds, 3.4 standard
  errors. **measured here**, five seeds each. On the corpus's own
  held-out part the gain is 0.012, 1.4 errors, not shown: the wider
  model gains more on text unlike its corpus. The head's rank, the
  width, caps what the scores of all contexts can hold and what of the
  loss's gradient reaches the body, so under some ratio of entries per
  dimension a dimension of width buys more than a layer. **hypothesis**;
  it predicts that the gain of a wider shape shrinks as the width grows
  at a fixed vocabulary, and turns once the body left is too small.
- The gain of trading depth and experts for width holds across shapes
  and shrinks as the width grows, as the rank reading predicted; the
  predicted turn, once the body left is too small, shows only as a lean.
  At the same footprint, widths of 80 and 96 with 7 to 9 layers gain
  0.030 to 0.047 at one seed each and differ among themselves by less
  than one seed separates, so the width matters more than the shape's
  details; a width of 112 with 7 layers, where the table is 78% of the
  parameters, gains only 0.023. **measured here**, one seed per shape,
  so the turn past 96 is a lean. And the same trade one size up, from a
  width of 96 with 11 layers to 120 with 8 at 4.7M of usage footprint
  and 46 tokens per parameter (171 entries per dimension), gains 0.005
  on hand-written texts over three seeds and nothing on the held-out
  part. **measured here**, three seeds, not shown. So the rank of the
  head stops limiting somewhere between 256 and 171 entries per
  dimension at these sizes and token counts, and the trade is a trait of
  narrow models, whose table is a large share of the parameters, not a
  rule for large ones.
- At a width of 96 with 16,384 entries (171 per dimension), a head whose
  rank is not bound by the width learns faster early and ends where the
  plain head ends: a mixture of four softmaxes leads by 0.031 nats of
  validation loss after 384 of about 820 updates, then ends at -0.006
  bits per byte on the corpus's held-out part and +0.004 on hand-written
  texts, both within the spread between seeds, for twice the training
  FLOPs; a rank lift that costs nothing (sigsoftmax) gains nothing at
  any point. The plain head uses 90.5 of its 96 dimensions (effective
  rank of its table). **measured here**, one seed each, about 100M
  tokens. So at this ratio and this length of training the output's rank
  does not bind the final loss, while more directions reached per update
  speed the early learning, as the gradient bottleneck predicts.
  **hypothesis** for the reading; it predicts a lead that lasts longer
  in a shorter training or at a larger ratio of entries per dimension.
- A trained head uses nearly all its width at both 171 and 256 entries
  per dimension: effective ranks (the exponential of the entropy of the
  normalized singular values) of 60.1 of 64 and 90.4 of 96 for the head,
  51.6 and 78.4 for the last hidden states, 45.3 and 67.4 for the
  centred log-probabilities. **measured here**, one model per width, on
  18 hand-written texts. A head with rank to spare would leave
  dimensions unused, so this fits a saturated head without proving the
  rank binds, and the trainings above say it does not bind the final
  loss.
- A head retrained on frozen hidden states cannot test the output's rank
  unless it reads about as many tokens as the model did. A nonlinear
  head of 16.8M parameters retrained on 4.4M tokens learned them by
  heart and lost to the original head (6.15 against 5.24 nats on
  held-out text at width 96); even a linear head of the original's
  shape, retrained on the same tokens, lost (5.36). **measured here**,
  one probe at each of widths 64 and 96. The control of such a probe is
  read on a held-out part of the text the probe trained on, with the
  model's own head frozen: read on text of another kind, even the linear
  control lost for the shift alone (4.38 against 4.29 nats). A probe of
  a part trained on far fewer tokens than the part's parameters measures
  its overfitting, not what the part can express; the question is
  answered by training the model with the changed head, as above.

- The published rank under which quality drops, about 1,000, does not
  transfer to small models trained briefly: every width from 64 to 256
  with 16,384 entries sits under it, and at 64 to 96 the rank does not
  bind the final loss. **hypothesis** for the reading past those widths.
- Where the head's rank does not bind, the case for a smaller vocabulary is
  its parameters, not its rank: at width 64 with 16,384 entries the shared
  table holds about a third of the model, and a smaller table moves those
  parameters into the body. **proved**, by counting; that the model gains
  is a **hypothesis**.

## Evidence

All figures from published sources in this section are **unchecked**.

### The output layer limits what a narrow model can express and learn

- *Breaking the Softmax Bottleneck* (2017, arXiv 1711.03953). The scores of
  every token are a product of the hidden state and the output table, so the
  matrix of log-probabilities has a low rank. The paper
  argues that language needs a higher rank, and shows gains from a head of
  higher rank on word vocabularies (10,000 and 100,000) and none on
  characters.
- The rank, derived: the matrix of log-probabilities over contexts and
  tokens is H·Wᵀ minus, in each row, the log of that context's normalizer.
  H·Wᵀ has a rank of at most d, and the normalizers add a matrix of rank
  one, so the whole has a rank of at most d + 1. **proved**
- Any single token can be put on top, derived: give the output vectors one
  norm, and take a hidden state equal to one token's vector; its score is
  the squared norm, and every other token's is smaller, since two
  distinct vectors of one norm have a smaller product. Scaling the hidden
  state raises that token's probability toward 1. In d dimensions the
  vectors of V tokens cannot all be far apart: the largest cosine between
  two of them is at least √((V − d) / (d (V − 1))), 0.09 at a width of 128
  with 65,536 entries and 0.06 at 256, which still leaves the chosen token
  well above the others. **proved**
- *Why do small language models underperform?* (2024, arXiv 2404.07647). On
  models of 14M to 410M parameters with a vocabulary of 50,000, quality
  drops when the rank of the output head falls below about 1,000, whatever
  the size of the model.
- *Lost in Backpropagation: The LM Head is a Gradient Bottleneck* (2026,
  arXiv 2603.10145). One update can move the scores in at most twice the
  width directions, of up to the vocabulary's size minus one. Between 95%
  and 99% of the gradient's norm is lost through the head. A model of width
  576 trained on sequences that repeat one token learns them with a
  vocabulary of 16,384, in part with 32,768, and not with 65,536 or 131,072
  (41M tokens of training): 2d / V of 7%, 3.5%, 1.8% and 0.9%. The paper
  gives no threshold in entries per dimension, and tested one width.

### A small vocabulary lowers the floor

- *Which transformer architecture fits my data? A vocabulary bottleneck in
  self-attention* (2021, arXiv 2105.03928). Width above the rank of the
  embedding, itself at most the vocabulary's size, adds little. It is a
  ceiling on useful width, not a floor, and the only published rule that
  names the vocabulary.
- *Scaling Laws with Vocabulary* (2024, arXiv 2407.13623). The best number of
  vocabulary parameters grows as the other parameters to the power 0.83, and
  the best vocabulary shrinks when training data is limited (from 16,000 to
  10,000 in their case). The smallest width tested is 512. With the
  vocabulary's parameters V·d and the others about k·L·d², the law gives
  V·d ∝ (L·d²)^0.83, so at a fixed depth V ∝ d^0.66. **proved** from it
- Narrow models that work: *TinyStories* (2023, arXiv 2305.07759), widths 64
  to 128 with 10,000 tokens of child-level text; induction at width 128 with
  a vocabulary of 65 characters (*Birth of a Transformer*, 2023, arXiv
  2306.00802); *GPT or BERT: why not both?* (2024, arXiv 2410.24159), width
  384 with a vocabulary of 8,192 on 10M words and width 768 with 16,384 on
  100M words.

### What speaks against a simple ratio

- Models in use work at 65 entries per dimension: a width of 768 with a
  vocabulary of 50,257.
- The repetition experiment that fails at 114 entries per dimension trains on
  41M tokens. Whether more training closes the gap is not measured.
- A width of 512 at 128 entries per dimension copies or not depending on
  the tokens it read, below.
- The rank limit concerns the output. A narrow input embedding costs little
  when the hidden width stays large (*ALBERT*, 2019, arXiv 1909.11942).

### Measured with WPT

Models on one corpus with a vocabulary of 65,536, one run of each unless
stated (RTX 5080 Laptop GPU, commit d0d454b22b). The figures of copying are
in [size-and-tokens.md](size-and-tokens.md).

- A model of width 128 and 21 layers (13.7M parameters without the
  vocabulary's two tables, 30.5M with them), 512 entries per dimension,
  trained on 1.18B tokens in 3,000 updates of 12 windows of 32,768 tokens,
  validation loss 3.49: it writes grammatical English and copies nothing
  from its context. Given a sentence that states a fact and the start of
  the same sentence, it does not repeat the fact, and it writes no token of
  a repeated sequence of 8 words. **measured here**
- A model of width 512 and 11 layers (124.0M parameters without the tables,
  191.1M with them), 128 entries per dimension, trained on 354M tokens in
  2,700 updates, validation loss 3.01: it does not repeat a fact or a
  number its context states, and writes no token of the repeated sequence.
  The model has read 1.9 tokens per parameter. A model of the same width
  and depth, with one loop and one shared table, that read 19 tokens per
  parameter writes 89% of the sequence's tokens (RTX 5090, commit
  7db97a409d, another corpus). **measured here**
- A model of width 256 and 11 layers (41.0M parameters without the
  vocabulary's tables, a lookup memory of 13.0M among them, 74.5M with the
  tables), 256 entries per dimension, trained on 1.18B tokens in 8,990
  updates of 131,072 tokens, validation loss 2.79: it writes 43% of the
  tokens of the repeated sequence and chooses a stated word among four
  68% of the time, each word scored alone by its own tokens. The same
  width with the same updates copies at 48% without the memory, and at
  95% and 82% at two seeds with one shared table
  ([vocabulary-tables.md](vocabulary-tables.md)). **measured here**

### Measures of our own: width against depth at one footprint

- Cobaye family at size 64 (`data/orders/cobaye.json`): 107M tokens,
  peak rate 0.032, tied table of 16,384 entries, footprint cap 2,384,345
  (the square root of held times active parameters). Width 64, 11
  layers, 32 experts: 2.3151, 2.2907, 2.3089 bits per byte on
  hand-written texts at seeds 195936478, 1, 2. Width 80, 8 layers, 20
  experts: 2.2677, 2.2852, 2.2834. At seeds 3 and 4: 2.2998 and 2.3034
  against 2.2734 and 2.2882. At seed 195936478 only: width 80 with 9
  layers 2.2717, width 96 with 7 layers 2.2733 and with 8 layers 2.2848,
  width 112 with 7 layers 2.2918.
- Cobaye family at size 96 (4.7M of usage footprint, 214M tokens, cap
  4,666,411), `96-w120-l8-lr3.2e-2` (width 120, 8 layers, 28 experts,
  footprint 4,584,854) against `96-lr3.2e-2` at seeds 195936478, 1, 2:
  hand-written +0.0011, -0.0049, -0.0123; held-out +0.0003, +0.0014,
  +0.0120.

## Open

- **The floor as a function of the vocabulary.** No source crosses width
  with vocabulary size below a width of 512 for a model that predicts the
  next token, with a test of copying. A measure needs one corpus built with
  several vocabularies (8,192, 16,384, 65,536), several widths under 512 at
  one depth and one schedule of updates, and the share of prompts where
  the model copies a token from its context.
- **Width 128 with the updates of width 256**: 8,990 updates of 131,072
  tokens, to separate the floor of width from the number of updates.
- Whether more training tokens, or more updates, lift a model that is under
  the floor, as the gradient bottleneck predicts.
- Whether a head of higher rank than the width (a mixture of heads, or a
  factorized output) moves the floor: at 171 entries per dimension it
  speeds the early learning and not the final loss; untested at the
  ratios where models fail to copy (256 and more).
- How the floor moves with depth: depth helps copying, and does not lift the
  limit on the output's rank.
- **The width-for-depth trade under 128 entries per dimension.** The
  relation above predicts no gain there, since the gain is already gone
  at 171. A trial of width 160 with 8 layers against 128 with 11, at
  9.2M parameters, 16,384 entries and equal footprint, would test it.
- **The rank at widths of 112 to 256, and in longer trainings.**
- Whether a head without the rank limit that adds no parameter
  (sigsoftmax) gains at a width of 64 (256 entries per dimension), where the
  limit is tighter than at 96, the only width measured. Predicted 0 to
  0.025 bits per byte better.
- Whether the first added facet of a mixture of softmaxes does most of the
  work, since it already takes the rank from d to about 2d: untested, and
  moot until a ratio of entries per dimension where four facets show a
  gain.
- **The size of the vocabulary at about 1M parameters.** At width 32
  with 16,384 entries (512 per dimension) the table is 48% of the
  parameters, and the size should move more than the merge algorithm
  does, whose published gains are small against it (*SuperBPE*, 2025,
  arXiv 2503.13423, **unchecked**). **hypothesis**. Doubt: the source
  was read as lowering bits per byte at 680M, while at 8B its bits per
  byte stand level with BPE's
  ([pre-tokenization.md](pre-tokenization.md)); its table by size would
  say what it gains in the small regime. A trial compares 4,096, 16,384
  and 65,536 entries at equal bytes read, each tokenizer learned from
  the same data. Predicted: 4,096 gains on the cost-adjusted score
  (1.09M to 0.70M parameters, about 0.06) and loses less than that in
  bits per byte; 65,536 loses on both. Refuted if 4,096 loses over 0.06
  bits per byte.
- Large released models of 2026 keep vocabularies of 200,000 and more, and
  one design at 0.3B parameters with 65,536 entries is reported to choose
  tokenizer and architecture together (*MNN-Pocket-0.3B*, arXiv
  2611.12311, a third party's report, unread). All **unchecked**; none
  measures what a model of about 1M parameters wants.
