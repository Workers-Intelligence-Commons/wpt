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
  factorized output) moves the floor.
- How the floor moves with depth: depth helps copying, and does not lift the
  limit on the output's rank.
