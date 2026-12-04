# What makes a small model read a long context better?

This file asks one question: which changes to a model let it use more of
a long text, at the sizes WPT trains, and what each needs of the windows
it trains on.

## Answer

The question is open under 500M parameters: the one source read measures
from there up, and this file gives its figures at 4B only.

- A weight matrix changed while the model reads, by one gradient step per
  chunk of text (In-Place TTT), raises a long-context test at 4B
  parameters: from 9.91 to 26.80 on RULER at 8,000 tokens for a model with
  only window attention, and from 38.09 to 43.82 with full attention.
  **published, one source**, **unchecked**. Doubt: one test at one
  length, with no spread between seeds in this file, so how the gain moves
  with the length of the text is not known.
- With window attention alone the change recovers 60% of what full
  attention gives on that test, 16.9 of 28.2 points, and with full
  attention it adds 5.7 points more. **proved**, by subtraction from the
  figures above
- Chunks of 512 to 1,024 tokens work best for it. **published, one
  source**, **unchecked**
- In a window no longer than one chunk, such a change does nothing: no
  chunk reads an update made by an earlier one, so the model is the model
  without it and its parts get a zero gradient. A model trained only on
  windows of one chunk or less learns nothing of it. **proved**, by
  the definition of the update
- More generally, in a window of T tokens with chunks of C tokens, the
  first chunk reads no update, so a share 1 − C/T of the positions reads
  one at least, and only those positions give the change's parts a
  gradient. With chunks of 1,024: 50% of a window of 2,048, 87.5% of one of
  8,192. **proved**, by the definition of the update. So the chunk trades
  against the window: a longer chunk leaves more of each window without
  the change.
- The changed matrix is a state of fixed size, like the state of a layer
  that keeps one from token to token: its update costs a fixed amount of
  work per token whatever the length of the text, where full attention's
  work per token grows with the length. Its inductive bias, what it
  assumes of the data, is that what matters from far back can be written
  into one matrix of fixed size. **proved**, by counting
  ([layer-changes.md](layer-changes.md) gives the same count for
  state-keeping layers)
- The working assumption: the gain is larger the less of the text the
  attention sees, since the model with only window attention gains 16.9
  points and the one with full attention 5.7. The change stores what the
  window does not reach, and full attention already reaches it.
  **hypothesis**; Open says what would test it.

## Evidence

All figures in this section are **unchecked**: they were read through
WPT's documentation, not the paper.

- *In-Place Test-Time Training* (2026, arXiv 2604.06169). The last
  projection of a gated feed-forward block changes by one step per chunk,
  toward a target made from the token embeddings through a short
  convolution, in every sixth layer. Trained from scratch at 4B
  parameters: RULER at 8,000 tokens from 9.91 to 26.80 with window
  attention alone, 38.09 to 43.82 with full attention. Chunks of 512 to
  1,024 tokens best. The smallest model measured has 500M parameters.
- That a chunk's update is read only by the chunks after it follows from
  the method's definition, as the paper gives it.
- The arithmetic. Full attention leaves window attention 38.09 − 9.91 =
  28.18 points behind, and the change recovers 26.80 − 9.91 = 16.89 of
  them, 60%. In a window of T tokens the first chunk, C tokens, comes
  before any update, so T − C positions follow one.
- The count of work. One step on a matrix of fixed size per chunk costs
  about as much per token as running that matrix on the token, and it
  does not grow with the number of chunks already read.

## Open

- **The change under 500M parameters.** A measure trains one order with
  and without it, on the same tokens and the same stages of windows, the
  last longer than two chunks, and compares the bits per byte on windows
  of the last stage's length and a test of copying from far back in the
  context. It closes when the gap is read against the spread between two
  runs of one order ([run-to-run-spread.md](run-to-run-spread.md)).
- **With sparse attention.** The paper tests window attention and full
  attention, never attention that picks distant tokens. If the working
  assumption holds, the gain falls as the attention reaches more of the
  text: it is smaller with a wider window and smallest when the attention
  reaches the whole text.
- **The chunk at short windows.** Whether a chunk shorter than 512 tokens
  pays in a model trained mostly on windows of a few thousand tokens,
  where a chunk of 1,024 leaves a quarter to a half of each window
  without the change.
- **The gain by length.** RULER at several lengths, beyond the training
  windows, says whether the gain grows with the length, as a state that
  carries what the window does not reach would.
