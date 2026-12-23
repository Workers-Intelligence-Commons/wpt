# What makes a small model read a long context better?

This file asks one question: which changes to a model let it use more of
a long text, at the sizes WPT trains, and what each needs of the windows
it trains on.

## Answer

The question is open under 500M parameters: the source of the changed
weight matrix below (In-Place TTT) measures from there up, and its
figures here are at 4B only.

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
- Under 10M parameters, with attention that also picks distant tokens,
  the change carries under a hundredth of a bit per byte. Switched off at
  use in a model trained with it (2.9M parameters, 37 tokens read per
  parameter, chunks of 1,024 tokens, two layers of eleven), it raises
  bits per byte by 0.0065 on the positions past the first chunk, 0.0044
  in the second chunk and 0.0087 past the second, 0.0035 over all
  tokens, and leaves the first chunk exactly as it was. **measured
  here**, one model, errors 0.0002 to 0.0006. The gain grows with the
  number of chunks already read, as a state that gathers the text
  should, but at this size it is about a fortieth of what a step of width
  gives. Switching a part off at use bounds what it carries from above,
  since the model leaned on it in training; removed from training at
  about 1M parameters and 100 tokens per parameter it cost +0.003
  ([training-recipe.md](training-recipe.md)), so both measures agree that
  in this regime it holds too little to be worth prolonging past one
  text. Whether the gain at 4B comes from window attention alone, which
  leaves the change all it can carry, is the working assumption above.

- A memory of far chunks that window layers also read, with a scorer
  choosing which chunks to keep (State Space Attention), loses at 5
  tokens per parameter and about 7M parameters: 0.03 to 0.07 bits per
  byte worse across the scores. **measured here**, one run. Confound:
  the model already reaches the whole window through exact and sparse
  attention, so the memory adds reach only for the window layers. The
  reading is a **hypothesis**: early in training the loss falls through
  the few tokens before each place, and a memory of far chunks has
  nothing to give yet. It predicts no loss, and possibly a gain at long
  windows, once the model is trained.
- To carry a published memory budget to a shorter window, keep the share
  of what a layer reads that comes from memory, not the number of
  chunks. The source's 36 chunks at 400M are the current one, one window
  chunk and 34 kept, so 94% memory, 17 kept chunks for each chunk of
  window and current one. **published, one source**, **unchecked**. That
  the share is what transfers is a **hypothesis**.

## Evidence

The published figures in this section are **unchecked**: they come from
WPT's documentation, not from the papers' own text.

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
- Measured here: the saved reference
  of order `cobaye` at width 64 (`cobaye-0260`, sparse attention with
  window and distant tokens, the change in two layers at a trained rate
  of 0.3), the loss of every token of 707 hand-written texts, each read
  in one window, with the update's rate at 0.3 and at 0, on a processor.
  The first 1,024 positions hold 46.7% of the bytes. One model, no
  training. Predicted: a rise under 0.005 past the first chunk, refuted
  at 0.02; found 0.0065.

- *State Space Attention* (2026, arXiv 2611.33625): the budget of chunks
  above, at 400M, and a soft phase over the first 40% of the pretraining
  tokens. Its figures come from WPT's record, not from the paper.
- Measured here: width 128, 5 tokens per parameter, 272 updates, every
  window layer of 128 tokens also reading 136 kept chunks of 16 tokens
  (2,304 tokens read in all), soft phase over the first 40% of updates.
  It reads 2.992 bits per byte on the hand-written texts and 2.221 on
  the held-out part, against 2.959 and 2.156 for the base (two more
  seeds of the base: 2.928 and 2.945 written). Twice the base's compute,
  in plain PyTorch.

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
