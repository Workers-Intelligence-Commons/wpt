# What makes a small model read a long context better?

This file asks one question: which changes to a model let it use more of
a long text, at the sizes WPT trains, and what each needs of the windows
it trains on.

## Answer

The question is open under 500M parameters: the one source read measures
from there up.

- A weight matrix changed while the model reads, by one gradient step per
  chunk of text (In-Place TTT), raises a long-context test at 4B
  parameters: from 9.91 to 26.80 on RULER at 8,000 tokens for a model with
  only window attention, and from 38.09 to 43.82 with full attention.
  **published, one source**, **unchecked**
- Chunks of 512 to 1,024 tokens work best for it. **published, one
  source**, **unchecked**
- In a window no longer than one chunk, such a change does nothing: no
  chunk reads an update made by an earlier one, so the model is the model
  without it and its parts get a zero gradient. A model trained only on
  windows of one chunk or less learns nothing of it. **proved**, by the
  definition of the update
- The working assumption: the gain is larger the less of the text the
  attention sees, since the model with only window attention gains more
  than the one with full attention. **hypothesis**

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

## Open

- **The change under 500M parameters.** A measure trains one order with
  and without it, on the same tokens and the same stages of windows, the
  last longer than two chunks, and compares the bits per byte on windows
  of the last stage's length and a test of copying from far back in the
  context. It closes when the gap is read against the spread between two
  runs of one order ([run-to-run-spread.md](run-to-run-spread.md)).
- **With sparse attention.** The paper tests window attention and full
  attention, never attention that picks distant tokens. Whether the gain
  stays when the attention already reaches the whole text.
- **The chunk at short windows.** Whether a chunk shorter than 512 tokens
  pays in a model trained mostly on windows of a few thousand tokens.
