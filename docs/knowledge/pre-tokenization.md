# Does the rule that cuts text before the merges change what a model learns?

This file asks one question: whether the rule a byte-pair tokenizer uses
to cut text into chunks before learning its merges (its pre-tokenization)
changes a model's quality, apart from the merge algorithm and the size of
the vocabulary.

## Answer

- At 350M parameters with vocabularies of 32k to 49k, cutting digits
  apart and at spaces (SpaceDigit) instead of not cutting at all gains
  about 3.5 points of average accuracy over a set of tasks, while the best
  merge algorithms differ by under half a point among themselves.
  **published, one source, unchecked** (the source's table could not be
  read cleanly).
- How well a tokenizer compresses text does not predict how good the
  model trained on it is: over 64 models, the correlation between tokens
  per corpus and accuracy is 0.24. So a tokenizer is judged on the
  trained model, not on its bytes per token. **published, agreed** (two
  sources: the same and *SuperBPE*, whose bits per byte do not track its
  task accuracy).
- Digits grouped by three from the left make a model add worse than
  groups from the right, 75.6% against 97.8% on one large model; the gap
  shrinks as models grow. Cutting every digit alone avoids the
  misalignment altogether, as several model families do. **published,
  one source**
- Under 300M parameters, and in bits per byte, no source measures the
  rule. Open (below).
- Why the rule should matter: when text is cut at whitespace only, merges
  are spent on chunks glued to punctuation (`word,`, `word.`, `foo(bar)`)
  and on arbitrary pieces of numbers. Cutting by class of character frees
  those entries for whole words and gives a number one spelling.
  **hypothesis**

## Evidence

- *Tokenization Is More Than Compression* (2024, arXiv 2402.18376):
  64 MPT models, 54 at 350M, 6 at 1.3B, 4 at 2.4B; pre-tokenization
  SpaceDigit 46.7 against None 43.2 (its Table 1); the top five merge
  variants 49.0 to 49.4, not significantly different; the initial
  vocabulary of PathPieceL moves accuracy by about 4.7 points; token
  count against accuracy, Pearson 0.241 (its Table 2).
- *Getting the most out of your tokenizer* (2024, arXiv 2402.01035):
  at 1.5B, HumanEval pass@1 21.1% with a punctuation-splitting rule,
  20.5% with GPT-4's, 15.8% with no pre-tokenization (its Table 2);
  vocabulary size from 32k to 256k moves it little.
- *Tokenization counts* (2024, arXiv 2402.14903): the addition result
  above, on GPT-3.5 at 8 shots (its Section 3.1).
- *SuperBPE* (2025, arXiv 2503.13423): bits per byte 0.7465 for BPE and
  0.7482 for SuperBPE at 8B, while SuperBPE wins on tasks.

## Open

- **A rule cut by classes at about 1M parameters.** The order
  `32-t100-classes` cuts letters, single digits, punctuation, and units of
  formatting (indentation, line ends, runs of marks such as `**`, `##`,
  `->`) apart, against whitespace alone, at the same vocabulary size, the
  same texts and the same bytes read. Predicted: 0.02 to 0.05 bits per byte
  better, with fewer bytes per token and so a little more compute per byte,
  which a cost-adjusted score counts. Refuted by no gain past about 0.034
  at three seeds (one seed spread of a difference), or by a loss. A gain
  says the rule matters as much in a tiny model as at 350M, and ablations
  then say which of the cuts gives it. Not measured.
- **Rules by language or by morphology**: no source here, not measured.
- **Cuts drawn anew at each reading** (BPE-dropout, 2018, arXiv 1804.10959,
  **unchecked**): one text gives several sequences of tokens, so more
  distinct data for the same bytes. It needs tokenizing during training,
  and counts only against a reference that reads the same bytes, on text
  scored per byte. Expected to matter where the corpus is read more than
  once. **hypothesis**
