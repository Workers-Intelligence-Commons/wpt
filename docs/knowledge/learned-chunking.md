# Can a model learn where to cut its text instead of reading a fixed vocabulary?

This file asks one question: whether a small model does better when it
reads bytes and learns, together with the rest of its weights, how to
group them, than when it reads the tokens of a vocabulary fixed before
training.

## Answer

The question is open under 200M parameters: no source measures it there on
text.

### What reading bytes changes, by counting

- A fixed vocabulary of V entries costs its two tables, 2·V·d parameters
  at a width d: 45% of a model of 11 layers at a width of 256 with a
  vocabulary of 65,536 ([vocabulary-tables.md](vocabulary-tables.md)). A
  model that reads bytes has 256 entries: its two tables hold 512·d, 0.13M
  parameters at a width of 256 against 33.5M. The saving, 2·(V − 256)·d,
  grows with the width, while its share of the model falls, since the
  body grows with the square of the width. **proved**, by counting
- A model that reads bytes sees as many positions as the text has bytes,
  about 4.6 times more than a model with GPT-2's vocabulary on English.
  Without grouping, its matrices then do about 4.6 times the work per byte
  of text, and its attention about 4.6² ≈ 21 times, since attention's work
  grows with the square of the number of positions. Grouping the bytes before the main layers brings the number of
  positions those layers see back near the number of tokens; the layers
  that read the bytes themselves still run on every byte. **proved**, by
  counting
- The matrix of the log-probabilities of every entry has a rank of at most
  the smaller of the width and the vocabulary's size. With 256 entries, a
  width of 256 or more gives the output its full rank, and a narrower
  model has 256/d entries per dimension, against 256 at a width of 256
  with 65,536 entries. So the floor on the width that a large vocabulary
  sets ([width-and-vocabulary.md](width-and-vocabulary.md)) no longer
  applies. **proved**
- A model of tokens receives each entry as one number, with none of its
  letters, so it knows how a token is spelled only by learning it from
  context. A model of bytes reads every letter. Its inductive bias, what
  it assumes of the data, puts spelling in its input. **proved**, by the
  definition of the input. At 200M a model of bytes scores 99.19 on a test
  of spelling against 69.89 for a model of tokens. **published, one
  source**, **unchecked**

### Learned cuts

- A model that learns its cuts, with one level of grouping, equals a model
  of tokens at an equal amount of compute per byte, and with two levels it
  is better by about 2% of bits per byte, from 680M to 1.6B parameters.
  **published, one source**, **unchecked**. Its groups hold about as many
  bytes as a token of GPT-2's vocabulary, and its cuts fall mostly on
  spaces: what it learns is close to words.
- That model starts behind the model of tokens and passes it only after 30B
  to 100B bytes of training. **published, one source**, **unchecked**.
  Doubt: no figure in the Evidence gives this crossing; the source's
  curves of loss against bytes would settle it.
- If that delay in bytes does not shrink with the size, only a model above
  0.33B to 1.1B parameters reads it at 20 tokens per parameter of about 4.6
  bytes each, 92 bytes per parameter. **proved**, by counting; that the
  delay is the same at every size is a **hypothesis**
- The cutting needs its rate held. Without the smoothing of the groups'
  outputs, the groups' size swings and the result drops. With the
  source's weight of 0.03 on the term that pulls the rate of cuts to a
  target, a target of 5 bytes per group gave 3.95, 21% short, and the
  authors who saw it raised the weight to 1.0. **published, one source**,
  **unchecked**
- A mechanism for that drift: more cuts send more positions through the
  main layers, so more compute per byte, which lowers the loss, and the
  loss then pulls toward more cuts than the target. **hypothesis**; Open
  says what would test it.
- Its layers that read the bytes are state-space layers; with attention
  layers in their place the result is the worst of the source's variants.
  **published, one source**, **unchecked**. Doubt: the Evidence does not
  give this comparison's figures.
- The gain in training data is measured on DNA, 3.6 times, and not on
  English text. **published, one source**, **unchecked**. Doubt: the
  Evidence does not give this figure.

### Cuts by a rule

- Cuts placed at spaces equal or beat a model of tokens at equal compute:
  1.009 against 1.013 bits per byte on books, 6% better on research
  papers. **published, one source**, **unchecked**. Two sources that group
  bytes into words at spaces, from 1B up, equal a model of tokens or beat
  it on one test. **published, agreed**, **unchecked**
- Groups of a fixed number of bytes are worse by about 10% of bits per
  byte. **published, one source**, **unchecked**
- A mechanism for it: a group of fixed length cuts words at places that
  move with the text before them, so one word reaches the main layers in
  as many forms as it has offsets, while a cut at a space gives it one.
  **hypothesis**; Open says what would test it.

### Bytes against tokens at an equal size

- At an equal number of parameters a model of bytes reaches fewer bits per
  byte than a model of tokens, and at equal compute the model of tokens
  wins, from 200M to 3B parameters. The model of bytes wants 3.2 times
  more bytes of text per parameter. **published, one source**,
  **unchecked**. At an equal number of parameters the model of bytes runs
  its layers on every byte, about 4.6 times the positions, so it spends
  more compute per byte of text: the two comparisons favour different
  sides by that ratio. **proved**, by counting, for the ratio of
  positions; that compute explains the whole gap is a **hypothesis**.
  Confound: the model of bytes adds tables looked up from hashes of the
  bytes before each one, so its gain at equal parameters may come from
  those tables and not from the bytes.
- Words entered and predicted as sets of hashed groups of three
  characters cut the tables by 85% and equal a vocabulary of 64,000 on 18
  tests at 1B and 3B. **published, one source**, **unchecked**
- A model of tokens already trained becomes a model of bytes with about
  125B bytes of further training, against the thousands of billions a
  model of bytes needs from nothing. **published, agreed**, **unchecked**

### The working assumption

- At small sizes the share of the tables is what a learned cutting could
  give back, and the amount of training it needs to catch up is what could
  take it away. The tables' share grows as the model shrinks, and a
  smaller model reads fewer bytes to pay the delay with, so nothing says
  which wins.
  **hypothesis**
- So a learned cutting judged on a small model that reads few bytes
  measures its delay, not what it gives a large model. A model of 4.7M
  of usage footprint that reads 214M tokens of 3.4 bytes reads 0.73B
  bytes, 40 to 140 times fewer than the 30B to 100B the published
  crossing needs, and 8 times its tokens still reads 6B. If the delay
  does not shrink with the size, such a trial loses whatever the cutting
  is worth, and its loss says nothing of a large model. **hypothesis**,
  resting on the crossing in bytes, which is **published, one source**,
  **unchecked**
- The part of the gain that comes from the tables gone fades as the model
  grows, since their share falls; the part that should carry to a large
  model is the learned cuts and their levels, the 2% of bits per byte at
  two levels from 680M to 1.6B. A trial on a small model must tell the
  two apart, for example against a model of tokens with a smaller or
  shared table ([vocabulary-tables.md](vocabulary-tables.md)).
  **hypothesis**
- Giving a model of tokens its spelling does not lower its loss at a few
  million parameters: each token's row plus the mean of rows of its byte
  n-grams (1 to 3, hashed into 4,096 shared rows) ends level with the
  plain table, ahead early then caught up, and adding them to the one
  table the input and the output share ends 0.004 behind. So at that
  size and 214M
  tokens a token's row learns its spelling's worth from context as fast
  as shared n-grams would, and what a model of bytes gains there should
  come from its cuts and its tables, not from reading letters.
  **measured here**, one run of each; the step from n-grams on the input
  to a model of bytes is a **hypothesis**

## Evidence

All figures from published sources in this section are **unchecked**: they
were read through an automatic reader of the papers' pages. Each source
exists under the id or address given.

### Learned cuts

- *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (H-Net,
  2025, arXiv 2507.07955). An encoder reads the bytes; a cut is placed
  where the vector of a position differs enough from the one before it (a
  cosine similarity of two projections); only the vectors at the cuts go
  through the main layers; their outputs are smoothed, spread back over the
  bytes, and a decoder predicts the next byte. The loss is the
  cross-entropy on the next byte plus 0.03 times a term that pulls the rate
  of cuts to a target. On 100B tokens of FineWeb-Edu, at about 700M
  parameters the model of tokens reaches 0.756 bits per byte, one level of
  grouping 0.755 and two levels 0.743, 1.7% under the tokens. At about
  1.3B the figures are 0.730, 0.728 and 0.715, 2.1% under. The groups
  hold 4.7 to 4.8 bytes with one level, where a token of GPT-2's
  vocabulary holds 4.6. The cuts fall mostly on spaces. Without the
  smoothing, the size of the groups swings and the result drops. The
  comparison holds the compute per byte equal, not the number of
  parameters. Nothing is measured under 200M parameters on text. Doubt:
  the Answer gives 680M to 1.6B, and these figures are at about 700M and
  1.3B; the source's table of sizes would settle the range.
- *SOMBRERO* (2026, arXiv 2601.22805). Taking the method again, a target
  of 5 bytes per group gave 3.95 with the weight of 0.03, which the authors
  raised to 1.0.

### Fixed cuts and cuts by a small model

- *Byte Latent Transformer* (2024, arXiv 2412.09871). The cuts come from
  a small model of bytes trained beforehand, which cuts where the next
  byte is hard to predict; the cutting is not learned with the model.
  None of its figures is used here.
- *MegaByte* (2023, arXiv 2305.07185). Groups of a fixed number of
  bytes. None of its figures is used here.
- *SpaceByte* (2024, arXiv 2404.14408). Cuts at spaces and like bytes, by a
  rule. At equal compute: 1.009 bits per byte against 1.013 for a model of
  tokens on books, 0.748 against 0.796 on research papers; with groups of a
  fixed size, 1.112 on books, 10% above the tokens.
- *Hierarchical Autoregressive Transformers* (2025, arXiv 2501.10322) and
  *Autoregressive U-Nets* (2025, arXiv 2506.14761). Bytes grouped into
  words at spaces, at 1B parameters and more: equal to a model of tokens
  for the first, 73.7 against 70.2 on a test of sentence endings for the
  second. Nothing under 200M.

### Bytes against tokens at an equal size

- arXiv 2610.05978 (2026). 200M to 3B, trained from nothing. Each byte's
  vector is averaged with vectors looked up from hashes of the 5 to 8 bytes
  before it. At equal parameters the bytes reach fewer bits per byte; at
  equal compute the tokens do. The model of bytes wants 3.2 times more
  bytes of text per parameter. On a test of spelling at 200M: 99.19 against
  69.89. Nothing under 200M, and no figure for the hashed tables alone.
- *T-FREE* (2024, arXiv 2406.19223). Words enter and leave as sets of
  hashed groups of three characters, the tables 85% smaller. At 1B and 3B
  it equals a vocabulary of 64,000 on 18 tests; no loss is given.

### From a model of tokens

- *Distilling Token-Trained Models into Byte-Level Models* (2026, arXiv
  2602.01007) and *Bolmo* (2025, arXiv 2512.15586). A model of tokens
  already trained is turned into a model of bytes with about 125B bytes,
  where training one from nothing takes thousands of billions. Both need
  the model of tokens first.

### Measured with WPT

- Cobaye 96 (width 96, 11 layers, footprint 4.67M, a vocabulary of
  16,384 with one shared table) on 214M tokens at seed 195936478, with
  and without spelling on the input (the n-grams above, 4,096 rows of
  width 96 starting at zero): 2.0769 and 2.0746 bits per byte on the
  hand-written texts, and 2.0787 with the n-grams in the shared table, 1.3569 and 1.3579 on the held-out part; validation
  loss 5.254 and 5.282 at update 192 (RTX 5080 Laptop). 3.4 bytes per token is the corpus's 4,099,923,248 bytes over
  its 1,179,648,000 tokens, less the 2% margin its build keeps.

### Derivations

- The delay in bytes. At 20 tokens per parameter and 4.6 bytes per token a
  model reads 92 bytes per parameter, so 30B bytes are read above 30B/92 ≈
  0.33B parameters and 100B above 1.1B.
- Attention without grouping. Attention compares every position with the
  ones before it, so its work grows with the square of the positions; 4.6
  times the positions give 4.6² ≈ 21 times that work.

## Open

- **A learned cutting on a cobaye long enough to judge it.** Once the
  number of tokens a small model can read is known (where its data term
  meets its size term, [size-and-tokens.md](size-and-tokens.md)), a
  model of one level of cuts against the model of tokens at several
  lengths says whether the delay in bytes shrinks at a few million
  parameters, and whether the comparison is worth running at that size
  at all.
- **A recurrent layer reading the bytes.** The source's cuts need
  state-space layers on the bytes; a gated delta rule layer is one, and
  measured in place of window attention on a model of tokens it says
  first whether such a layer learns well at this size.

- **A model of learned cuts under 100M parameters.** A measure trains one
  level of grouping at about 60M parameters against a model of tokens of
  the same total on the same bytes, and compares bits per byte at several
  amounts of training. It closes the question at that size if the gap is
  closed, or says how fast it closes, which also says whether the delay in
  bytes shrinks with the size.
- **What reads the bytes.** The same measure with attention over a short
  window in place of state-space layers says whether the published failure
  of attention holds at small sizes.
- **Cuts by a rule, under 200M.** The sources above find cuts at spaces as
  good as a vocabulary and groups of a fixed size worse, at 150M
  parameters and more. A measure trains a model of bytes cut at spaces
  against a model of tokens of the same total: whether the gain needs the
  cuts to be learned, or only the tables to be gone.
- **Why fixed groups lose.** If the offsets of words are the cause, groups
  of a fixed length lose less as the groups shorten, and a model of fixed
  groups trained on text whose words are padded to a multiple of the
  group's length loses nothing.
- **The drift of the rate of cuts.** If the loss pulls toward more cuts,
  with a weak pull the groups shrink further as training goes on, and the
  bits per byte gained by the extra cuts match what the extra compute per
  byte buys in a model of tokens.
- **Bytes at an equal number of parameters, under 200M.** The one source
  that compares them starts at 200M, where the tables are a smaller share
  of the model than at 60M.
- **A vocabulary whose merges are chosen in training.** A model that reads
  the tokens of a vocabulary and learns when to merge two neighbouring
  entries in one position: no source found measures it.
- **The word so far, given and not recomputed** (**hypothesis**). Add to
  each token's input the sum of the rows of the tokens since the last
  one that starts a word, with no table and no parameter. The mechanism:
  59% of the tokens sit inside a word and take 71% of what a step in
  width gains, and the model builds the word so far again at each of
  them through its layers. A doubt: spelling hashed into rows gained
  nothing, and a table keyed by the word so far
  ([lookup-memory.md](lookup-memory.md)) added only 0.003 bits per byte,
  so the same result is likely.
- **The share that a smaller or shared vocabulary already gives back**
  ([vocabulary-tables.md](vocabulary-tables.md)): a learned cutting is
  worth its cost only beyond that.
