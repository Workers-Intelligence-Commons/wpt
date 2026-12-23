# Can the vocabulary's two tables shrink without losing precision on the vocabulary?

This file asks one question: how a small model can spend fewer parameters
on its input embedding and its output head, which may be two separate
tables or one shared table, without lowering what its output can express.

## Answer

Under 100M parameters one measure made here favours one shared table; it
is one run of the model with two tables and two of the model with one.

- Two tables hold 2·V·d parameters, V the vocabulary and d the width,
  while L layers hold about k·L·d², k a constant of the layer's design.
  So the tables' share of the model, 2V / (2V + k·L·d), falls as the model
  widens, and the tables outweigh the layers below a width of 2V / (k·L).
  **proved**, by counting
- A plain dense layer has k = 12 (4d² in attention, 8d² in a
  feed-forward part of width 4d), so with a vocabulary of 65,536 and 11
  layers two tables outweigh the layers below a width of about 990, and
  one shared table below about 500. A layer with many routed experts has
  a larger k, about 37 in the model measured here, which brings those
  widths down to about 310 and 155. **proved**, by counting
- In that model, 11 layers with a vocabulary of 65,536, the two tables
  are 55% of the model at a width of 256 and 38% at 512. Doubling the
  width doubles the tables and multiplies the layers by 4. **proved**, by
  counting
- Sharing one table between the input and the output costs nothing or gains
  a little from 120M to 600M parameters, with 13% to 50% fewer parameters.
  **published, agreed**
- What sharing saves, V·d, is a share of the model that falls as it
  widens, by the same count: 27% of the model at a width of 256 here, 19%
  at 512. So sharing matters most to the narrowest models. **proved**, by
  counting
- Under 100M parameters no source compares the two at an equal number of
  parameters, and one source finds sharing harmful at a width of 64, with
  fewer parameters in the shared model. **published, one source**
- At a width of 256 with a vocabulary of 65,536, the model with one shared
  table, 44.8M parameters, copies a repeated sequence far better than the
  same model with two, 61.6M, trained on the same 1.18B tokens: 95% and
  82% of the tokens at two seeds, against 48%. The gap, 34 points at
  least, is well beyond the 13 points two seeds differ by on that test.
  **measured here**, three runs
- Its gain in loss is not shown. Its first seed ends at a validation
  loss of 2.79 against 2.85 for two tables, on the same windows, and
  stays ahead at every update compared. Its second seed ends at 2.85 on
  windows of its own, and the windows alone can move a loss by that much
  ([run-to-run-spread.md](run-to-run-spread.md)). **measured here**,
  three runs. The first seed's losses round to those of the model of
  74.5M with two tables and a lookup table in
  [lookup-memory.md](lookup-memory.md), 2.92 at update 8,000 and 2.79 at
  the end; to four decimals they are 2.9188 and 2.7932 for this model
  and 2.9172 and 2.7920 for that one, two different runs within 0.002 of
  each other.
- The model with one table also writes a number its context states more
  often at its first seed, 84% of the prompts in English against 18%. Its
  second run writes 45%, and that test moves by about 40 points between
  seeds, so this gain is not shown either. **measured here**, three runs
- Sharing changes two things at once, the number of parameters and the
  tie between reading a token and predicting it, which are confounds of
  each other; the measure does not say which of the two gives the gain.
- A shared table gives copying a direct path. With one table, the vector
  that reads a token is the vector that scores it at the output, so an
  attention head that moves an earlier token's vector to the current
  position raises that token's score without any learned map. With two
  tables the model must learn a map from the input's vectors to the
  output's. **hypothesis**. It predicts that a model with two tables
  started equal copies earlier in training than one with two tables
  started apart, at the same number of parameters.
- A narrower table written as a product of two smaller ones loses quality
  for every parameter it saves: cutting the rank from 512 to 128 and 48
  raises perplexity by 10% and 17%. **published, agreed**
- A head of higher rank than the width, such as a mixture of softmaxes,
  gains at most about 2% of perplexity and sometimes loses. **published,
  agreed**
- The best vocabulary for a model depends on the measure that compares
  vocabularies: a measure per character favours the largest vocabulary,
  one per byte has a minimum near 24,000 even before training.
  **published, one source**. A larger output vocabulary hurts a model of
  2.4M parameters and helps one of 85M. **published, one source**
- The working assumption: share the table and give the freed parameters to
  the width. Sharing leaves the output's table whole, so the output keeps
  its rank, and a wider model raises that rank
  ([width-and-vocabulary.md](width-and-vocabulary.md)). **hypothesis**

- **Half of a byte-pair vocabulary's entries carry under a tenth of the
  tokens, and few entries are dead.** A vocabulary of 16,384 entries
  learned on a sample of the same sources, read over 109M training
  tokens: the rarest half of the learned entries carries 8.7% of the
  tokens, the rarest quarter 2.7%; 0.2% are never seen and 1.9% are seen
  at most 100 times. **measured here**, one vocabulary. Mechanism,
  **proved** from how the vocabulary is learned: each merge joins the
  most frequent pair left, so each later entry is rarer than the ones
  before it, and the counts fall along the entries' order. So in a model
  whose table holds half its parameters, the rare half of the entries
  holds about a quarter of the parameters for a tenth of the text, each
  of its rows trained by about 1,000 occurrences or fewer, against about
  7,000 for an average row. Removing only the dead entries and the
  merge stepping stones (*Picky BPE*, 2024, cited from memory) frees at
  most about 2% of the table: the lever is the vocabulary's size, not
  its cleaning.

- Vocabularies are compared at equal bytes of training text, not equal
  tokens, since a token holds a different number of bytes under each: each
  model's token count is set from its vocabulary's bytes per token on the
  training texts, and the loss is read in bits per byte. **proved**
- **Narrower rows for the rarer half of the vocabulary lose.** Giving
  those rows a quarter of the width, projected up, and the freed
  parameters to the body (the shared feed-forward expert, 64 to 149
  wide) at the same footprint costs 0.143 bits per byte on hand-written
  texts and 0.123 on the corpus's held-out part, at width 64, about 2.9M
  parameters, 16,384 entries, 20 tokens per parameter and 288 updates.
  **measured here**, one seed per point of a factorial, a main effect
  over 8 runs against 8 (error about 0.011). At width 128, 1,088
  updates, the same change costs 0.035 and 0.031 (error about 0.003,
  three reference seeds): the loss shrinks with width and keeps its
  sign. Predicted: a gain of 0.02 to 0.05; found: a loss, so the
  prediction is refuted in this regime. Confounds: a short training
  whose loss stalls when the windows grow long, and the freed parameters
  went to the shared expert alone. It agrees with rare tokens losing
  most and gaining most from width
  ([where-small-models-lose.md](where-small-models-lose.md)).
- **In a small model the output head is most of what a generated token
  computes with.** At width 64 with 16,384 entries it is 1.05M of 1.96M
  active parameters. A head that scores a group of tokens first, then the
  tokens of one group (hierarchical or adaptive softmax), with 2,048
  frequent tokens first, reads about 250,000, so about 1.15M are active and
  the footprint falls by a factor of 0.77, about 0.04 bits per byte of
  cost-adjusted score if the loss does not move. **proved** for the count.
  That the loss moves little is the published result (Grave et al., 2016,
  arXiv 1609.04309, **unchecked**) and a **hypothesis** here.
- **Starting a merged token's row from its parts' rows does almost
  nothing once the model has read 100 tokens per parameter.** Each
  learned row turned halfway from its random draw toward 0.8 · left +
  0.6 · right of the two tokens its merge joins: hand-written texts
  0.011 bits per byte better, at about 1M parameters, width 32 and a
  vocabulary of 16,384, under one seed spread of a difference. **measured
  here**, one seed. The start is washed out because every row is updated
  thousands of times; where rows are seen rarely (fewer tokens per
  parameter, a larger vocabulary against the text read) it should count
  for more. **hypothesis**

- **Holding the rare rows tied to the common ones for the first 30% of
  training, then freeing them, gives no visible gain.** Rows 4,096 to
  16,384 made from the first 4,096 for 30% of the updates: hand-written
  texts +0.015, -0.008, -0.052 bits per byte on three seeds, mean -0.015,
  under three seed spreads of a difference. **measured here**, at about
  1M parameters, width 32, 100 tokens per parameter. The published
  curriculum (*Scaling LLM Pre-training with Vocabulary Curriculum*, 2025,
  arXiv 2502.17910, cited from memory, **unchecked**), which also reads and
  predicts the smaller vocabulary in its first stage, is not tested by
  this: here every token stayed in the input and the softmax, and only the
  rows were tied.

- **An input table generated from the token's index pays only past a
  crossing in tokens read.** *Leviathan* replaces the input table by a
  small network of the index written in three base-b digits, keeps a
  whole head, and gains on one shared table 0.021 nats at 200M, 0.060 at
  400M and 0.087 at 1.2B, almost all on tokens seen fewer than 1,000
  times; but it starts behind and crosses the shared table only near 3B
  tokens at 200M and 2.5B at 400M, and it holds a second V·d table.
  **published, one source**, **unchecked**. So a model of a few million
  parameters whose tables already outweigh its body, read on about 100M
  tokens, would be judged before that crossing if the crossing stays
  near a few billion tokens, and would pay a second table: predicted to
  lose there, untested. **hypothesis**. Doubt: the crossing falls from
  about 15 to about 6 tokens per parameter between the two sizes, so it
  follows neither a fixed number of tokens nor a fixed ratio, and two
  sizes do not say where it sits for a small model. What it suggests: a
  shared table's cost falls on rare tokens, so a code of the index added
  to the shared row, rather than replacing it, is the cheaper form to
  test at small sizes. **hypothesis**

## Evidence

All figures from published sources in this section are **unchecked**: they
were read through an automatic reader of the papers' pages. Each source
exists under the id or address given.

### One table or two

- *MobileLLM* (2024, arXiv 2402.14905). 30 layers, width 512. Two tables,
  135M: 44.8 of mean accuracy; one table, 119M: 44.6; one table and 2 more
  layers, 125M: 45.0.
- arXiv 2611.10556 (2026). One seed. One table, 142.5M: 2.8069 nats; two,
  181.1M: 2.8132.
- *Leviathan* (2026, arXiv 2601.22040). Width 1,024, vocabulary 200,000,
  8.4B tokens, one seed. One table, 407M: 2.784 nats; two, 611M: 2.801.
- *Adaptive Input Representations* (2018, arXiv 1809.10853). One table is
  better on WikiText-103, 23.45 against 24.25, and worse on Billion Word,
  27.51 against 27.13.
- Against: *SLlama* (2025, aclanthology.org/2025.emnlp-main.1198). Width
  64, 10M tokens. One table, 2.4M parameters: 56.0% on a grammar test; two,
  4.4M: 91.9%. The numbers of parameters differ.
- Against: arXiv 2603.26663 (2026). A shared table ends up shaped for the
  output; measured at 1B parameters and more.
- In use: SmolLM-135M and SmolLM2-135M share one table (width 576,
  vocabulary 49,152), as does Gemma 3 270M.

### Narrower and factorized tables

- *Tensorized Embedding Layers* (2019, arXiv 1901.10787). Width 512,
  267,735 words. Whole tables, 192M: perplexity 24.37; rank 128, 89M:
  26.92; rank 48, 72M: 28.51.
- *Leviathan*, above. A narrow input with a whole head: 2.807, worse than
  one shared table. An input composed by a small network, with a whole
  head: 2.724 against 2.784 at 400M.
- arXiv 2610.22428 (2026). Fixed codes in place of a learned input table:
  3.358 nats against 3.155.
- Against the source above: arXiv 2605.09751 (2026). Fixed binary codes in
  place of the input table, vocabulary 65,536, width 1,024, 17B tokens, 3
  seeds: a perplexity of 2.36 against 2.44 at 32 layers and 3.76 against
  3.77 at 9, within the spread of the seeds.
- *Differentiable Product Quantization* (2019, arXiv 1908.09756). The input
  table 163 times smaller at 83.2 against 83.4 of perplexity, on a small
  recurrent model, the output left whole.

### Heads of higher rank

- arXiv 2611.10556, above, at 142M: mixture of 2 softmaxes 2.8239 against
  2.8069 for the plain head; sigsoftmax 2.7992 with no parameter added.
- *Softmax Bottleneck Makes Language Models Unable to Represent Multi-mode
  Word Distributions* (2022, aclanthology.org/2022.acl-long.554). GPT-2
  small: 18.72 for the plain head, 18.63 for sigsoftmax and for a mixture
  of 3, 18.29 for a head with several facets that takes 1.6 times the
  time.

### A smaller vocabulary

- *Scaling Laws with Vocabulary* (2024, arXiv 2407.13623), read again by
  arXiv 2611.04215 (2026). The measure that compares vocabularies decides
  the result: bits per character favour the largest vocabulary, and bits
  per byte have a minimum near 24,000 even for an untrained model.
- *Over-Tokenized Transformer* (2025, arXiv 2501.16975). A larger output
  vocabulary hurts a model of 2.4M and helps one of 85M.
- arXiv 2608.11361 (2026). Width 512, 12 layers, 47M to 307M parameters
  with the tables, 50M tokens. Bits per byte: 1.368 at a vocabulary of
  8,192, 1.344 at 16,384, 1.346 at 65,536, 1.355 at 131,072. The whole
  spread is under 2%, on very little text.

### Counted from the model

A model of 11 layers, each with attention and 32 routed experts of half
the width, and a vocabulary of 65,536. At a width of 256 the layers hold
27.0M parameters, a block that predicts a further token 1.0M, and each
table 16.8M. At a width of 512 the layers hold 107.1M, the further block
3.8M, and each table 33.6M. So k = 27.0M / (11 × 256²) ≈ 37. With two
tables the model is 61.6M at 256 and 178.0M at 512, the tables 55% and
38% of it; one table saves 27% and 19%. With a lookup memory of 13.0M
added, which does not grow with the width, the same tables are 45% of
74.5M and 35% of 191.1M. **proved**, by counting

The width where the tables equal the layers: 2·V·d = k·L·d² gives
d = 2V / (k·L), and V / (k·L) for one table. With V = 65,536 and L = 11,
k = 12 gives 993 and 496; k = 37, with the further block counted, about
310 and 155. **proved**

### Measured with WPT

Two models of width 256, 11 layers, 32 routed experts, a vocabulary of
65,536 and no lookup memory, trained on the same 1.18B tokens with the
same stages (windows of 2,048, 8,192 then 32,768 tokens, 8,990 updates
of 131,072 tokens), the same seed and the same optimizer, at commit
b7dca7b2f7. One has two tables (61.6M parameters, 19.1 tokens per
parameter, RTX 5090), the other one shared table (44.8M, 26.3 tokens per
parameter, RTX 5080 Laptop GPU). The model with one table has a second
seed ([run-to-run-spread.md](run-to-run-spread.md)).

At the first seed, the model with one table has the lower validation loss
at every update compared: 3.32 against 3.40 at update 5,400, the last on
windows of 2,048 tokens, 2.92 against 2.97 at 8,000, and 2.79 against
2.85 at the end. It copies a repeated
sequence better, 95% of the tokens against 48%, on the 200 prompts of
the `copying` test of `wpt eval`. It writes a number its context states
in 84% of the prompts in English and 90% in French, against 18% and 38%;
those values were measured on the processor. Its
second seed copies 82% of the tokens, writes the stated number in 45% and
50% of the prompts, and ends at 2.85 on windows of its own.

The gap in copying, 34 points at the weaker seed, is larger than the 13
points the two seeds differ by. One run of the model with two tables
cannot settle the gap in loss, 0.06.

- **How the entries of a vocabulary are used** (the reference vocabulary
  of the cobaye family, 16,384 entries, 15,871 learned, read on the
  109,375,400 tokens order `0309` trained on): 30 learned entries never
  seen, 112 at most 10 times, 296 at most 100, 2,736 at most 1,000; the
  never-seen ones include line ends written `\r\n` that the corpus texts
  do not hold, and mid-word pieces such as ` toget`; 3.359 bytes per
  token on these texts. Doubt on those line ends: the job that learns a
  vocabulary and the job that builds a corpus both read the texts as
  held, neither converting line ends, so the entries may come from texts
  the vocabulary's sample held and these tokens did not. Counting CR
  bytes in the sample and in the corpus of one snapshot would settle it.

- The start from the parts (cobaye `32-t100-parts`, order `0329`, one seed): 2.4938 bits per byte on hand-written texts
  against `0309`'s 2.5047.

## Open

- **A second seed of the model with two tables**: the model with one table
  has two, and its gap in loss, 0.06, is the size of a gap that one run
  of the other cannot settle.
- **What gives the gain.** A model with one table made as wide as the
  model with two is large says whether the freed parameters do more in
  the body; a model with two tables started equal says whether the tie
  itself helps, and tests the path for copying above.
- A sweep of vocabularies from 4,096 to 65,536 at an equal total of
  parameters and equal training bytes, with a measure per byte.
- A head of higher rank at a width of 128 to 384 on real text.
- **A code added to the shared row for rare tokens.** A shared table's cost
  falls on rare tokens, so at a few million parameters adding to the input
  row a code composed from the token's index, instead of a second whole
  table, may collect part of what a generated input gains. A trial has to
  show a gain on the tokens with high ids at equal footprint. One such
  composed code, shared spellings by byte n-grams, gained nothing at about
  46 tokens per parameter of footprint
  ([learned-chunking.md](learned-chunking.md)). **hypothesis**
- **A loss that spells the next token.** A head shared by every token,
  which predicts the next token's characters from the hidden state, would
  give rare rows a signal through their spelling. A trial has to lower the
  loss on rare tokens at equal footprint. **hypothesis**
- **Whether any start of the table pays.** A tied table can be started
  from vectors learned on the corpus's co-occurrence counts. Bracket
  first: start it from the trained table of another seed, every other
  weight drawn as usual; no start built from counts should beat a table
  already trained on the same corpus. A gain under 0.022 bits per byte
  closes the idea between about 1M and 3M parameters and under 100
  tokens per parameter; a large one says building the counts is worth
  it, their compute counted in the training cost. **hypothesis**
- **A hierarchical or adaptive head** on a small model: the loss at
  equal data against the whole head, with a score whose active
  parameters count only the share of the head read.
- **The published vocabulary curriculum**: a first stage that reads and
  predicts a smaller vocabulary, the inactive rows out of the softmax, then
  the full one, against a reference reading the same bytes.
- **Rows started from their parts at 10 to 20 tokens per parameter.** Its
  gain at 100 tokens per parameter (0.011) reads as a gain of speed washed
  out; at few tokens it has to pass the seed spread, else it is nothing.
  **hypothesis**
- Whether narrower rows for rare tokens still lose at more tokens per
  parameter, or when the freed parameters widen the whole model.
