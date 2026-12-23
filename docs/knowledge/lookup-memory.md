# Does a parameter do more in a lookup table than in a layer?

This file asks one question: for a small model, whether parameters placed
in tables read by the last tokens are worth more than the same parameters
in layers. The design studied is the one of *Engram*: hashed tables of the
last tokens' N-grams, whose rows are added to a layer's input through a
learned gate.

## Answer

The question is open at small sizes.

- A table lowers the loss for almost no compute, gains most on facts, and
  works best early in the model. **published, agreed**
- A table's compute per token does not grow with its number of rows, and
  its parameters grow in proportion to them. Each token reads one row per
  order of N-gram and per hash head, so it reads orders × heads × row
  width numbers whatever the number of rows R, while the table holds
  orders × heads × R × row width. **proved**, by counting. This is why a
  table pays per unit of compute and not per parameter.
- A table read by the last tokens' ids depends on nothing the layers
  compute, so which rows a text needs is known before the model runs: the
  tables can stay in a larger, slower memory and the rows a batch needs
  be fetched while the earlier layers compute. **proved**, by the
  definition of the lookup; *Engram* makes the same point.
- The gain grows with the logarithm of the number of rows: each 4 times
  more rows adds about the same small step, 0.015 nats at 400M parameters.
  **published, agreed**. Since the parameters grow in proportion to the
  rows, the gain per parameter falls as log(R)/R: each step of gain costs
  4 times the parameters of the step before. **proved**, from that law
- Per parameter a table loses to dense layers. **published, agreed**.
  Against routed experts, parameters that are also read by few tokens, a
  table at an equal total ties or wins a little (*Engram*, at 26.7B).
  **published, one source**. A doubt: two sources may speak against the
  first statement. *SCONE* beats a plain model of the same total during
  training, and *Byte Latent Transformer* finds its tables better than 4
  more layers "in their place". Whether either compares at an equal total
  of parameters stored at inference is not established; their texts would
  settle it.
- The gain of a table shrinks as the model grows. In the one source that
  measures two sizes, a body about 8 times larger gains 0.016 bits per byte
  instead of 0.042 from a table 2.3 times larger. **published, one
  source**, one seed. A related design, the counts of a large text mixed
  into the model's output, gains 40% of perplexity at 117M parameters and
  11% at 70B. **published, one source**
- At a fixed table, its share of the model falls as the square of the
  width, since the layers grow with the square of the width and the table
  not at all: 13.0M is 32% of the body at a width of 256 and 11% at 512,
  in 11 layers. **proved**, by counting
- A lower loss from a lookup does not always give better generated text.
  **published, one source**
- At a width of 256 with a vocabulary of 65,536, a table of 13.0M
  parameters, 17% of the model, lowers the validation loss by 0.05, from
  2.85 to 2.79, with the same training tokens. **measured here**, one run
  with the table and one without. The gap is the same at update 8,000 of
  8,990, and 0.065 at update 5,400. It comes from one run of each model
  with the same seed, so on the same validation windows. Two seeds of a close order without a
  table differ by 0.001 on common windows
  ([run-to-run-spread.md](run-to-run-spread.md)), far below the gap, but
  one pair of seeds does not measure a spread: it is a gap to confirm,
  not a settled gain. The model with one shared vocabulary table and no
  lookup table in [vocabulary-tables.md](vocabulary-tables.md), 44.8M
  parameters, rounds to the same two losses: 2.9172 and 2.7920 for the
  model with the table, 2.9188 and 2.7932 for that one, two distinct runs
  within 0.002 of each other.
  The two reach that loss by opposite changes to the model without a
  table: one adds 13.0M parameters of lookup table, the other removes
  16.8M by sharing its vocabulary table. **measured here**, one run each
- Whether those 13.0M parameters do more in the table than in layers is
  not measured: the model without the table is smaller, not wider. The
  comparison changes the table and, with it, the number of parameters and
  the tokens read per parameter, which are confounds.
- A table of 0.96M parameters, its rows 16 times fewer (0.8M of
  parameters in the tables themselves), keeps none of that gain: its loss
  is that of the model without a table (2.84 against 2.85, and equal at
  update 8,000). **measured here**, one run. Two steps of 4 times fewer
  rows would leave, by the published law, about 0.03 of the gain; the
  measure finds at most 0.01. So the logarithmic law does not reach down
  to tables this small, at least in this model.
- A table does not bring what only the prompt states, by its definition:
  its input is the last tokens' ids, so it returns what training stored
  under that N-gram, and a sequence that appears only in the prompt was
  never stored. **proved**. The measure agrees: the model with the large
  table copies a repeated sequence at 43% of its tokens, the one without
  at 48%, a gap well inside the 13 points that two seeds of one order
  differ by on that test. **measured here**, one run each
- A trained model does not copy through its table: setting the table's
  output to zero after training moves copying by 5 to 7 points, up for
  the small table (69% to 74%) and down for the large one (44% to 37%).
  **measured here**, one run each. The models with the small table, the
  large one and none copy at 70%, 43% and 48%; what differs between them
  is what their layers learned during training, by the table's presence
  or by chance, and these figures do not rank the models.
- A small table gains nothing because each of its rows is shared by too
  many N-grams. A row holds what training wrote for every N-gram hashed
  to it, so with D distinct N-grams over R rows each row serves about D/R
  of them (**proved**), and as D/R grows a row tends to their average and
  tells the layer little. That this sets the threshold seen here is a
  **hypothesis**: it predicts that the gain depends on R/D, so that a
  corpus or a vocabulary with fewer distinct N-grams needs fewer rows.
- A table helps most early in the model because an early layer's state
  holds little more than the current token, and an N-gram's identity is
  what it lacks; a later layer has already gathered it through attention.
  **hypothesis**. It predicts that the gain falls as the table moves
  deeper, as *Engram* reports, and falls less in a model whose early
  layers are only local attention.
- A choice that follows: a small model that must stay small in bytes
  keeps small tables, and one that must stay small in compute takes large
  ones, since a table's parameters grow with its rows and its compute
  does not. Loops bring depth and no knowledge, tables bring knowledge and
  no depth ([experts-and-loops.md](experts-and-loops.md)), so the two are
  the natural pair to try together. **hypothesis**
- A table's gain falls mostly on the tokens inside a word, those whose
  text does not start with whitespace: 79% of the gain for 59% of the
  tokens, 0.053 nats each against 0.021 for the tokens that start a word.
  **measured here**, one run with the table and one without, at a width
  of 96. This fits a table that holds how words go on, the knowledge a
  wider model also buys most of (in the same models, a size step from a
  width of 64 to 96 puts 71% of its gain inside words). Adding to the
  N-grams one more gram, the tokens since the last that starts a word,
  raises the gain inside words from 0.053 to 0.064 nats and changes the
  bits per byte by under 0.01. **measured here**, one run each, a gap
  within the spread between seeds. The mechanism of that gram: a table
  keyed by the last N tokens of a subword vocabulary reads a long word
  through its last pieces only, and across the start of a word it mixes
  two words; a key made of the tokens since the word began (up to 6)
  does neither.
- The same hashed N-gram memory gains the same whether it is added to a
  layer's input or read by its own rank-32 code into the output's
  scores: 0.020 bits per byte on hand-written texts at a width of 96,
  within 0.001 of each other, both mostly inside words. **measured
  here**, one run each. Where the memory enters matters less than what
  keys it.
- A head that reads the memory adds rank to the output and gains nothing
  from it. With scores W·h + W₂·g(e), where g(e) is a code of r numbers
  looked up by the gram and W₂ has V × r parameters, the output's rank
  rises by up to r for no attention or layer compute. Measured with
  r = 32 at a width of 96, it gains what the same memory at a layer
  gains. **measured here**, one run. That the rank adds nothing because
  it does not bind in this regime
  ([width-and-vocabulary.md](width-and-vocabulary.md)) is the reading,
  a **hypothesis**.
- Routed experts chosen by a learned router already act mostly as a
  memory keyed by the current token in small models: the token's id
  alone explains 73 to 89% of the entropy of the first chosen expert in
  most routed layers, from width 64 to 128, without falling as the width
  grows; one layer in the middle reads 50 to 56% at widths 64 and 96. At
  a width of 128 that middle layer reads 82%. **measured here**, one
  model per width. At a width of 96 and 11 layers, over 180 written
  texts, the token's id explains 93% in the first routed layer, 75 to
  81% in the later sparse layers and 53% in the second layer with exact
  attention, and the routers use 3.3 to 4.7 bits of the 5 that 32
  experts allow; experts paired with shuffled tokens read 11%, the bias
  of the estimate. **measured here**, one model. That a layer which has
  just read the whole context routes less by the token is a
  **hypothesis**. A table reads such a memory for one lookup where an
  expert computes it with three matrix products, which is why parameters
  moved from experts to tables might do more. Measured, they do not: at
  a width of 96, half the routed experts moved into Engram's rows at an
  equal footprint reads -0.005 bits per byte on the held-out part and
  +0.007 on hand-written texts, both within the spread between seeds.
  **measured here**, one run each. A token-keyed expert and a table row
  are worth about the same per parameter here. In that exchange the
  tables went from 5,003 to 10,007 rows each and their gain inside words
  did not rise (0.047 nats against 0.053 with half the rows), a figure
  confounded with the 16 experts removed. The routing is lexical by what
  training favours, not by what the router reads: a router fed its input
  less the token's normalized embedding chooses by the token more (87 to
  99% of the entropy, against 53 to 93% without the change) and spreads
  wider over the experts (4.5 to 4.9 bits of 5 against 3.3 to 4.7), and
  gains nothing. So the hypothesis that routing is lexical because the
  router's input is mostly the token's embedding is refuted: the state
  carries the token's identity beyond its embedding. **measured here**,
  one run, 54 written texts. Doubt: the two readings are not on the same
  texts (54 with the change, 180 without), and fewer texts raise the
  estimate (shuffled experts read 20 to 21% on 54 and 11% on 180); on 54
  texts a model of width 96 without the change read 75 to 89% in most
  routed layers. The change did not make the routing less lexical; how
  much more lexical it made it needs both models read on the same texts.
- Counted at an equal usage footprint, a table is a tweak at about 23
  tokens per footprint parameter: on a curve of loss against footprint
  and tokens fitted on the family's references, Engram's raw gain of
  0.017 bits per byte at a width of 96 is 0.009 below the curve, the
  word gram's 0.020 also 0.009, the table read by the output 0.003 and
  half the experts moved into rows 0.002, each under a tenth of a size
  step from 64 to 96 (0.023). Most of the raw gain is the 17% of
  footprint the table adds. **measured here**, one run each; the curve
  passes exactly through its three points, so it carries no error of
  its own, and the gaps sit within the spread between seeds.
- Which N-grams key the table matters little once the table holds
  bigrams and trigrams: N-grams up to 4 tokens (24 tables instead of 16)
  read the same as the word gram, both within 0.003 bits per byte, at a
  width of 96 and about 23 tokens per footprint parameter. **measured
  here**, one run each.
- A second table read by a later layer (layer 6 of 11, beside one at
  layer 2) trained worse: its validation loss was 0.150 above the
  reference's at update 656, where the early stop ended it.
  **measured here**, one run, stopped before its end; whether the run
  had a fault of its own is not checked, so this is a doubt against
  later tables rather than a result.
- At four times those tokens, about 92 per footprint parameter, the raw
  gains hold: Engram 0.012 bits per byte on hand-written texts and 0.015
  on the corpus's held-out part, the word gram 0.017 and 0.023, against
  the mean of three seeds of the reference (2.2 to 3.9 standard errors),
  where at 23 tokens per parameter they were 0.017 and 0.020 written.
  **measured here**, one run of each table against three of the
  reference, before the footprint they add is charged. A raw gain that
  does not fade with four times the tokens reads as a lower ceiling
  rather than faster learning ([size-and-tokens.md](size-and-tokens.md)).
  **hypothesis**, since the gain at equal footprint is not yet counted
  at that length.
- A memory read by meaning, product keys in the design of *Memory Layers
  at Scale* (4 heads, the 16 best of 10,000 rows of width 96, at layer 6
  of 11), does not pay at a width of 96 and about 23 tokens per footprint
  parameter. In place of half the routed experts at an equal footprint
  it loses 0.011 bits per byte on hand-written texts and 0.013 on the
  held-out part, on tokens inside words and at word starts alike; beside
  all the experts (10% more footprint) it gains 0.008 and loses 0.002;
  at the base learning rate instead of the tables' five times it reads
  0.002 and 0.008 better than at five times. Each of these is one run,
  the last two within the spread between seeds. **measured here**, one
  run each. In place of half the experts it led early in validation
  loss (0.12 nats at update 192) and lost by the end, as every capacity
  added in this regime led early and ended level or behind. A memory of about 1M numbers that the text read does not fill is
  the reading. **hypothesis**; it predicts the memory pays only at a
  larger ratio of tokens to memory size.
- At 23 to 46 tokens per parameter, in the cobaye 96, no added memory
  (N-gram tables, a head that reads them, a memory read by meaning), no
  other layout of near and far attention layers and no spelled vocabulary
  table gives a gain that would justify trying it again in that regime.
  **measured here**, mostly one run each; the raw gains of the tables
  that hold at 4 times the tokens (above) are the doubt. The added
  memories, like the layers that keep a state, are worth a new trial only
  in a model that reads enough tokens for capacity to show; where that
  threshold lies is a **hypothesis**.

## Evidence

All figures from published sources in this section are **unchecked**: they
were read through an automatic reader of the papers' pages. Each source
exists under the id or address given.

- *Engram* (2026, arXiv 2601.07372). At an equal total of 26.7B parameters
  and equal compute, against a mixture of experts: loss 1.622 against
  1.634. The best share is 20% to 25% of the parameters not active per
  token; the best place is layer 2. With the table switched off, tests of
  facts keep 29% to 44% and reading tests 81% to 93%.
  Its lookups depend only on the input tokens, so its large tables can
  stay in a slower memory and be fetched ahead.
- arXiv 2606.08347 (2026). 9 layers of width 512 and 18 of width 1,024,
  one seed, so a body about 8 times larger, counting layers × width². Bits per byte 1.251 to 1.209 with
  26M of table at the small size, 1.086 to 1.070 with 60M at the large
  one: a gain of 3.4% against 1.5%.
- *Over-Tokenized Transformer* (2025, arXiv 2501.16975). A model of 400M
  with a hashed table of 12.8M rows of 2 and 3 tokens reaches the training
  loss of one of 1B. Each 4 times more rows: 0.015 less loss. 4.6% slower.
- *SCONE* (2025, arXiv 2502.01637). 419M: perplexity 26.1 to 23.4 with a
  side model of 170M for its table, better than a plain 589M at 24.7. The
  side model is a network whose outputs are stored as the table, so the
  parameters stored at inference may exceed 589M.
- *Byte Latent Transformer* (2024, arXiv 2412.09871). 1B: bits per byte
  0.850 to 0.822 with hashed tables; 4 more layers in their place give
  0.843.
- *Memory Layers at Scale* (2024, arXiv 2412.09764). 134M with memory, 937M
  in all: 0.91 to 3.16 and 7.7 to 18.77 on two tests of facts. At 8B a code
  test goes down.
- arXiv 2510.02375 (2025). 160M with 18M fetched: 34.1 to 40.3 on specific
  knowledge; the same 18M always present: 35.7.
- *Mixture of Lookup Experts* (2025, arXiv 2503.15798). Experts that read
  the token's vector alone, so their output is a table with one row per
  token. 160M active, 100B tokens: a mean score of 38.8 for the dense
  model, 40.8 with 4 such experts and 41.9 with 16, where a mixture of 34
  ordinary experts gives 41.8. The table of the 4 experts holds 1.8B
  numbers, 11 times the active model, for 2 points.
- arXiv 2602.00398 (2026). Feed-forward layers that read the token's
  vector alone, 50B tokens. 245M active: perplexity 22.08 against 23.19
  for a dense 265M. At an equal total of parameters the dense model wins.
- *PEER* (2024, arXiv 2407.04153) and *UltraMem* (2024, arXiv 2411.12364).
  A million experts of one neuron, or a sparse memory 12 times the dense
  part. At 151M dense and 500B tokens and more: loss 2.96 dense, 2.67 with
  the memory, 2.63 with a mixture of experts.
- *Infini-gram* (2024, arXiv 2401.17377). The counts of a text of 5,000B
  tokens mixed with a model of 117M: perplexity 22.82 to 13.71, 40% lower.
  The gain falls to 11% with a model of 70B, and the model had not read
  that text.
- arXiv 2601.21204 (2026). From 280M active. A table should stay under
  about half the parameters, read 3 to 5 tokens, and have its vectors
  scaled up before the layers read them.
- Against: *kNN-LM Does Not Improve Open-ended Text Generation* (2023,
  arXiv 2305.14625). Perplexity 14.8 to 12.6, and readers do not prefer the
  text.

### Counted from the model

A memory of 2 orders of N-gram (2 and 3 tokens) and 8 hash heads per
order has 16 tables. With rows of 16 numbers, a token reads 16 rows of 16,
256 numbers, at any number of rows. With about 50,021 rows per table the
tables hold 16 × 50,021 × 16 = 12.8M parameters; with about 3,126 rows,
0.8M. The gate and the projection to the width add about 0.2M at a width
of 256. The whole memory is 13.0M parameters at a width of 256 and 13.1M
at 512. The 11 layers without it hold 27.0M at 256 and 107.1M at 512, 4
times more for twice the width, so the memory is 32% of the body at 256
and 11% at 512. **proved**, by counting

The gain per parameter under a logarithmic law: if each 4 times more rows
gives a step s, a table of R rows gains s · log₄(R / R₀) above some R₀,
for a number of parameters proportional to R, so the gain per parameter
falls as log(R)/R. **proved**

### Measured with WPT

Three models of width 256, 11 layers, 32 routed experts and a vocabulary of
65,536, trained once each on the same 1.18B tokens with the same stages
(windows of 2,048, 8,192 then 32,768 tokens, 8,990 updates of 131,072
tokens), the same seed and the same optimizer. One has the memory counted
above at layer 2 (74.5M parameters, 15.8 tokens per parameter, commit
d0d454b22b, RTX 5080 Laptop GPU), one has the same memory with tables of
about 3,126 rows, 16 times fewer (62.5M, 18.9 tokens per parameter, commit
8777a037b8, RTX 5090), and one has none (61.6M, 19.1 tokens per
parameter, commit b7dca7b2f7, RTX 5090).

The large table lowers the validation loss by 0.05 against no table:
2.79 against 2.85 at the last update, 2.92 against 2.97 at update 8,000,
and 3.34 against 3.40 at update 5,400, the last update on windows of
2,048 tokens, so the gain is there from 60% of the run on. The small
table ends at 2.84 and equals no table at updates 5,400 and 8,000, at
3.40 and 2.97. One update later, the first on windows of 8,192 tokens,
the model without a table reads 3.330, a figure that does not compare
with losses on windows of 2,048
([run-to-run-spread.md](run-to-run-spread.md)). On the `copying` test of `wpt eval`, 200
prompts each, the models with the large table, the small table and none
write 43%, 70% and 48% of the repeated sequence's tokens, and the share
of sequences written whole ranks them in the same order. With the
weights that turn the table's rows into what it adds (W_V) set to zero in
the trained model, the same test gives 74% of the tokens and 54% of the
sequences whole for the small table (69% and 50% with it, on the same
machine), and 37% and 19% for the large one (44% and 24% with it). The
models differ by their table and, with it, by their number of parameters
and of tokens per parameter: the comparison says what the table adds to
this model, not what its parameters would do elsewhere.

- At a width of 96 (cobaye family, the size 96 trained on half its
  tokens, 107M, about 23 per footprint parameter, seed 195936478, one run
  each), the bits per byte on the hand-written texts are 2.1910 without a
  table (the reference `cobaye-0200`), 2.1741 with a table of 16 × 5,003
  rows of width 16 at layer 2, and 2.1710 with the word gram added. The
  split by word start reads each text from its start over at most 1,023
  tokens, 688,490 tokens in nine languages.
- On the held-out part the reference reads 1.4711. Engram up to 4-grams
  (row `0212`) reads 2.1721 written and 1.4527 held-out. Product keys in
  place of 16 of 32 experts (`0221`) read 2.2020 and 1.4838, beside all
  32 (`0229`) 2.1827 and 1.4733, and beside all 32 at the base rate
  (`0235`) 2.1811 and 1.4657. Engram at layers 2 and 6 (`0213`) reads
  3.9065 in validation loss at update 656 against 3.7563.
- The curve of loss against footprint and tokens passes exactly through
  size 64 at 107M (`0191`, 2.3054), size 96 at 107M (`0200`) and size 96
  at 214M (`0197`, 2.0746).
- At 428M tokens (`96x4`) the reference reads 2.0192, 2.0210 and 2.0121
  over three seeds (held-out 1.2981, 1.3015, 1.2913); Engram (`0250`)
  reads 2.0054 and 1.2820, and with the word gram (`0251`) 2.0008 and
  1.2738, one seed each.
- The rank head (`96h-memhead32`, one seed) has its own tables of 5,003
  rows with the word gram, a code of rank 32 and a W₂ of 32 × 16,384
  starting at zero. It reads 2.1714 bits per byte on the hand-written
  texts and 1.4458 on the held-out part, against 2.1710 and 1.4476 for
  the word gram at layer 2; footprint 5.58M against 5.47M, 61.4 MFLOP per
  token.
- Routing against the token, our own (cobaye, 32 routed experts of a
  latent half the width, top 2, layers 4 to 11, models of widths 64, 96
  and 128, one each): the mutual information between the token id and the
  first chosen expert over that expert's entropy, on 54 hand-written
  texts at 64, 96 and 128 and 180 at 96 trained on half its tokens.
  Pairing the experts with shuffled tokens reads 20 to 21% on 54 texts
  and 11% on 180, the bias rare tokens give the estimate; every layer
  reads far above it.

## Open

- **Tables against layers at an equal number of parameters, under 500M.**
  A measure trains one shape with no table, with the order's tables and
  with tables 4 times larger, each at the same total of parameters by
  changing the width, and compares the loss, `general_knowledge` and
  `copying` of `wpt eval`.
- **Whether a table pays depends on the total of parameters.** The gain of
  a table shrinks as the model grows, and its share of the model falls as
  the square of the width. Which of the two shrinks faster decides at
  which sizes a table is worth its parameters. A measure repeats the
  comparison above at two totals at least, with and without the table at
  an equal total.
- **The spread between two runs of these orders.** How far do the loss
  and the copying test of the width-256 models with and without the table
  move by chance? The same order trained again with another seed would
  say. Until then the gap of 0.05 in loss rests on being the same at two
  updates and on the spread of a close order, and the copying figures of
  these models have no spread of their own.
- **Ten times the rows at a width of 96.** Do 50,021 rows per table, 1.8
  times the footprint, pay for their footprint? Measuring it would give
  the slope of the logarithmic law at 4.7M of usage footprint. The one
  doubling measured (5,003 to 10,007) is confounded.
- **Between 0.8M and 12.8M of tables.** A table of 3.2M, 4 times smaller
  than the large one, gains about 0.035 if the published step of 0.015
  holds down to it, and nothing if the gain needs a number of rows per N-gram.
- **The rows a corpus needs.** Counting the distinct 2-grams and 3-grams
  of the training text gives D; the hypothesis above predicts that the
  gain appears near a fixed R/D, which a second vocabulary or corpus would
  test.
- **The layer the table feeds.** Layers 2, 4 and 8 at one size test that
  the gain falls with depth. Predicted, not measured: layer 1 and layer
  2 within 0.01 bits per byte at a width of 96.
- **The rate of the rows.** A hashed table's rows train at 5 times the
  model's rate, a factor never varied. A row is read by few tokens, so
  its updates are rare. A trial at 1.6 and 16 shows whether the factor
  binds: predicted a gain of 0.005 bits per byte or more at 16 and as
  much lost at 1.6, refuted if both land within 0.005.
- **The word gram on more seeds.** Its gain on written texts is -0.020
  bits per byte at 23 tokens per footprint parameter, one seed.
  Predicted, not measured: -0.015 to -0.025 on each of two more seeds.
  At 92 tokens per parameter one seed gives -0.017 against the mean of
  three references.
- **The tables' gains at equal footprint with 4 times the tokens.** The
  curve of loss against footprint needs a width of 64 trained on 428M
  tokens, which is not measured, so whether the raw gains that hold at 4
  times the tokens lower the ceiling at equal footprint is unknown.
- **Rows in storage, about 100 times more of them** (**hypothesis**, not
  measured). A hashed table's rows are known before the model runs,
  so they can live in storage and count at the storage rate
  ([counted-ngram-store.md](counted-ngram-store.md)), far past the few
  million rows measured; the published gain grows with the logarithm of
  the rows. A trial reads the loss gained against the storage's cost.
  Predicted: 0.02 to 0.05 bits per byte, with low confidence.
- **Where a memory read by meaning would pay.** Not measured: at an early
  layer against a middle one (predicted within 0.005 bits per byte; the published layers
  sit in the middle); 8 experts and 16,384 rows at the footprint of 16
  experts and 10,000 rows (0.005 gained if the memory is worth more per
  parameter than the experts); with an N-gram table holding the word
  gram (predicted to add, since one keys the last tokens and the other
  the context's meaning); and, with context routing and the word gram,
  at a width of 64, where each gain was predicted of the same sign and
  at least half its size at 96.
- **Whether a learned router does more than a hash of the token id at
  small sizes.** A trial trains the same model with every layer routed by
  a hash of the id, by a learned router, and mixed. Predicted: within
  0.022 bits per byte of each other. No router worse by 0.03 or more
  would say that the context's share of the choices carries what the
  token cannot, and that routing by context pays.
- Whether the tables' size should follow the model's width.
- Tables with loops: whether a looped model reads the table at every pass
  to advantage.
- Whether the gain in loss shows in generated text.
