# How should a model's choices change with its size?

This file asks one question: which choices of a model and of its training
stay the same from a few million parameters to a few billion, which must
change, and in which direction. It gathers what the other files of this
folder say about size, and each line names the file that holds its
evidence.

## Answer

No choice here is measured over the whole range. What is known gives a
direction for most choices and a value for few.

### What follows the size by a rule

- **Reading a small trial for a large model.** A gain whose cause is a
  limit of the small model, such as the vocabulary table's share of the
  parameters, fades as the model grows; only a gain that holds or grows
  over several sizes, each near its best settings, speaks for large
  models ([small-to-large.md](small-to-large.md)). **measured here** at
  two sizes, with one source

- **The training tokens.** 15 to 20 tokens per parameter, every parameter
  counted, when each token is read once
  ([size-and-tokens.md](size-and-tokens.md)). **published, agreed**. The
  ratio is fixed because the best size grows about as the square root of
  the compute; at an exponent of 0.46 it would grow 1.45 times for 100
  times the compute. **proved** from the published exponents
- **Training past the best ratio.** A model of fixed size keeps
  improving to at least 1,000 tokens per parameter (10,000 at 150M), with
  no plateau seen; what more tokens remove halves every 6.7 times the
  tokens, and near 150 tokens per parameter it is half of what the size
  term still holds, at any size ([size-and-tokens.md](size-and-tokens.md)).
  Measured at 4.67M (cobaye 96): each doubling from 46 to 183 tokens per
  parameter gains the same 0.055 bits per byte, no fading seen yet.
  **published, agreed** for the first, **proved** from one refit for the
  second
- **Attention's share of the compute.** Over windows of T tokens it adds
  T/(12·d) to the count 6·N·D at a width d, so it weighs most in narrow
  models with long windows ([size-and-tokens.md](size-and-tokens.md)).
  **proved**
- **The size of an update.** It grows about as the square root of the
  training tokens and as the size to the power 0.087 at fixed tokens, so
  at a fixed number of tokens per parameter about as N^0.5: 10 times the
  size wants about 3.2 to 3.6 times the tokens per update
  ([batch-and-updates.md](batch-and-updates.md)). **published, agreed**
  for the tokens, **proved** for the consequence
- **What the model can hold.** About 2 bits of knowledge per parameter for
  facts seen often: about 15 MB at 60M parameters, 250 MB at 1B. A small
  model cannot be asked for the facts of its corpus, at any training
  ([size-and-tokens.md](size-and-tokens.md)). **published, agreed**
- **The share of the vocabulary's tables.** Two tables hold twice the
  vocabulary times the width, while the layers grow with the square of
  the width, so the tables' share falls as the model widens. With 65,536
  entries and 11 layers with routed experts, the two tables are 55% of
  the model at a width of 256 and 38% at 512, and 45% and 35% once a
  lookup memory of 13.0M is added. They outweigh the layers below a width
  of 2V/(k·L), V the vocabulary, L the layers and k a layer's parameters
  over d². For 11 plain dense layers, k = 12, that is about 990 with two
  tables and 500 with one; with many routed experts, k about 37, about
  310 and 155 ([vocabulary-tables.md](vocabulary-tables.md)). **proved**,
  by counting
- **The best vocabulary.** The best number of vocabulary parameters grows
  as the other parameters to the power 0.83, from a width of 512 up. At a
  fixed depth that makes the best vocabulary grow as about the width to
  the power 0.66: twice the width, about 1.6 times the vocabulary
  ([width-and-vocabulary.md](width-and-vocabulary.md)). **published, one
  source** for the law, **proved** for the consequence
- **The experts' share of the body.** A routed expert grows with the
  square of the width when its widths follow the model's. In the shapes
  counted, where the rest of the body grows 2.3 times for twice the
  width, 32 experts are 43% of the body at a width of 256 and 56% at 512,
  so the number of experts weighs more on the stored size as the model
  widens ([experts-and-loops.md](experts-and-loops.md)). **proved**, by
  counting, for those shapes
- **The active share of a mixture.** About 20% of the parameters active
  per token is best, and the share does not move from 2B to 7B
  ([experts-and-loops.md](experts-and-loops.md)). **published, one
  source**. Nothing measures it under 2B.
- **A gain in nats shrinks with the size even when its worth does not.**
  A change worth a fixed factor k in parameters lowers a loss
  E + A·N^(−α) by A·N^(−α)·(1 − k^(−α)), which falls as the model grows.
  Gains are compared across sizes as parameters or tokens saved
  ([layer-changes.md](layer-changes.md)). **proved**. The gains in nats
  below that fall with the size are read with this in mind.
- **A learning rate that falls to zero.** Its gain over one that stops at
  a tenth grows with the tokens per parameter, 1.6% at 200 and 0.77% at
  20, and turns into a loss at 2. The size changes along with the ratio
  between the first two figures, a confound
  ([training-recipe.md](training-recipe.md)). **published, one source**,
  **unchecked**
- **A drafter's gain, by the batch.** Checking several drafted tokens in
  one pass reads each weight once, as writing one token does, so it costs
  nearly nothing while the pass waits on memory. A large batch already
  raises the operations per byte read, so a drafter gains less as more
  sequences are written at once
  ([speculative-decoding.md](speculative-decoding.md)). **proved**, under
  the roofline model

### What a small model must do differently

- **A store of counted N-grams beside it.** At about 1M parameters and
  100 tokens per parameter, counts of 1 to 4 tokens over its own training
  text, mixed into its prediction, gain 0.16 to 0.17 bits per byte on
  hand-written texts and 0.08 on the cost-adjusted score with the store
  counted as storage ([counted-ngram-store.md](counted-ngram-store.md)).
  **measured here**, three seeds, one size; the gain should shrink as
  the model widens.
- **A rate of its own.** A model of 2.9M parameters with NorMuon trains
  best at a peak rate near 0.026 to 0.032, eight times the rate it took
  from a model 4 to 16 times wider, and gains 0.07 bits per byte from it
  ([learning-rate.md](learning-rate.md)). **measured here**, three seeds.
  At width 96 the same rate gains only 0.017 held-out and 0.009 on
  hand-written texts, so the gap to the inherited rate shrinks as the
  width grows; how the best rate itself moves is open.
- **Width before depth under a large vocabulary.** At 2.9M parameters and
  16,384 entries, trading 3 of 11 layers and a third of the experts for a
  width of 80 instead of 64 gains 0.024 bits per byte on hand-written
  texts at the same footprint, and the gain shrinks again at 112
  ([width-and-vocabulary.md](width-and-vocabulary.md)). **measured
  here**, five seeds at 80, one at the other widths. One size up, at a
  width of 96 (171 entries per dimension), the same trade gains nothing
  shown (three seeds), so it pays only past a ratio of entries per
  dimension that lies between 171 and 256.
- **Small updates to bring copying.** At a fixed window, the tokens until
  a model copies from its context grow as the tokens per update to the
  power 0.63, about the same from 70M to 2.8B, so a model that reads few
  tokens reaches copying through small updates
  ([batch-and-updates.md](batch-and-updates.md)). **published, one
  source**. A doubt: the source may give the updates rather than the
  tokens, and its text would settle it.
- **A gap counts only above the spread between seeds of its own size.**
  Under 10M parameters two seeds differ by 0.002 to 0.025 bits per byte,
  with no steady fall from 2.9M to 9.2M. Published sources give about
  0.01 nats from 80M. At 45M one pair of runs, 0.001 apart, gives no
  spread to scale ([run-to-run-spread.md](run-to-run-spread.md)).
  **measured here**, three seeds at each of three sizes under 10M and two
  runs at 45M; **published, agreed**, **unchecked**, from 80M. That the
  spread shrinks at larger sizes is a **hypothesis**
- **One seed does not sharpen a gap.** Two models of one seed differ by a
  gap as noisy as two runs that share nothing, at 2.9M
  ([run-to-run-spread.md](run-to-run-spread.md)). **measured here**, three
  changes at two seeds each. A rerun of one order at one seed that does
  not repeat bit for bit spreads two to three times less than a new
  seed, at 2.9M and 37 tokens per parameter (same file); **measured
  here**, three runs of each kind
- **A weight changed while reading (In-Place TTT) pays at 4B and not
  under 10M.** At 4B with window attention it raises a long-context test
  by 17 points; at 2.9M with attention that also reads distant tokens,
  switched off at use it costs under 0.01 bits per byte
  ([long-context.md](long-context.md)). **published, one source**,
  **unchecked**, at 4B; **measured here**, one model, at 2.9M. Whether
  the size or the attention makes the difference is not separated
- **A ranking at a smaller size is right four times in five.** The
  ranking of two training recipes at 150M gives the better one at 1B in
  about 80% of the comparisons
  ([run-to-run-spread.md](run-to-run-spread.md)). **published, one
  source**, **unchecked**
- **A smaller vocabulary, or none.** A narrow model has a floor of width
  set by its vocabulary: with 65,536 entries a width of 256 copies from
  its context and a width of 128 does not
  ([width-and-vocabulary.md](width-and-vocabulary.md)). **measured here**,
  one run at a width of 128. A doubt: that model also had 21 layers
  instead of 11, a third of the updates and 3 times the tokens per update,
  so its failure may come from its training. Under that width the
  vocabulary shrinks, or the model reads bytes
  ([learned-chunking.md](learned-chunking.md)). **hypothesis**
- **One table for the input and the output.** Sharing costs nothing or
  gains a little from 120M to 600M. At a width of 256 with 65,536
  entries, one table, 44.8M parameters, copies a repeated sequence far
  better than two, 61.6M: 95% and 82% of the tokens at two seeds against
  48%. Its loss is 0.06 lower at the first seed, a gain not shown with
  one run of the model with two tables
  ([vocabulary-tables.md](vocabulary-tables.md)). **published, agreed**
  above 120M; **measured here**, three runs. What sharing saves is 27% of
  the model at a width of 256 and 19% at 512, so it matters most to the
  narrowest models. **proved**, by counting
- **Full precision.** Three-valued weights lose more the smaller the
  model (**published, agreed**), and win per byte only above a few
  hundred million parameters (**published, one source**)
  ([bits-and-parameters.md](bits-and-parameters.md)). If a coarse weight
  were worth a fixed share of a precise one, the gap at an equal number
  of parameters would fall as A·N^(−α) (**proved**); measured, it falls
  11 times from 48M to 700M, which asks an α near 0.9, from two sources.
  Parts kept precise cap the saving: with a share s precise and the rest
  at b bits, a model takes s + (1 − s)·b/16 of its bytes, so three values
  divide the bytes by only 2 to 2.4 when the tables are 35% to 45% of the
  model, as at widths of 512 to 256. **proved**. The saving grows as the
  tables' share falls with the width; that this sets the crossing is a
  **hypothesis**
- **Fewer experts.** A mixture of experts needs tokens before each expert
  pays, and a small model reads few
  ([experts-and-loops.md](experts-and-loops.md)). **hypothesis**. At
  2.9M and 37 tokens per parameter, a near-dense layer of the same
  footprint ends where 32 experts end on text outside the corpus, and
  dropping 30 of the experts loses more on the corpus's own held-out
  text than outside it. **measured here**, one seed each, every gap
  under one seed's noise.
- **Shared layers with many small experts, if the limit is the number of
  parameters.** At an equal number of parameters they beat a dense model
  by 0.036 nats at 44M and 0.012 at 244M, for about 1.7 times the
  training time ([experts-and-loops.md](experts-and-loops.md)).
  **published, one source**. At equal compute a second source finds them
  0.038 behind at its smallest size, in a range from 114M. **published,
  one source**
- **Loops, if the limit is the number of parameters.** At an equal number
  of parameters a loop beats the same model run once
  (**published, agreed**). In the one source that measures it at four
  sizes with 8 loops, the gain falls from 0.12 nats at 140M to 0.046 at
  770M, then holds at 1.3B; other sources do not show it growing as the
  model shrinks (**published, one source**, under a doubt). At equal
  compute a loop with ordinary addition between passes loses to a deeper
  model (**published, agreed**), by about 0.01 nats more per loop, and by
  less as the model grows, from 0.039 at 170M to 0.025 at 1.3B
  (**published, one source**). With the passes' changes decayed toward
  the loop's input, it ties a standard model of equal compute at 191M and
  gains 0.02 at 374M, with unshared layers around the loop; the decay's
  gain over a plain loop falls from 0.058 at 191M to 0.042 at 374M, and
  nothing is measured under 191M
  ([experts-and-loops.md](experts-and-loops.md)). **published, one
  source**. At 45M parameters, 2 loops with a lookup table lower the loss
  by 0.14 for 3 times the compute. **measured here**, one run each. At
  about 1M parameters and width 32, a loop over the first layers loses
  about 0.11 bits per byte against the deeper model, with or without the
  decay, at a quarter of the rate, or in Loopback's shape storing 18%
  fewer layers, where the cost-adjusted score still lost 0.041 (two
  seeds). **measured here**, one or two seeds each
- **The shape of a loop, at every size.** Loop the middle layers, with
  unshared layers before and after; start every pass from the prelude's
  output with the previous pass gated in from zero; give each pass its
  own residual mix and its own keys and values
  ([experts-and-loops.md](experts-and-loops.md)). **published, agreed**.
  On a cost-adjusted score a loop wins only by storing fewer layers for
  the same applications. **proved**, the arithmetic
- **Lookup tables that grow slower than the model.** The gain of a table
  shrinks as the model grows; a table of 13.0M parameters lowers the loss
  of a model of 61.6M by 0.05, and one 16 times smaller does nothing
  ([lookup-memory.md](lookup-memory.md)). **measured here**, one run each.
  Whether those parameters do more in layers at an equal total is open.
- **NEFTune's alpha by width, length and embedding size.** Its noise
  per element of the input embeddings has a root mean square of alpha /
  sqrt(3 L d), L the pass's padded length and d the width, whatever the
  embeddings' size (**proved**). At width 256, passes of about a
  thousand tokens and embeddings of root mean square 4.8, alpha 5 gives
  noise of 0.1% of them (**measured here**, 8 passes), and it trained as
  plain fine-tuning did at every budget
  ([assistant-fine-tuning.md](assistant-fine-tuning.md)). **measured
  here**, 3 seeds
- **No dynamic fine-tuning on a weak start.** It raises only the tokens
  the model already gives 0.1 or more, and pushes down those it gives
  under 0.01: on a model of 32M parameters whose median probability of an
  assistant's token was about 0.02, it raised the plain loss above the
  start, where the paper's 1.5B to 8B models gained
  ([assistant-fine-tuning.md](assistant-fine-tuning.md)). **measured
  here**, 3 seeds; the threshold is a **hypothesis**, and so is its use
  as an extra step after enough plain fine-tuning

### What changes as the model grows

- **Settings found small carry to a large model only under a
  parametrization that scales them.** Under µP or CompleteP the best rate
  and initialization stay put as width and depth grow, from a base width
  of about 256; the rate's fall with the tokens read, the weight decay's
  timescale and the batch follow rules of their own
  ([settings-that-transfer.md](settings-that-transfer.md)). **published,
  agreed**

- **What a size step buys at small widths.** From a width of 64 to 96 at
  171 to 256 vocabulary entries per dimension, 71% of the gain falls on
  tokens inside a word, copying gains under half of what unseen tokens
  gain, and the gain is the same at every position in the context
  ([where-small-models-lose.md](where-small-models-lose.md)). **measured
  here**, three seeds per width; past 96 not measured

- **Depth.** The best depth rises with the size. With subwords it is
  about 5 layers at 40M, 12 at 130M and 24 at 370M, as N^0.71; with
  bytes it follows 5.3 × (N / 1M)^0.46 from 0.3M to 50M, about 29 layers
  at 40M, six times the first ([depth-and-width.md](depth-and-width.md)).
  **published, one source** each; the two disagree, a doubt. The depth
  below which the loss falls off rises with the size as well, from under
  2 layers in one source to under 10 at about 1B in another.
  **hypothesis**, read across sources. A learning rate found at one depth
  does not carry to another. **published, one source**. The two pull
  apart: a series that shares its settings keeps one depth, and the best
  series changes it. At a fixed number of parameters, the keys and values
  a model keeps per token grow as the square root of its depth: 4 times
  deeper, twice the cache. **proved**, by counting
- **Copying needs the tokens, not only the width.** A model of width 512
  that read 1.9 tokens per parameter copies nothing; one that read 19
  writes 89% of a repeated sequence
  ([size-and-tokens.md](size-and-tokens.md)). **measured here**, one run
  of each model, confounded by a loop, one table fewer and a different
  number of updates
- **A loop costs at generation too.** Each pass keeps its own keys and
  values of the prompt: a model of `loops + 1` passes keeps that many
  times what one pass keeps of it. The tokens written may keep the last
  pass's alone, in one model of 1.4B trained with a loss on every pass
  ([experts-and-loops.md](experts-and-loops.md)). **measured here**, and
  **published, one source**. A loop whose passes start again from the
  embedding and read the earlier tokens through the previous pass's output
  keeps one pass's while writing, measured at 113M only. **proved** and
  **published, one source**
- **Writing an answer catches up with choosing it.** From 0.1B to 104B,
  small models answer worse when asked than when their answers are ranked
  by likelihood, and size and instruction data reverse it
  ([size-and-tokens.md](size-and-tokens.md)). **published, one source**
- **Bytes lose their advantage.** At an equal number of parameters bytes
  beat tokens from 200M to 3B, and the tables they remove are a smaller
  share of a larger model; at equal compute tokens win
  ([learned-chunking.md](learned-chunking.md)). **published, one source**,
  **unchecked**. So the gain of bytes should be largest at the smallest
  sizes, where nothing measures it. **hypothesis**
- **Learned cuts become possible.** A model that learns where to cut its
  text passes a model of tokens only after 30B to 100B bytes of training
  (**published, one source**, **unchecked**). At 20 tokens per parameter
  of about 4.6 bytes, 92 bytes per parameter, only a model above 0.33B to
  1.1B parameters reads that much
  ([learned-chunking.md](learned-chunking.md)). **proved**, by counting;
  that the delay in bytes does not shrink with the size is a
  **hypothesis**
- **Some changes to the layers pay only on large models.** The first
  layer's values carried to every layer gain from 82M to 468M; removing
  from the attention the part along the token's own value gains more the
  larger the model, and most other changes are measured from 400M
  ([layer-changes.md](layer-changes.md)). **published**, **unchecked**.
  Predicting several tokens from one position turns from a loss at 0.3B
  to a gain at 1.3B. **published, one source**, **unchecked**
- **What adds storage pays small; what adds computation pays only once
  storage stops binding.** A model holds about 2 bits of knowledge per
  parameter whatever its depth or loops, so where its loss on text is
  bound by what it can hold, a part that adds stored facts (a counted
  store, a larger or better vocabulary, a learning rate that fills the
  weights faster) gains, and a part that adds computation over the same
  weights (a loop, a richer layer, a state) gains little or loses.
  **hypothesis** that unites the measures here: at about 1M parameters
  and 100 tokens per parameter, the store gains 0.165 bits per byte and
  every loop, layer change and growth gains nothing visible
  ([experts-and-loops.md](experts-and-loops.md),
  [counted-ngram-store.md](counted-ngram-store.md)). The sizes where the
  published gains of computation start: loops from 44M (*MoEUT*) and
  more often 140M to 240M (*Parcae*, *Loopback*, *Hyperloop*), with a
  loss still at 135M (*Mixture-of-Recursions*); layers that keep a
  state from 300M (below). Our family spans 0.6M to 7M parameters
  outside the tables, one to two orders of magnitude under them.
  **published**, one source each, figures unchecked here
- **More tokens per parameter favours stored layers over a loop.** A loop
  that runs the same applications from fewer layers loses ground as it
  reads: here its gap to the deeper model grew from a lead at a third of
  training to 0.41 nats at the end (about 1M, 100 tokens per parameter,
  one seed), and *Hyperloop*'s lead over a deeper model of equal depth
  vanished at about 740 tokens per parameter. Mechanism: training past
  the best ratio fills the weights, and then the model with more of them
  holds more. **measured here** and **published, one source**; the
  mechanism a **hypothesis**. So training longer does not make a loop
  pay; a larger model, or a task bound by computation, might
- **Layers that keep a state.** Under 200M none beats attention at an
  equal number of parameters, and mixed with attention they gain from
  300M; from 400M they alone beat attention alone
  (**published, agreed**, **unchecked**). The best mix is 3 to 6 of them
  for one layer of attention, at 340M and 1.3B
  ([layer-changes.md](layer-changes.md)). **published, one source**,
  **unchecked**. At about 1M parameters and 100 tokens per parameter,
  two window layers made Gated DeltaNets change nothing visible
  (+0.004 bits per byte). **measured here**, one seed
- **Fewer readings of a scarce text.** On 200M tokens the best number of
  passes is 16 at 150M and 300M parameters and 8 at 600M and 1.4B
  ([reading-scarce-text.md](reading-scarce-text.md)). **published,
  agreed**. The best weight decay follows the parameters per distinct
  token, at about 1.07 times that ratio from 0.75 to 3. **published, one
  source**. Nothing measures either under 15M parameters.
- **The optimizer matters less.** Optimizers on whole matrices save 1.4
  times the tokens at 130M and 1.1 times at 1.2B
  ([training-recipe.md](training-recipe.md)). **published, agreed**,
  **unchecked**
- **Coarse weights and many experts become worth their cost**
  ([bits-and-parameters.md](bits-and-parameters.md),
  [experts-and-loops.md](experts-and-loops.md)). **published, agreed**
- **A teacher is already there.** A series trains a larger model beside
  each small one; imitation pays only when the teacher exists and the
  student reads few tokens
  ([teachers-and-specialists.md](teachers-and-specialists.md)).
  **published, one source**. In one source a student under a tenth of its
  teacher's size loses and one of a fifth or more gains; the student's
  size changes with the ratio, a confound. **published, one source**,
  **unchecked**
- **Domain specialists averaged.** Against one model of equal compute,
  their average gains on the domains seen 10% of perplexity at 125M and
  6% at 1.3B, and on unseen domains turns a 13% loss at 125M into an 8%
  gain at 1.3B ([teachers-and-specialists.md](teachers-and-specialists.md)).
  **published, one source**, **unchecked**, two sizes

- **What a held-out part of the corpus measures.** A larger model scores
  better on it than its training deserves, since it memorizes more of
  what the training text still holds of it; a text from outside the
  corpus does not move this way
  ([held-out-text.md](held-out-text.md)). **published, one source**,
  **unchecked**; the cause is a **hypothesis**
- **Forecasting.** A power law of loss against compute fitted on small
  models gave a model of 360 times their compute within 1%
  ([predicting-a-larger-model.md](predicting-a-larger-model.md)).
  **published, one source**, **unchecked**

### How often a parameter works

One reading holds the statements above together. **hypothesis**

- A model has two budgets, its parameters and its compute per token, and
  what a choice costs depends on which is short.
- A small model is short of parameters. A parameter that is read for few
  tokens, or that repeats another, is the costly one: a second vocabulary
  table, an expert that runs for one token in eight, a lookup row. Compute
  is what it can add: the same layers run again raise the loss less per
  parameter than anything else measured here, and in one source the gain
  of a loop at an equal number of parameters is largest at the smallest
  sizes.
- A large model is short of compute. It adds parameters that cost no
  compute, many experts of which few run, lookup tables, and avoids
  running a layer twice: at equal compute a deeper model beats a loop with
  ordinary addition between passes at every size measured. One source
  finds a loop with decayed passes at or ahead of it from 191M to 3B.
- Inside the layers the rule is the same at every size: a matrix whose
  numbers are shared or of low rank loses to a whole one
  ([layer-changes.md](layer-changes.md)). Sharing pays between whole
  parts that do the same job, two tables or two passes, not inside a
  part.
- So the small model is not the one with the most distinct parameters,
  and the large one is not the one that can afford more compute: the
  evidence points the other way on both. What a small model wants is
  every parameter at work on every token, more than once if needed.

### The shapes these give

The statements above, read together, give a shape for each range of
parameters. Each shape is a reading of them, not a measured best.
**hypothesis**

- **How text enters.** Under 30M parameters text enters as bytes cut at
  spaces, or through a vocabulary of a few thousand entries, since a
  narrow model has a floor of width set by its vocabulary and the gain of
  bytes should be largest at the smallest sizes. From 30M to 150M the
  vocabulary is sized to the width. From 150M to 1B it has tens of
  thousands of entries. Above 1B a vocabulary still serves, or learned
  cuts over bytes, since a model learns where to cut only after more
  bytes than a smaller one reads at 20 tokens per parameter.
- **Its tables.** Under 30M parameters the model has one table, or none.
  From 30M to 1B it has one table for the input and the output. A
  lookup table joins from 30M to 150M only if it beats layers at an
  equal total of parameters. From 150M to 1B lookup tables
  take a falling share of the model, since their gain shrinks as the
  model grows. Above 1B lookup tables are there for compute, not for
  size, since a large model is short of compute.
- **Its body.** Under 30M parameters its depth is open, since the two
  laws of depth disagree there: the one for subwords, carried under its
  range, gives about 2 to 4 layers from 10M to 30M, and the one for bytes
  15 to 25. The body
  has few experts, since each expert needs tokens a small model does not
  read, and loops, since a small model is short of parameters. From 30M
  to 150M its depth rises from about 5 to 12 layers with subwords, it
  carries the first layer's values on, and loops with passes chosen by
  token. From
  150M to 1B its depth rises with the size, and layers that keep a state
  are mixed with attention. Above 1B it has many experts, and coarse
  weights where bytes are the limit, since both become worth their cost
  as the model grows.
- **How it is trained.** Under 30M parameters the updates are small,
  since their size follows the number of training tokens and a small
  model reads few. Doubt: the one measure here, at 2.9M parameters and
  37 tokens read per parameter, lost 0.134 bits per byte with updates
  four times smaller at half the rate, one run, so it does not separate
  the size of an update from the rate; the size of an update at both
  extremes at each of two rates would. It reads its text several times if text is scarce.
  From 30M parameters up it reads 15 to 20 tokens per parameter. From 30M
  to 150M it trains with an optimizer on whole matrices, whose saving of
  tokens is larger at the smaller size.

## Evidence

The evidence for each statement is in the file its line names. Two things
hold for any comparison of sizes or of choices, and come from measures
made with WPT.

- **Two validation losses compare only on windows of one length.** The
  model of 61.6M parameters without a lookup table reads 3.400 at update
  5,400, the last on windows of 2,048 tokens, and 3.330 one update later,
  the first on windows of 8,192
  ([run-to-run-spread.md](run-to-run-spread.md)). Set beside the 3.335
  of the model of 74.5M with a lookup table at update 5,400, the second
  figure hid a gap of 0.065 that was there on common windows, and that
  ended at 0.053 ([lookup-memory.md](lookup-memory.md)). **measured
  here**, one run each
- **A test of copying moves between runs by more than the choices
  compared.** Three models that differ by one table copy 43%, 48% and 70%
  of a repeated sequence, in an order no choice explains
  ([lookup-memory.md](lookup-memory.md)). **measured here**, one run each

## Open

Each measure names the sizes it needs. A series answers a question when
the same change is measured at three sizes at least, with the same tokens
per parameter at each.

### Before any comparison

- **The spread between two runs of one order.** Measured from 2.9M to
  9.2M with three seeds; still to measure at one larger size at least.
  Every gap below is read against it.

### On the model as it is, one change at a time

- **One table against two with another seed**, at 60M, then at one size
  under it and one above.
- **The first layer's values carried to every layer**, at 60M, then at the
  ends of the series if it gains.
- **A learning rate that falls to zero**, at 20 tokens per parameter.
- **The number of experts by size**: 8, 16 and 32 at two sizes, to find
  the tokens an expert needs.
- **A lookup table against layers at an equal total**, at two sizes, to
  find where the table stops paying.
- **A share of masked tokens in the loss**, at 60M, with the copying test.

### The vocabulary by size

- **A sweep of vocabularies at each width**: 4,096 to 65,536 at widths of
  128, 256 and 512, at an equal total of parameters and equal bytes of
  text, measured per byte. It gives the vocabulary a width wants, and the
  floor of width under each vocabulary.

### Other ways to read the text

- **Bytes cut at spaces against tokens at an equal total**, at 30M, 60M
  and 150M: where the advantage of bytes ends.
- **Learned cuts against cuts at spaces**, at the size where the first
  measure favours bytes.

### Other bodies

- **A loop with passes chosen by token** against a plain model and a
  plain loop, at an equal number of parameters and equal compute, at 30M
  and 60M.
- **A loop's own rules**: decay between passes, a loss on every pass,
  loop KV written one pass per token, half the layers looped, the
  learning rate, more passes than trained, at 45M then about 120M
  ([experts-and-loops.md](experts-and-loops.md)).
- **One depth against a depth that rises with size**, each with its own
  learning rate, over a series.
- **Layers that keep a state in place of layers that read a short
  window**, at 60M and 150M.

### Going larger

- **Whether a choice made at 60M holds at 500M.** The changes above that
  gain are measured again at the largest size before a series keeps them:
  the published gains of a table, of a loop and of an optimizer all
  shrink with size.
- **Width 512 at 20 tokens per parameter**, the first size where the
  two vocabulary tables are 38% of the model and not 55%.
