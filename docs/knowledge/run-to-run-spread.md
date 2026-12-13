# How far do two runs of one order differ?

This file asks one question: how much the result of training changes when
the same model is trained again with another random seed, what causes it,
and which gap between two models one run of each can show.

## Answer

- Two runs of one order never give the same model: training amplifies
  any difference, down to one bit of one weight, and no single source of
  randomness is the cause. **published, agreed**, **unchecked**. This
  holds between seeds, and between runs whose operations run in no fixed
  order: two runs of one order with one seed, one code and one GPU can
  end with the same weights to the last bit, every tensor equal, in the
  same time as any other run. **measured here**, two runs at 2.9M
  parameters. Two later runs of one order at one seed, at a later
  code, each trained (none given back by a cache of results), differed
  from each other and from a third in 306 of 307 tensors and by 0.008
  bits per byte; the causes were sums in no fixed order and kernels
  chosen by timing, and with both removed two whole trainings repeat
  again (the statements below). A repeat check has
  to show in its log that it trained: a cache that gives back a kept
  result under the same order and seed makes any run look repeatable
- Under 10M parameters the spread between seeds is several times the
  published one: at 2.9M parameters on 107M tokens, three seeds differ by
  0.015 bits per byte on text none of them read, 0.019 on the corpus's
  held-out part (0.045 nats a token) and 0.055 nats on the validation loss
  of training. **measured here**, three runs. That the spread shrinks as
  the model grows is a **hypothesis**: one size here, and the published
  sizes start at 80M.
- The spread grows with the learning rate: at 2.9M parameters, raising
  the peak rate from 0.004 to 0.032 or 0.064 (NorMuon on the matrices)
  raises the deviation of one run on hand-written texts from 0.0026 to
  about 0.0125 bits per byte, about five times, while the mean falls by
  0.07. **measured here**, three seeds at each of three settings. Larger
  steps leave the weights in places that differ more from seed to seed,
  so a gap read at a well-tuned rate needs more seeds than one read at a
  low rate. **hypothesis**. So the spread has to be measured again each
  time the learning rate moves. Doubt: a later model of the same size and regime
  (2.9M parameters, 37 tokens per parameter, one attention head, routed
  experts) shows the reverse: from 0.004 to 0.032 the deviation of one run
  falls from 0.0093 to 0.0053 bits per byte on hand-written texts, from
  0.032 to 0.0016 on the corpus's held-out part and from 0.041 to 0.012 on
  other fixed texts, over three seeds at the low rate and four at the high
  one. So the rate alone does not set the spread's direction; a guess, not
  measured, is that a rate far below the best leaves each run further from
  where its loss would settle, so the draw matters more. Six seeds at the
  high rate, then the same at the old model's settings, would settle it.
- The error of a gap paired over the items of a test measures the noise
  of the texts drawn, not the noise of training, so it cannot say whether
  two single runs differ by more than a second run of either would. Two
  runs of one order and one seed that did not repeat differ by 0.007 bits
  per byte on 707 hand-written texts, ten times the paired error of that
  gap, which a test over the items reads as certain. **measured here**,
  one pair at 2.9M parameters and 37 tokens read per parameter. A gap
  between two runs is therefore read against the spread between runs,
  and a significance computed over items alone is not evidence of an
  effect. Among the scores that rest on few items, a second run of the
  same order moved 10 of 127 beyond their paired error, 2 up and 8 down.
  **measured here**, the same pair.
- Runs of one seed that do not repeat need no unordered sum to part: a
  choice made once per process by timing is enough. Where a kernel's
  block size, or the way a pass is computed, is picked as the fastest of
  several candidates each time a process starts, two processes can keep
  different candidates, which sum in different orders and round
  differently, and each run then follows one of a few exact variants.
  Seven runs of one order and one seed gave three values of the loss on
  the first batch, before any weight moved, about 1.5e-5 of the loss
  apart, and two runs that began on one value gave the same loss to the
  last digit over the 40 updates both made. **measured here**, seven
  runs at 1.1M parameters. That the timed choice is the cause is
  **measured here**: two runs that read their choices from one kept
  record, instead of timing them, gave equal losses to the last digit
  over every update whose windows held at most two blocks of keys,
  while two runs that each timed their own differed from update 1, by
  1.5e-5 of the loss. One pair of each, at 1.1M parameters. The
  variants are not bounded by a count of the candidates: the run that
  filled the kept record opened on a fourth value of the first loss,
  where three forward tile sizes had suggested at most three. A choice
  between two whole ways of computing a pass, timed per process, flips
  as well: one process of eight kept the other way on the same shape.
  **measured here**, eight processes on one saved model. Two things follow for any
  code that tunes itself by timing. A check that two runs repeat can
  pass by chance, when both draw the same variant, so it takes several
  runs, or the first losses compared to the last digit. And the first
  loss of a run, kept to full precision, names its variant at no cost.
- An unordered sum repeats while it has at most two terms besides a zero
  start: floating-point addition is commutative, so a + b and b + a give
  the same bits, and it is not associative, so from three terms on the
  order of the additions sets the rounding. **proved**. So a gradient that
  blocks of keys add into one query's place by atomic additions repeats
  while a window holds at most two blocks of the backward pass's tile,
  and stops repeating once it holds more, whatever the GPU. Two runs that
  read the same kernels and tiles gave equal losses to the last digit
  through windows of two blocks and parted, at rounding level, at the
  first update of windows of four, nine updates later growing to 4e-2.
  **measured here**, one pair at 1.1M parameters. The same holds of a
  library's scatter-add, not only of hand-written kernels: one backward
  pass repeated four times on one batch gave all its gradients equal at
  windows of one block and up to about half of them different, by up to
  5e-3 of a tensor's largest value, at windows of 256 to 2,048 tokens,
  both with atomic additions in a custom kernel and with the framework's
  own index-add; with the framework's deterministic mode, none differed.
  **measured here**, one saved model of 2.9M parameters, four repeats
  per setting.
- Once two runs part at rounding level, training carries the gap to the
  whole weights within a few tens of updates: two runs of one seed whose
  losses differed by 1e-5 of their value at the first update held 890 of
  their 903 tensors different by 1% to 15% of each tensor's largest
  value after 40 updates, all but the parts that never train. **measured
  here**, one pair at 1.1M parameters. Its weights are then far from
  its twin's, yet its scores stay closer to them than another seed's
  do, as the next statement measures: what the seed fixes, the starting
  weights and the windows, keeps a share of the result that rounding
  does not undo.
- At 2.9M parameters, 37 tokens read per parameter and a rate an eighth
  of the best, three runs of one seed that did not repeat spread two to
  three times less than three seeds: a deviation of one run of 0.0106
  against 0.0322 bits per byte on the corpus's held-out part, 0.0049
  against 0.0093 on hand-written texts, 0.0151 against 0.0405 on other
  fixed texts. **measured here**, three runs of each kind; a deviation
  from three runs is known to about a factor of two, so the ratio of
  1.9 on hand-written texts is at the edge of what they can show. The
  two other seeds lay below the family's seed on all three measures, by
  about 0.05 on the held-out part, while the reruns lay within 0.012 of
  it: a seed carries a level of its own. Yet over twelve settings, each
  trained at the same three seeds, the seeds carry only 14% to 23% of
  the variance the settings leave, under the 5% point of an F test, and
  the rest keeps nearly the whole spread between seeds (0.015 against
  0.016 on the held-out part). **measured here**, 36 runs at 2.9M
  parameters and 37 tokens per parameter. So the seed's level holds for
  one setting and mostly not across settings. Read after the count, so a
  **hypothesis**: the level belongs to the draw of the starting weights
  and the windows, which a change of a part's shape redraws; the six
  settings that change only the training (the rate, its schedule, a cap
  on the scores, an average of the last states) had the same seed lowest
  six times in six on the held-out part, the six that change a shape
  once. If it holds, a trial that changes no shape may be read at its
  reference's seed against the reruns' spread, and one that changes a
  shape against the seeds'.
- A training repeats bit for bit only when every choice the hardware
  could make differently is taken out: each sum done in a fixed order
  (one program per tile of queries summing over the keys, 7 tile products
  of attention's backward pass against 5 with atomic additions), each
  path and tile size chosen by a rule rather than by timing, and the
  compiler's own kernels chosen without timing. A wait on the host is
  also forbidden wherever the pass is recorded as a graph, so the ordered
  forms must be built from sorts and searches, not from masks whose size
  the host reads. **proved** for what each form computes. That nothing
  else parts two runs is **measured here**: two whole trainings of the
  ordered form, at two commits of the same files, gave every weight the
  same to the last bit (one pair at 1.1M parameters and one at 2.9M,
  nine stages of windows from 128 to 32,768 tokens). A third run of the
  same order without the ordered form parted from them at the first
  measure of its loss and ended 0.0056 nats above in validation loss,
  inside the spread between seeds.
- What the order costs follows the length of the window: a tile of
  queries that sums over every block of keys does work that grows with
  the blocks a window holds, where adding into the queries spread it over
  more programs. Measured here, one pair: within 3% up to 8,192 tokens,
  +37% at 16,384 and +21% at 32,768 for the stage's whole time. Choosing
  each kernel by a rule rather than by timing every candidate saves more
  than that in a short run: the whole run was 7% shorter ordered.
  **measured here**.
- The gradient of a vocabulary table, summed in a fixed order, costs a
  sort of every token id of the update, so its cost follows the tokens
  per update and not the model's arithmetic: in a model whose table is
  about half its parameters (width 32, 16,384 entries, 131,072 tokens per
  update) that sort and gather took about 23% of the GPU's time in an
  update, the largest single part. **measured here**, one profiled
  update. The same sum as a dense product of the ids' one-hot rows by the
  gradient is ordered by construction and needs no sort, for about
  2·T·V·d operations (T tokens, V entries, d the width); that it is
  faster where the table is large against the layers is a
  **hypothesis**, not built.
- A rule that asks a gap for k spreads means what it says only when the
  spread is known. With the spread estimated from n runs, the gap over
  the estimate follows Student's t with n - 1 degrees of freedom, whose
  tails are heavy when n is small: a gap of two runs with no effect
  passes "3 spreads of a difference" 7 times in 100 when 3 runs gave the
  spread, 4 in 100 with 4 runs, 2 in 100 with 6, 1 in 130 with 10, 1 in
  250 with 20, against 1 in 370 for a known spread. **proved**, from the
  distribution, and simulated with the reference among the runs that
  give the spread. So a threshold in spreads is replaced by the quantile
  of t for the runs it has, or the spread is given about 10 runs. The
  error compounds with the number of scores judged: when m scores can
  each move, the chance that one does without cause is about m times
  that of one. A measured pair of controls agrees: with the spread
  from 4 runs, a rerun of the reference with no change was judged worse
  on one score of about a hundred, a false move, while a known effect
  (a rate eight times higher, 0.096 bits per byte lower on hand-written
  texts) was found as a gain on every measure of bits. **measured
  here**, one verdict each, at 2.9M parameters; one false move in one
  control fits the 3 in 10 the count predicts and does not measure it.
- That spread is in the models, not in the text that measures them: the
  validation loss reads the same 2.6M tokens for every seed, and bits per
  byte on 15M tokens, six times more, give nearly the same spread.
  **measured here**, three runs
- Between 2.9M and 9.2M parameters, three seeds of one order differ by
  0.002 to 0.025 bits per byte, depending on the size and the measure,
  with no measure always the noisiest and no steady fall from one size to
  the next. Three seeds give a standard deviation only to within a factor
  of about two either way, so a threshold read from three seeds needs a
  margin. **measured here**, three runs at each of three sizes. At 1.1M
  parameters, width 32 and 100 tokens read per parameter, at the best
  rate, three seeds differ by 0.024 on hand-written texts (2.505, 2.552,
  2.523), four times the 0.0053 of the 2.9M model at 37 tokens per
  parameter. **measured here**, three runs. Whether the narrower width or
  the longer training widens it is not told apart.
- Training two different models at one seed does not shrink the noise
  of their gap at 2.9M parameters: three changes, each at two seeds, gave
  gaps on the held-out part that moved by 0.001, 0.022 and 0.047 bits per
  byte from one seed to the other, as much as gaps between runs that share
  nothing, whose spread is 0.034 there. Text never read moved as much or
  more. **measured here**, three changes at two seeds each. The models
  share their windows and the start of every part the change leaves
  alone, so what parts them is the training itself: a different width
  changes every step after the first, and that difference grows as two
  seeds' does. **hypothesis**
- The validation loss of a language model of 80M to 300M parameters
  differs between seeds by about 0.01 nats (one standard deviation).
  **published, agreed**, two sources, **unchecked**. Doubt: a third
  source finds the seed moves the loss by up to 4%, about 0.1 nats on a
  loss near 2.5, ten times more; its size and setting were not read, and
  reading them would say whether it measures the same thing.
- The spread between seeds grows with the number of readings of the
  text: at 80M parameters, 0.01 nats on average with each token read
  once, 0.02 to 0.10 with the text read 32 times. **published, one
  source**, **unchecked**
- Two runs of one recipe of 45M parameters on 1.18B tokens, measured on
  the same windows, differ by 0.001 nats, with an error of 0.001: less
  than a tenth of the published spread. **measured here**, two runs.
  Doubt: one pair does not measure a spread. If the spread at 45M were
  the published 0.01 nats, the difference of two runs would have a
  standard deviation of 0.014, and it would fall within 0.001 about one
  time in eighteen (**proved**, for a spread that follows a normal law).
  So the pair makes a spread of 0.01 at 45M unlikely without ruling it
  out, and its 0.001 lies below both the 2.9M spread above and the
  published one from 80M. A third run would say which.
- A looped model's loss moves between seeds no more than a standard
  model's: at 191M, two seeds move a plain loop by 0.0013 and a loop with
  decayed passes by 0.0032, against 0.0090 for the standard model, on the
  same windows. A gap of 0.005 between two models there changes sign from
  one seed to another: -0.0047, +0.0011, -0.0064. **published, one
  source**
- Changing only the initial weights, or only the order of the text, gives
  nearly the whole spread each. **published, one source**, **unchecked**.
  The two sources do not add as independent ones would: their spreads
  alone, 0.0076 and 0.0072, would give √(0.0076² + 0.0072²) = 0.0105
  together, and both changed give 0.0082. Any one difference is amplified
  until it gives about the whole spread, whatever its source, as the
  first statement says. **hypothesis**, from five runs per setting
- The movement of a measure from one saved state to the next within one
  run follows its spread between seeds, so one run gives an estimate of
  how noisy a measure is before any second seed. **published, one
  source**, **unchecked**
- Tests that count right answers differ far more between seeds than the
  loss does, by 2 points and more, and a continuous measure such as the
  loss or bits per byte separates two models better. **published,
  agreed**, **unchecked**
- Two runs of one order of 45M parameters copy a repeated sequence at
  95% and at 82% of its tokens: a test of copying moves by 13 points
  between seeds, so it ranks two models only when they differ by much
  more. The same two runs write a number their context states in 84% and
  45% of the prompts in English, 90% and 50% in French: a test of writing
  a stated number moves by about 40 points. Writing a stated word moves
  less, by 16 points in English and 2 in French. **measured here**, two
  runs. These moves are in the models, not in the prompts: a share
  measured on n prompts is known to about √(p(1 - p) / n), 2 to 3 points
  for the copying test's 200 prompts at 82% to 95% (**proved**).
- A test that scores a choice among given answers moves little between
  seeds, and a test that scores what the model writes moves a lot: asked
  which of four candidates is likeliest, the same two runs pick the stated
  word or number in 98% to 100% of the prompts, a move of 0 to 2 points,
  where writing it moves by 16 to 40 in three cases of four and by 2 in
  the fourth. Both runs also have the same loss on
  common windows, within 0.001. **measured here**, two runs. Writing
  keeps a token only when it ranks first among every token of the
  vocabulary, so a small shift of probability near that rank flips a
  prompt from right to wrong, while the loss and a choice among four
  barely move. **hypothesis**
- A loss measured on a few million tokens moves by about 0.05 nats with
  the windows drawn, as much as most gaps between models. Two models are
  compared on the same windows, or the gap says nothing: two runs of one
  order measured on different windows end 0.06 apart, which the windows
  alone can give. **measured here**, two runs. Doubt: the file does not
  give how many tokens the 20 batches of that measure hold, so "a few
  million" has no source here; the order's batch and window at that
  commit would give it.
- The error of a loss falls as one over the square root of the number of
  windows, σ_w / √n, where σ_w is the spread of the loss from one window
  to another (**proved**: it is the standard error of a mean). Measured on
  the same windows, two models' difference has the spread of their
  difference window by window instead, which is far smaller because a
  hard window is hard for both. At 45M parameters, windows of 2,048
  tokens, that spread is 0.054 against σ_w = 0.75: pairing divides the
  error by 14, as about 190 times more windows would. **measured here**,
  two runs
- The windows count more than the tokens: if the tokens of a window were
  independent, a spread of 0.75 between windows of 2,048 tokens would ask
  each token's loss to spread by 0.75 × √2,048 = 34 nats, about eleven
  times the mean loss of 3.1. The tokens of one window share a document
  and its difficulty, so a measure gains more from more windows than from
  longer ones. **hypothesis**: the spread of one token's loss was not
  measured
- Two models of different vocabularies have no windows of tokens in
  common, and a loss per token divides by counts of tokens that differ
  with the vocabulary: they are compared in bits per byte on the same
  bytes, every token's loss counted once over the bytes those tokens stand
  for. **proved**
- A model predicts a token better the more of the text before it the
  window holds, so two validation losses compare only on windows of one
  length: a loss on longer windows is lower for the same model. One measure
  here agrees: the model of 44.8M parameters reaches 2.79 on its last
  stage's windows of 32,768 tokens and 3.10 on windows of 2,048 tokens of
  the same corpus. A second measure differs only by the length, the
  windows drawn and one update of training: the model of 61.6M parameters of
  [lookup-memory.md](lookup-memory.md) reads 3.400 at update 5,400 on
  windows of 2,048 tokens and 3.330 one update later, the first on
  windows of 8,192. **hypothesis**, with those two measures, one run each
- When the kept weights, or the update an early stop ends at, were chosen
  by their loss on a held-out text, a later measure on that same text
  (bits per byte included) is a little optimistic. Weights kept as an
  average, or the last weights, chose nothing on it, and its measure is
  fair. **proved**: a choice made on a measure biases that measure
- So one run of each model shows a gap in validation loss when it is
  several times the spread between seeds of that size, on the same
  windows. The threshold follows the size compared: under 10M parameters
  the spread measured above, 0.002 to 0.025 bits per byte; from 80M, 0.02
  nats if the published spread holds; at 45M, one pair of runs gives no
  spread to scale. **hypothesis**. One source agrees at two sizes: at
  191M a gap of 0.005, about half the two seeds' difference of the
  standard model, changes sign from seed to seed, and at 374M a gap of
  0.023 to 0.026, about four times that difference, keeps its sign on
  both seeds. **published, one source**
- The rank of two models cannot be read early in training: predicting the
  final result needs most of the run, about 120,000 of 143,000 updates in
  one series. **published, one source**, **unchecked**. One pair measured
  here does not speak against it or for it: at update 5,400 of 8,990, on
  common windows, the model with a lookup table already led the one
  without by 0.065 and ended 0.053 ahead
  ([lookup-memory.md](lookup-memory.md)), and one pair says nothing of
  how often an early rank holds. **measured here**, one run each
- The rank of two training recipes at 150M parameters gives the better
  one at 1B in about 80% of the comparisons, so a ranking at a size about
  7 times smaller is right four times in five. **published, one source**,
  **unchecked**
- Giving two different models the same seed removes little of the spread,
  and training made exactly repeatable costs 3 to 8 times the time.
  **published, one source** each, **unchecked**. Doubt: the cost does
  not fit the runs above, where a run repeated bit for bit took the same
  time as any other. The source measured image models in 2021; the cost
  likely depends on how much of the work sums values in an order the
  device picks, and the source's models and ours differ there. Reading
  which operations the source made repeatable would settle whether its
  cost carries to a transformer.
- Nothing published measures initial weights without randomness, or an
  average of the last weights, as a way to shrink the spread between seeds
  of a language model. Measured here, a longer average does not: at 2.9M
  parameters, 37 tokens per parameter and a high rate, averaging about
  the last 20% of the updates in place of 10% left the deviation of one
  run on hand-written texts at 0.016 against 0.0125, and raised the mean
  by 0.008 ([training-recipe.md](training-recipe.md)). **measured
  here**, three seeds. So the spread comes from where each seed's
  training goes, not from the wandering of its last updates.
  **hypothesis**, the reading of that refutation.
- A single best result among several tried at one seed owes part of its
  lead to luck. At 2.9M parameters, a schedule that led the reference by
  0.0125 bits per byte at its first seed led by +0.002 and -0.009 (a
  loss) at the next two, a mean of 0.0007; a shape of two heads that led
  by 0.030 lost 0.036 at its second seed; two exact attention layers
  that led by 0.024 ended +0.002 over three seeds. **measured here**,
  three cases. Each first lead was under the 0.032 one seed needs at
  that spread, and each was chosen because it led, which is the
  winner's curse: a lead read at one seed is a sorting, and only fresh
  seeds judge it.
- The evaluation itself repeats: run twice on the same saved weights at
  one commit, the battery gives the same figures to the last digit, so
  its noise is all in the models. **measured here**, two models. A
  probe that reads otherwise is no check of it: six texts read by hand
  gave a model 0.02 to 0.14 nats per token less than its reference,
  while the battery's 707 texts gave it 0.24 bits per byte more. The
  probe held few texts, and it read them without the end-of-text token
  the battery puts first, which turned out to be the cause
  ([training-recipe.md](training-recipe.md)). **measured here**, one
  model pair. So a check of an instrument reads the instrument's own
  texts, in the instrument's own way, before it doubts the instrument.

## Evidence

All figures from published sources in this section are **unchecked**,
except those of *Loopback Transformer*: they were read through an
automatic reader of the papers' pages. Each source exists under the id or
address given.

### The size of the spread

- *Pre-training under infinite compute* (2025, arXiv 2509.14786). 300M
  parameters, 200M tokens, 5 runs for each setting. Standard deviation of
  the loss: 0.0082 nats with the initial weights and the order of the text
  both changed, 0.0076 with the weights alone, 0.0072 with the order
  alone. Independent sources add their variances, so the two alone would
  give 0.0105 together.
- arXiv 2609.11917 (2026). 80M, 5 seeds, each token read once: 0.00 to
  0.02 nats, 0.01 on average. With the text read 32 times: 0.02 to 0.10.
- arXiv 2410.11840 (2024). The seed can move the loss by up to 4%. The
  size, the loss and whether 4% is a spread or the widest gap were not
  read.
- *PolyPythias* (2025, arXiv 2503.09543). 14M to 410M, about 10 seeds
  each. At 410M, 2 seeds of 10 stand apart with jumps of the loss.
  Predicting the final result from part of a run needed about 120,000 of
  143,000 updates.
- *Loopback Transformer* (2026, arXiv 2611.07226), its Table 10 and its
  text. Each seed sets the initial
  weights and the order of the text; every model is measured on the same
  1,024 windows of 4,096 tokens. At 191M, two seeds: standard model
  2.6234 and 2.6144, plain loop 2.6802 and 2.6815, loop with decayed
  passes 2.6187 and 2.6155. With a third seed, the decayed loop's gap to
  the standard model is -0.0047, +0.0011 and -0.0064 over the three
  seeds. At 374M, two seeds: standard 2.4198 and 2.4257, decayed loop
  2.3971 and 2.3996, a gap of -0.0227 and -0.0261.

### Its causes

- arXiv 2103.04514 (2021) and arXiv 2304.01910 (2023). A change of one bit
  in the initial weights gives as different a model as another seed; every
  source of randomness acts alike.
- arXiv 2001.11396 (2020). On image models, the randomness of the GPU's
  own operations gave 74% to 87% of the spread.
- arXiv 2106.11872 (2021). Training made exactly repeatable on a GPU costs
  196% to 746% more time.

### What separates two models with few runs

- *Signal and Noise* (2025, arXiv 2508.13144). The movement of a measure
  from one saved state to the next within a run follows the spread between
  seeds (R² 0.82 for the initial weights, 0.86 for the order of the text).
  Deciding between two models on bits per byte is right 83.7% of the time
  against 77.0% on a count of right answers; on the average of the last
  states, 71.3% against 68.9%.
- arXiv 2406.10229 (2024). At 7B, 10 seeds: counts of right answers
  differ by 0.2 to 2 points.
- arXiv 2504.11393 (2025). The spread between runs reaches about 2 points
  at 1B; the rank of two recipes at 150M predicts the better one at 1B in
  about 80% of the comparisons.
- arXiv 2103.03098 (2021). The spread is estimated by changing every
  source of randomness together, and an estimate from few runs is poor;
  pairing two models on one seed helps little when the models differ.

A threshold of 3 spreads with an estimated spread, simulated (a million
draws with no effect, the gap taken between a new run and the reference,
the spread from the reference and n - 1 other runs): the gap passes with
probability 0.073, 0.038, 0.017, 0.0075 and 0.0041 for n of 3, 4, 6, 10
and 20.

### Measured with WPT

One order trained twice with two seeds: width 256, 11 layers, 32 routed
experts, a vocabulary of 65,536 in one shared table, 44.8M parameters,
1.18B tokens in 8,990 updates (commit b7dca7b2f7, RTX 5080 Laptop GPU).
Each run measures its validation loss on 20 batches of windows drawn anew
at each measure from its own seed, so the two runs never read the same
windows. Within one run that loss moves by 0.05 to 0.08 from one measure
to the next, while the training loss falls smoothly. Between the two runs
the gap is as large, and it changes sign: the second seed is 0.05 lower at
update 6,000, then 0.06 higher at update 8,000 and at the last update,
2.85 against 2.79.

On the `copying` test of `wpt eval`, the same 200 prompts for both runs,
the first seed writes 95% of the repeated tokens and the second 82%; whole
sequences, 89% and 74%. Asked to write a number its context states, the
first seed does it in 84% of the English prompts and 90% of the French,
the second in 45% and 50%. Asked to write a stated word, they reach 14%
and 30% against 30% and 28%, a move of 16 points in English and 2 in
French. Asked instead which of four candidates is likeliest, the first
seed picks the stated word and number in 100% of the prompts in both
languages, the second the word in 98% of the English prompts and 100%
otherwise. The stated values were measured on the processor, at commit
321bb02efa.

The two saved models were then measured on one set of 2,048 windows of
2,048 tokens drawn once from the training tokens, 4.2M tokens. Their
losses are 3.1022 and 3.1032. The loss of one window differs from
another's by 0.75 (one standard deviation), so each model's loss on these
windows is known only to 0.017. Their difference, taken window by window,
is 0.0010 with an error of 0.0012: the windows' own spread cancels when
two models read the same windows. That error times √2,048 gives the spread
of the difference from one window to the next, 0.054, against 0.75 for the
loss itself; (0.75 / 0.054)² = 190. These windows are shorter than the
last stage's, which is why the loss is higher than the run's own last
measure of 2.79.

### Repeatable runs and seeds under 10M parameters

Pocket's architecture at widths 64, 96 and 128 (2.9M, 5.9M and 9.2M
parameters, on 106M to 338M tokens; orders `pocket:64` and `cobaye`),
measured in bits per byte on the corpus's held-out part and on the
hand-written and depot fixed texts (commits 407d224f84 to 38fbc972cb, RTX
5080 Laptop GPU, one process).

- One seed run twice saved models whose tensors are all equal bit for
  bit. Two runs at width 64.
- Three seeds of one order differ by 0.002 to 0.025 bits per byte,
  depending on the size and the measure. At width 64 the hand-written
  texts gave 0.015 with one way of drawing the initial weights and 0.003
  with the other, and the held-out part 0.019 and 0.017; width 96 gave
  0.001 to 0.005 and width 128 0.007 to 0.010. Three runs at each of four
  orders.
- Three changes at width 64, each trained at two seeds against the
  reference of each seed: shared experts 48 wide instead of 64, routed
  experts 24 wide instead of 32, a latent width of 24 instead of 32. Their
  gaps on the held-out part were -0.0003 and -0.0015, +0.048 and +0.070,
  -0.015 and +0.032; on the hand-written texts, +0.019 and -0.003, +0.028
  and +0.058, -0.006 and +0.022.
- At width 96 on 428M tokens (92 per footprint, four times the 107M of
  `96h`; rate 0.032, branch hill-climb, commits 1e44bab00e and e91404cf66),
  three seeds: hand-written texts 2.0192, 2.0210, 2.0121, a deviation of
  one run of 0.0047; held-out part 1.2981, 1.3015, 1.2913, 0.0052;
  validation loss at the last update 3.0491, 3.0523 and (seed 2) not
  read. About as large as at 214M tokens (0.006 at width 96 at this
  rate): four times the tokens did not make the seeds closer.

Runs that did not repeat, and what did not cause it (commit 867882c93a
and commits of the same files, RTX 5080 Laptop GPU under Windows, one
process, order `cobaye`):

- Width 64 trained twice at one seed gave different weights; the
  training losses part by the first hundred updates, by 0.0003 nats. The
  second run is 0.0074 ± 0.0007 bits per byte above the first on the
  hand-written texts, 0.0084 ± 0.0021 on the depot fixed texts and
  0.0121 ± 0.0025 on the held-out part, each error paired over the items.
  One pair.
- Width 32 trained twice the same way parts as early, with the passes
  compiled and with them run uncompiled, and both runs of each pair cut
  every stage into the same passes. So neither the compilation of the
  passes, nor the way a stage is cut into passes, nor the width explains
  it. One pair with compilation, one without.
- Against the first run at width 64, a peak learning rate eight times
  higher (0.032 for 0.004) lowers the hand-written texts by 0.096 bits
  per byte, 13 times the gap between the two runs of the reference, and
  the held-out part by 0.137. One run, which agrees with the fall of 0.07
  measured over three seeds.

How the seed reaches a run in this code: the windows read come from the
seed through a hash, apart from the model, and each part of the model
draws its initial weights from the seed and its own name
(`wpt_model.drawing`). So two models of one seed read the same windows
and start equal in every part they share. The first runs at width 64
drew their weights one after another, the code before that: a run that
changed one part then started every part drawn after it elsewhere.

The variants of one seed (commit 867882c93a and commits of the same
files, RTX 5080 Laptop GPU under Windows, order `cobaye` at width 32,
passes not compiled, each run tuning its kernels afresh): the loss of
update 1 was 12.8288536 in two runs, 12.8290443 in one and 12.8291883 in
four; the two runs of the first value gave 40 equal losses; three runs
of the last value, stopped after one update, saved equal weights and
optimizer state. At width 64 with compiled passes three runs gave one
loss at update 1 and two of them parted at update 2. Between two seeds
the loss of update 1 differs by 9e-3.

The timed choices fixed (branch `hill-climb`, 2026-12-08, order
`cobaye` at width 32, 304 updates, passes not compiled): a first run
filled a kept record of the kernels' choices and opened on a fourth
value of the first loss, 12.8287563; two runs reading that record gave
equal losses on updates 1 to 88 (windows of 128 and 256 tokens) and
first differed at update 89, by 1.1e-4 on a loss of 9.26, then on 215
of the 224 updates left, by up to 4.2e-2. Two runs of the same order
stopped after 40 updates, each timing its own choices, differed in 890
of 903 tensors. The one-pass probe used the saved reference at width 64
on random tokens, windows of 128 to 2,048 tokens, four repeats in one
process and across processes.

The two spreads (same branch, order `cobaye` at width 64, rate 0.004,
2026-12-08): the reference at the family's seed three times
(`cobaye-0260`, `0261`, `0271`) and at seeds 1 and 2; the five kept
reports of the pretraining battery give the deviations of the Answer.
The count over twelve settings read the kept reports of 36 runs of
2026-12-04 and 12-05 at the same width, a two-way layout of settings by
seeds without repeats; F ratios of the seeds 2.96 (held-out part), 3.37
(hand-written texts) and 1.80 (depot fixed texts), against 3.44 for the
5% point at 2 and 22 degrees of freedom. The reference retrained at the
later code (windows that open on the end-of-text token, another system)
lay above its own earlier runs at the same seed by 0.035 to 0.047 on the
held-out part and 0.013 to 0.020 on hand-written texts, so a spread or
a reference measured at one commit is measured again after a change to
the windows or the system. The two controls of the verdict were judged
against `cobaye-0260` with those four runs as the spread.

The ordered form's control (branch hill-climb, record of 2026-12-12,
RTX 5080 Laptop GPU, each run without the cache of compiled kernels, so
every compilation started from nothing): `cobaye:32` twice with the
ordered form and once without (runs `0303`, `0304`, `0305`), and
`cobaye:64-lr3.2e-2` twice with it (`0293`, `0294`), each at its own
commit of the same files. Each ordered pair gave its 307 tensors equal
bit for bit. The run without the ordered form took 620 s against 576 and
574, its first three stages 229 s against 159 s, its stages of 16,384
and 32,768 tokens 68 and 89 s against 93 and 108 s. The cost of the
table's gradient comes from one profiled update of `cobaye:32-t100`
(update 50, stage 1): 0.295 s of GPU time in 0.369 s of wall time, the
sort and gather of the table's gradient about 23%, the optimizer 15%,
the fused head and loss 7%. The three seeds at 1.1M are `0309`, `0311`
and `0312` (`cobaye:32-t100`, rate 0.032).

## Open

- **Whether a rerun moves less than another seed at other sizes and
  rates.** At 2.9M parameters and a low rate, three reruns spread two to
  three times less than three seeds; whether the ratio holds at the best
  rate, or at another size, is not measured. Once runs repeat bit for
  bit the question is moot for reruns, and stays for runs of one seed
  that differ by one setting.
- **Whether one seed shrinks the noise at larger sizes**, or for a
  change that leaves every shape alone, such as a learning rate: two
  seeds of each, against the reference of each seed, would say. A count
  over twelve settings already made found the seed's level six times in
  six for settings that change only the training and once in six for
  those that change a shape, a lead read after the fact: the next
  training-only settings run at three seeds predict the same seed
  lowest again.
- **The spread at 40M to 200M parameters on 1B to 4B tokens.** One pair
  of runs at 45M gives 0.001; a spread needs three runs at least, and
  another size.
- **Why the spread grows with readings.** At 80M, 32 readings widen it
  from 0.01 to up to 0.10 nats. The same order read 1 and 4 times, three
  seeds each, would say whether it holds under 10M parameters.
- **Whether writing flips at the first rank.** If the moves of a writing
  test come from a token near the first rank, the prompts that differ
  between two seeds are those where the stated value's probability is
  close to the best other token's. Measuring that margin per prompt on
  the two runs above would test it.
- **Whether the spread on text the model never read is the same.** The
  common windows above come from the training tokens, read once.
- **The spread of a test of copying from the context.** The same repeats
  give it, on the `copying` test of `wpt eval`.
- **Whether an average of the last weights shrinks the spread.** The same
  runs evaluated with and without the average.
- **Whether a model with loops, or with a lookup table, has the same
  spread** as a plain one under 100M. At 191M, two seeds find a looped
  model's spread no larger.
