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
  parameters
- Under 10M parameters the spread between seeds is several times the
  published one: at 2.9M parameters on 107M tokens, three seeds differ by
  0.015 bits per byte on text none of them read, 0.019 on the corpus's
  held-out part (0.045 nats a token) and 0.055 nats on the validation loss
  of training. **measured here**, three runs. That the spread shrinks as
  the model grows is a **hypothesis**: one size here, and the published
  sizes start at 80M.
- That spread is in the models, not in the text that measures them: the
  validation loss reads the same 2.6M tokens for every seed, and bits per
  byte on 15M tokens, six times more, give nearly the same spread.
  **measured here**, three runs
- Between 2.9M and 9.2M parameters, three seeds of one order differ by
  0.002 to 0.025 bits per byte, depending on the size and the measure,
  with no measure always the noisiest and no steady fall from one size to
  the next. Three seeds give a standard deviation only to within a factor
  of about two either way, so a threshold read from three seeds needs a
  margin. **measured here**, three runs at each of three sizes
- Two different models trained at one seed differ on the held-out part by
  a gap that repeats from one seed to the next far better than the spread
  between seeds: one change at 2.9M parameters gave a gap of -0.0003 and
  -0.0015 bits per byte at two seeds, where the seeds themselves differ
  by 0.017. On text the models never read, the same gap moved by 0.022
  to 0.027 and changed sign. So a comparison at one seed is sharp on texts
  like the training texts and not on others. **measured here**, one
  change at two seeds; why the never-read texts do not follow is a
  **hypothesis**: what a model does on them depends on details of its
  weights that one seed does not hold fixed
- The validation loss of a language model of 80M to 300M parameters
  differs between seeds by about 0.01 nats (one standard deviation).
  **published, agreed**, two sources, **unchecked**
- Two runs of one recipe of 45M parameters on 1.18B tokens, measured on
  the same windows, differ by 0.001 nats, with an error of 0.001: less
  than a tenth of the published spread. **measured here**, two runs
- A looped model's loss moves between seeds no more than a standard
  model's: at 191M, two seeds move a plain loop by 0.0013 and a loop with
  decayed passes by 0.0032, against 0.0090 for the standard model, on the
  same windows. A gap of 0.005 between two models there changes sign from
  one seed to another: -0.0047, +0.0011, -0.0064. **published, one
  source**
- Changing only the initial weights, or only the order of the text, gives
  nearly the whole spread each. **published, one source**, **unchecked**
- Tests that count right answers differ far more between seeds than the
  loss does, by 2 points and more, and a continuous measure such as the
  loss or bits per byte separates two models better. **published,
  agreed**, **unchecked**
- Two runs of one order of 45M parameters copy a repeated sequence at
  95% and at 82% of its tokens: a test of copying moves by 13 points
  between seeds, so it ranks two models only when they differ by much
  more. The same two runs write a number their context states in 84% and
  45% of the prompts in English, 90% and 50% in French: a test of writing
  a stated value moves by about 40 points. **measured here**, two runs
- A loss measured on a few million tokens moves by about 0.05 nats with
  the windows drawn, as much as most gaps between models. Two models are
  compared on the same windows, or the gap says nothing: two runs of one
  order measured on different windows end 0.06 apart, which the windows
  alone can give. **measured here**, two runs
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
  the same corpus. **hypothesis**, with that one measure, which also
  differs by the windows drawn
- When the kept weights, or the update an early stop ends at, were chosen
  by their loss on a held-out text, a later measure on that same text
  (bits per byte included) is a little optimistic. Weights kept as an
  average, or the last weights, chose nothing on it, and its measure is
  fair. **proved**: a choice made on a measure biases that measure
- So one run of each model shows a gap in validation loss when it is
  several times the spread between seeds, on the same windows: about 0.01
  nats from the one pair of runs measured here, 0.02 if the published
  spread holds. **hypothesis**
- The rank of two models cannot be read early in training: predicting the
  final result needs most of the run. **published, one source**,
  **unchecked**; and **measured here**, one run each
  ([choices-by-size.md](choices-by-size.md))
- Giving two different models the same seed removes little of the spread,
  and training made exactly repeatable costs 3 to 8 times the time.
  **published, one source** each, **unchecked**
- Nothing published measures initial weights without randomness, or an
  average of the last weights, as a way to shrink the spread between seeds
  of a language model.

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
  alone.
- arXiv 2609.11917 (2026). 80M, 5 seeds, each token read once: 0.00 to
  0.02 nats, 0.01 on average. With the text read 32 times: 0.02 to 0.10.
- arXiv 2410.11840 (2024). The seed can move the loss by up to 4%.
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

### Measured with WPT

One order trained twice with two seeds: width 256, 11 layers, 32 routed
experts, a vocabulary of 65,536 in one shared table, 44.8M parameters,
1.18B tokens in 8,990 updates (commit b7dca7b2f7, RTX 5080 Laptop GPU).
Each run measures its validation loss on 20 batches of windows drawn anew
at each measure from its own seed, so the two runs never read the same
windows, and within one run the loss moves by 0.05 to 0.08 from one
measure to the next while the training loss falls smoothly.

| | First seed | Second seed |
| --- | --- | --- |
| Validation loss at update 6,000, own windows | 3.25 | 3.20 |
| Validation loss at update 8,000, own windows | 2.92 | 2.98 |
| Validation loss at update 8,990, own windows | 2.79 | 2.85 |
| Repeated sequence, tokens written | 95% | 82% |
| Repeated sequence, written whole | 89% | 74% |
| Stated word, likeliest of four, English and French | 100%, 100% | 98%, 100% |
| Stated word, written, English and French | 14%, 30% | 30%, 28% |
| Stated number, likeliest of four, English and French | 100%, 100% | 100%, 100% |
| Stated number, written, English and French | 84%, 90% | 45%, 50% |

The copying figures are those of the `copying` test of `wpt eval`, the
same 200 prompts for both runs; the stated values were measured on the
processor, at commit 321bb02efa.

The two saved models were then measured on one set of 2,048 windows of
2,048 tokens drawn once from the training tokens, 4.2M tokens:

| | First seed | Second seed |
| --- | --- | --- |
| Loss on the common windows | 3.1022 | 3.1032 |
| Error of each loss, from the spread between windows | 0.017 | 0.017 |
| Difference, window by window | 0.0010 | |
| Error of the difference | 0.0012 | |

The loss of one window differs from another's by 0.75 (one standard
deviation), so a loss on these windows is known to 0.017, while the
difference between two models on the same windows is known to 0.001: the
windows' own spread cancels. These windows are shorter than the last
stage's, which is why the loss is higher than the run's own last measure.

### Repeatable runs and seeds under 10M parameters

The order `pocket:64`: width 64, 11 layers, 32 routed experts with top 4,
a vocabulary of 16,384 in one table, 2.9M parameters, 107M tokens in 816
updates through nine stages of windows from 128 to 32,768 tokens (commit
407d224f84 with uncommitted changes, RTX 5080 Laptop GPU, one process).
Four runs: seeds 1337, 1 and 2, and seed 1337 again. Each model measured
by `wpt eval` on the corpus's held-out part (`bits_per_byte`, 15.4M
tokens) and on the hand-written and depot fixed texts, all in bits per
byte; the validation loss is the run's own last measure, on the same
windows for every seed.

| | 1337 | 1337 again | 1 | 2 | spread of 3 seeds |
| --- | --- | --- | --- | --- | --- |
| Hand-written fixed texts | 2.40482 | 2.40482 | 2.4331 | 2.4120 | 0.015 |
| Depot fixed texts | 2.04085 | 2.04085 | 2.0807 | 2.0591 | 0.020 |
| Held-out part | 1.69701 | 1.69701 | 1.7332 | 1.7068 | 0.019 |
| Validation loss, nats | 4.0583 | | 4.1663 | 4.0903 | 0.055 |

The two runs of seed 1337 saved models whose 307 tensors are equal bit
for bit; their files differ only in how they are laid out. The run took
456 to 537 seconds whatever the seed.

How the seed reaches a run in this code: the windows read come from the
seed through a hash, apart from the model, and each part of the model
draws its initial weights from the seed and its own name
(`wpt_model.drawing`). So two models of one seed read the same windows
and start equal in every part they share. The four runs above drew their
weights one after another, the code before that: a run that changed one
part then started every part drawn after it elsewhere.

### Seeds and one change in the cobaye family

The family `cobaye` (`data/orders/cobaye.json`): pocket's architecture at
widths 64, 96 and 128 (2.9M, 5.9M and 9.2M parameters) on 106M, 214M and
338M tokens, each part's initial weights drawn from the seed and its name
(commits c19c27fe83 to 38fbc972cb, RTX 5080 Laptop GPU, one process).
Three seeds at each size: the family's, 195936478, then 1 and 2. All
figures in bits per byte.

| Width | Measure | Family seed | 1 | 2 | Spread |
| --- | --- | --- | --- | --- | --- |
| 64 | Hand-written fixed texts | 2.3791 | 2.3739 | 2.3768 | 0.0026 |
| 64 | Held-out part | 1.6888 | 1.6558 | 1.6666 | 0.017 |
| 64 | Depot fixed texts | 2.0105 | 1.9605 | 1.9922 | 0.025 |
| 96 | Hand-written fixed texts | 2.0943 | 2.0912 | 2.0955 | 0.0022 |
| 96 | Held-out part | 1.3696 | 1.3723 | 1.3718 | 0.0014 |
| 96 | Depot fixed texts | 1.6744 | 1.6657 | 1.6673 | 0.0046 |
| 128 | Hand-written fixed texts | 2.0000 | 1.9898 | 1.9799 | 0.010 |
| 128 | Held-out part | 1.2630 | 1.2505 | 1.2516 | 0.0069 |
| 128 | Depot fixed texts | 1.5809 | 1.5689 | 1.5642 | 0.0086 |

One change, at width 64: the shared experts 48 wide instead of 64, at
the family seed and at seed 1, each against the reference of its seed.

| Measure | Gap, family seed | Gap, seed 1 | Gap moved by |
| --- | --- | --- | --- |
| Held-out part | -0.0003 | -0.0015 | 0.0012 |
| Hand-written fixed texts | +0.019 | -0.0028 | 0.022 |
| Depot fixed texts | -0.0036 | -0.0313 | 0.027 |

## Open

- **The spread of a gap at one seed, from more than one change.** One
  change at two seeds is all that measures it: two or three more changes,
  each at two seeds, would say whether 0.001 on the held-out part holds.
- **Why text the models never read does not follow the seed.** If the
  gap on it settles with more seeds, reading three seeds gives its
  error; whether some measure of such text pairs better, for example one
  over more text, is not known.

- **The spread at 40M to 200M parameters on 1B to 4B tokens.** One pair
  of runs at 45M gives 0.001; a spread needs three runs at least, and
  another size.
- **Whether the spread on text the model never read is the same.** The
  common windows above come from the training tokens, read once.
- **The spread of a test of copying from the context.** The same repeats
  give it, on the `copying` test of `wpt eval`.
- **Whether an average of the last weights shrinks the spread.** The same
  runs evaluated with and without the average.
- **Whether a model with loops, or with a lookup table, has the same
  spread** as a plain one under 100M. At 191M, two seeds find a looped
  model's spread no larger.
