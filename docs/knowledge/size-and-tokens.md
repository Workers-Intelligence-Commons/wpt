# How large a model for how many training tokens?

This file answers one question: given a number of training tokens, how many
parameters a model should have, how far more tokens keep lowering the
loss of a model of fixed size, and how many tokens a model needs before
it shows a behaviour.

## Answer

In this file, N is the number of parameters, D the number of training
tokens and C the compute of a training.

### Parameters for a token budget

- When every token is read once and compute is the limit, the best size is
  one parameter for 15 to 20 training tokens, all parameters counted, the
  vocabulary tables included. **published, agreed**, from 55M to 16B
  parameters and 5B to 400B tokens.
- A fixed ratio is what the published exponents mean. The compute of a
  dense model is about 6·N·D, so if the best N grows as C^a, the best D
  grows as C^(1-a), and D/N as C^(1-2a). The fits give a from 0.46 to
  0.513: the ratio stays the same within the error of the fits, and at
  a = 0.46 it would grow 1.45 times for 100 times the compute. **proved**
  from the published exponents.
- The count 6·N·D leaves out attention over the context. Per layer and per
  token, causal attention over T tokens costs about 2·T·d operations
  forward against 24·d² for the layer's matrices of width d, so it adds a
  share T/(12·d) to the count. It stays small while the window is short
  against twelve times the width, and dominates beyond: 0.22 at a width of
  768 and windows of 2,048, 10.7 at a width of 256 and windows of 32,768.
  The input table, a lookup, adds parameters and no compute. **proved**,
  for layers whose inner part is 4 times the width.
- Counting the tables matters most at small sizes. The tables grow with
  the width and the body with its square, so the tables' share falls as
  the model grows ([vocabulary-tables.md](vocabulary-tables.md)), and a
  fit that leaves them out undercounts the small models most and finds a
  steeper law. **published, one source** for the law; the share is
  **proved**.
- Near the best ratio the loss is flat. At a smooth minimum the extra loss
  grows as the square of the distance in the logarithm of the size, so a
  ratio off by a factor 2 costs about a tenth of what a factor 10 costs.
  **proved**, near enough to the minimum for its curve to be quadratic;
  how far that reaches is not measured here. One refit finds ratios from
  4 to 40 inside its error bars, which agrees. **published, one source**
- Small models need their own settings: once warm-up, batch, learning rate
  and the optimizer's second moment are chosen for each size, the best
  ratio is 11 to 22. **published, one source**, from 55M to 901M.
- Under 1B tokens the rule is an extrapolation. One measure is in its
  favour: with 100M tokens read once, the best size is about 7M
  parameters, 14 tokens per parameter. **published, one source**
- When the data is the limit and compute is not, a larger model that reads
  the data several times wins: up to 4 readings are worth about as much as
  new data, and the gain fades near 16. **published, one source**. The
  readings, and what changes with them, are in
  [reading-scarce-text.md](reading-scarce-text.md).
- A training method can reach a given loss with far fewer tokens: a model
  of 124M parameters reaches the loss of GPT-2 small with about 330M
  tokens, 2.7 per parameter, where the first recipe for that loss read
  10B, 30 times more. **published, one source**. That such a method moves
  the loss at every ratio and leaves the best ratio where it was is a
  **hypothesis**: nobody has fitted the best ratio for it.
- With a vocabulary of 65,536, a model that reads 15.8 tokens per parameter
  (width 256, 11 layers, 74.5M parameters, 1.18B tokens) beats, on the
  validation loss and on copying, a model 2.4 times smaller that reads 39
  (width 128, 21 layers, the same tokens) and one 2.6 times larger that
  reads 1.9 (width 512, 11 layers, 354M tokens). The larger model used
  0.77 times the compute of the middle one, so that comparison is close to
  one at equal compute, and the middle one wins by 0.22. This agrees with
  the rule, tables counted, and does not test it. The confounds: the
  three differ in depth or in tokens read as well as in size, and the
  smallest read its tokens in updates 3 times larger. **measured here**,
  one run of each model

- **The size and data terms interact.** In a dense GPT-style ladder from
  47.6M to 1.71B parameters on Nemotron-CC (vocabulary 50,304, AdamW,
  WSD over the last 20% of training, up to 300B tokens), the separable
  `L = E + A/N^α + B/D^β` misses the held-out 1.7B model (RMSE 0.0174),
  while `L = E + (A/N^α + B/D^β)^k` reaches RMSE 0.0056 with fitted
  `k = 0.4105`. The floor E and constants belong to one corpus, tokenizer
  and validation set; they do not give the loss scale of another recipe.
  **published, one source**. The compute-optimal curve of that recipe is
  `L*(C) = 1.030 + 60.894 C^-0.084`. **published, one source**

### How far past the best ratio

- The best ratio of about 20 tokens per parameter is the ratio that gives
  the lowest loss for a fixed compute, not the least a model needs. Past
  it, a model of fixed size keeps getting better: no plateau of the loss
  is seen up to 10,000 tokens per parameter at 150M parameters, nor up to
  640 to 1,000 at 0.4B to 1.4B, and the law fitted near the best ratio
  still predicts the loss at 640. **published, agreed**, two sources,
  models up to 1.4B. Beyond 10,000, nothing is measured.
- So the ceiling is the size, not a number of tokens. In the fitted form
  L = E + A/N^α + B/D^β, more tokens only shrink the last term, and the
  loss tends to E + A/N^α, the loss of the size with endless data. Each
  doubling of the tokens removes 1 - 2^(-β) = 22% of what the data term
  still holds, so that term halves every 6.7 times the tokens. **proved**
  from the form, with β = 0.366 from a refit of Chinchilla's runs, which
  is **published, one source**. Against it, a model of 4.67M parameters
  of usage footprint (the square root of the parameters held times those
  active per token) gains the same 0.055 bits per byte on written texts
  at each doubling from 214M to 856M tokens, 46 to 183 tokens per
  footprint parameter, where the refit predicts each gain at 0.78 of the
  one before: its data term has not started to fade there. **measured
  here**, one run per length. The confounds: each length also reads a
  longer schedule and a prefix of the corpus whose mix of sources may
  differ.
- In that refit the data term equals the size term near 20 tokens per
  parameter, is half of it near 150, and a tenth of it near 10,000, at
  any size from 5M to 100B parameters within a factor 1.3, since the
  ratio moves as N^(α/β - 1) = N^-0.05. So past about 150 tokens per
  parameter, what more tokens can still remove is small beside what a
  larger model would. **proved** from the refit, which was fitted on
  runs from 70M to 16B parameters near the best ratio: at 150 and beyond
  it is an extrapolation, which the two measures above support up to
  1,000.
- A change to the model can move either term, and one length of training
  cannot tell which. In L = E + A/N^α + B/D^β, a change that lowers A or E
  lowers the ceiling, the loss of the size with endless data: at a fixed
  size its gain is the same at every number of tokens. A change that
  lowers B or raises β only learns faster: its gain is a share of the
  data term, so it fades as that term does, toward zero with endless
  data. Measured at two lengths, a gain that holds belongs to the
  ceiling and one that shrinks to the speed. **proved** from the form.
  Changes that lead the cobaye 96 early in a run and end level (Engram,
  the word gram, a Gated DeltaNet) read as speed at most;
  **hypothesis**, since a point early in one run also sits early in its
  schedule, which a run of that length would not. Doubt: at four times
  the tokens (92 per footprint parameter) Engram and the word gram keep
  raw gains of 0.012 and 0.017 bits per byte, near their 0.017 and 0.020
  at a quarter of those tokens, and a Gated DeltaNet that ends level at
  half that length leads by 0.032 nats of validation loss at its end
  ([lookup-memory.md](lookup-memory.md), [layer-changes.md](layer-changes.md));
  a gain that holds as the tokens grow belongs to the ceiling, so these
  may not be speed alone. One run each, with the footprint each change
  adds not charged.
- Released models are trained far past the best ratio: the median dense
  model under 1B parameters reads about 6,800 tokens per parameter, from
  1B to 10B about 1,040, from 10B to 100B about 210, over 257 base
  models. **published, one source**. They do so because a smaller model
  costs less to run: once the compute of inference is counted, the best
  model is smaller and reads many more tokens per parameter.
  **published, agreed**
- Training far past the best ratio has costs outside the loss. A model
  read on more tokens is harder to fine-tune: OLMo-1B pre-trained on 3T
  tokens, about 2,500 per parameter, scores over 2% lower after
  instruction tuning than the same model at 2.3T, and the drop appears
  past 2.5T. The cause given is that the parameters grow more sensitive
  to any change as pre-training goes on. **published, one source**, at
  1B and 7B
- It is also harder to quantize: the loss that rounding the weights after
  training adds grows about as a power of the tokens per parameter, so
  past some number of tokens more data makes the rounded model worse.
  **published, one source**, models up to 1.7B. Why a model that has
  read more loses more to rounding is a **hypothesis** here: weights that
  carry more of what the text holds have less room for error.
- When the distinct text runs out, reading it again is worth nearly as
  much as new text up to about 4 readings and fades near 16
  ([reading-scarce-text.md](reading-scarce-text.md)).
- At 4.7M parameters of usage footprint, the square root of the
  parameters held times those active per token, doubling the tokens
  from 23 to 46 per parameter lowers the bits per byte on hand-written
  texts by 0.116, about half of what 64 to 96 in width gains. **measured
  here**, one run of each

### When a behaviour appears

- Copying from the context needs at least 2 layers of attention. A head
  that finds the token after an earlier copy of the current one matches
  on a key that holds the previous token, and only an earlier layer of
  attention can write the previous token into a position. **published,
  one source**, the mechanism with the measure.
- Copying appears at about the same number of tokens from 70M to 2.8B
  parameters, at a fixed size of update. **published, agreed**
- It depends on the update's size, between a fixed number of tokens and a
  fixed number of updates: at a fixed window, the tokens until it appears
  grow as the windows per update to the power 0.63. Small updates bring
  it sooner in tokens and later in updates
  ([batch-and-updates.md](batch-and-updates.md)). **published, one
  source**
- A model of width 512 that reads 19 tokens per parameter copies 89% of
  the tokens of a repeated sequence, where a model of the same width and
  depth that read 1.9 wrote none. The confounds: the two also differ by
  one loop, by one vocabulary table instead of two, and by their number
  of updates, which sets when copying appears and is not given for the
  second. **measured here**, one run of each model
- Measured on the training weights of one run, the share of a repeated
  sequence written fell from 38% to 14% in 600 updates after the training
  windows grew from 2,048 to 8,192 tokens, and an average of the last 10
  states wrote 43%. **measured here**, one run. Whether the windows'
  length or the averaging moves it is open.

### Choosing an answer against writing it

- A model can rank a value its context states first among four and still
  not write it. Writing greedily needs the value's first token above all
  the tokens of the vocabulary, and choosing needs the whole value above
  three others. So the share written cannot pass the share of prompts
  where that first token is the likeliest of the whole vocabulary, a
  different split of the same text aside. **proved**, for greedy writing.
  At 19 tokens per parameter and 65,536 entries, the stated word is the
  likeliest of four in 99% of the English prompts, its first token has a
  median rank of 2, which puts the bound under one half, and it is
  written in 33%. A stated number is chosen in 100% and written in 47%.
  The same gap holds in French. **measured here**, one run
- So a test by choice among a few answers says more than the model does
  when it writes. Where the answer starts, most of the probability goes
  elsewhere than the stated value: its first token gets 0.13 on average
  for a word and 0.37 for a number.
  **measured here**, one run
- The same kind of gap is published between ranking answers by their
  likelihood and making a model give one: small models do better ranked
  than asked, and size and instruction data close the gap, then reverse
  it. No published source measures it on a value its context states, under
  0.1B parameters, or by training tokens. **published, one source**, with
  a second agreeing on two ways of choosing

### What a model can hold

- The facts a model can recall grow in proportion to its parameters:
  about 2 bits of knowledge per parameter for a fact the corpus states
  1,000 times, about 1 bit at 100 times, at any depth of 2 or more.
  **published, agreed**. So a test of facts measures the corpus as much
  as the model.
- A fact that sits among unrelated text is learned up to 20 times worse.
  **published, one source**
- *Doubt*: another source finds a raw capacity of about 3.6 bits per
  parameter. The two measure capacity on different data, synthetic
  biographies against random strings, and nothing in this file says
  whether the gap comes from the data or from the definition. Reading the
  two papers' definitions side by side would settle it.

## Evidence

All figures from published sources in this section are **unchecked**,
except those under "Choosing an answer against writing it", which were
compared with the sources' own text.

### Parameters for a token budget

- Ajroldi et al., "Deriving Scaling Laws for OpenEuroLLM Models: Learning
  Rate, Batch Size and Loss" (2026, arXiv 2608.28308), on dense GPT-style
  models of 47.6M-1.71B parameters, Nemotron-CC, vocabulary 50,304, AdamW
  with WSD annealing over the last 20%, up to 300B tokens:
  Chinchilla `L=E+A/N^α+B/D^β` with `E=1.418, A=208.5, α=0.2807, B=528.7,
  β=0.2534` has held-out 1.7B RMSE 0.0174, while Skaling
  `L=E+(A/N^α+B/D^β)^k` with `E=1.03, A=23,430, α=0.491, B=4,630,
  β=0.3496, k=0.4105` has RMSE 0.0056; compute-optimal
  `L*(C)=1.030+60.894 C^-0.084` with C in FLOPs. Fit constants belong to
  their data, tokenizer and validation set.
- *Training Compute-Optimal Large Language Models* (2022, arXiv 2203.15556).
  More than 400 runs, 70M to 16B parameters, 5B to more than 400B tokens.
  The best size grows as compute to the power 0.46 to 0.50, about 20 tokens
  per parameter: 400M parameters for 8B tokens. Its smallest run reads 5B
  tokens.
- *Chinchilla Scaling: A replication attempt* (2024, arXiv 2404.10102). A
  refit of the same runs: exponent 0.513, about 20 tokens per parameter,
  with 4 to 40 inside the error bars.
- *Resolving Discrepancies in Compute-Optimal Scaling* (2024, arXiv
  2406.19146). 55M to 901M parameters. The best ratio is 11 to 22 tokens per
  parameter once warm-up, batch, learning rate and the optimizer's second
  moment are tuned for each size; small models need their own settings.
- *Reconciling Kaplan and Chinchilla Scaling Laws* (2024, arXiv 2406.12907).
  The older, steeper law came from leaving the embeddings out of the count
  at small sizes.
- *Scaling Data-Constrained Language Models* (2023, arXiv 2305.16264). More
  than 400 runs, 7M to 9B parameters, 100M, 400M and 1.5B distinct tokens,
  up to 1,500 readings. With 100M tokens read once, the best size is about
  7M parameters; the best loss comes from a model 20 to 60 times larger that
  reads the data many times. About 44 readings diverged. *Doubt*: what
  diverged at 44 readings, the training or the loss against the rule, is
  not established here, nor how it fits a gain that fades near 16. The
  paper's text would settle it.
- modded-nanogpt (github.com/KellerJordan/modded-nanogpt). 124M parameters,
  11 layers of width 768, reach a validation loss of 3.28 on FineWeb with
  under 330M tokens; the first recipe for that loss read 10B.
- The compute count. Forward, each parameter of a matrix does one multiply
  and one add per token, 2 operations, and the backward pass does twice
  that, so a training costs about 6·N·D. Then D/N = C/(6·N²), which is
  constant when N grows as C^0.5, and grows as C^0.08 when N grows as
  C^0.46; 100^0.08 = 1.45. Attention: over a causal window of T tokens, a
  token sees T/2 earlier tokens on average, and its scores against them
  and the mean of their values each cost d multiply-adds per token seen.
  That is 2·T·d operations per token and per layer forward, against the
  24·d² of the layer's 12·d² parameters; the ratio is T/(12·d).
- The flat minimum. Near a minimum, the first derivative is zero and the
  extra loss is the second derivative times the square of the distance,
  over two. With the distance taken in the logarithm of the size, a
  factor 2 against a factor 10 gives (ln 2 / ln 10)² = 0.09.

### How far past the best ratio

The figures of this part were compared with the sources' own text,
except those marked **unchecked**.

- *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model
  Scaling Laws* (2024, arXiv 2401.00448). Models of 150M to 6B; the
  largest ratios are 10,000 tokens per parameter at 150M, 1,000 at 370M,
  500 at 750M, 250 at 1.3B (**unchecked**, from its Table 4). "Loss does
  not plateau as we scale to 10,000 tokens per parameter for our 150M
  model"; "it takes exponentially more tokens to reduce loss at large
  ratios"; beyond 10,000 "behavior changes" is left possible.
- *Language models scale reliably with over-training and on downstream
  tasks* (2024, arXiv 2403.08540). Token multipliers from 20 to 640 tokens
  per parameter; the law predicts "a 1.4B parameter, 900B token run (i.e.,
  32× over-trained)". At 5 tokens per parameter the scaling "becomes
  unreliable".
- *Chinchilla Scaling: A replication attempt* (2024, arXiv 2404.10102).
  L = 1.8172 + 482.01/N^0.3478 + 2085.43/D^0.3658, an optimum near 20
  tokens per parameter (25.6 with the outliers kept). The ratios at which
  the data term is one, one half and one tenth of the size term come from
  solving B/D^β = k·A/N^α: D/N = 26, 171 and 13,904 at 5M; 20, 132 and
  10,713 at 1B; 16, 105 and 8,541 at 100B. The loss is in nats per token
  of the MassiveText corpus, so its terms do not carry to another corpus
  or tokenizer; the ratios between them are what this file uses.
- *Latent Feedback Is a Compute and Data Amplifier* (2026, arXiv
  2611.20404). 257 base models whose reports give both counts; "the
  median 1B–10B dense model trains on 1,040" tokens per parameter. The
  figures under 1B and from 10B to 100B are **unchecked**, read from its
  appendix B through a summary.
- *Test-Time Scaling Makes Overtraining Compute-Optimal* (2026, arXiv
  2604.01411) and arXiv 2401.00448 above: counting inference, "you should
  overtrain significantly beyond the standard Chinchilla recommendation
  of 20 tokens per parameter"; the best ratio is given in figures only.
- *Overtrained Language Models Are Harder to Fine-Tune* (2025, arXiv
  2503.19206). "OLMo-1B model pre-trained on 3T tokens leads to over 2%
  worse performance on multiple standard LLM benchmarks than its 2.3T
  token counterpart", past "2.5T tokens"; "the change in perplexity
  increases monotonically with the number of pre-training tokens" for a
  fixed learning rate. Seen on OLMo-1B, OLMo-2-7B and LLM360-Amber-7B.
- *Scaling Laws for Precision* (2024, arXiv 2411.04330). The loss added
  by quantizing after training grows as D^γD / N^γN; "there exists an
  amount of pretraining data beyond which additional data is actively
  harmful to performance at inference-time". The exponents, about 0.51
  and 0.34, are **unchecked**; no threshold in tokens is given. Runs up
  to 1.7B and 26B tokens, about 1,000 tokens per parameter.
- Measured with WPT: cobaye 96 (width 96, usage footprint 4.67M, a
  vocabulary of 16,384), seed 195936478, one run per length, everything
  but the length the same and the schedule stretched to the tokens (RTX
  5080 Laptop GPU). On the hand-written texts it reaches 2.1910 bits per
  byte on 107M tokens, 2.0746 on 214M, 2.0192 on 428M and 1.9638 on
  856M, and on the held-out part of the corpus 1.3579, 1.2981 and 1.2360
  from 214M. The first doubling gains 0.116 on written texts and 0.113
  held-out; each one from 214M gains 0.055 written and 0.06 held-out,
  the same both times, up to 183 tokens per usage footprint parameter.
  Width 64 at 107M reaches 2.3054, so going from 64 to 96 gains 0.2308
  at the same tokens. The confounds: each length also reads a longer
  schedule and perhaps another mix of the corpus.

### When copying appears

- *In-context Learning and Induction Heads* (2022, arXiv 2209.11895).
  Induction heads form abruptly at about 2.5B to 5B tokens across 34 models,
  and never in models of one layer. They pair a head that writes the
  previous token into each position with a head that matches on it.
- *LLM Circuit Analyses Are Consistent Across Training and Scale* (2024,
  arXiv 2407.10827). Models of 70M to 2.8B parameters, 2.1M tokens per
  update: induction heads just after 2B tokens, about the same at every
  size, which is about 1,000 updates.
- *Language Models Grow Less Humanlike beyond Phase Transition* (2025, arXiv
  2502.18802). The transition comes near 2B tokens for three sizes with
  large batches, and near 64M tokens for a model of 2 layers with small
  batches.
- *Predicting the Emergence of Induction Heads* (2025, arXiv 2511.16893).
  50M to 350M, 1B tokens. The tokens until the copying heads form grow as
  the update's windows to the power 0.63 times the window's length to the
  power 0.38, over 500 to 2M tokens per update.
  *Doubt*: the source can be read in two ways. One reading, used in
  [batch-and-updates.md](batch-and-updates.md) and
  [size-and-tokens.md](size-and-tokens.md), gives the tokens until the
  heads form, as the windows per update to the power 0.63 times the
  window's length to the power 0.38; the other gives the updates, as the
  square root of the batch times the context. Both cannot hold: with the
  first, smaller updates bring the heads sooner in tokens and after more
  updates; with the second, sooner in both. Neither reading is backed by
  the paper's own words, so its statement of the law would settle which
  quantity it gives, and with it every figure of copying by the size of
  an update in this folder.

### When a fact is recalled

- *Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws*
  (2024, arXiv 2404.05405). About 2 bits of knowledge per parameter when
  each fact is seen 1,000 times, at any depth of 2 or more; about 1 bit at
  100 times. A fact that sits among unrelated text is learned up to 20 times
  worse.
- *How much do language models memorize?* (2025, arXiv 2505.24832). A raw
  capacity of about 3.6 bits per parameter.

### Choosing an answer against writing it

No published source found measures what the `copying` test does: a value
stated in the context, ranked among four by likelihood against written
by the model, in models under 1B parameters or along their training. The
sources below measure related gaps on questions of knowledge, where the
answer is not in the context.

- *Likelihood Ranking doesn't Scale Like Prompting in LLMs* (2026, arXiv
  2609.29390). 95 released models of about 0.1B to 104B parameters, base
  and instruction-tuned, 10 multiple-choice datasets, 88,910 questions.
  One accuracy ranks declarative statements, one per answer, by
  perplexity; the other shows the question and its options and lets the
  model write its answer, greedily, in at most 15 tokens. The first
  changes little with size; the second rises steeply. Small models often
  do much worse asked than ranked, large ones much better, and
  instruction-tuned models reach the size where asking catches up with
  ranking earlier than base models. That size is given only in a figure,
  and its value is not taken here. Not measured on: a value given in the context, a written answer
  without options shown, models under 0.1B, the number of training tokens.
- *OLMES: A Standard for Language Model Evaluations* (2024, arXiv
  2406.08446). 15 base models of 1B to 70B. It compares two ways of
  choosing: ranking each answer's text by likelihood, and picking the
  letter of an answer among options shown. On ARC-Challenge the 8 weakest
  models are near chance by letter and above it by ranking; on OpenBookQA,
  Pythia-1B gets 26.0 by letter and 40.4 by ranking. OLMo-7B-0424 starts
  answering MMLU by letter after about 400B training tokens, and is then
  better by letter than by ranking. Not measured on: a written answer, a
  value in the context, models under 1B.
- *"My Answer is C": First-Token Probabilities Do Not Match Text Answers
  in Instruction-Tuned Language Models* (2024, arXiv 2402.14499). Six
  instruction-tuned models of 7B to 70B. The answer whose first token is
  likeliest differs from the one the model writes in up to more than 60%
  of the questions; on OpinionQA, from 66.2% for Llama2-Chat 7B to 13.3%
  at 70B. Models heavily trained on conversation or safety data differ
  most. Not measured on: base models, models under 7B, a value in the
  context.
- *Surface Form Competition: Why the Highest Probability Answer Isn't
  Always Right* (2021, arXiv 2104.08315), read in its abstract only. On
  GPT-2 and GPT-3, other strings that would be valid answers, but are not
  among the options, take part of the probability; ranking among the
  options sets them aside. This is the mechanism of the bound above: a
  model can put the stated word above three others and below a token
  that is not among them. That it explains all of the gap of the
  `copying` test is a **hypothesis**.
- *Leveraging Large Language Models for Multiple Choice Question
  Answering* (2022, arXiv 2210.12353), read in its abstract only. Picking
  the letter of an answer needs an ability the authors call symbol
  binding, which varies greatly by model. No figure read.

### Measured with WPT

The `copying` test of `wpt eval` (docs/evaluation.md) writes a sequence
of 8 words twice then its first half, and states a value in a sentence
then asks for it, against three others (chance 25%). A value is written
when the model's likeliest tokens after the prompt spell it.

- Three models on the same corpus, a vocabulary of 65,536, the last stage
  on windows of 32,768 tokens, validation loss on such windows (RTX 5080
  Laptop GPU, commit d0d454b22b). Width 128 and 21 layers, 30.5M
  parameters, 1.18B tokens in 3,000 updates of 393,216 tokens: loss 3.49,
  no token of the sequence written, the stated word chosen in 30% of the
  prompts and the stated number in 44%. Width 256 and 11 layers, 74.5M
  parameters, 1.18B tokens in 8,990 updates of 131,072 tokens: loss 2.79,
  43% of the sequence's tokens written and the whole second half in 24%
  of the sequences, the word chosen in 68% and the number in 84%. Width
  512 and 11 layers, 191.1M parameters, 354M tokens in 2,700 updates:
  loss 3.01, no token of the sequence, the word chosen in 56% and the
  number in 74%. The compute, at 6·N·D, is 2.2, 5.3 and 4.1 times 10^17
  operations. Without the drafter `wpt eval` needs, which none of the
  three models has, stated values are counted by tokens, which refuses
  most values written right: by tokens none of the three writes a stated
  word or number, 4% at most. **measured here**, one run of each model
- *Doubt*, the same in [width-and-vocabulary.md](width-and-vocabulary.md):
  that file places a floor of width for copying between 128 and 256 at
  this vocabulary, but the model of width 128 also had 21 layers instead
  of 11, 3,000 updates instead of 8,990, and 3 times the tokens per
  update, so its failure has two readings, a floor of width or its
  training. Under the reading of arXiv 2511.16893 used in this folder,
  updates 3 times larger put copying 3^0.63 = 2.0 times later in tokens,
  and that reading is itself in doubt (above). The extra depth should
  help copying, not hinder it. A run of width 128 and 11 layers with
  8,990 updates of 131,072 tokens would separate the floor from the
  training.
- A model of 196.0M parameters (width 512, 11 layers, 32 routed experts, 1
  loop, a lookup table at layer 2, one shared vocabulary table, a
  vocabulary of 65,536) trained once on 3.72B tokens, 19 tokens per
  parameter, with windows of 2,048, 8,192 then 32,768 tokens (RTX 5090,
  commit 7db97a409d). Its validation loss, on windows of 32,768 tokens of
  another corpus than the three models above, so not comparable with
  theirs, ends at 2.40. The `copying` test, on 200 prompts each, its
  stated values measured on the processor: 89% of
  the sequence's tokens written and 78% of the sequences whole. In
  English the stated word is the likeliest of four in 99% of the prompts
  and written in 33%, its first token of median rank 2 and mean
  probability 0.13; the stated number is the likeliest in 100% and
  written in 47%, its first token of median rank 1 and mean probability
  0.37. In French: the word 98% and 28%, rank 4.5, probability 0.07; the
  number 100% and 44%, rank 1, probability 0.14. **measured here**, one
  run
- In the model of width 256, measured on its training weights, the share of
  sequence tokens written falls from 38% at update 5,000 to 14% at update
  6,000, the windows going from 2,048 to 8,192 tokens at update 5,400, and
  is 20% at update 8,650. The finished model, whose weights are an average
  of 10 states, writes 43%. **measured here**, one run

## Open

- Where the loss of a model of fixed size stops falling, past 10,000
  tokens per parameter, which nothing has measured; and whether the
  refit's terms hold past 1,000, where the two measures stop.
- What is the ceiling E + A/N^α of the cobaye's sizes, and which known
  changes lower it? A fit of its four numbers on runs of sizes 64, 96 and
  128 at lengths from 1 to 16 times 107M tokens would give it. Predicted,
  not measured, in bits per byte on written texts: width 96 at 16 times
  107M tokens, the corpus read twice, 1.91 ± 0.015 if the doublings keep
  gaining 0.055, over 1.935 if the gains fade or the second reading
  costs; width 128 at 338M, 1.96 ± 0.03, and 0.05 to 0.10 lower at 676M;
  width 64 at 2 and 4 times 107M, 2.20 and 2.14 ± 0.03, gaining less at
  each doubling than width 96 if its ceiling is nearer.
- Why does the doubling from 107M to 214M tokens gain twice the next
  ones? A run too short for its schedule would explain it,
  **hypothesis**; two schedules at one length would tell.
- Whether the changes that add capacity lower the floor. At few tokens
  per parameter every one of them led early and ended level: a lookup
  table, the word gram, a Gated DeltaNet, the first layer's values, a
  memory head, several output facets, a key memory. That is what capacity
  left unfilled looks like, so at many tokens these are the candidates
  for a lower floor E. **hypothesis**; a measure at two lengths or more
  of each tells.
- Why the cobaye 96 gains the same 0.055 bits per byte at each doubling
  from 214M to 856M tokens, where the refit predicts each gain at 0.78
  of the one before: its data term does not fade yet at 183 tokens per
  footprint. No floor is measured: one fitted on three lengths, 1.969, is
  passed by the loss of the fourth, 1.964. Two seeds at each length, and
  a length of 16 times 107M (past the corpus, so read twice), would
  separate the noise and find where the gains start to shrink.
- From how many tokens per parameter fine-tuning and quantization start
  to lose, below 1B parameters.
- Why copying of a sequence falls when the windows grow, and whether the
  average of states or the last updates bring it back: one run shows it.
  A measure tests the copying of states before and after a change of
  window in a second run, and of the last state alone against the
  average.
- Why a model that ranks a stated value first among four does not write
  it, and what brings the writing: more tokens, conversations in the
  training text, or a later training step. No published source measures
  this gap on a value stated in the context, under 0.1B parameters or by
  training tokens; on questions of knowledge, size and instruction data
  close it. A measure runs the `copying` test on the same model after
  each, and records for each prompt the token the model writes in place of
  the value, which tells a word outside the four from a wrong one among
  them.
- The model of width 512 at 19 tokens per parameter without its loop and
  with two vocabulary tables, to separate what the tokens gave from what
  the loop and the table gave.
- The best size under 1B tokens with a current training method: the one
  study there uses an older architecture and one dataset. It would also
  test whether a better method leaves the best ratio where it was.
- Whether the limit of about 16 readings holds for models under 100M
  parameters and for a corpus that is not web text.
- The tokens, or updates, until a model recalls a common fact, by model size,
  under 1B parameters.
- Whether the best width or depth changes with the token budget: every study
  of shape fixes one budget.
- How the best ratio moves when attention over long windows dominates the
  compute, which the count 6·N·D leaves out.
