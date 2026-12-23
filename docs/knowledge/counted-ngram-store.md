# Does a store of counted N-grams, mixed into a small model's prediction, pay for its size?

This file asks one question: whether counts of what followed each short
context in the training text, kept beside a trained model and mixed into
its next-token probabilities at use, make the model better once the
store's size is counted. The store is never trained: it is counted from
the tokens the model read. Learned tables read by the last tokens, as in
*Engram*, are another question ([lookup-memory.md](lookup-memory.md)).

## Answer

- **A small model does not keep what its own training text holds about
  word pairs and triples.** Counts over the same tokens it trained on,
  mixed into its prediction, lower its bits per byte on hand-written
  texts it never read by 0.16 to 0.17 when the model holds about 1M
  parameters and has read 100 tokens per parameter. **measured here**,
  four seeds (-0.163 to -0.172); the spread between seeds (0.009) is a
  twentieth of the gain.
- **The gain pays for the store under a storage rate.** The store, 230
  times the model's own weights in bytes, counts at a hundredth of a
  byte of memory per byte stored (the store is read by a few lookups per
  token, from a disk or flash): the cost-adjusted score gains 0.077 to
  0.086 with an error of 0.004. Counted as memory, byte for byte, no
  store size pays. **measured here**, four seeds; the rate is a ruling of
  value, not a measure ([docs/evaluation.md](../evaluation.md)).
- **Held in fast memory, a store of the whole training text would pay
  only at about 0.3 bytes per token it counts.** The usage footprint is
  the geometric mean of the parameters held and those computed with, so
  once the store is most of what is held, each doubling of it costs 0.05
  on the cost-adjusted score and brings about 0.032 bits per byte: no
  store size pays. The tokens kept with a suffix array take about 6
  bytes a token, 20 times that, and no known store reaches 0.3 with its
  gain intact. **proved** from the score's form, with the slope
  **measured here** at 2.9M parameters and 37 tokens per parameter, one
  model.
- **A nearest-neighbour read over hidden states costs more than the
  counts.** Keeping the hidden state of every training token takes d
  numbers per token at a width d, so what is stored per parameter of the
  model grows as d times the tokens per parameter. At a width of 32 and
  100 tokens per parameter (109M tokens) the states take 7 GB, whose
  footprint costs about 0.25 bits per byte even at a hundredth of a byte
  of memory per byte stored. **proved**, by counting. That no published
  gain reaches that cost is a **hypothesis**, and nothing was run.
- **The gain comes from short contexts seen a few times.** 70% of it
  comes from tokens whose longest known context is 2 or 3 tokens (median
  counts 25 and 4), 15% from 4 tokens, 11% from 5 to 8. **measured
  here**, one model. The mechanism, a **hypothesis**: a model whose width
  is small against its vocabulary cannot hold a distinct next-token
  distribution for each of the millions of pairs and triples it read,
  while the store holds each one exactly. Its inductive bias is the
  N-gram's: what follows a short context depends on that context alone.
- **The gain grows with the logarithm of the store.** Each doubling of
  the tokens counted adds about 0.032 bits per byte between a sixteenth
  and the whole of the text, without yet falling. **measured here**, one
  model, three store sizes. Keeping only the continuations seen at least
  m times shrinks the store faster than the gain: m = 2 keeps 21% of the
  entries and 92% of the gain, m = 4 keeps 7% and 75%, m = 8 keeps 3%
  and 58%. **measured here**, one model. So a pair seen once carries
  little of what the weights miss: it is mostly pairs and triples seen a
  few times.
- **Byte for byte, weights give more than a store.** Per doubling of
  the footprint, a model twice as large gained about six times what the
  store gains per doubling of its bytes counted as parameters: 0.23 bits
  per byte for the step from width 64 to 96 against about 0.04 for the
  store. **hypothesis**, read from two measures at 37 tokens per
  parameter, one run each, with a confound: the larger model also read
  twice the tokens, the store none. So a store earns its place only
  where its bytes cost less than the weights' (storage read by a few
  lookups, not fast memory), or by what weights lack: it changes after
  training, holds a sequence read once exactly, and can hold text the
  model never read. **hypothesis** for all three of these. A doubt on the
  second: dropping the pairs seen once keeps 92% of the gain above, so
  on text of the training kind, exact memory of single readings is worth
  little loss.
- **Which pruning pays depends on the rate a store's byte is counted
  at.** Counted at a hundredth of a byte of fast memory, the stores
  keeping pairs seen 2 to 4 times net about +0.09 on the cost-adjusted
  score; at a quarter, only the store of pairs seen 32 times nets
  anything (+0.011); at a full byte, none does. **measured here**, one
  model at 2.9M parameters and 37 tokens per parameter, the net counted
  from its measured gains at each rate.
- **The gain should shrink as the model grows**, since a wider model
  holds more of the pairs and triples itself. **hypothesis**: nothing here
  measures it at a second size. Published interpolations of N-gram counts
  with large language models still lower their perplexity (*Infini-gram*,
  2024, arXiv 2401.17377; *kNN-LM*, 2019, arXiv 1911.00172, with stored
  hidden states instead of counts), so the gain does not vanish at once.
- **Training the weights through a store counted on their own training
  text makes the pair worse, not better.** With the loss taken on the mix
  of model and store, each place's own count left out, the weights gave
  up 0.60 bits per token alone, and the mix at use was 0.16 bits per token
  worse on held-out text and 0.079 bits per byte worse on hand-written
  texts than the plain model with the same store, at about 1M parameters
  and 100 tokens per parameter. **measured here**, one seed. The
  mechanism is a **hypothesis** with evidence: leaving one count out does
  not make training text new to the store, since repeats within a
  document and near-copies across documents stay counted. The training
  mix reached 3.0 to 3.6 nats while the same mix on held-out text gives
  3.81, so the weights learned to cede what the store will not cover on
  new text. A store that training reads must be blind to the text being
  trained on, as cross-fitting makes it (Open).
- **Training through a store takes the gradient away from what the store
  predicts.** With the loss -log((1 - λ)p + λq), p the model's and q the
  store's probability of the next token, the gradient the weights get at
  that place is the one of -log p times 1 - r, where r = λq / ((1 - λ)p +
  λq) is the store's share of the mix. So the weights spend their
  capacity on what short contexts do not dictate. **proved**, by the
  derivative. Whether that division pays is the two measures around this
  one: it did not.

- **Counting the store on the other half of the text removes most of the
  loss, not all of it.** With each training place reading a store counted
  only on the half of the tokens it is not in (split between documents),
  the pair of weights and store read hand-written texts 0.028 bits per
  byte worse than weights trained alone and given the full store after,
  against 0.079 worse with leave-one-out counts. **measured here**, one
  seed, at about 1M parameters and 100 tokens per parameter. So the leak
  through repeats was most of the loss, and what remains says the weights
  gain nothing from knowing the store during training at this size.
  With one seed, the remaining 0.028 is not shown.
- **The mix's weights are fitted on text of the corpus, so the score on
  held-out text is a little optimistic for a store.** The store's gain is
  read on texts the fit never touched, and a held-out score that shares
  its source with the fit never decides alone. **proved**, by the
  definition of the fit.

## Evidence

- **The store as a model part** (cobaye `32-t100`: about 1.09M
  parameters, 100 tokens per parameter, vocabulary 16,384, width 32;
  orders `0309`, `0310`, `0311`, `0312`, seeds 0 to 3; RTX 5080 Laptop). Contexts of 1 to 4 tokens,
  continuations seen at least twice: 17.6M contexts and 36.0M
  continuations, 498 MB. At each token the longest context the store
  holds is mixed with the model by a weight per context length and per
  bucket of the context's count, fitted on 2M held-out tokens no step
  trained on. For three of the four runs: hand-written
  texts -0.165, -0.172, -0.164 bits per byte; held-out texts -0.230,
  -0.239, -0.217; cost-adjusted score -0.079, -0.086, -0.079 (the
  footprint term +0.086). For the run of order `0310` (seed 1): -0.163 on
  hand-written texts, -0.223 on held-out texts, -0.087 on depot texts,
  cost-adjusted -0.077. Predicted: a gain of 0.12 to 0.20 bits per byte
  and of 0.04 to 0.12 net; found 0.163 to 0.172 on hand-written texts and
  0.077 to 0.086 net.
- **Store size and pruning** (cobaye `64-lr3.2e-2`, 2.9M
  parameters, 37 tokens per parameter, one model, the mix computed outside
  the model, on the processor). Stores of 1/16, 1/4 and all of the 106M
  tokens, contexts of 1 to 8: gains 0.005, 0.071 and 0.132 bits per byte
  on held-out text. Contexts of 1 to 4 with continuations seen at least
  m = 1, 2, 4, 8, 32 times: 170M, 35.0M, 11.8M, 5.0M and 1.07M entries,
  gains 0.134, 0.124, 0.101, 0.078 and 0.034. Under the strict count,
  an entry as 4 parameters held, the store of pairs seen 32 times costs
  0.065 on the cost-adjusted score against its gain of 0.034, and the
  whole store about 10.5 times the footprint, about 0.04 of gain per
  doubling. The whole store, kept as its 106M tokens and a suffix array,
  is 638 MB, about 319M parameters at 2 bytes each: it costs 0.34 on the
  cost-adjusted score against a gain of 0.13 bits per byte.
  The comparison with weights takes the family's step from width 64 to
  96 (about twice the parameters, each at the family's own tokens),
  0.231 bits per byte on hand-written texts.
- A confound of every measure: the store is counted from the
  model's own training text. The gain says what the weights did not
  keep; on a text far from the corpus the store finds fewer contexts,
  and the hand-written texts, which the corpus never held, are where the
  gain was read for that reason.

- In training through the store, the weight of the mix for each context
  length and count bucket followed the model by expectation-maximization
  (from 0.3, each cell moving 0.05 of the way to the mean posterior of
  its places after each update), and was fitted again for the trained
  model at use. The store was counted from the run's own tokens,
  contexts of 1 to 4 with pairs seen twice.
- Training through the store (cobaye `32-t100-through`, order `0328`, one seed, RTX 5080 Laptop): with its refit store
  2.4188 bits per byte on hand-written texts against `0309` with its
  store 2.3399; held-out 6.855 bits per token alone and 5.492 mixed,
  against 6.252 and 5.335. The λ refit at use moved by a few hundredths
  from `0309`'s, so the mix's weights are not the cause. The model alone
  read hand-written texts 0.173 bits per byte worse than `0309` alone.

- Training through a cross-fitted store (cobaye `32-t100-through-split`,
  order `0336`, one seed): with its store 2.3679 bits per byte on
  hand-written texts against `0309` with its store 2.3399 (+0.028,
  predicted -0.00 to -0.05, refuted only past +0.034). One seed.

## Open

- The whole `pretraining` battery on a model with a store: its
  guardrails, recall and copying above all, which a store could help or
  harm.
- A second size, to see how fast the gain falls as the model widens.
- **The counts as soft targets, the store dropped at save**
  (**hypothesis**, not measured; a form of distillation). At
  each place whose context the store holds, add β times the
  cross-entropy against the store's distribution (contexts of 1 to 4
  tokens seen twice, the 16 most frequent continuations kept). Only the
  scores of those continuations are needed, so the scores of the whole
  vocabulary are never held; the footprint is unchanged and the training
  compute rises little. A trial reads β at 0.1 and 1 against training
  alone. Expected 0.01 to 0.03 bits per byte where the data term weighs
  as much as the size term (37 tokens per parameter), and as a high
  guess 0.04 to 0.08 at 100 tokens per parameter and 1M parameters, half
  the gain of the store at use; under 0.02 refutes it.
- **The store's prediction given to the model as input** (**hypothesis**,
  not measured). Each token's input also receives the table rows of the
  store's likeliest continuations, weighted by their counts, through a
  gate starting at zero, so every layer computes the correction to the
  counts, for a few row reads per token. A trial reads the pair against
  the same store mixed at the output only; expected 0.02 to 0.06 bits
  per byte beyond it. The training text leaks into the store as in
  training through it, so the store read in training must be blind to
  the text trained on.
- **Training through a store, to the end.** The cross-fitted 0.028 was
  measured on one seed: two more seeds, each with its own store, close
  it, and only a gap past 0.034 refutes training through the store. A
  variant makes the store blind also to near-copies, by splitting the
  text by source and not by document.
- **A store counted on text the model never trained on.** The gain
  measured comes from counts of the training text, so it says what the
  weights did not keep, not that unseen text helps. A measure builds the
  store from text of the same languages that no step read, at the same
  number of entries, and compares the two gains.
- **What the lookups cost in time.** The score charges the store's bytes
  and nothing per token. Writing time with and without the store, on a
  device whose store sits on disk or flash, would set the storage rate
  and say whether a term for latency is needed.
- **The residual of an N-gram model.** Training a neural model on what an
  N-gram model fails to predict is published work (2022, arXiv
  2210.14431, **unchecked**, not read); its result and regime would say
  whether the loss measured here has a known cause.
- **Matches of any length.** An index of the whole training text that
  answers with the longest match, beside the model (*Infini-gram*, arXiv
  2401.17377), is not measured. It adds memory rather than changing the
  network.
- The pruned store as a model part: m = 4 or 8 against m = 2 under the
  storage rate.
