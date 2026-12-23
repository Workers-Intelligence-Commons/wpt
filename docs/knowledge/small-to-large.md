# When does a result on a small model hold on a large one?

This file asks one question: when a change wins or loses on models of a
few million parameters, what that says of the same change on models
hundreds or thousands of times larger, and what makes the answer change
from one size to the next.

## Answer

- Scaling laws already hold from about 4M parameters (embeddings left
  out), but only on the frontier where every size is fully tuned: with 4
  random settings per size no law shows, with 64 it shows imprecisely,
  with 256 it is exact. Small models are very sensitive to their
  settings, and that sensitivity fades as they grow, so a small trial
  read at one untuned setting can say the opposite of the large model.
  **published, one source, unchecked**
- So a change is compared to its reference only once both sit near their
  own best settings, the learning rate and its decay first, which carry
  most of the error of an untuned law in that source. **hypothesis**
  drawn from the source, not measured here
- A gain that comes from a limit of the small model fades as the model
  grows, because the limit does. Two such limits measured here: trading
  layers for width under a vocabulary table of fixed size gains at a
  width of 64 and about nothing at 96 (the head's rank stops limiting,
  [width-and-vocabulary.md](width-and-vocabulary.md)); a learning rate
  eight times the inherited one gains 0.07 bits per byte at 2.9M and
  0.01 at 5.9M ([learning-rate.md](learning-rate.md)). **measured here**,
  three seeds at each of two sizes
- A limit a small model has and a large one lacks can hide or inflate
  the effect of every change measured on it, so which such limits bind is
  checked before a trial is read as evidence about large models. A head
  whose width is far under the vocabulary's size is one: the matrix of
  log-probabilities over contexts has rank at most the width plus 1, and
  published work puts the point where that rank starts to cost quality
  near 1,000 (arXiv 2404.07647, **published, one source**, **unchecked**).
  Yet a limit that exists need not bind: at width 96 under a vocabulary
  of 16,384, lifting the head's rank by mixing four facets gave the same
  final loss for twice the compute (-0.006 bits per byte on the held-out
  part, +0.004 on hand-written texts), after leading early. **measured
  here**, one run, 4.7M of usage footprint, 107M tokens. So the rank did not
  decide the final loss there. **hypothesis** for other widths and
  longer trainings.
- The share a vocabulary table of fixed size takes of the parameters
  falls as the model grows, as d·V against about 12·L·d² for the body, so
  any change whose effect runs through that share (the head's rank, the
  table's rate, tying) is expected to shrink with the size, and one
  acting on the body to keep or grow its effect. **proved** for the
  shares; the effects are a **hypothesis**
- Hence a curve over three sizes says more than any one gain: a gain that
  grows or holds from size to size is a candidate for large models, one
  that shrinks is the trace of a small model's limit. **hypothesis**

## Evidence

- *Small-Scale Experiments: Are We There Yet?* (Lourie, Cho, Ullrich,
  Lotfi, 2026, arXiv 2608.11859): Llama-like models from 4M to 268M
  effective parameters on FineWeb-Edu, laws fitted on 4M to 34M and
  tested on 268M; up to 256 random settings per size; a tuned setting
  per budget cuts the test error of the law by about 50%, tuning the
  rate's decay by about 98%; the effective number of settings falls
  toward one as the model grows; small trials recover that
  pre-normalization wins more as models grow. Figures from a summary of
  the paper, **unchecked** against its text.
- Our measures (cobaye family): the width trade gains 0.024 bits per
  byte on hand-written texts at width 64 over five seeds and 0.005 at
  width 96 over three; the rate 0.032 against 0.004 gains 0.070 at 2.9M
  and 0.009 at 5.9M over three seeds each. A vocabulary table of 16,384
  entries is about 36% of the parameters at width 64 and 27% at width
  96.
- The head's rank: order `cobaye:96h` with four facets mixed by softmax
  (runs `0216` and `0220`) against
  the reference `0200`.
- *Lost in Backpropagation* (2026, arXiv 2603.10145): at low rank a head
  also drops 95 to 99% of the gradient's norm. **unchecked**

## Open

- **Whether the head's rank binds at other widths or with more tokens.**
  It was tested at width 96 and 23 tokens per parameter. The same lift of the rank at width 64, and at four times the
  tokens, with its gain read at the end of training, would say.
- **How many settings a trial needs at these sizes.** The source's 64 to
  256 are per size and for a law; for one change against one reference,
  whether two or three rates per side suffice is not measured.
- **Whether a gain that holds from 64 to 128 holds past 100M.** No change
  here was trained past 9M parameters.
- **Whether a ladder of sizes tells which gains carry to a large
  model.** The method it would test: run the trials that decide at
  several sizes above about 4M parameters that no fit of the size tables
  used, never at one size; write a gain as a compute multiplier at each
  size with its trend, and keep it for a target size only if the trend
  holds or grows toward it. **hypothesis**
