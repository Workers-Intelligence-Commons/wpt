# Which fine-tuning on conversations makes a model learn the most of an assistant's replies per FLOP?

This file asks one question: when a pretrained model is fine-tuned on
conversations to answer as an assistant, which way of making the loss
(plain next-token loss of the assistant's tokens, dynamic fine-tuning,
NEFTune, Anchored Learning) leaves it predicting an assistant's replies
best for the compute spent, and what each one costs in compute.

## Answer

On a model of 32M parameters fine-tuned on 259 conversations, read at
equal FLOPs with 3 seeds each, no method learns more per FLOP than plain
fine-tuning. NEFTune at alpha 5 equals it, while dynamic fine-tuning and
Anchored Learning learn less. Whether that holds for larger models and
more conversations is open.

- Measured the same way for every method, the plain next-token loss of
  the assistant's tokens of conversations no model trained on is a
  measure of what was learned that a method's own loss is not: dynamic
  fine-tuning and Anchored Learning minimize other losses, and a method is
  read on what it makes of the model, not on its own objective.
  **hypothesis**
- Anchored Learning with r rounds after a plain part, its epochs split
  into 1 + r parts of equal length, spends on each update of a round the
  update's training plus a forward pass of each of its two frozen models,
  5/3 of a plain update. Its E epochs then cost what (E / (1 + r)) (1 +
  5r/3) epochs of plain fine-tuning cost: 8.7 for 6 epochs in 2 rounds,
  2.9 times a plain run of 3 epochs, counted as forward 2 and backward 4
  FLOPs per parameter. **proved** from the method's definition and that
  count
- On a model of 32M parameters (12.9M used by a token) fine-tuned on 259
  conversations, read at equal FLOPs on 64 other conversations, no
  method's plain loss of the assistant's tokens lies below plain
  fine-tuning's at any budget. Plain fine-tuning lowers that loss from
  4.12 nats per token after 11 updates to 3.66 after 99. Dynamic
  fine-tuning raises it as it trains, from 4.26 to 4.78, so its
  gap to plain fine-tuning grows from +0.13 to +1.12. Anchored Learning
  equals plain fine-tuning through its plain part, then lies 0.31 to 0.52
  above it once its rounds start. NEFTune at alpha 5 equals plain
  fine-tuning within 0.0002 at every budget. The gaps of dynamic
  fine-tuning and of Anchored Learning's rounds are far above the seeds'
  spread. **measured here**, 3 seeds each
- The spread between seeds of one fine-tuning, the seed changing only
  the order the conversations are read in, is 0.003 to 0.015 nats per
  token of the assistant (one standard deviation) at every budget of the
  plain runs above. That is the size of spread published for the
  validation loss of pretraining
  ([run-to-run-spread.md](run-to-run-spread.md)). **measured here**, 3
  seeds
- Dynamic fine-tuning weighs each token's loss by the probability p the
  model gives it, p taken as a number: its gradient is the plain one with
  each token's share multiplied by p. A token the model finds unlikely
  then teaches almost nothing, and nothing in the loss holds its
  probability up while the likely tokens are pushed higher. **proved**
  from the loss
- Under an optimizer whose step does not follow the scale of the
  gradient (Adam, Muon and its variants), dynamic fine-tuning's smaller
  gradient does not make smaller steps: at the same learning rate its
  steps are as large as plain fine-tuning's, and only their direction
  differs. A learning rate does not have to be raised for it, and the
  method's authors used the same one for both. Under plain SGD it would
  have to. **proved** from the optimizers' update rules
- Dynamic fine-tuning helps only a start model that already gives most of
  the target tokens a high probability. The method's paper fine-tunes
  models of 1.5B to 8B, most of them trained on mathematics, on worked
  mathematics, and says it fails on hard examples and data underrepresented
  in pretraining. **published, one source**. On a start model whose
  median probability of an assistant's token is 0.02, it learned the
  20% of the tokens the model already gave more than 0.5, which carried
  1% of the plain loss, and pushed down the 42% under 0.01, which carried
  76% of it: the plain loss of an assistant's tokens rose from 4.32 to
  4.80 nats while its own loss fell from 0.107 to 0.072. **measured
  here**, one run, read token by token on the 64 conversations below.
  Before choosing it, measure the start model's median probability of
  the target tokens. **hypothesis**: where that probability is high it
  may help, as the paper finds; where it is low, as in a model of tens of
  millions of parameters on conversations, it does the opposite of
  learning them. What the threshold is stays open
- Dynamic fine-tuning is not a stronger fine-tuning: it exposes and
  amplifies the behaviors the model already has. Weighting each token's
  loss by the probability the model gives it, it pushes further what the
  model already predicts and leaves what it does not. It rests on three
  things: the loss, where an unlikely token teaches almost nothing
  (**proved**, above); the measure where it learned only the tokens the
  model already gave more than 0.5 and pushed the unlikely ones down; and
  the paper's results, which are on models that already predict their
  targets. **hypothesis**
- Dynamic fine-tuning may be good as an extra step after enough plain
  fine-tuning, once the model already gives most of the target tokens a
  high probability. It follows from the hypothesis above: plain
  fine-tuning would first give the model the behavior that dynamic
  fine-tuning then amplifies. The measures above rest it: dynamic
  fine-tuning learned only the tokens the model already gave more than
  0.5. So does the paper, which fine-tunes models that already predict
  their targets. **hypothesis**. The fair retrial under Open is the trial
  that would test it
- NEFTune's noise, uniform in [-1, 1] times alpha / sqrt(L d) on each
  element of the input embeddings (L the pass's padded length, d the
  width), has a root mean square of alpha / sqrt(3 L d), whatever the
  embeddings' own size. Its share of an embedding then shrinks as the
  width and the length grow, and as the embeddings grow. For example, a
  model whose embedding multiplies its table by a fixed scale gets from
  the same alpha a share of noise smaller by that scale. **proved** from
  the formula
- At width 256, on passes of 8 conversations padded to 800 to 1,300
  tokens, alpha 5 gives noise of root mean square 0.005 to 0.006, 0.1% of
  the embeddings' 4.8. Such noise changes a pass's gradient by 0.6% to
  0.8% of its norm, ten times the noise by 0.8% to 1.0%, and a hundred
  times the noise, 11% of the embeddings, by 3% to 6%. **measured
  here**, 8 passes at each alpha on the same start model
- The gradient change barely grows from alpha 5 to 50, so at alpha 5 it
  may be mostly the change any tiny difference makes, such as a few tokens
  sent to other experts, and not the noise's own effect. **hypothesis**.
  Whether a larger alpha helps is open
- NEFTune at alpha 5 may equal plain fine-tuning because its noise is too
  small to change what is learned, 0.1% of the embeddings. Nothing
  measures this: the equality is measured, its cause is not.
  **hypothesis**
- If so, the noise would have to be scaled by the embeddings' root mean
  square for one alpha to mean the same share of the embeddings in every
  model. **hypothesis**: the paper's alpha assumes embeddings of the size
  its models have

## Evidence

### Sources

- *On the Generalization of SFT: A Reinforcement Learning Perspective
  with Reward Rectification* (2025, arXiv 2508.05629, code at
  https://github.com/yongliang-wu/DFT): dynamic fine-tuning, the loss of
  each token weighed by its probability, without a gradient through the
  weight (equation 9; the code multiplies each token's cross-entropy by
  the softmax probability of its target, detached), reduced as plain
  fine-tuning reduces it. Its settings: Qwen2.5-Math 1.5B and 7B,
  LLaMA-3.2-3B, LLaMA-3.1-8B and DeepSeekMath-7B, on 100,000 worked
  problems of NuminaMath-CoT, AdamW at 5e-5 (2e-5 for LLaMA-3.1-8B), 256
  sequences of up to 2,048 tokens per update, a warm-up of 10% then a
  cosine decay, 1 epoch in its published command. Its ablation tried
  2e-4, 1e-4, 5e-5 and 1e-5 for both methods on Qwen2.5-Math-1.5B: 1e-4
  and 5e-5 did best for both, and it found no trend with batches of 32 to
  256. It reports that the method lowered the accuracy on Natural
  Questions where plain fine-tuning raised it (30.1% against 36.6%, from
  31.2%), that it "may also not be an ideal choice for hard examples or
  domains underrepresented in the training data", and that it splits the
  training tokens' probabilities in two, raising some and pushing others
  down. It reports no perplexity or plain loss. Checked against the
  paper's HTML version 3 and the code's README, read through a summary
  of their text, not line by line.
- *NEFTune: Noisy Embeddings Improve Instruction Finetuning* (2023, arXiv
  2310.05914): uniform noise on the input embeddings during fine-tuning,
  scaled by alpha / sqrt(L d). **unchecked**
- *Stabilizing LLM Supervised Fine-Tuning via Explicit Distributional
  Control* (2026, arXiv 2605.04468): Anchored Learning, rounds that
  distill the model toward a mix of a plain fine-tuning's result and the
  model as each round finds it. **unchecked**

### Measured with WPT

The four models: the orders pocket-256x11-assistant, -dft, -neftune and
-anchored, trained when each method was a step of its own,
answer-as-assistant, -dft, -neftune (alpha 5) and -anchored (2 rounds,
alpha 0.5 in logits, 6 epochs); the same training is now the step
answer-as-assistant with the method assistant-tokens, -dft, -neftune or
-anchored, which the order chooses. Each was one run, seed 1337, from the same
start model pocket-256x11 (width 256, 11 layers, 32 routed experts with
top 4, a vocabulary of 16,384 in one shared table, 32.2M parameters,
12.9M used by a token), on the 259 conversations of snapshot
2026-11-30T18-17-25Z, 8 conversations per update at a constant learning
rate of 1e-4: 99 updates (3 epochs) for the first three, 198 (6 epochs,
a plain part of 66 then two rounds of 66) for Anchored Learning. Trained
on an RTX 5080 Laptop GPU at commit df6f389132 with uncommitted changes.
Their FLOPs were not recorded: the runs predate the count, and the ratio
above comes from the definition.

Measured by wpt eval's test assistant_replies (64 conversations written
for that test, about 25,000 tokens of the assistant's, in six languages,
half with tools), on an AMD Radeon 860M, paired conversation by
conversation:

| model | nats per token | bits per byte |
| --- | --- | --- |
| start, pocket-256x11 | 4.3250 ± 0.0510 | 2.2985 ± 0.0419 |
| answer-as-assistant | 3.6605 ± 0.0412 | 1.9454 ± 0.0312 |
| -neftune | 3.6605 ± 0.0411 | 1.9454 ± 0.0312 |
| -anchored | 3.8659 ± 0.0410 | 2.0545 ± 0.0334 |
| -dft | 4.7952 ± 0.0537 | 2.5484 ± 0.0457 |

Paired gaps to answer-as-assistant in nats per token: -neftune +0.0000
± 0.0002, -anchored +0.2054 ± 0.0117, -dft +1.1347 ± 0.0346; the start
model +0.6645 ± 0.0360. A conversation's paired gap varies by about 0.09
nats from one conversation to the next between the two closest methods
that differ (plain and anchored), and by 0.28 against dynamic
fine-tuning.

These end points cannot separate a method from its budget, because the
four ran at different FLOPs (Anchored Learning about 2.9 times the
others), so Anchored Learning's higher loss mixes the two. Each is also
one run, which is why the curves below read the methods at equal FLOPs
with 3 seeds. Every model also read all 259 conversations, so nothing
here says how each method does with fewer.

Why dynamic fine-tuning ended above its start, read token by token on
the same 64 conversations (25,338 tokens of the assistant's), on the
CPU, at commit de7af23745. Its loss and its gradient match the paper's
formula (the method's tests check both against the formula), and nothing
in the run scales its steps by the loss: the optimizer is NorMuon for
the matrices, whose update has a fixed size, and AdamW for the rest. The
run did minimize its own loss, the mean of -p log p, from 0.107 at the
start to 0.072, where plain fine-tuning raised it to 0.118. Grouped by
the probability the start model gives each token:

| start p | tokens | share of the start's plain loss | share of DFT's weight | change of log p, plain | change of log p, DFT |
| --- | --- | --- | --- | --- | --- |
| under 0.001 | 21.9% | 49.2% | 0.0% | +1.93 | -1.76 |
| 0.001 to 0.01 | 20.3% | 26.7% | 0.4% | +0.59 | -0.87 |
| 0.01 to 0.1 | 22.4% | 18.0% | 4.0% | +0.44 | -0.00 |
| 0.1 to 0.5 | 15.0% | 5.2% | 17.2% | +0.18 | +0.43 |
| 0.5 and above | 20.4% | 0.9% | 78.4% | -0.02 | +0.12 |

Plain fine-tuning raised the probability of 68% of the tokens; dynamic
fine-tuning of 51%, and the others fell by 1.77 nats on average. The
share of tokens above 0.5 went from 20% to 31% under it, the split in
two the paper describes. A smaller check, a few updates of each method
from the start model on half of these conversations, was stopped by the
machine running short of memory and gave no figure.

### Measured at equal FLOPs, 3 seeds

The same four orders ran with seeds 1337, 1338 and 1339 (wpt train
--seed) and were read at the same FLOPs. Each order chooses its method:
assistant-tokens, -dft, -neftune with alpha 5, and -anchored with 2
rounds, alpha 0.5 and 6 epochs. Each run kept a point every 11 updates
(wpt train --points-every 11), and assistant_replies measured every
point. scripts/compare_points.py then read each method at the same
FLOPs, interpolating each conversation's loss between the two points
around a budget, up to the end of the plain runs. Every run was trained
and measured on an RTX 5080 Laptop GPU at commit d489558af3, whose
folder held an untracked file.

| FLOPs | plain | seeds' spread | DFT gap | NEFTune gap | Anchored gap |
| --- | --- | --- | --- | --- | --- |
| 3.94e13 | 4.1245 | 0.0154 | +0.1346 ± 0.0082 | +0.0000 ± 0.0002 | +0.0001 ± 0.0001 |
| 7.88e13 | 3.9958 | 0.0073 | +0.2812 ± 0.0112 | -0.0000 ± 0.0001 | -0.0001 ± 0.0001 |
| 1.18e14 | 3.9096 | 0.0073 | +0.4428 ± 0.0173 | -0.0001 ± 0.0001 | +0.0001 ± 0.0001 |
| 1.58e14 | 3.8433 | 0.0079 | +0.6033 ± 0.0228 | +0.0001 ± 0.0001 | +0.0001 ± 0.0001 |
| 1.97e14 | 3.7877 | 0.0044 | +0.7466 ± 0.0269 | +0.0002 ± 0.0001 | +0.3111 ± 0.0208 |
| 2.36e14 | 3.7429 | 0.0027 | +0.8629 ± 0.0294 | +0.0000 ± 0.0001 | +0.5237 ± 0.0290 |
| 2.76e14 | 3.7031 | 0.0055 | +0.9773 ± 0.0315 | -0.0001 ± 0.0001 | +0.4685 ± 0.0262 |
| 3.15e14 | 3.6624 | 0.0050 | +1.1198 ± 0.0343 | -0.0002 ± 0.0001 | +0.4319 ± 0.0242 |

Plain is in nats per token of the assistant, the mean of the seeds, and
its spread one standard deviation of the seeds. Each gap is paired with
plain conversation by conversation, its error the larger of the
conversations' and the seeds'.

Anchored Learning's plain part is plain fine-tuning, so its gap of
0.0001 there is what two runs of nearly the same training differ by on
this GPU. NEFTune's gap is no larger than that. **hypothesis**: that
part reads the conversations in the plain run's order.

### NEFTune's noise reaches every training pass

NEFTune's noise is on in every training pass at alpha 5. The method
adds it through a forward hook on the model's embedding, which is on for
training passes only. To check it, 8 passes of 8 of the 64
conversations above, padded as the conversations environment pads
them, were each made twice by the plain method and once by NEFTune at
the same seed, from the start model pocket-256x11, on the same RTX 5080
Laptop GPU at commit d489558af3.

| alpha | noise / embedding (root mean square) | gradient change, plain against plain | gradient change, NEFTune against plain |
| --- | --- | --- | --- |
| 0 | 0% | 0 to 4.5e-4 | 0 to 4.4e-4 |
| 5 | 0.10% to 0.13% | 0 to 3.8e-4 | 5.7e-3 to 8.2e-3 |
| 50 | 1.0% to 1.3% | 0 to 4.2e-4 | 7.6e-3 to 9.6e-3 |
| 500 | 10% to 13% | 0 to 3.8e-4 | 3.4e-2 to 5.7e-2 |

A gradient change is the norm of the difference of two gradients over
the norm of the plain one.

The embeddings' root mean square is 4.8, because the model's shared
embedding table has a spread of 0.17 and its embedding multiplies it by
sqrt(3 d), 27.7.

At alpha 0 NEFTune's gradient differs from the plain one no more than
two plain passes differ, and at alpha 5 it differs 15 times more, so the
hook adds the noise. The trained weights cannot show it alone: after 99
updates the plain and NEFTune runs of seed 1337 lie 0.24 apart, against
12.2 between either and the start, but the distance between two plain
runs of one seed is not measured.

## Open

- What each method forgets of plain text at equal FLOPs (bits_per_byte
  on the held-out part of the start model's corpus): Anchored Learning is
  meant to keep more of the start model.
- NEFTune at alpha 500 or more on this model, where its noise is 10% of
  the embeddings or more: whether it changes the plain loss of the
  assistant's tokens at equal FLOPs by more than the seeds' spread, which
  would test whether alpha 5's noise is too small. The share the paper's
  models saw, from the root mean square of their embeddings, would say
  where to start.
- Whether scaling NEFTune's noise by the embeddings' root mean square
  makes one alpha mean the same effect in every model.
- Whether dynamic fine-tuning's higher plain loss goes with worse
  answers, or with answers as good on the tokens that matter: a test of
  behavior.
- A fair retrial of dynamic fine-tuning gives it a start that already
  predicts the conversations well: the model after plain fine-tuning,
  then dynamic fine-tuning for a part of the same budget, against plain
  fine-tuning for the whole budget, both with the paper's warm-up and
  cosine decay and its learning rates of 1e-4 and 5e-5, where our run
  used a constant 6e-4 for 10 epochs
  (data/orders/pocket-256x11-assistant-dft.json), at equal FLOPs and
  3 seeds. Dynamic fine-tuning is worth keeping only if it then lowers
  the plain loss, or improves a test of behavior, by more than the
  seeds' spread. It is the trial that tests the hypothesis in the
  Answer that dynamic fine-tuning is good as an extra step after enough
  plain fine-tuning.
- The start model's median probability of the target tokens above which
  dynamic fine-tuning stops pushing most of them down.
