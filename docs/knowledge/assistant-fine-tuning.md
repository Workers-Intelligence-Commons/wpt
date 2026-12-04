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
  count, for frozen models of the trained model's size. At equal FLOPs
  a round then makes 3/5 as many updates as plain fine-tuning, so any
  reading of Anchored Learning at equal FLOPs mixes the
  effect of its loss with that of fewer updates
- On a model of 32M parameters (12.9M used by a token) fine-tuned on 259
  conversations, read at equal FLOPs on 64 other conversations, no
  method's plain loss of the assistant's tokens lies below plain
  fine-tuning's at any budget. Plain fine-tuning lowers that loss from
  4.12 nats per token after 11 updates to 3.66 after 99. Dynamic
  fine-tuning raises it as it trains, from 4.26 to 4.78, so its
  gap to plain fine-tuning grows from +0.13 to +1.12. Anchored Learning
  equals plain fine-tuning through its plain part, then lies 0.31 to 0.52
  above it once its rounds start. That gap is largest, 0.52, early in its
  rounds, and narrows to 0.43 by the end of the plain runs' budget; what
  it does beyond is not measured. NEFTune at alpha 5 equals plain
  fine-tuning within 0.0002 at every budget. The gaps of dynamic
  fine-tuning and of Anchored Learning's rounds are far above the seeds'
  spread. **measured here**, 3 seeds each
- Dynamic fine-tuning's gap to plain fine-tuning grows with the compute
  spent, at every budget read: +0.13 at the first budget, +1.12 at
  eight times that budget. **measured here**, 3 seeds
  each. Its harm is therefore not a fixed cost of starting, and more
  epochs of it on such a start would raise the plain loss further.
  **hypothesis**, beyond the budget read
- Anchored Learning's rounds raise its own plain loss, and not only lag
  behind plain fine-tuning for want of updates: early in its rounds its
  loss lies at least 0.06 above its own loss at the last budget where it
  still equalled plain fine-tuning. **proved** from the measured figures
  above, as the Evidence shows. What in the rounds raises it is not
  measured
- The spread between seeds of one fine-tuning, the seed changing only
  the order the conversations are read in, is 0.003 to 0.015 nats per
  token of the assistant (one standard deviation) at every budget of the
  plain runs above. That is the size of spread published for the
  validation loss of pretraining
  ([run-to-run-spread.md](run-to-run-spread.md)). The spread is largest
  at the first budget and smaller at the later ones. **measured here**, 3
  seeds
- Dynamic fine-tuning weighs each token's loss by the probability p the
  model gives it, p taken as a number: its gradient is the plain one with
  each token's share multiplied by p. A token the model finds unlikely
  then teaches almost nothing, and nothing in the loss holds its
  probability up while the likely tokens are pushed higher. **proved**
  from the loss
- The gradient of dynamic fine-tuning's loss is that of −p, so the
  method raises the mean probability of the target tokens where plain
  fine-tuning raises their mean log probability. On the target token's
  own logit its push is p (1 − p), where plain fine-tuning's is 1 − p: it
  is largest for tokens at p = ½, falls toward 0 as p nears 0, and
  vanishes as p nears 1, where plain fine-tuning's vanishes too.
  **proved** from the loss
- Under an optimizer whose step does not follow the scale of the
  gradient (Adam, Muon and its variants), dynamic fine-tuning's smaller
  gradient does not make smaller steps: at the same learning rate its
  steps are as large as plain fine-tuning's, and only their direction
  differs. A learning rate does not have to be raised for it, and the
  method's authors used the same one for both. Under plain SGD it would
  have to. **proved** from the optimizers' update rules
- Every gain the method's paper reports is on start models fine-tuned on
  data close to what they were pretrained on: models of 1.5B to 8B, most
  of them trained on mathematics, fine-tuned on worked mathematics. The
  paper says itself that the method may not suit hard examples or data
  underrepresented in pretraining. **published, one source**. On a start
  model whose median probability of an assistant's token is 0.02 (doubt:
  the Evidence places that median only between 0.01 and 0.1; the start
  model's probabilities of those tokens, read again, would give it), it
  raised the tokens the model already gave 0.1 or more and pushed down
  the 42% it gave under 0.01, which carried 76% of the plain loss: the
  plain loss of an assistant's tokens rose from 4.32 to 4.80 nats while
  its own loss fell from 0.107 to 0.072. The tokens the start model gave
  0.01 to 0.1 kept their probability on average: those below fell and
  those above rose. **measured here**, one run, read token by token on
  the 64 conversations below. The tokens it raised most were those from
  0.1 to 0.5, by 0.43 in log probability, more than those from 0.5
  upward, by 0.12, as its push p (1 − p) predicts. Those above 0.5 also
  had less room to rise, at most log 2 = 0.69, so the measure does not
  separate the two causes.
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
  (**proved**, above); the measure where it raised only the tokens the
  model already gave 0.1 or more and pushed the unlikely ones down; and
  the paper's results, which are on models fine-tuned on data close to
  their pretraining. **hypothesis**
- Dynamic fine-tuning may be good as an extra step after enough plain
  fine-tuning, once the model already gives most of the target tokens a
  high probability. It follows from the hypothesis above: plain
  fine-tuning would first give the model the behavior that dynamic
  fine-tuning then amplifies. The measures above rest it: dynamic
  fine-tuning raised only the tokens the model already gave 0.1 or more.
  So does the paper, which fine-tunes models on data close to their
  pretraining. **hypothesis**. The fair retrial under Open is the trial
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
- The gradient change is then a floor that barely depends on the noise,
  0.6% to 1.0% from alpha 5 to 50, plus a part that grows with the noise
  and shows only once the noise nears 10% of the embeddings: ten times
  the noise adds about 0.2 points of change below that and 3 to 5 points
  above it. **measured here**, same passes, on a model with routed
  experts
- The floor may be the change any tiny difference makes in a model that
  sends each token to a few experts: a token near a tie between two
  experts goes to the other one, and that changes its gradient by a
  fixed amount however small the push that moved it. **hypothesis**. It
  predicts that a dense model of the same width, without routing, shows a
  gradient change that grows in proportion to small noise, with no floor.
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
conversation. These end points cannot compare the methods, because the
four ran at different FLOPs (Anchored Learning about 2.9 times the
others) and once each: the curves below read the methods at equal FLOPs
with 3 seeds. They show what dynamic fine-tuning did to its start. Plain
fine-tuning lowered the plain loss of the assistant's tokens from 4.32
nats per token to 3.66, 0.66 ± 0.04 below its start. Dynamic fine-tuning
ended at 4.80, 1.13 ± 0.03 above plain fine-tuning, and so 0.47 above
its start. Every model also read all 259 conversations, so nothing
here says how each method does with fewer.

Dynamic fine-tuning's push follows from its loss, −sg(p) log p with sg
holding p as a number: its gradient is −p ∇log p = −∇p. With p the
softmax of the logits, the gradient of −log p on the target's logit is
−(1 − p), so dynamic fine-tuning's is −p (1 − p).

Why dynamic fine-tuning ended above its start, read token by token on
the same 64 conversations (25,338 tokens of the assistant's), on the
CPU, at commit de7af23745. Its loss and its gradient match the paper's
formula (the method's tests check both against the formula), and nothing
in the run scales its steps by the loss: the optimizer is NorMuon for
the matrices, whose update has a fixed size, and AdamW for the rest. The
run did minimize its own loss, the mean of -p log p, from 0.107 at the
start to 0.072, where plain fine-tuning raised it to 0.118.

Grouped by the probability the start model gives each token, the plain
loss and dynamic fine-tuning's weight lie at opposite ends. The 42% of
the tokens it gives under 0.01 carried 76% of its plain loss and 0.4% of
dynamic fine-tuning's weight. The 20% it gives 0.5 or more carried 0.9%
of the plain loss and 78% of the weight. Dynamic fine-tuning then moved
each group the way its weight points. It lowered the log probability of
the tokens under 0.001 by 1.76 and of those from 0.001 to 0.01 by 0.87,
where plain fine-tuning raised them by 1.93 and 0.59. The tokens from
0.01 to 0.1 did not move under it on average, where plain fine-tuning
raised them by 0.44. It raised those from 0.1 to 0.5 by 0.43 and those
from 0.5 upward by 0.12.

Plain fine-tuning raised the probability of 68% of the tokens; dynamic
fine-tuning of 51%, and the others fell by 1.77 nats on average. The
share of tokens above 0.5 went from 20% to 31% under it, the split in
two the paper describes.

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

Plain fine-tuning's loss, the mean of the seeds, fell at every budget,
from 4.12 nats per token of the assistant at 3.94e13 FLOPs to 3.66 at
3.15e14. Its spread, one standard deviation of the seeds, was 0.003 to
0.015 at the eight budgets read, largest at the first. Each gap below is
paired with plain fine-tuning conversation by conversation, its error
the larger of the conversations' and the seeds'. Dynamic fine-tuning's
gap grew at every budget, from +0.13 ± 0.01 to +1.12 ± 0.03, so its
plain loss rose from 4.26 to 4.78. NEFTune's gap stayed within 0.0002 of
zero at every budget. Anchored Learning's gap stayed within 0.0001 of
zero up to 1.58e14 FLOPs. It then reached +0.31 ± 0.02 at 1.97e14 and
+0.52 ± 0.03 at 2.36e14, and narrowed to +0.43 ± 0.02 at 3.15e14.

That Anchored Learning's rounds raise its own loss follows from these
figures. At 1.58e14 its loss equals plain fine-tuning's. At 2.36e14 it is
plain fine-tuning's plus 0.52. Plain fine-tuning's loss fell at every
budget, by 0.46 in all from the first to the last, so it fell by at most
0.46 between those two. Anchored Learning's loss at 2.36e14 is then at
least 0.52 − 0.46 = 0.06 above its own at 1.58e14.

Doubt: the plain runs cost about 3.18e12 FLOPs per update (3.15e14 over
99 updates), so a plain part of 66 updates should last to about 2.1e14.
The gap is already +0.31 at 1.97e14, about update 62. Either the plain
part of these runs is shorter than 66 updates, or its FLOPs are counted
another way. Reading the plain part's length and its FLOPs in the runs'
records would settle it.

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

A gradient change is the norm of the difference of two gradients over
the norm of the plain one. Two plain passes differed by at most 4.5e-4,
and NEFTune at alpha 0 by as little. NEFTune's change grew with its
noise, far less than in proportion. At alpha 5, noise of 0.10% to 0.13%
of the embeddings' root mean square, it was 5.7e-3 to 8.2e-3. At alpha
50, 1.0% to 1.3% of the embeddings, it was 7.6e-3 to 9.6e-3. At alpha
500, 10% to 13% of the embeddings, it was 3.4e-2 to 5.7e-2.

The embeddings' root mean square is 4.8, because the model's shared
embedding table has a spread of 0.17 and its embedding multiplies it by
sqrt(3 d), 27.7.

At alpha 0 NEFTune's gradient differs from the plain one no more than
two plain passes differ, and at alpha 5 it differs 15 times more, so the
hook adds the noise.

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
  used a constant 1e-4 for 3 epochs, at equal FLOPs and 3 seeds. Dynamic fine-tuning is worth keeping only if it then lowers
  the plain loss, or improves a test of behavior, by more than the
  seeds' spread. It is the trial that tests the hypothesis in the
  Answer that dynamic fine-tuning is good as an extra step after enough
  plain fine-tuning.
- The start model's median probability of the target tokens above which
  dynamic fine-tuning stops pushing most of them down.
- What in Anchored Learning's rounds raises its plain loss: the same runs
  with the rounds' distillation toward the plain result alone, and toward
  the model as each round finds it alone, would give the rise to one or
  the other.
- NEFTune's gradient change on a dense model of width 256, at alpha 5,
  50 and 500: a change in proportion to the noise, with no floor, would
  give the floor of the routed model to its routing.
