# Which fine-tuning on conversations makes a model learn the most of an assistant's replies per FLOP?

This file asks one question: when a pretrained model is fine-tuned on
conversations to answer as an assistant, which way of making the loss
(plain next-token loss of the assistant's tokens, dynamic fine-tuning,
NEFTune, Anchored Learning) leaves it predicting an assistant's replies
best for the compute spent, and what each one costs in compute.

## Answer

The question is open: what is below compares end points of single runs
of unequal compute, not the methods at equal FLOPs.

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
  conversations, measured on 64 other conversations: the plain loss went
  from 4.325 to 3.661 nats per token of the assistant; NEFTune at alpha 5
  ended at the same 3.661 (a gap of 0.0000 ± 0.0002); Anchored Learning
  with 2 rounds at 3.866, 0.205 ± 0.012 above the plain loss while
  spending about 2.9 times its FLOPs; dynamic fine-tuning at 4.795, 1.13
  ± 0.03 above the plain loss and 0.47 ± 0.02 above the model it started
  from. **measured here**, one run each, end points of unequal FLOPs
- Dynamic fine-tuning, which weighs each token's loss by its probability,
  raised the plain loss of an assistant's tokens on unseen conversations
  above where it started: it learns less of the tokens the model finds
  unlikely, and the plain loss counts them most. **hypothesis**, from that
  one run; what it does to the model's answers needs a test of behavior
- NEFTune's noise, alpha / sqrt(L d) on each element of the input
  embeddings (L the pass's padded length, d the width), shrinks as the
  width and the length grow: at width 256 and passes of conversations of
  a thousand tokens or more it is a few percent of an embedding element's
  spread (0.17 in that model), and it changed the weights by 2% of what
  the fine-tuning moved them (distances 0.25 against 12.2). Its alpha
  would have to grow with the passes' length to act at all on such a
  model. **hypothesis**, from that one run

## Evidence

### Sources

- *On the Generalization of SFT: A Reinforcement Learning Perspective
  with Reward Rectification* (2025, arXiv 2508.05629): dynamic
  fine-tuning, the loss of each token weighed by its probability.
  **unchecked**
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

What these figures cannot say: the four ran at different FLOPs (Anchored
Learning about 2.9 times the others), so its higher loss mixes a method
and a budget; each is one run, and no spread between seeds of a
fine-tuning is measured yet; the end of a fine-tuning on 259
conversations is not the end of learning, so the rank may change along
the run; and every model read all 259 conversations, so nothing here
says how each method does with fewer.

## Open

- The methods at equal FLOPs: their curves of the plain loss of the
  assistant's tokens against the FLOPs spent (wpt train --points-every,
  which records each point's FLOPs), with 3 seeds each (each order as it
  is, seed 1337, then with wpt train --seed 1338 and --seed 1339), read
  at the same budgets
  (scripts/compare_points.py). A method learns more per FLOP when its
  curve lies below the others' by more than the seeds' spread.
- The spread between seeds of one fine-tuning: no figure exists for it,
  here or published in this file's sources, and every gap above is read
  against the conversations' error alone.
- What each method forgets of plain text at equal FLOPs (bits_per_byte
  on the held-out part of the start model's corpus): Anchored Learning is
  meant to keep more of the start model.
- NEFTune with alpha scaled so that its noise is the share of an
  embedding element the paper's models saw: whether it then changes what
  is learned.
- Whether dynamic fine-tuning's higher plain loss goes with worse
  answers, or with answers as good on the tokens that matter: a test of
  behavior.
