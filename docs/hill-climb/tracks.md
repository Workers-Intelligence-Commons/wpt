# Record of tracks: hill-climbing cobaye's pretraining

This file is the record of tracks the skill `hill-climb-pretraining`
asks for. It says what every trial changed, what it predicted before it
ran, and what came of it. A new session starts from it.

## The goal and where it stands

- **Goal**: the best pretraining WPT can have at each cobaye size, and the
  knowledge gathered on the way. The user gave an open budget on
  2026-12-04: trials go on until the user says stop.
- **Where**: branch `hill-climb`, one commit per trial, never merged
  without the user. Every long job runs on a training machine with a
  GPU, never on the machine the session works from.
- **Side effects agreed**: a training machine's GPU busy for hours at
  a time; a copy of the dock's keys on it; a few GB of disk there; the
  Notion database "Papiers" read, never written.

## How trials run

- Every trial runs from a checkout of this branch on the training
  machine, whose GPU work goes to the gpu worker that trained the
  references. Where and how, with that machine's names, is kept outside
  git, in `runs/session/hill-climb.md` on the workstation.
- Each run trains `cobaye:SIZE` on corpus
  `130415e980ba4ddbb46947d84d025093a872308142894a69795606747585df97`
  into `runs/cobayes/FOLDER` with `--no-drafter`, then runs the
  pretraining battery (`bits_per_byte`, `fixed_written_texts`,
  `fixed_depot_texts`). A queue runs them one after another, each at
  the commit of its trial.
- A trial is a row of `data/orders/cobaye.json` named after its size and
  its change, such as `64-b32k`. The commit of the trial adds the row.

## The reference and its spread

The reference is `cobaye` as on main at 8c879dd5bd: by-part optimizer at
lr 0.004, warm-up 4%, steps schedule, 131,072 tokens per update, beta2
0.95. Its measures at three seeds (195936478, 1, 2), mean and standard
deviation of one run:

| size | held-out bpb | written bpb | cost-adjusted |
| --- | --- | --- | --- |
| 64 | 1.6704 ± 0.0168 | 2.3766 ± 0.0026 | 5.5512 ± 0.0027 |
| 96 | 1.3713 ± 0.0015 | 2.0937 ± 0.0022 | 5.3997 ± 0.0022 |
| 128 | 1.2550 ± 0.0101 | 1.9899 ± 0.0100 | 5.3786 ± 0.0101 |

Held-out 128's deviation is 0.0069; the cost-adjusted score moves as the
written bits per byte, since cost terms do not move between seeds.

A gap between a trial and its reference at one seed has the noise of two
runs: √2 times the deviation above. So one seed shows a gap at 3
standard errors only past about 0.071 held-out and 0.011 written at 64,
0.006 and 0.009 at 96, 0.029 and 0.042 at 128. Three seeds give a
deviation only to within about a factor of two.

**The spread at the high rate (2026-12-04).** At lr 0.032 (steps) and
0.064 (linear), three seeds each at 64 give written 2.3151, 2.2907,
2.3089 and 2.3026, 2.2926, 2.3174: a deviation of one run near 0.0125,
about five times the 0.0026 at lr 0.004; held-out 0.016. A gap between
two of these settings at one seed moved by 0.011 from seed to seed
(-0.0125, +0.0019, +0.0085). So from here on, at 64, a written gap needs
about 0.032 at one seed, 0.019 over three, to stand at 3 standard
errors, and every one-seed comparison below written after this date is
read against that. The spread at 96 at the high rate is being measured
(`96-lr3.2e-2` at seeds 1 and 2).

Seeds a trial may spend: 5 at 64 (195936478, 1, 2, 3, 4), 4 at 96, 3 at
128. Fresh seeds for the keep decision, never used to choose: 101, 102,
103.

## Trials

### Trial 0: the setup repeats itself (2026-12-04)

`cobaye-0018-repro-32`: `cobaye:32` at seed 195936478 from the training
machine's manager, against `cobaye-0001-reference-32` trained from the
workstation's manager at 443d4f2878. Predicted: every tensor equal.
Refuted by any tensor that differs, which would be a change outside the
trials.

Result: every one of the 307 tensors differs. Not a bug: the reference
of size 32 (and of 48) was trained at 407d224f84 with uncommitted
changes, before c19c27fe83 drew each part's starting weights from the
seed and its own name; its provenance and the new run's differ only in
the code. `cobaye-0018-repro-32` becomes the reference of size 32. The
references of 64 to 128 come after c19c27fe83, so the check moves to
size 64: `cobaye-0027-repro-64`, `cobaye:64` at seed 195936478 against
`cobaye-0003-reference-64` (443d4f2878 with uncommitted changes).
Predicted: every tensor equal. If not, the same order is trained twice
at one commit to tell a code change from a setup that does not repeat.

Result: 306 of 307 tensors differ. The only change to training code
since 443d4f2878 is 21d138bacd, which frees the recorded graphs before a
stage measures its memory, so a stage may fit more windows per pass and
sum its gradients in another order; 443d4f2878's uncommitted changes are
unknown. The gap stays within the spread between seeds: held-out
+0.0091, written +0.0045 for the old reference. `cobaye-0027-repro-64`
becomes the reference of 64 at seed 195936478, and the references at
seeds 1 and 2 are trained again at the current code
(`cobaye-0029`, `cobaye-0030`). `cobaye-0028-repro-32-again` trains
`cobaye:32` a second time at 8c879dd5bd: equal tensors would show that
the setup repeats.

### Trial 1: learning rate, update size and beta2 at 64 (2026-12-04)

Why: the learning rate 0.004 comes from `pocket`, a model 4 to 16 times
wider, and was never set at cobaye's sizes. 131,072 tokens per update
give size 64 only 864 updates; the fitted best update size of *How to
Allocate Your Tokens?* (2026, arXiv 2607.01487), 0.667·D^0.566 tokens,
gives about 23,500 for size 64's 107M tokens, though that law was fit
from 50M parameters and 32K tokens per update up (unchecked). *Resolving
Discrepancies in Compute-Optimal Scaling* (2024, arXiv 2406.19146) finds
beta2 0.99 best below about 200M (unchecked).

Each row at seed 195936478 first; more seeds only for the rows that
pass the sorting measures.

- `64-lr8e-3`, lr 0.008. Hypothesis: with few updates, a larger step
  travels further, and NorMuon's normalized updates stay stable there.
  Predicted: held-out -0.01 to -0.03, written -0.005 to -0.02. Refuted
  if written bits per byte are higher than the reference's.
- `64-lr2e-3`, lr 0.002. Same hypothesis seen from below. Predicted:
  worse by 0.01 to 0.04 on both. Refuted if written is lower than the
  reference's by more than 0.004 (one standard error of a one-seed gap).
- `64-b32k`, 32,768 tokens per update, 3,456 updates. Hypothesis: the
  update is about 5 times past the critical size, so a quarter of it
  spends the same tokens on 4 times more useful updates. Predicted:
  held-out -0.02 to -0.06, written -0.01 to -0.04, the largest gain of
  the batch. Refuted if written is not lower than the reference's by
  more than 0.004.
- `64-b32k-lr2e-3`, the same with lr 0.002. Hypothesis: a smaller update
  is noisier, and the best rate falls about as its square root. Predicted:
  within 0.01 of `64-b32k` on both, either way. Refuted if it differs
  from `64-b32k` by more than 0.02 on written.
- `64-beta2-0.99`, beta2 0.99 for the AdamW parts (tables, norms).
  Hypothesis: a longer memory of the second moment steadies the tables'
  rare rows. Predicted: within ±0.01 on both, a gain not shown at one
  seed. Refuted if it moves written by more than 0.011 either way.

### Trial 2: head width, depth and experts (2026-12-04)

Architecture changes, first at 32 to show they run, then at 64 with the
learning rate trial 1 finds and one step either side of it. Footprints
at 64, against the cap of 2,384,345: `64-head64` 2,182,312,
`64-head64-deep` 2,369,930, `64-e16k2` 2,105,259. A smaller footprint
alone lowers the cost-adjusted score by 0.1·log2 of its ratio: 0.013
for `64-head64`, 0.018 for `64-e16k2`.

- `head64`, one head of 64 instead of 128. At a width of 64 one head of
  128 makes every attention projection twice the model's width, and a
  window layer rotates 64 of its dimensions, so a head of 64 is rotated
  whole there. Hypothesis: the extra head width buys little at these
  widths. Predicted at 64: written +0.000 to +0.010, cost-adjusted
  -0.003 to -0.013. Refuted if the cost-adjusted score is not lower.
- `head64-deep`, the same with 7 sparse layers instead of 5 (13 layers,
  Attention Residuals over all 26 sublayers), spending the saved
  parameters on depth. Hypothesis: Attention Residuals make depth pay
  where a plain residual stream would not (*DepthBench*, 2026, arXiv
  2609.32534, at 400M, unchecked). Predicted at 64: written -0.005 to
  -0.020 against the reference. Refuted if written is higher than the
  reference's.
- `e16k2`, 16 routed experts with 2 per token instead of 32 with 4, each
  as wide. Hypothesis: the experts' count matters less than the active
  share at these sizes, and the share is the same. Predicted at 64:
  written +0.000 to +0.020, cost-adjusted within ±0.01. Refuted if
  written is lower than the reference's by more than 0.011, which would
  say fewer experts are better here.

### Trial 1, first results (2026-12-04)

- ~~The setup repeats~~ (corrected 2026-12-05): `cobaye-0028` did not
  train. The dock keeps each step's result under a fingerprint of the
  order, the seed and the commit, and gave back `cobaye-0018`'s ("step 1
  read-text: reused"), so its equal tensors show nothing. The check runs
  again as `cobaye-0094`, at a commit with the same files as 8c879dd5bd
  and another hash.
- `64-lr8e-3` (`cobaye-0019`) against `cobaye-0027-repro-64`, seed
  195936478: written -0.0332, held-out -0.0300, depot -0.0057,
  cost-adjusted -0.0332. Written stands about 9 standard errors of a
  one-seed gap (0.0037) from zero; held-out does not yet (0.024). The
  gain is larger than predicted (-0.005 to -0.020): the hypothesis holds
  and the best rate may be higher still.

Dropped before running, since 0.008 gained: `64-lr2e-3` and
`64-b32k-lr2e-3`, whose rate now lies on the far side of the reference
from the gain.

### Trial 1b: a learning rate of 0.016 at 64 (2026-12-04)

- `64-lr1.6e-2`, lr 0.016. Hypothesis: the best rate at 64 lies above
  0.008. Predicted: written -0.02 to -0.05 against the reference, within
  ±0.015 of `64-lr8e-3`. Refuted if written is higher than `64-lr8e-3`'s
  by more than 0.011, which would put the best rate at or below 0.008.

Results:
- `64-lr1.6e-2` (`cobaye-0031`): written -0.0527, held-out -0.0697,
  depot -0.0569, cost-adjusted -0.0527 against the reference; written
  -0.0195 against `64-lr8e-3`, past the 0.011 of one seed. The
  hypothesis holds: the best rate at 64 lies above 0.008, and maybe
  above 0.016. Held-out now stands about 3 standard errors from zero.
- `32-head64` (`cobaye-0024`), at lr 0.004: written +0.0350, held-out
  +0.0171, cost-adjusted +0.0188 against `cobaye-0028`. It runs; it is
  worse at the reference's rate, which trial 1 showed is far from the
  best, so it is judged at 64 at the new rate.

### Trial 1c: a learning rate of 0.032 at 64 (2026-12-04)

- `64-lr3.2e-2`, lr 0.032. Hypothesis: each doubling gains less (0.033,
  then 0.020), so the best rate is near 0.016 to 0.032. Predicted:
  written within ±0.015 of `64-lr1.6e-2`. Refuted if it gains more than
  0.015 over `64-lr1.6e-2`, which would put the best rate further up; if
  it loses more than 0.015, the best lies between 0.008 and 0.032.

Results:
- `64-lr3.2e-2` (`cobaye-0032`): written -0.0596, held-out -0.0779,
  depot -0.1056, cost-adjusted -0.0595 against the reference; written
  -0.0069 against `64-lr1.6e-2`, within the prediction. Each doubling
  gains less: 0.033, 0.020, 0.007 on written.
- `32-head64-deep` (`cobaye-0025`), at lr 0.004: written +0.0243,
  held-out +0.0133 against `cobaye-0028`. It runs; judged at 64 at the
  new rate.

### Trial 3: the rate's peak, its seeds, its sizes, and trial 2 at the new rate (2026-12-04)

The new candidate reference is lr 0.032. Its seeds 1 and 2 at 64 are
compared with `cobaye-0006` and `cobaye-0007`, the references at those
seeds trained at an older commit: the gap expected, about 0.06, is
fifteen times the noise of one seed, so the code's drift does not
matter here. `cobaye-0029` and `cobaye-0030`, the references at the
current code, leave the queue.

- `64-lr6.4e-2`. Hypothesis: the gains shrinking by doubling put the
  peak near 0.032. Predicted: written within +0.000 to +0.020 of
  `64-lr3.2e-2`. Refuted if it gains more than 0.011 over it.
- `64-lr3.2e-2` at seeds 1 and 2. Predicted: written -0.04 to -0.08
  against the reference of each seed, held-out likewise. Refuted if
  either seed's written gap is above -0.02.
- `96-lr1.6e-2`, `96-lr3.2e-2`, `128-lr1.6e-2`, `128-lr3.2e-2`.
  Hypothesis: NorMuon's updates are normalized, so its best rate barely
  moves with the width; the tables' AdamW rate is per entry and does not
  either. Predicted: both gain at 96 and 128, written -0.03 to -0.06 for
  the better of the two, and the better is the same rate at both sizes
  within one doubling. Refuted if neither gains 0.02 at 96, or if the
  best rate halves from 64 to 128 (a rate that falls as 1/width).
- `64-head64-lr3.2e-2`, `64-head64-deep-lr3.2e-2`, `64-e16k2-lr3.2e-2`:
  trial 2's hypotheses and predictions, now against `64-lr3.2e-2`. A
  rate either side follows for any that comes within 0.011.
- `64-b32k-lr1.6e-2`, 32,768 tokens per update at half the rate.
  Hypothesis: as in trial 1, with the rate falling as the square root of
  the update. Predicted: written -0.00 to -0.03 against `64-lr3.2e-2`.
  Refuted if worse than it by more than 0.011. `64-b32k` at 0.004 stays
  queued: it measures the update's effect at the old rate.
- `64-beta2-0.99-lr3.2e-2`: trial 1's beta2 prediction against
  `64-lr3.2e-2`, at a rate where the tables move faster and a longer
  memory may matter more. Predicted: within ±0.011.

Results so far:
- `64-lr6.4e-2` (`cobaye-0033`): written -0.0319 against the reference,
  +0.0276 against `64-lr3.2e-2`: the peak is bracketed, the hypothesis
  holds, and the prediction (+0.000 to +0.020) undershot the loss. A
  parabola in log2 of the rate through 0.016, 0.032 and 0.064 (written
  2.3219, 2.3151, 2.3427) puts the best rate at 64 near 0.026, less than
  0.002 better than 0.032 by that fit, which one seed cannot show: 0.032
  stays.
- `32-e16k2` (`cobaye-0026`), at lr 0.004: written +0.0108, held-out
  +0.0044, cost-adjusted -0.0008 against `cobaye-0028`. It runs and is
  not clearly worse.

Results of trial 3 so far:
- `64-lr3.2e-2` at three seeds, each against the reference of its seed:
  written -0.0596, -0.0831, -0.0678, mean -0.0702 with a standard error
  of 0.0069 (10 errors from zero); held-out -0.0779, -0.0844, -0.0728,
  mean -0.0784, error 0.0034 (23 errors); cost-adjusted mean -0.0701.
  The prediction (-0.04 to -0.08) holds at both seeds. It passes the
  sorting measures at 64; the judging sizes 96 and 128 and the fresh
  seeds 101 to 103 are still to run before it can become the reference.

### Trial 4: a rate that falls in a straight line to zero (2026-12-04)

The optimizer gains a schedule `linear` (code in this commit): the same
warm-up, the peak held until `decay_from` of the updates, then a straight
fall to zero. *Straight to Zero* (2025, arXiv 2502.15938, unchecked)
finds it lowers the loss by 0.77% at 20 tokens per parameter against a
fall to a tenth; cobaye reads 36.6. The steps schedule already ends at a
tenth, and the average of the last states removes part of the wandering
a decay removes, so they may share their gain.

- `64-linear-lr3.2e-2`, linear from the warm-up's end. Hypothesis: a
  fall to zero removes the wandering of the last updates better than two
  drops. Predicted: written -0.005 to -0.020 against `64-lr3.2e-2`.
  Refuted if it is not lower by more than 0.004.
- `64-linear-lr6.4e-2`: a linear fall spends a lower mean rate, so its
  best peak may be higher. Predicted: within ±0.015 of
  `64-linear-lr3.2e-2`; refuted as a guide to the peak if it gains more
  than 0.011 over it.
- `64-wsd-lr3.2e-2`, held to half the updates, then linear. Hypothesis:
  more time at the peak travels further, as in WSD. Predicted: within
  ±0.011 of `64-linear-lr3.2e-2`.

### Trial 5: which parts need the high rate (2026-12-04)

The optimizer gains `vector_lr_factor` (code in this commit): the AdamW
parts (the tied vocabulary table, norms, Attention Residuals' queries,
attention sinks) run at that factor times the rate the NorMuon matrices
run at.

- `64-lr3.2e-2-vectors4e-3`: matrices at 0.032, AdamW parts at 0.004.
- `64-lr4e-3-vectors3.2e-2`: matrices at 0.004, AdamW parts at 0.032.

Hypothesis: NorMuon's updates have an RMS of 0.18 times the rate, so at
0.004 the matrices move about 0.0007 per entry per update and cannot
travel far in 864 updates, while Adam's per-entry steps of about the
rate already let the table move. Predicted: the first row keeps at
least two thirds of `64-lr3.2e-2`'s gain of 0.060 on written (written
at most 2.335), the second keeps less than a third (written above
2.355). Refuted if the second row keeps more than half the gain.

### Trial 6: weight decay apart from the rate (2026-12-04)

The weight decay is applied as rate times decay, so moving the rate from
0.004 to 0.032 also made the decay eight times stronger: its timescale,
1/(lr·wd), fell from 2,500 updates (2.9 runs) to 312 (36% of the run).
Part of trial 3's gain may be the decay's (a reading of the code by the
research brief of 2026-12-04, not a measure).

- `64-lr3.2e-2-wd1.25e-2`: rate 0.032, decay 0.0125, the reference's
  product. Hypothesis: the gain is the rate's, not the decay's.
  Predicted: within ±0.011 of `64-lr3.2e-2` on written. Refuted if it
  loses more than 0.011, which would give part of the gain to the decay.
- `64-lr3.2e-2-wd0.2`: twice the decay. Predicted: within ±0.011 of
  `64-lr3.2e-2`. Refuted if it gains more than 0.011, which would say
  the stronger decay helps and more of it helps more.

### Trial 7: no multi-token prediction loss (2026-12-04)

- `64-nomtp-lr3.2e-2`: the token-after-next loss at weight 0 instead of
  0.3, then 0.1 after 80% of the updates; the block still runs, so the
  footprint and compute stay. Hypothesis: at 2.9M parameters the shared
  layers have no capacity to spare for a second target, and
  DeepSeek-style multi-token prediction lowered quality at 1.4B
  (*LightMTP*, 2026, arXiv 2610.06031, from a Notion note, unchecked).
  Predicted: written -0.005 to -0.020 against `64-lr3.2e-2`. Refuted if
  it is not lower by more than 0.004.

### Trial 8: an architecture for 3M parameters, not 300B (2026-12-04)

The model's layout comes from large models: one query head of 128, 32
routed experts with 4 per token, 11 layers in HySparse2's layout. At
2.9M parameters several of these may cost more than they bring. All rows
at lr 0.032, against `64-lr3.2e-2`; footprints against the cap of
2,384,345. A footprint smaller by a ratio r lowers the cost-adjusted
score by 0.1·log2(r) on its own.

- `64-h2x64-lr3.2e-2`, two heads of 64 instead of one of 128 (footprint
  2,324,625). Hypothesis: two heads can attend to two places at once, as
  copying needs, at no added size. Predicted: written -0.000 to -0.015.
  Refuted if written is higher by more than 0.004.
- `64-shallow-h4x64-lr3.2e-2`, 9 layers (one window layer each side
  instead of two) with four heads of 64 (2,331,090). Hypothesis: at this
  size heads matter more than depth; the best depth near 2M non-table
  parameters is about 7 layers (*The Model Shape Behind Scaling Laws*,
  2026, arXiv 2605.27989, bytes, from a Notion note). Predicted: written
  -0.005 to -0.020. Refuted if higher by more than 0.004.
- `64-e8k2-lr3.2e-2`, 8 experts with 2 per token (1,976,644; -0.027 on
  the score from the footprint). Hypothesis: 32 experts each see too few
  tokens to specialize at this size. Predicted: written +0.000 to
  +0.015, cost-adjusted -0.012 to -0.027. Refuted if the cost-adjusted
  score is not lower.
- `64-e2k1-lr3.2e-2`, 2 experts with 1 per token, almost a dense layer
  of the two shared experts (1,857,821; -0.036 from the footprint).
  Hypothesis: below 10M a mixture does not pay for the parameters it
  holds idle. Predicted: written +0.000 to +0.025, cost-adjusted -0.011
  to -0.036. Refuted if the cost-adjusted score is not lower.
- `64-shallow-ew48-lr3.2e-2`, 9 layers with routed experts 48 wide
  instead of 32 (2,353,809). Hypothesis: the same parameters do more as
  width of experts than as two more window layers. Predicted: written
  within ±0.010. Refuted if it moves more than 0.011 either way, which
  would give a clear direction.
- `64-sparse3-h2x64-ew48-lr3.2e-2`, 9 layers by 3 sparse layers instead
  of 5, two heads of 64, experts 48 wide (2,327,639). Hypothesis: the
  same as the two above together. Predicted: written -0.005 to -0.020.
  Refuted if higher by more than 0.004.

### Trial 9: shorter windows, a dense layer, and a broad trial (2026-12-04)

A second research brief (2026-12-04) ranked, for these sizes, a dense
gated layer in place of the mixture first, several heads second, no
multi-token prediction third; no paper measures this regime, so its
effect sizes are guesses. All rows at lr 0.032, against `64-lr3.2e-2`.

- `64-short-lr3.2e-2`: six stages, windows of 128 to 2,048 then 32,768,
  each a sixth of the tokens, instead of nine from 128 to 32,768. The
  model's context, and so the windows the evaluation reads, stays 32,768;
  compute falls from 7.37e7 to 6.71e7 FLOPs per token. Hypothesis: a
  model this small uses little context beyond a few thousand tokens, so
  tokens spent on windows of 4,096 to 16,384 teach it less than short
  windows, whose updates mix more documents. Predicted: written -0.000 to
  -0.015, cost-adjusted lower by at least 0.0027 from the compute alone.
  Refuted if written is higher by more than 0.004.
- `64-dense-sw176-lr3.2e-2`: 2 routed experts with 1 per token and the
  shared experts 176 wide instead of 64, a nearly dense layer at the
  reference's footprint (2,373,934). Hypothesis: below 10M a mixture
  holds parameters idle that a dense layer would use on every token
  (*Scaling Laws for Fine-Grained MoE*, 2024, arXiv 2402.07871: the
  mixture's gain shrinks with the size; from a Notion note). Predicted:
  written -0.005 to -0.030. Refuted if it is not lower by more than
  0.004.
- `64-combo-a-lr3.2e-2`, a broad trial: the nearly dense layer (shared
  experts 184 wide), two heads of 64, and no multi-token prediction loss
  (footprint 2,352,247). Predicted: written -0.010 to -0.050, more than
  any of its parts alone. Refuted if it is not lower by more than 0.011;
  if it gains, it is split into its parts, which trials 7 and 8 already
  run alone.

- `64-groups2-lr3.2e-2`: the second half as two groups of one exact
  layer and two sparse layers, instead of one exact layer and five
  sparse layers; still 11 layers. The second exact layer's chooser puts
  the footprint 0.36% over the cap, so the shared experts are 60 wide
  instead of 64 (footprint below the cap): a small confound.
  Hypothesis: one exact layer of a 2.9M model chooses the 1,024 tokens
  five sparse layers read, so a poor choice costs five layers; a second
  exact layer halves that reach. Predicted: written -0.000 to -0.010.
  Refuted if it is higher by more than 0.004.

### Trial 10: one loop through the layers (2026-12-04)

A loop runs the text through every layer a second time with the same
weights: the footprint stays, the run's compute rises from 7.89e15 to
1.44e16 FLOPs (1.82 times), so the cost-adjusted score pays about
0.017. At equal parameters a looped model gains, and the gain grows as the
model shrinks, 0.12 nats at 140M with 8 loops
([experts-and-loops.md](../knowledge/experts-and-loops.md)); a decayed
loop, each pass adding a quarter of its change, gains more (*Loopback
Transformer*, 2026, arXiv 2611.07226). Both rows at lr 0.032, against
`64-lr3.2e-2`.

- `64-loop1-lr3.2e-2`, one loop. Hypothesis: at 2.9M the gain per pass is
  large enough to pay its compute. Predicted: written -0.010 to -0.040,
  cost-adjusted -0.000 to -0.023. Refuted if the cost-adjusted score is
  not lower.
- `64-loop1-decay-lr3.2e-2` was dropped before it ran: a family's size
  table cannot write "no decay" (null) in a column, so the decayed loop
  waits until the plain one shows a gain.

### Trial 4, results so far, and trial 4b (2026-12-04)

- `64-linear-lr3.2e-2` (`cobaye-0045`): written 2.3107, -0.0044 against
  `64-lr3.2e-2`, at the edge of the 0.004 the prediction asked: not shown
  at one seed.
- `64-linear-lr6.4e-2` (`cobaye-0046`): written 2.3026, the best so far:
  -0.0720 against the reference, -0.0125 against `64-lr3.2e-2`, -0.0081
  against `64-linear-lr3.2e-2`; held-out -0.0816, depot -0.1111. With the
  steps schedule, 0.064 lost 0.028 to 0.032; with the linear fall it
  gains. The prediction (within ±0.015) holds. A schedule that falls to
  zero spends a lower mean rate, so its best peak lies higher.

Trial 4b:
- `64-linear-lr1.28e-1`. Hypothesis: the linear fall's best peak lies
  between 0.064 and 0.128. Predicted: written higher than
  `64-linear-lr6.4e-2`'s by 0.000 to 0.030. Refuted if it is lower by
  more than 0.011.
- `64-linear-lr6.4e-2` at seeds 1 and 2. Predicted: written -0.060 to
  -0.095 against the reference of each seed. Refuted if either gap is
  above -0.04.

- `96-linear-lr6.4e-2`, `128-linear-lr6.4e-2`: the linear fall at 0.064
  at the judging sizes. Predicted: written -0.03 to -0.08 against the
  reference of each size, and lower than the steps schedule at 0.032 at
  the same size. Refuted if it does not gain 0.02 at 96.

### Trial 11: a value residual (2026-12-04)

The model gains `value_residual` (code in this commit): every window and
exact layer after the first sums its values and the first layer's with
two learned weights, both starting at 0.5 (ResFormer's learnable form,
arXiv 2410.17897); the sparse layers read the exact layer's mixed
values. Two parameters per such layer; a test shows that at weights
(1, 0) the model gives the scores of the same weights without it.

- `64-vres-lr3.2e-2`, against `64-lr3.2e-2`. Hypothesis: the first
  layer's values carry each token's identity, which deeper layers' values
  lose; Attention Residuals already let a layer's input read the
  embedding, a confound that may take part of the gain. Predicted:
  written -0.000 to -0.015 (ResFormer -0.034 at 82M; -0.013 at 70M from
  IMU-1, Notion notes). Refuted if it is not lower by more than 0.004.

### Trial 12: the average of the last states, with and without a fall to zero (2026-12-04)

An open question of `docs/knowledge/training-recipe.md`: whether an
average of the last weights still gains after a decay to zero. Without
the average (`average_states` 0) the step keeps the weights of its last
stage's lowest validation loss, which the corpus's validation windows
choose; the measures read other texts.

- `64-lr3.2e-2-noavg`, steps schedule, no average. Predicted: written
  higher than `64-lr3.2e-2`'s by 0.000 to 0.015: with drops to a tenth,
  the weights still wander and the average removes part of it.
- `64-linear-lr6.4e-2-noavg`, linear fall, no average. Hypothesis: the
  fall to zero removes the same wandering, so the average adds little.
  Predicted: within ±0.004 of `64-linear-lr6.4e-2`. Refuted if it loses
  more than 0.011.

### Trial 4, the held rate (2026-12-04)

- `64-wsd-lr3.2e-2` (`cobaye-0047`): written 2.3001, the best so far:
  -0.0106 against `64-linear-lr3.2e-2`, -0.0150 against `64-lr3.2e-2`,
  -0.0025 against `64-linear-lr6.4e-2`; held-out -0.0883 and depot -0.1088
  against the reference. Within the ±0.011 predicted, at its edge: half
  the updates at the peak, then a fall to zero, beats a fall from the
  start at the same peak.

Trial 4c:
- `64-wsd-lr6.4e-2`. Hypothesis: the held rate and the higher peak add up,
  as the linear fall gained at 0.064. Predicted: written -0.000 to -0.012
  against `64-wsd-lr3.2e-2`. Refuted if it is higher by more than 0.011
  (the peak at 0.064 then overshoots once it is held).
- `64-wsd0.8-lr3.2e-2`, held to 80% of the updates. Hypothesis: more time
  at the peak travels further still, as WSD's short decays report.
  Predicted: within ±0.011 of `64-wsd-lr3.2e-2`, lower more likely.

### Trial 13: Canon layers (2026-12-04)

The model gains `canon_layers` (code in this commit): each layer adds a
causal depthwise convolution of its last 4 tokens, starting at zero, to
the normed input of its attention (Canon A) and of its experts (Canon C),
from *Physics of Language Models: Part 4.1, Architecture Design and the
Magic of Canon Layers* (Allen-Zhu, 2025). They pass their last inputs on
through segments and the cache, as Engram's convolution does; a test
reads them through the cache. 5,632 parameters at size 64, paid for by a
shared width of 62 instead of 64 (footprint 2,380,691, cap 2,384,345).

- `64-canon-lr3.2e-2`, against `64-lr3.2e-2`. Hypothesis: mixing each
  token with its 3 neighbours before every attention and every
  experts block gives the shallow model local n-gram features for free,
  which its 3 window layers otherwise spend attention on. Predicted:
  written -0.005 to -0.030. Refuted if it is not lower by more than
  0.004.

### Trial 14: NorMuon's momentum and the warm-up, on the held rate (2026-12-04)

Built on `64-wsd-lr3.2e-2`, the best so far, which also runs at seeds 1
and 2 (predicted: written -0.060 to -0.095 against the reference of each
seed; refuted if either gap is above -0.04).

- `64-wsd-lr3.2e-2-mom0.9`, `-mom0.98`: NorMuon's momentum, 0.95 so far.
  Hypothesis: with 864 updates, a momentum that averages over about 20
  updates is near its best. Predicted: each within ±0.011 of
  `64-wsd-lr3.2e-2`; refuted if either gains more than 0.011.
- `64-wsd-lr3.2e-2-warm0.01`, `-warm0.1`: a warm-up of 9 and 86 updates
  instead of 35. Hypothesis: NorMuon's normalized updates need little
  warm-up even at a high rate, and a long one wastes updates at a low
  rate. Predicted: within ±0.011 for 0.01; 0.1 higher by 0.000 to 0.015.
  Refuted if 0.1 gains more than 0.011.

### Trial 4b results, and a gain that was luck (2026-12-04)

- `64-linear-lr6.4e-2` at seeds 1 and 2 (`cobaye-0066`, `0067`): written
  -0.0812 and -0.0594 against the reference of each seed, in the
  -0.060 to -0.095 predicted at its edge. Against `64-lr3.2e-2` at the
  same seed: -0.0125, +0.0019, +0.0085 over the three seeds, mean
  -0.0007, standard error 0.006. **The linear fall at 0.064 does not beat
  the steps schedule at 0.032**; its one-seed lead was luck, the lesson
  that started the spread's new measure above.
- `64-linear-lr1.28e-1` (`cobaye-0065`): written 2.3367, +0.034 against
  `64-linear-lr6.4e-2`, beyond the 0.000 to 0.030 predicted; not refuted
  (it was refuted by a gain). The linear fall's best peak lies between
  0.032 and 0.064, likely nearer 0.064 than 0.128.
- So `64-wsd-lr3.2e-2`'s -0.015 at one seed is not shown either; its
  seeds 1 and 2 are queued and decide it.

### Trial 15: a soft cap on the scores (2026-12-04)

The model gains `logit_cap` (code in this commit): each next-token score
z is read as c·tanh(z/c), in every path and in the fused head and loss,
whose gradient takes the slope 1 - tanh² (*Gemma 2*, 2024, arXiv
2408.00118; the modded-nanogpt speedrun's cap of 15). No parameter.

- `64-cap15-lr3.2e-2` at seeds 195936478, 1 and 2, against `64-lr3.2e-2`
  at the same seeds. Hypothesis: at a high rate, a few scores grow large
  and confident early, and the cap keeps the tied table from being pushed
  by them, which steadies training. Predicted: written -0.000 to -0.015
  over the three seeds; the spread then shows only past 0.019, so a
  result inside that is written as not shown. Refuted if the mean is
  higher by more than 0.019.

- `64-wsd-lr6.4e-2` (`cobaye-0073`): written 2.3098, +0.0097 against
  `64-wsd-lr3.2e-2` at one seed; the prediction (-0.000 to -0.012) missed
  in sign, not refuted (that needed +0.011, and the spread now needs 0.032
  at one seed to show anything). The held rate's peak stays at 0.032.

- Dropped before they ran: `96-linear-lr6.4e-2` and `128-linear-lr6.4e-2`
  (the linear fall at 0.064 only matches the steps at 0.032 at 64, so
  the steps at 0.032 climb in their place), and `64-b32k` at lr 0.004 (a
  rate no longer in use; `64-b32k-lr1.6e-2` asks the question).

### Trial 16: a longer average of the last states (2026-12-04)

- `64-lr3.2e-2-avg20`: 20 states at 0.9 instead of 10 at 0.8, a moving
  average over about the last 20% of the updates instead of 10%, at
  seeds 195936478, 1 and 2. Hypothesis: the spread grew five times with
  the rate because the last weights wander further at a high rate; a
  longer average removes more of it. Predicted: written -0.000 to -0.012
  in mean, and a deviation between the three seeds below the 0.0125 of
  `64-lr3.2e-2`. Refuted if the mean is higher by more than 0.019, or if
  the deviation is not lower (three seeds read it only to within about a
  factor of two, so only a deviation under about 0.006 confirms).

- `64-wsd0.8-lr3.2e-2` (`cobaye-0074`): written 2.3236, +0.0235 against
  `64-wsd-lr3.2e-2` at one seed: inside the 0.032 one seed needs, and
  outside the ±0.011 predicted, on the side of a loss; a fall over the
  last 20% of the updates leaves less of the wandering removed than a
  fall over half. Not run further.

### Trial 17: a wider model at the same footprint (2026-12-05)

At a width of 64 and 16,384 entries, the output head's rank is 64: the
scores of every context lie in a space of 64 dimensions (*Why do small
language models underperform?*, 2024, arXiv 2404.07647, finds a loss of
quality below about 1,000), and the gradient that reaches the body
through the head loses 95 to 99% of its norm (*Lost in Backpropagation*,
2026, arXiv 2603.10145, at 2B; the smallest widths suffer most). Each
shape pays for a wider table with fewer layers and experts, under the
cap of 2,384,345, the tokens unchanged:

- `64-w80-l8-lr3.2e-2`: width 80, 8 layers (2 sparse), 20 experts;
  footprint 2,355,271.
- `64-w80h96-l9-lr3.2e-2`: width 80, heads of 96, 9 layers, 20 experts;
  footprint 2,350,681.
- `64-w96h96-l7-lr3.2e-2`: width 96, heads of 96, 7 layers (1 sparse), 12
  experts, shared width 44; footprint 2,369,581.

Hypothesis: at this size the head's rank limits the model more than its
depth or its experts. Predicted: written -0.00 to -0.05 against
`64-lr3.2e-2` at the same seed, the widest gaining most if the
hypothesis holds. Refuted if all three are higher by more than 0.032 (a
gap one seed shows). Those within 0.032 run at seeds 1 and 2, and a
winner at two more rates (0.016 and 0.064) since its best rate may move.

### Setup: the compile cache (2026-12-05)

From `cobaye-0076` on, every run passes `--no-compile-cache`: the GPU
worker keeps its own compiled kernels and no longer fetches the dock's
archives, which took 2 min 10 s to 2 min 35 s a run and grew with the
archives; a run at 64 now takes about 11 min 50 s instead of 13 min 40 s.
`cobaye-0090`, `64-wsd-lr3.2e-2` at the commit and seed of `cobaye-0047`,
gave the same 307 tensors only because the dock gave back 0047's result
without training (see trial 1's correction); `cobaye-0094` checks the
repeat for real, and the change of setup with it, since it runs without
the dock's cache.

### Trial 17, first result, and trial 17b (2026-12-05)

- `64-w80-l8-lr3.2e-2` (`cobaye-0091`): written 2.2677, **-0.0474**
  against `64-lr3.2e-2` at seed 195936478; held-out -0.0362, depot
  -0.0474, cost-adjusted -0.0500. Past the 0.032 one seed shows, and
  inside the -0.00 to -0.05 predicted: the head's rank limits this model
  more than three of its layers and a third of its experts. Seeds 1 and 2
  run next.

Trial 17b, wider still, each under the cap:
- `64-w96h64-l8-lr3.2e-2`: width 96, heads of 64, 8 layers, 12 experts,
  shared width 40; footprint 2,313,567.
- `64-w112-l7-lr3.2e-2`: width 112, heads of 64, 7 layers, 6 experts of
  which 2 per token, shared width 16, latent width 24; footprint
  2,341,488; its table is 78% of its parameters.
Predicted: if the rank is what limits, the gain grows from 80 to 96 and
shrinks or turns at 112, where the body becomes too small; written
against `64-lr3.2e-2`: 96 at -0.03 to -0.08, 112 at -0.08 to +0.03.
Refuted if 96 is higher than `64-w80-l8` by more than 0.032.

### The setup no longer repeats bit for bit (2026-12-05)

`cobaye-0094` (without the dock's compile cache) and `cobaye-0099` (with
it), both `cobaye:32` at seed 195936478 at commits whose files are those
of 8c879dd5bd, both trained (no "reused" in their logs): each differs
from `cobaye-0018`, and from the other, in 306 of 307 tensors (the final
norm by up to 0.007 on weights near 1.8). Written bits per byte 3.5574
against 0018's 3.5490. So one order at one seed no longer gives one
model; the compile cache is not the cause. The last repeat that held,
in `docs/knowledge/run-to-run-spread.md`, ran at ac770b8b59; the only
change to the model or the training since is 21d138bacd (a stage's
recorded graphs released before the next stage measures its memory).
`cobaye-0100` and `cobaye-0101`, meant to train `cobaye:32` twice at the
files of ac770b8b59, told nothing: at that code the dock's fingerprint
leaves the commit out, and 0100 was given back without training. Where
the repeat broke stays unknown; the check left is to train the current
code twice with the dock's step cache out of reach.

What it changes for the trials: a run's noise was already read against
the spread between seeds, measured on runs of this same setup, and
pairing two runs at one seed was already found to remove nothing (0.011
a gap at the high rate). So no comparison above loses its meaning, but
"same seed" no longer means "same windows and the same start, then the
same bits", only "same windows and the same start".

- `64-w80-l8-lr3.2e-2` at seeds 1 and 2 (`cobaye-0095`, `0096`): written
  2.2852 and 2.2834, against `64-lr3.2e-2`'s 2.2907 and 2.3089: gaps
  -0.0474, -0.0055, -0.0255 over the three seeds, mean **-0.026**,
  standard error about 0.010 (2.6 errors); held-out -0.036, +0.011,
  -0.025, mean -0.017; cost-adjusted mean -0.029. Not yet 3 errors:
  seeds 3 and 4 run for both, the last two seeds 64 allows.

- `96-w120-l8-lr3.2e-2`, the same move at 96: width 120 instead of 96,
  8 layers instead of 11, 28 experts instead of 32; footprint 4,584,854,
  cap 4,666,411; at seeds 195936478, 1 and 2, against `96-lr3.2e-2` at
  the same seeds. Hypothesis: the head's rank still limits at width 96,
  less than at 64. Predicted: written -0.00 to -0.03 in mean, smaller
  than at 64. Refuted if the mean is higher by more than the spread at
  96 shows (measured by `96-lr3.2e-2`'s three seeds).

- Trial 17 and 17b at seed 195936478, written against `64-lr3.2e-2`'s
  2.3151: `64-w80h96-l9` (`cobaye-0092`) 2.2717, -0.0434;
  `64-w96h96-l7` (`cobaye-0093`) 2.2733, -0.0418; `64-w96h64-l8`
  (`cobaye-0097`) 2.2848, -0.0303. Every wider shape gains past the 0.032
  one seed shows or near it, and they differ among themselves by less
  than one seed tells apart: the gain holds from 80 to 96, and the
  shapes' details matter less than the width.

- `64-w112-l7` (`cobaye-0098`): written 2.2918, -0.0233 at one seed,
  inside the -0.08 to +0.03 predicted: the gain shrinks past a width of
  96, where 78% of the parameters are the table and 7 thin layers are
  left. Read with the shapes above, the best width at this footprint
  lies near 80 to 96 (one seed each, so only the turn past 96 is a
  lean, not a measure).

- `64-w80-l8-lr1.6e-2` and `64-w80-l8-lr6.4e-2`: the wider shape at half
  and twice the rate, since a change of shape can move the best rate.
  Predicted: both higher than `64-w80-l8-lr3.2e-2` at the same seed by
  0.000 to 0.030, as the narrow shape's bowl was. Refuted as a guide to
  the rate if either is lower by more than 0.032.

- `64-w80-l8-lr3.2e-2` against `64-lr3.2e-2` at seeds 3 and 4
  (`cobaye-0102` to `0105`): written 2.2734 against 2.2998, 2.2882
  against 2.3034. Over the five seeds 64 allows: written gaps -0.0474,
  -0.0055, -0.0255, -0.0264, -0.0152, mean **-0.0240**, standard error
  0.0070, **3.4 errors: shown**; held-out -0.0363, +0.0114, -0.0246,
  -0.0073, -0.0020, mean -0.0118, error 0.0084, 1.4 errors: **not
  shown**; cost-adjusted about the written gap minus 0.0007 (footprint
  1.2% lower, compute 3.7% higher). It does not go to the battery yet
  (both gains must stand at 3 errors at every judging size); it climbs
  to 96 (`96-w120-l8-lr3.2e-2`, three seeds). The wider model gains on
  texts outside the corpus more than on the corpus's own held-out part.

- `128-w160-l8-lr3.2e-2` (row written, not queued until 96 answers): width
  160 instead of 128, 8 layers, 32 experts; footprint 6,977,779, cap
  7,097,553.

### Overnight results, read 2026-12-05

Against `64-lr3.2e-2` at seed 195936478 (written 2.3151, held-out
1.6019), one seed each, where one seed shows only past 0.032 written:

- **`64-vres-lr3.2e-2` (`cobaye-0070`), trial 11: written 2.2476,
  -0.0675; held-out -0.0622; depot -0.0921.** Past the -0.000 to -0.015
  predicted, by far: the first layer's values matter much more to this
  model than ResFormer's -0.034 at 82M suggested. Seeds 1 to 4 and three
  seeds at 96 (`96-vres-lr3.2e-2`) run next.
- `64-groups2-lr3.2e-2` (`cobaye-0062`): written -0.0242, held-out
  -0.0232; seeds 1 and 2 next.
- Inside one seed's noise: Canon (`0075`) -0.0093; NorMuon only on
  matrices at 0.032 with AdamW parts at 0.004 (`0048`) -0.0042; no MTP
  (`0052`) -0.0058; dense with a shared width of 176 (`0060`) -0.0002;
  weight decay 0.0125 (`0050`) -0.0049 and 0.2 (`0051`)
  +0.0002; heads of 64 deep (`0038`) -0.0099; heads of 64 (`0037`)
  +0.0117; 16 experts of 2 (`0039`) +0.0089; the loop (`0063`) +0.0091;
  combo-a (`0059`) +0.0095; no average (`0072`) +0.0011, with the linear
  fall (`0071` against `0046`) +0.0061.
- Worse: matrices at 0.004 with AdamW parts at 0.032 (`0049`) +0.1199,
  so the gain of the rate comes from the NorMuon matrices; updates of
  32,768 tokens at 0.016 (`0040`) +0.1343; the short stages (`0061`)
  +0.0251.
- Soft cap at 15 (`0084` to `0086`, trial 15): written -0.0109, +0.0023,
  -0.0043, mean -0.0043, not shown; refuted neither way.
- Longer average (`0087` to `0089`, trial 16): +0.0063, +0.0031,
  +0.0142, mean +0.0079, and a spread between its seeds of 0.016, not
  lower: refuted, the wandering a longer average removes is not the
  spread's source.
- The held rate (`0077`, seed 2): -0.0075 against the steps; over seeds
  195936478, 1, 2: -0.0150, -0.0107, -0.0075, mean -0.0111. The two
  schedules share their first half, so their gaps vary less than two
  unrelated runs (0.0038 here); not shown against the spread of one run.
- The wider shape at 64 (`0109`, `0110`): 0.016 gives 2.3169 and 0.064
  gives 2.2941 against 2.2677 at 0.032: its best rate stays at 0.032.

Size 96, at seeds 195936478, 1, 2:
- `96-lr3.2e-2` against the reference at 0.004: written -0.0143,
  -0.0134, +0.0009, mean -0.009; held-out -0.0157, -0.0157, -0.0187,
  mean -0.0167 with a spread of 0.0018, shown. The rate gains far less
  at 96 than at 64 (-0.07): its best rate may lie lower at 96 (0.016 at
  96 is queued).
- `96-w120-l8-lr3.2e-2` against `96-lr3.2e-2`: written +0.0011, -0.0049,
  -0.0123, mean -0.0054; held-out +0.0003, +0.0014, +0.0120. **The width
  gain does not hold at 96**: trial 17 is not kept (it must win at every
  judging size). The relation: at 16,384 entries, trading layers for
  width gains 0.024 at a width of 64 and about nothing at 96, so the
  head's rank stops limiting between 256 and 170 entries per dimension.

- `64-vres-lr1.6e-2`, `64-vres-lr6.4e-2`: the value residual at half and
  twice the rate. Predicted: both higher than at 0.032 by 0.000 to
  0.030. Refuted as a guide to the rate if either is lower by more than
  0.032. Tests added: with the residual's weights away from their start,
  no token changes the scores before it, and the cache reads as the
  whole text does, so the gain is no leak.

- `64-vres-groups2-lr3.2e-2`: the value residual and the two exact groups
  together, at seeds 195936478, 1, 2, against `64-lr3.2e-2`. Hypothesis:
  the residual gives later layers the token's own values, the groups give
  a second exact attention; they act on different things, so their
  gains add. Predicted: written -0.06 to -0.10. Refuted as additive if it
  gains less than the value residual alone at the same seeds by more
  than 0.032 in mean.

- `64-h2x64-lr3.2e-2` (`cobaye-0053`): written 2.2855, -0.0296; held-out
  -0.0265. Not refuted (the refutation was +0.004), and past the -0.015
  predicted, near what one seed shows: seeds 1 and 2 next.
- `64-e2k1-lr3.2e-2` (`cobaye-0054`): written +0.0196, held-out +0.0488,
  cost-adjusted -0.0167. Not refuted: a near-dense layer loses on bits per
  byte and gains on cost about as predicted, but the loss on the held-out
  part, twice the written one, says the 30 experts held idle carry the
  corpus's own facts.

- Trial 18, `64-sigsoft-lr3.2e-2`: sigsoftmax at the output, each score
  z read as z + log σ(z) (arXiv 1805.10829; *onóna*, arXiv 2611.10556),
  no parameter added. Hypothesis: the function is not linear in z, so
  the log-probabilities are no longer bounded to rank width + 1, which
  matters most where the width (64) is far under the vocabulary (16,384),
  the same limit the wider shapes eased at 64. Predicted: written -0.000
  to -0.025 at 64, smaller at 96. Refuted if written is higher by more
  than 0.032 at one seed, or than 0.019 in a 3-seed mean.

- `64-vres-lr3.2e-2` at seeds 1 and 2 (`cobaye-0111`, `0112`), against
  `64-lr3.2e-2`: written -0.0386 and **+0.0649**; held-out -0.0363 and
  +0.0002; depot -0.1557 at seed 2. Over three seeds: written -0.0137 ±
  0.0402, held-out -0.0327 ± 0.0181: not shown. Seed 2 is odd: its
  validation loss ends lower than the reference's (3.86 against 4.02 at
  update 656), its depot texts gain the most of any run, and its written
  texts lose in every Latin-script language (+0.07 to +0.18) while
  Arabic, Korean and Chinese gain (-0.04 to -0.14). The first layer's
  value weights learned at the three seeds are alike (layer 4: 0.94/0.32,
  0.77/0.42, 0.82/0.76), so the mix did not run away. Two readings: the
  written texts' spread has heavy tails, which one run at 0.0125 cannot
  show, or this seed learned a corpus-specific shortcut. Seeds 3 and 4
  (`0116`, `0117`) and 96 at three seeds will tell.

- `96-vres-lr3.2e-2` (`cobaye-0113`): held-out +0.0821, written
  +0.2442, depot +0.0556 against the reference, while its last
  validation loss in training is the same as `96-lr3.2e-2`'s (3.1935
  both). A probe on its saved weights, by plain forward and by the
  evaluation's own reading through the cache (`wpt_worker.evaluation.
  losses`, Triton and PyTorch attention, texts to 12,000 tokens), gives
  it 0.02 to 0.14 nats per token *below* `cobaye-0036`'s on the same
  texts. Check: the battery run again on copies of 0113 and 0036
  (`cobaye-0130`, `0131`), with no training, at the same commit, gives
  the same figures to the last digit: the battery repeats, and the
  probe's six texts were too few to stand for 707 (at seed 2 at 64 the
  loss sat in the Latin-script languages). The doubt on the battery is
  withdrawn.
- `96-vres-lr3.2e-2` at seed 1 (`cobaye-0114`): written -0.0150,
  held-out +0.0000 against `96-lr3.2e-2` at seed 1; at seed 2
  (`cobaye-0115`): written +0.2010, held-out +0.1103, while its last
  validation loss in training is *lower* than the reference's (3.1369
  against 3.1859). Two of three seeds at 96 and one of five at 64 break
  between the last update and the saved model.
- Trial 19, `64-vres-noavg-lr3.2e-2` at seed 2, `96-vres-noavg-lr3.2e-2`
  and `96-noavg-lr3.2e-2` at seed 195936478: the value residual with no
  average of the last states. Hypothesis: the training's validation loss
  reads the last weights and matches the reference's, while the battery
  reads the average of the states of the last 18% of updates; the value
  residual's output is a product of its mix weights and its value
  matrices, which move together at a rate of 0.032, so the average of
  the states is not a state the model passed through, and at some seeds
  it lands far from any. Predicted: without the average, 0112's and
  0113's losses vanish: 64 seed 2 written below 2.3089 (its reference),
  96 written below `96-noavg-lr3.2e-2`'s. Refuted if either stays above
  its reference by more than 0.032.

- `64-vres-noavg-lr3.2e-2` at seed 2 (`cobaye-0132`): written 2.4354,
  worse than with the average (2.3738): trial 19 refuted, the average is
  not what breaks the value residual.
- **Found: the break comes from END at the first position.** Probes on
  the saved weights, 12 French written texts by plain forward: read
  bare, 0112 beats its reference (5.003 against 5.048 nats per token);
  read as the battery reads them, END then the text, 0112 loses (5.827
  against 5.082), at every position, not only the first ones (5.62
  against 4.91 past token 512); read with another text, then END, then
  the text, as training windows hold them, 0112 and 0113 win again
  (4.861 against 4.908, 4.303 against 4.359). 0111, which the battery
  scores well, reads all three ways alike. The training windows are
  slices of the token stream that start anywhere, so END almost never
  sits at a window's first position, while the battery puts it there in
  every text: a case training does not teach and its validation loss
  does not measure. Some seeds of the value residual learn to read the
  first position's values in a way an END there breaks. This is outside
  the trial (the training data's windows against the battery's reading),
  reported to the user; until it is settled, the value residual's
  battery figures read a gap in the training, not the change alone.

- `96-vres-noavg-lr3.2e-2` (`cobaye-0133`): written 2.9037, +0.81
  against the reference, held-out +0.35: without the average the value
  residual reads END at the first position even worse, so the average
  softened the break rather than caused it, as at 64 (`0132`).

### The skill now aims at large models (2026-12-05)

The skill was changed on main: the trials serve the large models WPT
will train, a trial's result is how its effect scales over 64, 96 and
128, a hyperparameter is studied as a relation with the size, and a
larger size's GPU time goes only to a trend the smaller sizes show.
Read against it, the queue drops the searches of one value at one size
(`0042` beta2, `0078` to `0081` momentum and warm-up) and the shape
variants at 64 alone (`0055` to `0058`); it keeps the rates at 96 and
128 (`0041`, `0043`, `0044`), which say how the best rate moves with the
size. The value residual's runs wait (`0116`, `0117`, `0120` to `0124`,
`0134`) until the training windows and the battery agree on END at the
first position, reported to the user, since the battery's figures for
it read that gap and not the change alone. Trial 17's wider shape stays
not kept: its gain shrinks from 64 to 96, which the skill now reads as a
trait of small models, the vocabulary table's share, and the relation
it gives is written in `docs/knowledge/width-and-vocabulary.md`.

- Trial 20, `64-groups-of-experts-lr3.2e-2`: grouped experts (*Grouped
  Mixture-of-Experts*, 2026, arXiv 2611.36205, abstract only): the
  routed experts' latent of 32 cut into 2 slices of 16, each with 30
  experts of its own and its own choice of 4; footprint 2,371,018, cap
  2,384,345. Why it should hold at a large size: published at 69B after
  5,000B tokens, where it reaches the fine-grained mixture's loss at
  1.79 times less sparsity; the mechanism, more combinations of experts
  per token (C(30,4)² against C(32,4)) at the same compute, does not
  lean on the vocabulary table's share. Predicted: written -0.000 to
  -0.020 at 64, a gain that holds or grows at 96 and 128. Refuted at 64
  if written is higher by more than 0.032 at one seed or 0.019 in a
  3-seed mean; refuted as a large-model change if the gain shrinks from
  64 to 96 to 128. Rows for 96 and 128 written, the same change (2
  groups of 30): footprints 4,627,361 and 7,022,490, under 4,666,411 and
  7,097,553; queued once 64's three seeds win.
- `64-groups-of-experts-lr3.2e-2` (`cobaye-0135` to `0137`) against
  `64-lr3.2e-2`: written -0.0163, +0.0151, +0.0212, mean +0.0067 ±
  0.0116; held-out -0.0172, +0.0163, +0.0196, mean +0.0062 ± 0.0118. Not
  refuted (the mean stays under +0.019) and not a win: it does not climb
  (skill: a larger size only checks a trend the smaller ones show). What
  its effect may depend on, a hypothesis: each group's slice of the
  latent is 16 wide here, where the published models' are hundreds; an
  expert working on 16 numbers can tell few things apart, so more
  combinations of narrow experts buy little. The relation to find is
  the gain against the slice's width, at 64 by cutting a wider latent;
  it waits behind tracks with a clearer reason.
- `64-groups2-lr3.2e-2` at seed 1 (`cobaye-0118`): written +0.0293,
  held-out +0.0201; with the first seed, mean written +0.0026, held-out
  -0.0015: the first seed's -0.024 was noise so far. Seed 2
  (`cobaye-0119`): written +0.0005, held-out -0.0059; over three seeds
  written +0.0019 ± 0.0154, held-out -0.0030 ± 0.0126: no gain at 64, so
  two exact groups do not climb.
- `64-h2x64-lr3.2e-2` at seed 1 (`cobaye-0125`): written +0.0357,
  held-out +0.0373; with the first seed, mean written +0.0030 ± 0.0326:
  the first seed's -0.030 was noise so far; seed 2 (`0126`) runs after
  the END runs.

### Every training window opened by END (2026-12-05)

Not a trial of the model: a fix of the training, approved by the user
after the value residual's breaks were traced to it (see the overnight
results and `docs/knowledge/training-recipe.md`). Each window's first
token, which is only read, is now END, in training and validation alike,
so every model learns the place every text it is given starts at. Every
earlier result compares models trained without it, so the reference and
the value residual are trained again with it before any trial is judged
on it:

- `64-lr3.2e-2` and `64-vres-lr3.2e-2` at seeds 195936478, 1 and 2
  (`cobaye-0138` to `0143`), then `96-lr3.2e-2` and `96-vres-lr3.2e-2`
  at the same seeds (`cobaye-0144` to `0149`).
- Predicted: the reference moves within noise on written and held-out
  (between -0.02 and +0.01 against its run without the fix at the same
  seed), since a plain model already read END first within 0.03 nats.
  The value residual breaks at no seed: written within +0.03 of its
  reference at every seed, with a mean gain of 0.00 to -0.03 at 64 and
  96, as when its texts came after another text.
- Refuted if a value-residual seed still loses more than 0.05 written
  to its reference at the same commit: then END at the start is not the
  whole cause.
- First attempt at `d41f8c5e22`: every run failed at its start, since
  the text windows imported END from the tokenizer, which the gpu worker
  refuses to import. Fixed at `54ee0b6c22` (END's id from the model, and
  a test that loads every training part where the tokenizer cannot be
  imported); the twelve runs queued again at that commit.
- First results at 64. The reference with END against without, same
  seed: written -0.0319 at seed 195936478 (2.2832 against 2.3151) and
  +0.0168 at seed 1 (2.3075 against 2.2907); held-out -0.0210 and
  +0.0214. Both written gaps fall outside the -0.02 to +0.01 predicted,
  one each way: the fix moves a run as much as another seed does, so the
  references are compared only to runs with the fix.
  `64-vres` with END at seed 195936478 (`0139`): written 2.2300, -0.0532
  against its reference with END (0.24 of a size step), held-out
  -0.0423; no break at this seed. Seed 1 (`0141`): written 2.2535,
  -0.0540 against 2.3075, held-out -0.0472; no break. Seed 2 next.
- The reference with END at seed 2 (`0142`): written 2.2836 against
  2.3089 without, -0.0253. Over three seeds the fix moves written by
  -0.0319, +0.0168, -0.0253, mean -0.0135, held-out -0.0210, +0.0214,
  -0.0261: within the spread of one run, and from here every comparison
  pairs runs numbered 138 and above (the pairing script's FROM=138),
  since the references with and without END share their row names.
- The value residual with END at seed 2 (`0143`): written 2.2805
  against 2.2836, -0.0030, held-out -0.0018. Over the three seeds,
  written -0.0541, -0.0030, -0.0533, mean -0.0368 se 0.0169 (2.2 se);
  held-out mean -0.0304 se 0.0144. Seed 2 failed without END too
  (`0112`, +0.06), so the failure follows the seed, not chance. The
  validation loss shows where: the value residual leads by 0.14 at
  update 480 at seed 2 as at seed 0 (0.17), then loses its lead while
  the rate drops (0.08 at 656, 0.027 at 816), where seed 0 keeps 0.135.
  Hypothesis: the mixed values make a direction that the decayed rate
  cannot hold at some starts or data orders. Seeds 3 and 4 of both rows
  (`cobaye-0174` to `0177`, at `54ee0b6c22` as the other END runs) say
  how often a seed fails; the 96 runs say whether it fails there.
  The final mixing weights of the five mixing layers are alike at the
  three seeds (the last one 0.53/1.12, 0.55/1.23, 0.46/1.08 for its own
  and the first layer's values), so the failure is not a weight that
  drifted there.
- The reference with END at 96 (`0144`): written 2.0719 against 2.0800
  without (-0.0081), but held-out 1.3725 against 1.3540 (+0.0185, six
  times the 0.003 spread of three seeds at 96) and the depot's fixed
  texts 1.8298 against 1.6526 (+0.177, every language by about 0.25),
  where at 64 END moved the depot texts by -0.018. The training curves
  of `0036` and `0144` are alike to the end (validation 3.1935 and
  3.1830), so the loss comes from how the evaluation reads the text,
  not from training. The evaluation reads a text in windows of 32,768
  tokens, END first, so its windows do start as training's do; the
  depot texts run far past the training windows of 2,048 tokens. Being
  measured: the depot loss by position at 64 and 96, with and without
  END. Until it is read, no comparison rests on the depot texts, and
  the END runs at 96 at seeds 1 and 2 (`0146`, `0148`) say whether it
  follows the seed.
  Read: over the first 12,000 tokens of every depot text, `0144` and
  `0036` stay within 0.02 nats at every position. The loss is in the
  23 texts longer than one window (up to 380,518 tokens): the
  evaluation's later windows start mid-text, on the last token of the
  window before, without END (`wpt.eval.held_out.windows_of`), and hold
  22% of the depot's tokens. On 4,096 tokens from token 32,768 of those
  texts, `0144` loses 6.430 nats per token when the window starts
  mid-text and 4.632 when END comes first; `0036`, trained without END
  first, 4.635 and 4.645; at 64, `0138` 5.331 and 5.070, `0032` 5.110
  and 5.119. A model that always saw END at position 0 leans on it, as
  on an attention sink, and the lean grows with the size (+0.26 at 64,
  +1.80 at 96). Training is right for a model that reads a text from its
  start; the depot measure reads past the training windows in pieces
  that no reader of the model would make. Reported to the user, since
  the measure is outside the trials. Meanwhile, trials are read on the
  hand-written texts, which fit one window, and on held-out, and never
  on the depot texts.
  The user chose to train both: from the commit after `dcb05281db`, a
  window's first token is read as END in half of the windows, drawn by
  the window's place in the walk and the order's seed alone. Every
  reference is trained again so (`cobaye-0191` on), the END runs not
  yet started are dropped, and every trial still queued runs at the new
  commit; comparisons pair runs numbered 191 and above (FROM=191).

## Large ideas (2026-12-05)

The user turned the work toward large gains: ideas worth a large share
of a size step, which at width 64 to 96 is 0.220 bits per byte on the
hand-written texts (mean of three seeds). Candidates, each from a limit
of today's models, with the share it would give if it worked (guesses,
to rank them, not predictions):

- **The first layer's values in every layer** (value residual), already
  built: about 0.3 of a step at its first seed, waiting for the END runs
  to say whether it holds.
- **Compute spent where tokens are hard.** Every token goes through every
  layer, though most are easy to predict. A router that sends only part
  of the tokens through each layer's sublayers (*Mixture-of-Depths*,
  Raposo et al., 2024, arXiv 2404.02258) spends the saved compute on a
  wider or deeper model at the same cost. Share: 0.2 to 0.5, at equal
  compute only, so the cost-adjusted score judges it.
  Trial 21, its first version: **null experts** (MoE++, arXiv
  2410.07348). Each routed layer's router scores 8 choices that compute
  nothing beside 31 experts, with top_k 5: balancing gives each of the 39
  choices the same load, so a token uses 0 to 5 experts, 3.97 on average
  against the reference's 4, and the router decides which tokens get
  fewer. The 3 hash-routed layers take 5 experts (no nulls there), about
  1.6% more compute per token, which the cost-adjusted score counts.
  Footprint 2,379,653 under 2,384,345. `64-nulls-lr3.2e-2` at seeds
  195936478, 1, 2 (`cobaye-0150` to `0152`), and at 0.016 and 0.064 at
  the first seed (`0153`, `0154`), against the END references
  (`0138`, `0140`, `0142`).
  Predicted: written -0.005 to -0.030 at 64 (up to 0.14 of a size step),
  a gain that grows at 96 and 128, since a larger model has more experts
  for the router to withhold. Refuted at 64 if the three-seed mean is
  higher than the reference by more than 0.019; refuted as a large idea
  if it gains less than 0.022 (a tenth of a step) at every rate.
- **Attention that subtracts two maps** (*Differential Transformer*,
  2024, arXiv 2410.05258: about 62% of the parameters for the same loss
  from 830M to 13B, a constant factor, so about 0.7 of a size step at
  every size; nothing published under 830M). Trial 22. Each pair of
  heads reads the same keys and values, so its output RMSNorm(o_a -
  lambda o_b)(1 - lambda_init) is (softmax_a - lambda softmax_b) V, the
  paper's difference with maps that differ by their queries alone, since
  the model has one key-value head.
  - `64-diff-lr3.2e-2`: 4 query heads of 64 in 2 pairs, so the output
    reads 128 as the reference's one head of 128; keys and values of 64;
    28 experts instead of 32 to stay under the cap (footprint 2,370,373
    under 2,384,345). Seeds 195936478, 1, 2 (`cobaye-0155` to `0157`),
    and 0.016 and 0.064 at the first seed (`0158`, `0159`), against the
    END references.
  - `64-diff1pair-lr3.2e-2` (`0160`) against `64-h2x64-lr3.2e-2` at the
    END commit (`0161`): the same two heads of 64, with and without the
    difference, which isolates it from the change of heads.
  Predicted: written -0.01 to -0.05 at 64 for `64-diff`, and the single
  pair under its control by at least 0.01; a gain that holds or grows at
  96 and 128, as the paper's constant factor says. Refuted at 64 if the
  three-seed mean is above the reference's by more than 0.019, or if the
  pair does no better than its control; refuted as a large idea if it
  gains less than 0.022 at every rate.
  Doubt on its cost: the counts give attention 12 x d_model x block_size
  FLOPs per token whatever the heads, while 4 query heads of 64 compute
  twice the scores of one head of 128; the cost-adjusted score then
  undercounts `64-diff`'s attention, which is to be weighed by hand if
  it wins by its cost.
  Its runs were queued again at `f1cb9ba5c3` before any started: NorMuon
  cut a differential layer's gate into the query heads instead of the
  pairs its output reads.
- **Shared experts for the tokens that need them** (*Mixture-of-Depths*,
  arXiv 2404.02258, here on the feed-forward sublayer only). Trial 23.
  In each router-balanced layer a router of its own sends half of the
  tokens through the shared experts, weighted by its score, and the rest
  past them; the half saved is spent on wider shared experts (79 instead
  of 64), footprint 2,380,684 under 2,384,345. At width 64 the output
  head takes most of the compute, so the trial asks whether choosing the
  tokens costs less than the width buys; at a large size, where the
  feed-forward part takes most of the compute, the same choice halves
  it. `64-depth-lr3.2e-2` at seeds 195936478, 1, 2 (`cobaye-0162` to
  `0164`), at 0.016 and 0.064 (`0165`, `0166`), against the END
  references. Predicted: written -0.020 to +0.010 at 64, a gain that
  grows with the size as the feed-forward share of compute grows.
  Refuted at 64 if the mean is above the reference's by more than 0.019;
  refuted as a large idea if it gains less than 0.022 at every rate and
  does not gain more at 96 than at 64.
- **Layers that share their experts** (*MoRE: Mixture of Reused
  Experts*, 2026, arXiv 2609.18176: from 114M to 1.15B parameters, lower
  perplexity than a plain MoE at equal parameters and compute; the
  abstract gives no gap). Trial 24. Each run of P neighbouring
  router-balanced layers shares one pool of their routed experts, n
  each, and every layer chooses its k among all P n with its own router
  and reads them through its own latent projections, which already tell
  the layers apart, so the paper's depth embeddings are left out. The
  held parameters stay those of separate experts, the routers grow by
  P; the choices a layer can make grow from C(n, k) to C(P n, k), and
  each expert is trained on the tokens of P layers.
  - `64-pool2-lr3.2e-2`: pairs of layers, 30 experts each instead of 32
    to pay for the routers (footprint 2,371,018 under 2,384,345). Seeds
    195936478, 1, 2 (`cobaye-0167` to `0169`), 0.016 and 0.064
    (`0170`, `0171`).
  - `64-pool4-lr3.2e-2` (28 each, 2,369,758, `0172`) and
    `64-pool8-lr3.2e-2` (25 each, all eight layers, 2,372,181,
    `0173`): how the gain moves with the pool.
  Predicted: written -0.005 to -0.03 at 64 for pairs, a gain that grows
  from pairs to fours and falls by eight (the layers' needs part); at
  96 and 128 a gain that holds, as the paper's constant gap from 114M
  to 1.15B says. Refuted at 64 if the pairs' three-seed mean is above
  the reference's by more than 0.019; refuted as a large idea if no
  pool gains 0.022.
- **Deeper and thinner at the same footprint** (*MobileLLM*, 2024,
  arXiv 2402.14905: under a billion parameters, deep and thin beats wide
  and shallow at equal parameters, 30 layers against 12 at 125M;
  *DepthBench*, 2026, arXiv 2609.32534: Attention Residuals make added
  depth pay again). Trial 25. The footprint is the geometric mean of
  held and active parameters, and each layer adds about 70k active ones,
  so depth is bought by thinning each layer: its attention head, its
  shared experts, its count of routed experts. The reference has 11
  layers (one head of 128, shared experts of 64, 32 experts). Every
  shape keeps one Attention Residuals group per sublayer, as the
  reference (22 groups): 34, 46 and 14.
  - `64-deep17-lr3.2e-2`: 17 layers (3 window layers on each side of
    the first exact one, then 2 groups of an exact layer and 4 sparse
    ones), one head of 64, shared experts of 32, 24 experts; held
    2,935,791, active 1,891,311, footprint 2,356,373; 4.45e7 FLOPs per
    token against 3.55e7 (+25%, attention's cost per layer). Seeds
    195936478, 1, 2 (`cobaye-0178` to `0180`), 0.016 and 0.064 (`0181`,
    `0182`).
  - `64-deep23-lr3.2e-2` (23 layers, a head of 64, the narrowest the
    kernels take, shared experts of 16, 15 experts; footprint
    2,368,059; 5.46e7 FLOPs, +54%; `0183`) and
    `64-shallow7-lr3.2e-2` (7 layers, a head of 128, shared 136, 56
    experts; 2,373,672; 2.90e7 FLOPs, -18%; `0184`): the shape of the
    curve along the depth.
  Predicted: written -0.01 to -0.05 at 64 for 17 layers, less or a loss
  at 23 (shared experts of 16 hold too little), a loss of 0.01 to 0.04 at 7;
  the cost-adjusted score gains less than the bits per byte, since the
  deep shapes compute more. Refuted at 64 if 17 layers' three-seed mean
  is above the reference's by more than 0.019 and 7 layers do no worse
  than the reference; refuted as a large idea if 17 layers gain less
  than 0.022 at every rate. Whatever comes, the three depths give the
  loss along the depth at a fixed footprint, a relation for setting a
  model's shape without training it.
- **How the large ideas are chosen, corrected (2026-12-05).** Trials 21,
  22 and 23 came from 2024 papers (MoE++, Differential Transformer,
  Mixture-of-Depths), while the model already carries newer work on the
  same parts: its attention is HySparse's (arXiv 2602.03560) and
  HySparse2's (arXiv 2609.26368), sparse layers that reuse the exact
  layer's choice of tokens and its values, and a second half whose keys
  and values come from the first half's output. Differential attention
  answers the noise of a full softmax over every token, which sparse
  layers reading a chosen 1,024 already cut. From here the large ideas
  come from the newest sources first, and an older idea runs only when
  no newer work on the same part is already in the model. The queue
  runs trials 24 (MoRE, 2026) and 25 (depth, 2026) before 21 to 23,
  which stay queued for the knowledge they give.
- **A loop whose passes decay** (*Loopback Transformer*, 2026, arXiv
  2611.07226: a pass after the first starts from the loop's input plus a
  quarter of the pass's change, with no parameter; from 374M to 3B it
  beats a standard model of the same executed depth with 40 to 75% of
  its parameters, nothing clear at 191M; with 8 passes at inference the
  loss rises 0.060 against 0.454 for a plain loop). Trial 26. The model
  already has the rule (`loop_decay`); trial 10 dropped it because a
  size table cannot leave a cell empty, and a decay of 1 now means no
  decay (h0 + 1 (out - h0) is out), so every other row writes 1 and
  stays as it was. Same footprint as the reference; 1.82 times its
  training compute for one loop, about 3.5 times for three, which the
  cost-adjusted score pays.
  - `64-loop1-decay-lr3.2e-2`: one loop, decay 0.25, seeds 195936478,
    1, 2 (`cobaye-0185` to `0187`).
  - `64-loop1-lr3.2e-2` at seed 195936478 again (`0188`): the plain
    loop with END, its control (`0063` ran before END).
  - `64-loop3-decay-lr3.2e-2` (`0189`): three loops, where the decay
    should matter most.
  Predicted: written -0.01 to -0.04 for one decayed loop against the
  reference, and below the plain loop by at least 0.01; three decayed
  loops below one. Refuted at 64 if the decayed loop does no better than
  the plain one; refuted as a large idea if it gains less than 0.022
  against the reference. The bits per byte judge it at equal parameters,
  the cost-adjusted score at equal compute: the paper wins on the first
  and not always on the second.
- **Learning from the tokens that teach.** The loss weighs every token
  alike, though many are already known or unlearnable noise. Training on
  the tokens whose loss stands above a reference's (*Rho-1*, Lin et al.,
  2024, arXiv 2404.07965), with the model's own averaged weights as the
  reference so that no other model is needed. Share: 0.1 to 0.4; refuted
  if the hand-written texts lose while the held-out part wins.
  Set aside before any trial, by reasoning: Rho-1's selection works
  because its reference was trained on text chosen for its quality, so
  the excess loss marks the tokens that text teaches. The model's own
  averaged weights follow the model within a few hundred updates, so
  their excess loss is mostly noise, and it costs one more forward pass
  per update (about a third more compute). It comes back only with a
  reference trained on the hand-written kind of text, which needs a
  corpus choice from the user.
- **A model that reads its context twice.** Attention reads each earlier
  token once, through one layer's keys; the loop already in the model
  runs layers again on the same tokens. Untried here at a fixed
  footprint with Attention Residuals. Share: unknown; the loop's first
  trial (`0063`) lost 0.009 at one seed, inside noise.

## Where the model is short (2026-12-05)

The large ideas start from here: what a size step buys, split token by
token, shows where a small model's capacity is short. The references at
64 (`0032`, `0034`, `0035`) and at 96 (`0036`, `0082`, `0083`), before
END, each pair's mean over three seeds, on the 688,490 tokens of the
hand-written texts in nine languages, each text from its start (END)
over at most 1,023 tokens; losses in nats per token, 4.685 at 64 and
4.243 at 96.

- **Size buys the rest of a word, not the next word.** Tokens inside a
  word (not starting with a space or a line break) are 59% of the
  tokens and take 71% of the gain, 0.534 nats each; the tokens that
  start a word hold 49% of the loss and take 29% of the gain, 0.308
  each. Completing a word is lexical memory, which grows with the
  parameters; choosing the next word grows far less.
- **Copying from the context stays costly and size barely helps.** A
  token whose pair with the token before it already appeared earlier in
  the text costs 2.057 nats at 64 and 1.830 at 96, a gain of 0.227,
  under half the 0.556 of tokens never seen before. Whether the context
  dictates the token is measured next, with three tokens of context.
- **Position is not where it is short.** The gain per token is 0.44 to
  0.46 from position 8 to past 512; the model uses its context no
  worse at 64 than at 96, relative to its start.
- Rarer tokens (ids above 4,096) lose most and gain most (6.121 nats,
  0.514 gain); French gains most of the nine languages (0.596).

- **The context rarely dictates the token, so copying is not where it is
  short.** With three tokens of context, a token the earlier text
  dictates (the same three tokens always followed by it) is 4.9% of the
  tokens and 0.7% of the loss at 64, 0.632 nats at 64 and 0.508 at 96;
  a token whose context appeared earlier followed by another token is
  5.4% and 6.4% of the loss; tokens whose context never appeared are
  88.6% of the tokens and 92.4% of the loss, 4.884 nats at 64 and 4.421
  at 96. What is short is knowledge held in the weights, not reading
  the context.
- **Removing a part, one at a time** (mean loss on the same texts, in
  nats; `0032` at 64, 4.718; `0036` at 96, 4.246). Window attention
  costs most at both sizes (+2.73, +2.51); the shared experts +0.93 and
  +1.18; the routed experts +0.34 and +0.45, under half the shared
  experts though they hold most of the expert parameters. Exact
  attention matters less at 96 (+0.56 to +0.17) and sparse attention
  more (+0.59 to +1.16): at 96 the sparse layers do the long reading.
  At 64 the first three layers carry most (+1.50, +1.40, +0.85 removed
  whole); at 96 the weight spreads to the later layers. The routed
  experts, the model's held memory, earn little for what they hold.

Both point to lexical memory held cheaply: an n-gram table (Engram) or
routed experts that earn more per parameter they hold.

## Sorting at 96 on half its tokens (trial 27, 2026-12-05)

From the user's correction: trials are sorted at one seed at 96 trained
on half its tokens (`96h-*`, about a quarter of an hour each), and
judged against the reference curve with `scripts/verdict.py`, which
needs the 96 reference at half and at full length (`96h` and `0197`)
and 64 (`0191`). No footprint cap: a trial that grows pays for it on
the curve. A tenth of a size step is 0.022 bits per byte.

Predictions, each a gain under the curve at 96h, one seed:

- `96h-engram` (an Engram table of 5,003 rows at layer 2): the tokens
  inside a word gain, +0.03 to +0.06; refuted if under +0.01. The
  table's rows cost held parameters, so the curve charges it 0.08 of a
  footprint doubling.
- `96h-latent96` (routed experts work at the full width): +0.01 to
  +0.03, if the routed experts are short of width rather than of use;
  refuted if it falls on the curve.
- `96h-deep17` (17 layers at the same width): +0.02, from the later
  layers taking weight at 96; refuted under +0.005.
- `96h-loop1-decay` (one decaying loop, 1.66 times the compute): it
  must gain past 0.07 to beat the curve's compute slope; predicted to
  fall under it.
- `96h-pool2` and `96h-vres`: on the curve within 0.02.

Queued behind them, written before any of them ran:

- `96h-engram-big` (50,021 rows, 1.8 times the footprint): if lexical
  memory is what is short, ten times the rows gain more than the 5,003
  table, past the 0.08 the curve charges; refuted if it gains no more.
- `96h-engram-l1` (the table at layer 1): within 0.01 of layer 2.
- `96h-e16w96` (16 routed experts twice as wide, the same held
  parameters): if the routed experts earn little because each is too
  narrow, +0.01 to +0.02; refuted on the curve.
- `96h` at seed 1: the spread at this size and length, which the
  verdict needs.

`0191` (64, half the windows on END) reads 2.3054 bits per byte on the
written texts, between `0032` without END (2.3151) and `0138` with END
always (2.2832), one seed each.

Trial 27, first reading (one seed, before the curve): `0200` (96h)
reads 2.1910 bits per byte on the written texts and 1.4711 on the
held-out part; `0201` (Engram, 5,003 rows) 2.1741 and 1.4555, gains of
0.017 and 0.016 for 1.12 times the footprint. Under the predicted 0.03,
above the 0.01 that refutes it: not shown yet. Its gain falls where the
mechanism says: tokens inside a word are 59% of the tokens and take
79% of the gain (0.053 nats each, 0.021 for tokens that start a word).
The table does hold lexical memory; whether more rows buy more is
`0208`'s question.

`0211` (the word so far, one seed): 2.1710 on the written texts and
1.4476 on the held-out part, against `0201`'s 2.1741 and 1.4555: +0.003
and +0.008. On the written texts that is under the +0.004 that refutes
the prediction; on the held-out part it holds. Its gain over `0200` is
0.064 nats per token inside a word (`0201`: 0.053) and 0.025 at a word
start (0.021): the word gram adds where it was meant to, a little. Not
shown at one seed; it gets a second seed only if `0208` or the head's
trials do not take the lead.

Trial 28, the word so far (an idea of ours, from the measures above):
Engram's N-grams are the last two or three tokens whatever they are, so
a token inside a long word is read through its last pieces only, and
across a word start the table mixes two words. `engram_word` adds one
more gram per hash head: the tokens since the last that starts a word
(its text begins with whitespace), at most six. `96h-engram-word` is
`96h-engram` with it, 8 more tables of the same size. Predicted: the
tokens inside a word gain 0.01 to 0.02 nats more than with `0201`'s
table, written-text gain +0.008 to +0.015 over `0201`; refuted if under
+0.004, which at one seed reads as no effect, so it gets a second seed
if it lands between.

`0202` (routed experts at the full width, 1.26 times the footprint)
reads 2.1848 on the written texts and 1.4646 on the held-out part, a
gain of 0.006 and 0.007 over `0200`: on or above the curve once its
footprint is paid, so the routed experts are not short of width. Left.

Engram's follow-ups, queued before `0211` and `0208` end, each against
`0201`:

- `96h-engram-o4` (N-grams up to 4, 24 tables instead of 16): the
  longer gram reaches further into a word; +0.005 to +0.01.
- `96h-engram-2layers` (a second table at layer 6): if the later layers
  also read memory, +0.005; refuted on the curve.
- `96h-engram-word-big` (the word gram with 50,021 rows): only worth
  its 1.8 times the footprint if `0208` shows that rows buy memory.

## The softmax bottleneck (trial 29, 2026-12-05)

At width 96 and 16,384 tokens, the matrix of log-probabilities over
contexts has rank at most 97. Published work puts the point where a
head's rank starts to cost quality near 1,000 (*Why do small language
models underperform?*, 2024, arXiv 2404.07647), and finds the head also
throws away 95 to 99% of the gradient's norm at low rank (*Lost in
Backpropagation*, 2026, arXiv 2603.10145). If the rank binds here, it
binds most on sharp, context-specific distributions, such as the end of
a word already started: what a size step buys (64 to 96 raises the rank
from 65 to 97). A model of width 1,024 or more with this vocabulary is
far less bound, so this limit is one the cobaye has and large models
lack: it may mask or inflate every trial's effect here.

Measured first, without training a model: on the frozen `0200` and
`0032`, a linear head of the same rank retrained on their hidden
states (the control) against a nonlinear head of rank up to 1,120,
trained the same way on the depot texts, both read on the written
texts. Predicted: the nonlinear head beats the control by 0.05 nats or
more at 96 and more at 64; refuted if under 0.02.

`96h-sigsoft` (z + log σ(z) on the scores, no parameter) lifts the rank
past the width at no cost. Predicted +0.01 to +0.03 on the written
texts if the rank binds; on the reference within 0.01 otherwise.

The family Pocket (`data/orders/pocket.json`), models meant for use,
has widths 64 to 256 with the same vocabulary of 16,384: every size of
it sits under the rank where published work finds the head costs
quality, so an answer here serves those models directly, and the family
`coherent` at 512 in part.

Question for the user: if the rank binds, should the cobaye family get
a head of high rank, so that its trials measure what large models
would gain rather than what a narrow head allows?

`96h-mos4` (a mixture of 4 softmaxes sharing the table of rows,
`head_facets`, arXiv 1711.03953): log-probabilities of rank up to 4
times the width, for 37,632 more parameters and about twice the head's
compute. Predicted +0.03 or more on the written texts if the rank
binds, which must also clear the curve's charge for the compute;
refuted under +0.01.

An idea of ours that joins the two limits measured: a head that reads
memory. Engram's rows are added to a layer's input, so whatever they
hold must pass through the hidden state of width D to reach the scores,
and through a head of rank D + 1. A second, low-rank head fed by the
lookup itself, scores = W h + W₂ g(e) with e the gram rows and W₂ a
table of V × r, adds up to r to the rank where the memory says the
token is (the end of a word), for V × r held parameters and no
attention or layer compute. Hypothesis: if `0216` or the head probe
shows the rank binds and Engram's gain lies inside words, this head
gains more inside words than Engram at layer 2 alone. Built only once
the probe answers.

Built while the probe ran (`memory_head`, engram.MemoryHead): its own
tables of 5,003 rows with the word gram, a code of rank 32 and a W₂ of
32 × 16,384 that starts at zero. `96h-memhead32`: 1.20 times the
reference's footprint and 1.06 times its compute, with no Engram in the
layers, so it is read against `0201` (Engram at layer 2, 1.12 times the
footprint) as well as `0200`. Predicted: inside a word it gains at least
as much as `0201` (0.053 nats), and on the written texts +0.02 or more
over `0200`; refuted if under `0201`'s +0.017.

How the head probe will be read. The nonlinear head holds 16.8M
parameters and trains on about 5M tokens of depot texts, so it can learn
those texts by heart; it is read on the written texts, which it never
saw. A gain over the control therefore shows the rank binds; no gain
says little, since overfitting could hide it, and then `0216` (whose
facets add 37,632 parameters only) decides. If the rank binds:

- the gain inside words against at word starts says whether the rank
  is what a size step buys inside words, or a cost spread over all
  tokens;
- a gain larger at 64 than at 96 says the cost falls as the width
  grows, as the rank argument predicts, and gives its rate;
- the Pocket sizes (64 to 256) carry the cost with them, so the answer
  becomes a candidate for those models, and the cobaye's other trials
  are read knowing that part of what a size step buys is rank.

The probe as first run read nothing: trained on the depot texts and
read on the written ones, even the retrained linear head lost (4.3795
against the original 4.2880 nats at 96), and the nonlinear head, its
trained head left free at a rate of 1e-3, broke (6.28). It runs again
read on a held-out tenth of the same texts, the trained head frozen,
at 3e-4.
Run again so, it still reads nothing: on the held-out tenth (484,859
tokens), the original head 5.2371 nats at 96h and 5.5351 at 64, the
retrained linear head 5.3598 and 5.6767, the nonlinear head 6.1464 and
6.9787. Every retrained head loses, the large one most: 4.4M tokens
are too few to train a head of 16.8M parameters, which learns the
training texts by heart. Left: a probe of the head needs the training
corpus, and `0216` answers the question by training instead.

Effective ranks (the exponential of the entropy of the normalized
singular values), on 18 written texts of up to 512 tokens: the head
uses 60.1 of 64 dimensions at 64, 90.4 of 96 at 96 and 90.5 at 96h; the
final hidden states 51.6, 78.4 and 77.6; the centred log-probabilities
45.3, 67.4 and 66.1. The head leaves almost no dimension unused, which a
head with rank to spare would: consistent with a saturated head, not a
proof of it.

`0215` (sigsoftmax), validation loss against `0200` at the same
updates: +0.027 at 96, +0.018 to +0.054 up to 512, +0.013 at 656. The
cheapest lift of the rank does not help so far.
Its result, one seed: 2.1859 on the written texts and 1.4777 on the
held-out part, against `0200`'s 2.1910 and 1.4711: -0.005 and +0.007,
both inside the noise, and its 0.009 nats per token are spread evenly
over tokens inside a word and at a word start. Refuted as an answer at
this size: a lift of the rank that costs nothing does nothing here.
`0216` (four facets) says whether a real rank lift does.

Withdrawn (the rank does not bind, see `0220`). Question for the user: the other answer published to the bottleneck
is a smaller vocabulary (the rank needed grows with it). The vocabulary
belongs to the corpus, which trials leave as it is. If the probe shows
the rank binds, is a trial of the cobaye on a vocabulary of 8,192 (the
same corpus tokenized again) allowed? The work goes on with the heads
meanwhile.

## The routed experts route by the token (2026-12-05)

Why the routed experts earn little for what they hold: on `0200` (96h),
over 180 written texts, the share of the first chosen expert's entropy
that the token id alone explains (mutual information over entropy; the
same estimate with the experts shuffled against the tokens gives 11%,
the floor rare tokens make it read): 93% at layer 4, 75 to 81% at
layers 5, 8, 9, 10 and 11, 76% at layer 8, and 53% at layer 7, the
second exact layer. The routers use 3.3 to 4.7 bits of the 5 that 32
experts allow. So at this size the routed experts act mostly as a
memory keyed by the current token, a unigram memory computed by matrix
products, while Engram's tables hold bigrams and trigrams for one read
each. This agrees with *Mixture of Parrots* (experts add memorization
more than reasoning).

Hypothesis: the held parameters of the routed experts would do more as
tables keyed by longer contexts, or routing would do more if what it
reads were less lexical. A trial: part of the routed experts' held
parameters moved into Engram's rows at equal footprint, against `0201`.

`96h-e16-engram10k`: 16 routed experts instead of 32 and Engram's tables
at 10,007 rows instead of 5,003, the footprint of `0201` within 0.2%.
Predicted: on or under `0201` by 0.005 or more on the written texts, the
gain inside words larger than `0201`'s 0.053 nats; refuted if it loses
0.01 or more to `0201`, which would mean the routed experts hold more
than a token-keyed memory.

An idea of ours from the same measure: if the routers choose by the
token because the hidden state is still mostly the token's embedding,
a router that reads its input less the token's normalized embedding
(`context_routing`, a learned scale per dimension) chooses on what the
context added. `96h-ctxroute`: D more parameters per routed layer.
Predicted: the token id explains under half the routers' entropy, and
the written texts gain +0.01 or more; refuted if it reads on `0200`
within 0.01.

## Tracks not yet tried

From the Notion database "Papiers" and `docs/knowledge`, newest first
where they conflict:

- A frozen vocabulary table (*Embeddings Are Overpriced?*, 2026, arXiv
  2610.22428, abstract only): binary codes drawn from a pre-trained
  table, which loses 0.20 nat. Not a trial here: the codes come from a
  model already trained, and the footprint counts held parameters.

- A logit cap or a z-loss, which may let a rate above 0.032 train (arXiv
  2309.14322 trains 2.4M models up to 0.1 with QK-norm).
- A head width of 64 instead of 128 at widths 64 to 128, where one head
  of 128 is wider than the model.
- Fewer, wider routed experts at the smallest sizes (32 experts of width
  32 at a width of 64).
- More depth, which Attention Residuals make pay again (*DepthBench*,
  arXiv 2609.32534).
- Weight decay above 0.1 for few updates (*Power Lines*, arXiv
  2505.13738; *Frontier Pre-training at Microsoft AI*).
- A vocabulary of about 8,192 instead of 16,384, its freed parameters
  put into width (*Scaling Laws with Vocabulary*, 2024, arXiv
  2407.13623, from width 512 up). Not a trial here: the vocabulary is
  the corpus's, which trials leave as it is; it needs the user's choice.
- A wide stream with narrow middle layers (*Variable-Width Transformers*,
  2026, arXiv 2606.18246: the middle at 30% of the width, the narrowest
  point at 75% of the depth; 22% less compute for the same loss from
  200M). If trial 17's wider shapes win, this keeps the head's rank while
  giving back the middle's parameters.
- Twin embeddings with a gated output (*onóna*, arXiv 2611.10556), and
  sigsoftmax alone at no parameter cost.

## A generated input table is weighed and not run (2026-12-05)

*Leviathan* (2026, arXiv 2601.22040) replaces the input table by a small
network of the token's index written in three base-b digits, keeps a
whole untied head, and gains on one shared table 0.021 nats at 200M,
0.060 at 400M and 0.087 at 1.2B, almost all of it on tokens seen fewer
than 1,000 times. But at 200M it starts behind and crosses the shared
table only near 3B tokens (2.5B at 400M), and it holds a second V·D
table. The cobayes read about 100M tokens and their tables already
outweigh their bodies, so it would be judged before its crossing and
pay a second table: predicted to lose at every cobaye size, not run.
What it says that we can use: a shared table's cost falls on rare
tokens, so a cheaper answer at our scale would add to the shared input
row a composed code of the index rather than replace it. Left open,
behind the queued trials.



The token-keyed routing holds at every size: on 54 texts, 73 to 84% at
64, 75 to 89% at 96 and 76 to 84% at 128 (old reference `0005`),
against 20 to 21% shuffled; the middle layer that reads less at 64 and
96 (50%, 56%) reads 82% at 128. Nothing in it fades as the model grows,
so `0218` and `0219` matter at every judging size.

`0216` (four facets) under way: validation loss 4.1425 at update 384
against `0200`'s 4.1735 (-0.031), where sigsoftmax read 4.1920
(+0.019). A real lift of the head's rank gains early where the free
one lost. Its cost: 115.0 MFLOP per token against 58.2 (the head runs
four times), so it spends twice the reference's compute, the compute of
`0197` (96 on all its tokens), which is its control at equal FLOPs on
the curve. Its wall time is 15 times the reference's (3,296 s against
220 s at update 384): the facets leave the fused head and loss for
checkpointed chunks of 4,096 tokens in FP32, which sigsoftmax already
paid 2.5 times for. A fused kernel for the facets is worth writing only
if `0216` lands under the curve.

The facets' loss is now fused (commit 7307195868): the kernel gives each
facet's own loss and gradient, and the mixture only weighs each
facet's row by its share of the target's probability. On 16,384
tokens at width 96, four facets and 16,384 scores, the same loss in 42
ms against 625 and 0.38 GiB at peak against 5.61. `0216` is stopped at
update 384 (it would have held the GPU over two more hours) and runs
again as `0220`, the same order on the fused code; `0216`'s early
reading stands as the sort. The memory head's scores join the fused
kernel too (commit 372fa4e835): the hidden state and the code side by
side, read by the two tables side by side, exactly when the head has no
cap and no sigsoftmax; `0217` runs on it.
`0216` did not stop on SIGTERM: from stage 5 on (windows of 2,048
tokens, the layers recomputed 4 windows per pass) it wrote nothing for
20 minutes with the GPU at 0%, so it was killed. Whether the unfused
facets hung or only crawled on the host is not known; the fused path
leaves that stage's memory far lower, which `0220` shows.
`0220` on the fused path: update 192 at 236 s against 1,844 s for
`0216`, about 2.3 times the reference's time for twice its FLOPs, and
the same validation loss as the unfused run (5.8202 against 5.8089 at
update 96, 4.9449 against 4.9363 at 192).

`96h-mos2`, written before `0220` ends and run only if `0220` lands
under the curve: two facets, 77.2 MFLOP per token against 115.0 for
four and 58.2 for one. If the rank is what binds, the first facet added
does most of the work (the rank goes from 97 to about 194, already past
what four facets of width 96 add per facet): predicted to keep at
least two thirds of `0220`'s gain under the curve for a third of its
extra compute. Refuted if its gain under the curve is under half of
`0220`'s, which would make the gain follow the compute spent in the
head rather than the rank.

`0220` (four facets, fused), one seed: 1.4652 on the held-out part and
2.1947 on the written texts, against `0200`'s 1.4711 and 2.1910:
-0.006 and +0.004, both in the noise, for twice the FLOPs. Its lead in
validation loss (-0.031 at update 384) closed by the end; its 0.005
nats per token over the written texts are all at word starts, inside
words it loses 0.003. Refuted: the head's rank does not bind the final
loss of the cobaye at 96h, so the softmax bottleneck is not where the
small cobayes lose. `96h-mos2` is not run. The memory head (`0217`)
still runs: it adds a memory of the last tokens to the scores, which
is more than a rank. Written in
`docs/knowledge/width-and-vocabulary.md`. The question to the user
about a smaller vocabulary loses its reason and is withdrawn.

## A memory read by meaning in place of half the experts (2026-12-05)

The measured limit: the routed experts act as a memory keyed by the
token, computed by three matrix products per expert, and Engram's
tables are keyed by the last tokens' ids; nothing in the cobaye keeps
a memory keyed by what the context means, where 92% of the loss sits
(contexts that do not dictate the token). *Memory Layers at Scale*
(2024, arXiv 2412.09764) finds a memory of product keys beats routed
experts at equal compute and parameters. `key_memory.KeyMemory`: 4
heads, each scoring two halves of a query against 100 half-keys,
reading the 16 best of 10,000 rows of width 96, gated by SiLU, its
output starting at zero; at layer 6, in the experts sublayer beside the
experts. `96h-e16-keymem10k`: 16 routed experts instead of 32 and that
memory, footprint 0.996 of `0200`'s, 58.7 MFLOP per token against 58.2.
Against `0200`. Predicted: -0.01 or better on the written texts, the
gain mostly on tokens starting a word (Engram's falls inside words),
so the two should add. Refuted if it reads +0.01 or worse, which would
say that at this size a memory read by meaning does no better than the
experts it replaces.

`0217` (memory head, rank 32, word gram), one seed: 1.4458 on the
held-out part and 2.1714 on the written texts, against `0200`'s 1.4711
and 2.1910 (-0.025, -0.020), footprint 5.58M against 4.67M, 61.4 MFLOP
per token against 58.2. Its 0.049 nats per token fall 86% inside words.
It lands where `0211` (Engram with the word gram at layer 2: 1.4476,
2.1710, footprint 5.47M) lands: the same N-gram memory read at the
output instead of in a layer does the same, so the prediction that the
output's rank would add to it is refuted with `0220`. Whether either
pays its 17 to 20% of footprint waits on the curve, so `0197` moves up
the queue to run next.

`0218` (16 experts, Engram at 10,007 rows, `0201`'s footprint), one
seed: 1.4507 held-out and 2.1809 written, against `0201`'s 1.4555 and
2.1741: -0.005 and +0.007, both in the noise. Neither the predicted
gain (-0.005 or better on the written texts) nor the refutation (+0.01
or worse). Its gain inside words over `0200` is 0.047 nats against
`0201`'s 0.053 with half the rows: doubling the rows did not raise it,
and the experts given up cost about what the rows brought. At this
size a parameter moved from the routed experts to Engram's rows is
worth about the same; token-keyed routing does not make the experts
worse than a table. Engram's rows past 5,003 add little (the published
gain grows with the logarithm of the rows), which `0208` (50,021 rows)
measures directly.

## The night of 2026-12-05 (written before any of them ran)

Each against its control at the same seed, one seed unless said; a gap
under 0.01 bits per byte is noise until more seeds.

- **Seeds of the best candidate.** `96h-engram-word` at seeds 1 and 2,
  with `0200`'s order at seeds 1 (`0207`) and 2: whether its -0.020 on
  the written texts holds. Predicted: -0.015 to -0.025 at each seed.
- **Engram's tables at another rate** (`table_lr_factor`, 5 by default,
  never tried): 1.6 and 16 against `0211`. A row is read by few tokens,
  so its updates are rare; predicted: 16 gains 0.005 or more, 1.6 loses
  as much. Refuted if both land within 0.005 of `0211`.
- **Combinations with the word gram.** Context routing with it, against
  `0211`: predicted to add `0219`'s effect, whatever it is, within
  0.005. The key memory with it (16 experts), against `0211` at equal
  footprint: predicted -0.01, since the two memories key different
  things (the last tokens, the context's meaning). Refuted if it reads
  +0.005 or worse.
- **Where and how large the key memory is.** At layer 3 instead of 6,
  against `0221`: predicted within 0.005 (the published layers sit in
  the middle). With all 32 experts (footprint 5.14M), against `0200` and
  on the curve: predicted -0.01 or better. With 8 experts and 16,384
  rows at `0200`'s footprint, against `0221`: if the memory is worth
  more than the experts per parameter, it gains 0.005 more; refuted if
  it loses 0.01 to `0221`.
- **The same three at 64** (ctxroute, engram word, key memory with 16
  experts and 6,400 rows at the reference's footprint), against `0191`
  (64, END first): each gain predicted the same sign as at 96h and at
  least half its size, which says how it moves with the width.

The key memory's values and half-keys take the tables' role in the
optimizer, so they move at `table_lr_factor` (5) times the rate.

## The curve (2026-12-05, `0197` in)

References: `0191` (64, 2.3054), `0197` (96 on all its tokens, 2.0746)
and `0200` (96 on half, 2.1910); three points for three coefficients,
so the fit is exact and carries no error of its own. Doubling the
tokens at 96 gains 0.116 bits per byte on the written texts; the size
step 64 to 96 is 0.231. Gains under the curve, one seed each: Engram
(`0201`) 0.009, with the word gram (`0211`) 0.009, memory head
(`0217`) 0.003, half the experts into Engram (`0218`) 0.002,
sigsoftmax (`0215`) 0.005, four facets (`0220`) -0.067 (its doubled
FLOPs would have bought 0.116). Every one is under a tenth of a step
(0.023): tweaks at best. Engram's raw 0.020 is mostly the 17% of
footprint it adds. So the night's queue puts the trials at an equal
footprint first (key memory variants and the 64 runs), and Engram's
seeds and rates last.

`0219` (context routing), one seed: 1.4701 held-out and 2.1852 written
against `0200`'s 1.4711 and 2.1910 (-0.001, -0.006), at the same
footprint and FLOPs: within the noise, so the prediction (-0.01 or
better) is refuted. Whether its routers stopped choosing by the token
is measured next, to tell a routing that changed and did not help from
one that did not change.

`0221` (key memory) trains at 129 s for 192 updates against about 104
s for `0200`, its validation loss 5.1621 there against 5.2821.
Measured on `0219` (54 written texts): the token id explains 87 to 99%
of the first chosen expert's entropy in every routed layer (99% at
layer 6), against 53 to 93% in `0200`, with the routers spread wider
(4.5 to 4.9 bits of 5, against 3.3 to 4.7). Taking the token's
embedding out of what the router reads made the routing more lexical,
not less: the hidden state carries the token's identity beyond its
embedding, and training drives the experts toward token-keyed memory
whatever the router reads. The hypothesis that the routing is lexical
because the input is still mostly the embedding is refuted.

`0221` (key memory, 16 experts, `0200`'s footprint), one seed: 1.4838
held-out and 2.2020 written against 1.4711 and 2.1910 (+0.013,
+0.011): refuted at the threshold written. It loses on both kinds of
token (0.017 nats inside words, 0.026 at word starts), and its early
lead (-0.12 at update 192) closed, as the four facets' did. Two
readings: half the experts were worth more than 10,000 rows, or the
memory learns badly with its values and half-keys at 5 times the rate
(the tables' role). `0229` (the memory beside all 32 experts) tells the
first; `96h-keymem10k-tlr1` (the same at the base rate, `0235`)
tells the second, against `0229`. Predicted: `0229` lands under `0200`
by 0.005 or more on the written texts; `0235` beats `0229` by 0.005 or
more. Both run first in the night.

`0212` (Engram up to 4-grams, footprint 5.47M as `0211`), one seed:
1.4527 held-out and 2.1721 written, against `0211`'s 1.4476 and 2.1710
and `0201`'s 1.4555 and 2.1741: the 4-gram does what the word gram
does, within the noise, and both stay a tweak on the curve (about
0.009 under it). Engram's gram choice is settled at this size.

`0229` (key memory beside all 32 experts, footprint 5.14M), one seed:
1.4733 held-out and 2.1827 written against `0200`'s 1.4711 and 2.1910
(+0.002, -0.008): within the noise, and a tweak on the curve. The
prediction (-0.005 or better on the written texts) holds on the
written texts alone and not on the held-out part. So the memory adds
almost nothing even when nothing is taken from the experts: `0221`
lost because the memory is worth less than the experts it replaced,
and what it adds alone is near zero at 10,000 rows. `0235` (the same at
the base rate) says whether its rate held it back.

## The night of 2026-12-05, as it went

The queue ran `0235`, then stalled at 00:20 for eleven hours: the
early-stop watcher sent SIGTERM to `0213` (Engram at layers 2 and 6),
whose validation loss read 3.9065 at update 656 against `0200`'s 3.7563
(+0.150), and the run never exited, waiting on a lock with the GPU idle,
without writing the runner's "SIGTERM: stopping" line. `0216` hung the
same way after a SIGTERM. Both times the signal went to uv and to its
Python child at once. The runner's handler should stop at the end of
the update, and a second signal should kill at once; neither happened.
Cause unknown (no stack: ptrace is refused there). A bug outside the
trials, reported to the user. The watcher now kills the Python process
with SIGKILL, and kills any training whose log stays silent 20
minutes.

`0235` (key memory beside all 32 experts, at the base rate instead of
5 times), one seed: 1.4657 held-out and 2.1811 written, against
`0229`'s 1.4733 and 2.1827 (-0.008, -0.002), and `0200`'s 1.4711 and
2.1910. The prediction (beats `0229` by 0.005) holds on the held-out
part only; both within the noise. The memory stays a tweak at any rate
tried: at 10,000 rows of width 96 it holds about 1M numbers, and the
cobaye at 107M tokens does not fill it.

## Architecture tracks chosen with the user (2026-12-06)

The user chose four tracks, all on the architecture: the layout of the
layers, an input that knows each token's spelling, a head that shares
it, and recurrent layers in place of window layers. The low-value
trials left from the night are dropped (`0227`, `0228`, `0231`, Engram's
rates and seeds).

**Layout.** Window attention weighs most in the ablations (+2.73 nats
removed at 64, +2.51 at 96) and the second half's exact layer least
(layer 6, +0.02 at 64, +0.06 at 96), while the sparse layers weigh
+0.59 at 64 and +1.16 at 96. At 11 layers, more depth to local
attention: `96h-w3s3` (W W W E W W W E S S S, footprint +1%) and
`96h-w4s1` (four windows on each side, one sparse layer, +2%). Predicted:
`w3s3` -0.01 on the written texts, `w4s1` about the same or worse
(the sparse layers' long reach weighs more at 96 than at 64). Refuted
if both read +0.01 or worse, which would say the reference's balance of
local and long reach is already right at 96.

**Spelling.** Every capacity added so far leads early and ends where
the reference ends, while doubling the tokens gains 0.116: the cobaye
is limited by what it sees. A token's row learns only where that token
appears; Engram's gain falls inside words, where the pieces of a word
must be composed. `spelling.Spelling` adds to a token's row the mean of
the rows of its hashed byte n-grams (1 to 3, with start and end marks,
4,096 shared rows of width 96, starting at zero), so tokens that share
letters share what they learn, as fastText does for words.
`96h-spell-input` adds it to what the layers read; `96h-spell-both`
adds it to the one shared table, so the output head's rows are spelled
too. Footprint 4.82M (+3.3%), the same FLOPs. Predicted: `input` -0.01
or better on the written texts, the gain largest on rare tokens and
inside words; `both` better than `input` by 0.005 (the head is where
rare tokens are hardest to predict). Refuted if `input` reads within
0.005 of `0200`, which would say a row per token already learns as
fast as shared spellings at 107M tokens.

**Moved to size 96 (2026-12-06).** The user asked for runs that read
more tokens: the cobaye 96h reads about 23 tokens per parameter, near
Chinchilla's ratio, while the models WPT aims at read 100 or more, so a
change that adds capacity may only show once the model reads more. The
user chose twice the tokens; unique tokens are worth at least repeated
ones (*Scaling Data-Constrained Language Models*, 2023, arXiv
2305.16264), and size 96 is 96h on twice its tokens, with its reference
`0197` (2.0746 written) on the curve. So the layout and spelling trials
run at 96 instead of 96h (`0240` to `0243`), with the same predictions
against `0197`, and the 96h ones (`0236` to `0239`) are dropped. The
added-memory track (Engram, key memory, memory head) is closed by the
rule of breadth: its waiting trials (`0208`, `0210`, `0214`, `0233`,
`0234`) are dropped. Open: whether the memories that tied at 96h pull
ahead at 96, which `0197` against `0201`-like rows at 96 would show.

## Where the cobaye's data term meets its size term (2026-12-06)

The ratio of tokens per parameter decides which term of the loss a trial
can move: near 20 the data term weighs as much as the size term, so a
change that adds capacity meets a model short of tokens, as the added
memories did (ahead early, level at the end), while the models WPT aims
at read 200 to 1,000 tokens per parameter, where the size term dominates
(`docs/knowledge/size-and-tokens.md`). The user wants a cobaye that both
iterates fast and says something of large models, so the ratio is chosen
from our own measure, with a margin for the architecture changes and
seeds that will run on it.

The measure: size 96 at 4 and 8 times 107M tokens (428M and 856M, 92 and
183 tokens per footprint parameter), beside `0200` (107M) and `0197`
(214M), all at seed 195936478. A fit L(D) = E + B/D^β on the four
lengths gives the cobaye's own β and the loss its size tends to.
Predicted, from the Chinchilla refit's β = 0.37: each doubling gains
0.78 of the one before, 0.116, then about 0.090, then about 0.070, on
the hand-written texts. Refuted if the gains fall faster than 0.6 per
doubling (the cobaye is nearer its size's floor than the refit says, and
a short ratio suffices) or slower than 0.9 (the data term weighs more
here, and a longer ratio is needed).

The four lengths read prefixes of the one corpus every cobaye reads
(built at 1,179,648,000 tokens), so `0200` and `0197` keep what they
read. Confound: a prefix holds the snapshot's own mix of the five
shares until a tag set of the build reaches its budget, so a longer
prefix may read another mix; the corpus job's record of each tag set
would say where. Rows `96x4` and `96x8` (428,221,752 and 856,443,504
tokens), runs `0244` and `0245`.

**Recurrent layers in the window layers' place.** Window attention
weighs most in the ablations, and a window layer reads only its last
WINDOW tokens, while the second half's exact layer, the one that reads
everything, weighs least (+0.02 at 64, +0.06 at 96): the long reach the
model has is little used, perhaps because it is too costly to learn
through. A Gated DeltaNet (arXiv 2412.06464, `delta.py`) reads every
earlier token through a decaying matrix per head, with a bias to what is
near from its decay, at a fixed cost per token; the paper's hybrids of it
with attention beat a transformer at 1.3B. `96-delta2` makes layers 2
and 5 Gated DeltaNets and keeps windows at 1 and 4 (footprint 4.72M,
FLOPs 55.9M per token against 58.2M); `96-delta4` makes all four
(4.78M, 53.7M). Predicted: `delta2` -0.01 on the written texts against
`0197`, `delta4` about level (it loses the window's exact recall of
nearby tokens). Refuted if `delta2` reads +0.01 or worse, which would
say a window layer's exact local reading is worth more here than
reaching every token. Both run before the crossing measure (`0246`,
`0247`).

**`0240` (spelling on the input, size 96): refuted.** Written 2.0769
against `0197`'s 2.0746, held-out 1.3569 against 1.3579; under the
curve -0.0044 (it pays for its 3.3% more footprint), one seed. It led
early (validation 5.254 against 5.282 at update 192), then ended level,
as every addition did at 96h. So shared spellings on the input do not
teach rare tokens faster at 214M tokens: a token row learns as fast as
its byte n-grams would. `0243` (the spelled table shared with the head)
still runs: it tests the output side, which this one did not.

**H-Net (learned cuts over bytes): open, deferred.** The user proposed
going further than spelling, to a model that reads bytes and learns its
cuts. Reasoned with the user: the published H-Net passes tokens only
after 30B to 100B bytes, and the cobaye 96 reads 0.73B, so a trial now
would measure the delay, not the idea. It waits for two answers: the
crossing measure (`0244`, `0245`), which sets how long a cobaye can
read, and the DeltaNet trials (`0246`, `0247`), since the cuts need
recurrent layers on the bytes. Written as hypotheses in
`docs/knowledge/learned-chunking.md`.

**`0241` (layout W W W E W W W E S S S, size 96): a tweak.** Written
2.0693 against `0197`'s 2.0746 (-0.0053), held-out 1.3539 against
1.3579; under the curve +0.0042, a fiftieth of a size step, one seed.
Predicted -0.01, not refuted (the refutation needed both layouts at
+0.01 or worse), but below a tenth of a step: moving depth from the
sparse layers to windows changes little at 96. `0242` (four windows a
side, one sparse layer) says whether more of the same moves further.

**`0242` (layout W W W W E W W W W E S, size 96): a tweak; the layout
track is closed.** Written 2.0716 (-0.0030 against `0197`), held-out
1.3546; under the curve +0.0008, one seed. Three sparse layers moved to
windows gave +0.0042, four gave +0.0008: the balance of window and
sparse layers is not where the cobaye is short. By the rule of breadth,
no more layouts; the next part tried is the recurrent layers.

**`0243` (the spelled table shared with the head, size 96): refuted;
the spelling track is closed.** Written 2.0787 against `0197`'s 2.0746
(+0.0041), held-out 1.3553 against 1.3579; under the curve -0.0062, one
seed. Predicted better than `0240` by 0.005, it is worse by 0.0018 on
the written texts. Spelling the output's rows does not help either: at
214M tokens a token's row, on either side, learns what its letters
would give.

**`0246` stopped by the stopper, not by its result.** Its log went
silent for over 20 minutes at stage 8 (windows of 16,384 tokens):
torch.compile unrolled the chunk-to-chunk loop, 256 steps per layer at
that length. Through stage 7 it trained (validation 4.967 against
`0197`'s 5.282 at update 192, 24% slower). The loop now runs outside
compile (8 s to compile at 16,384 tokens on the processor). `0247` was
stopped at its start for the same reason. Both run again as `0248`
(`96-delta2`) and `0249` (`96-delta4`), with the predictions written
above.

**`0244` (size 96 at 4 times 107M tokens): the gains fall faster than
predicted.** Written 2.0192, held-out 1.2981. The doublings gain 0.1164
then 0.0554 on the written texts (ratio 0.48) and 0.1132 then 0.0598 on
the held-out part (0.53), one seed each. Predicted 0.78 per doubling
from the Chinchilla refit; refuted, past its threshold of 0.6. Fitted
on the three lengths, L = E + B/D^β gives β ≈ 1.07 and a floor E ≈
1.969 on the written texts (β ≈ 0.92, E ≈ 1.231 held-out), so at 4
times its tokens the cobaye 96 is already within 0.05 of what its size
can reach on these texts. Doubt: three points fit three numbers
exactly, and the longer runs also read a longer schedule and perhaps
another mix of the corpus; `0245` tests it. Predicted for `0245` (8
times): written 1.993 and held-out 1.267, within 0.01; refuted if
written is under 1.98 or over 2.005.

**`0248` (Gated DeltaNet in layers 2 and 5, size 96): level; refuted.**
It trained to the end: validation loss 3.1896 at update 1632 against
`0197`'s 3.1862 (+0.003), after leading by 0.34 at update 192 (4.944
against 5.282), and level by update 1456 (3.2731 against 3.2722); 24% to
60% slower, the chunks running outside compile. Predicted -0.01 on the
written texts; the validation loss says level, so the prediction is
refuted. It then failed in the sample written after training, which
reads through the generation cache, which refused a DeltaNet's state:
fixed (commit b264a6d502, whole-row reads only), so its bits per byte
were not measured; retraining for them would cost 45 minutes for a
figure the validation loss already gives. As the sources read say
(`docs/knowledge/layer-changes.md`: state-keeping layers mixed with
attention gain from 300M, not below 200M), and as every addition did at
this length, it leads early and ends level. `0249` (four layers) was
stopped: the same hypothesis, stronger, and it would have failed in the
same place. The DeltaNet track waits, with Engram and the word gram,
for a cobaye that reads enough tokens for capacity to show (`0245`).

**`0245` (size 96 at 8 times 107M tokens): refuted; the gains do not
shrink.** Written 1.9638, held-out 1.2360, 93 minutes. Predicted 1.993,
refuted under 1.98: the floor of 1.969 fitted on three lengths is
passed. From 214M to 428M to 856M tokens each doubling gains 0.0554
then 0.0554 written, 0.0598 then 0.0621 held-out: the data term does not
fade at 183 tokens per footprint. The larger gain from 107M to 214M
(0.1164) is the step from a run too short for its schedule, a reading
not tested. What it means for the cobaye: no crossing is found below 8
times, so the length cannot be set from a crossing; at every length up
to 183 tokens per footprint, more tokens still gain about a quarter of
the size step from 64 to 96 per doubling, and a change that helps the
model use its data shows as much as one that adds capacity. A length
is then a choice of time against how much a capacity change can show;
proposed to the user (4 times, 51 minutes a trial, and the three changes
that led early and ended level, Engram, the word gram and DeltaNet,
retried there against `0244`).

## Judging by the ceiling (2026-12-06)

**Why.** At 46 tokens per footprint the cobaye 96 is far from what its
size can reach: one doubling of its tokens gains 0.055 to 0.116, a
quarter to a half of the size step from 64 to 96, so a small change in
what and how much it reads moves it more than most changes to the model,
and every change that added capacity led early and ended level. The
user asked for a measure where a gain stands for the architecture
itself, and chose what to aim at: **a lower ceiling**, the loss a size
reaches with endless data, E + A/N^α in the law L = E + A/N^α + B/D^β.
A change that only learns faster lowers B or raises β; its gain fades
as the tokens grow, so it helps a large model little, since a large
model reads its data term nearly away (`docs/knowledge/size-and-tokens.md`,
"How far past the best ratio").

**How.** Three parts, the first two queued on 2026-12-06 at commit
e91404cf66 (rows added with a column `steps.1.settings.readings`, 1 but
for `96x16`, which reads its 856M tokens twice: a family's corpus is the
largest size's, so a size past 856M would have asked for a new corpus):

1. **Sorting at 4 times** (`96x4`, 428M tokens, 92 per footprint, 51
   minutes), against `0244`, with the noise measured there: `0253` and
   `0254`, `0244` at seeds 1 and 2. The three changes that led early,
   `0250` Engram, `0251` the word gram, `0252` DeltaNet in layers 2 and
   5, run first.
2. **The map of the ceiling**: `0255` size 128 at 338M, `0256` and
   `0257` size 64 at 2 and 4 times 106M, `0258` 128 at 676M, `0259` 96
   at 1.71B (16 times 107M, the corpus read twice). With `0191`,
   `0200`, `0197`, `0244` and `0245`, ten runs over three sizes and up
   to five lengths, enough to fit the four numbers of the law and give
   each size's ceiling. Ordered so the longest runs last; the queue
   ends near 06:30 at the GPU's measured speeds, with 128's guessed
   from its compute.
3. **Judging in two steps**: a change that sorts well at 4 times runs
   at 8 and 16 times. Its gain holds as the tokens grow if it lowers the
   ceiling, and fades if it only learns faster. Only the first is kept.

**Predictions**, one seed each:
- `0253`, `0254`: written within 0.012 of `0244` (2.0192), so a
  deviation of one run between 0.003 and 0.012 (0.006 at 96 on 214M,
  0.0125 at 64 at this rate). Refuted past 0.02.
- `0250`, `0251`, `0252` at 4 times: if they only learn faster, each
  within the noise of `0244`, that is within twice the deviation of
  `0253` and `0254`; a gain under the curve past that shows them
  lowering the ceiling. No direction is predicted: this run asks which.
- `0259` (16 times): written 1.91 ± 0.015 if the doublings keep gaining
  0.055; over 1.935 says the gains start to fade, or that reading the
  corpus a second time costs, which `0259` alone cannot separate.
- `0255` (128 at 338M): written 1.96 ± 0.03; `0258` (676M) 0.05 to 0.10
  lower. `0256`, `0257` (64 at 2 and 4 times): 2.20 ± 0.03 and 2.14 ±
  0.03, gaining less at each doubling than 96 does if the ceiling is
  nearer at 64.

**`0250` (Engram at 4 times): raw gain 0.014, not yet judged.** Written
2.0054, held-out 1.2820, against `0244`'s 2.0192 and 1.2981: -0.0138 and
-0.0161 before any account of its footprint (+17%) and compute. At 1
times (`0201`, 96h) its raw gain was 0.020 written, 0.009 under the
curve. The curve at 4 times needs `0257` (64 at 4 times), and the noise
`0253` and `0254`: judged in the morning.

**`0251` (Engram with the word gram at 4 times): raw gain 0.018, not yet
judged.** Written 2.0008, held-out 1.2738: -0.0184 and -0.0243 against
`0244`, more than Engram alone (`0250`, -0.0138 and -0.0161), same
footprint. At 1 times its gain under the curve was 0.009, as Engram's.
Judged under the curve at 4 times with `0257` and the noise of `0253`
and `0254`.

**A rented RTX 5090 trains the cobaye 96 1.4 times as fast (2026-12-06).**
`cobaye:96-lr3.2e-2` at seed 195936478, as `0197`, on one RTX 5090 of
RunPod's Secure Cloud (1.39 dollars an hour; its Community Cloud had none
left), the manager on the usual training machine and a gpu worker on the
rented one started from the public code: 965 s of training against 1,360
s for `0197`, 673 s against 936 s from update 192 to 1456 (compilation
left out), 1.39 to 1.41 times as fast. Validation loss 3.1975 at update
1632 against 3.1862 (+0.011). The model is small enough that a larger
GPU is not filled; many cheap GPUs at once, one trial each, is where
rented machines would save time. Compiled kernels for that GPU now sit
on the dock, so the next one skips 2 minutes of compiling.

**`0252` (DeltaNet in layers 2 and 5 at 4 times): leads in validation
loss; its bits per byte lost.** Validation loss 3.0176 at update 3264
against `0244`'s 3.0491 (-0.032), where at 2 times it ended level
(+0.003). Engram (`0250`) ends at 3.0070 by the same measure. The run then
failed writing its sample: the generation cache's check of a DeltaNet
state read the GPU inside a CUDA graph's capture (`cudaErrorStreamCaptureUnsupported`),
which the CPU tests do not reach; fixed at 10a2f1709b (a device-side
assertion while capturing), checked on the training machine's GPU: a
DeltaNet model samples 60 tokens through the cache, where the code
before the fix fails the same way. The model was not saved, so `0260`
trains it again at the end of the queue.

**The noise at 4 times (`0253`, `0254`): a deviation of 0.005; the
prediction holds.** `96x4` at seeds 195936478, 1 and 2: written 2.0192,
2.0210, 2.0121 (mean 2.0174, deviation of one run 0.0047), held-out
1.2981, 1.3015, 1.2913 (1.2970, 0.0052). Predicted 0.003 to 0.012:
holds. Not smaller than at 214M tokens (0.006): the length does not
quiet the seeds, so a gap at one seed against the mean of the three
references has a standard error of about 0.0054 written and 0.0060
held-out, and three standard errors are 0.016 and 0.018. Raw gaps
against that mean, before the curve: the word gram (`0251`) -0.0166
written and -0.0232 held-out (3.1 and 3.9 standard errors), Engram
(`0250`) -0.0120 and -0.0150 (2.2 and 2.5). Both add 17% of footprint,
which the curve at 4 times (`0257`) takes off.


## Session of 2026-12-08, evening: the instrument does not repeat, no trial runs

This session starts under the skill as rewritten on main (a result is
said by its regime, not its size). It opened on the negative control the
skill asks for at the start of every session. The control fails, so no
trial ran: every measure below is on the instrument.

**The control, read from runs already made today** (`cobaye-0260` and
`cobaye-0261`, the reference trained twice at one seed at commits of the
same files, both trained): different weights. The record of the cause
was "not found" (`docs/knowledge/run-to-run-spread.md`, Open).

**Question 1: which operation stops repeating.** Rival hypotheses,
written before the measure:

- A, the attention's backward pass: the Triton kernels add the queries'
  gradients by atomic additions whose order the GPU picks (their own
  documentation says so). Predicts: one backward pass on one batch from
  one set of weights, run several times in one process, gives gradients
  that differ in the attention's inputs and everything under them, and
  the same pass with the PyTorch form of the attention repeats.
- B, something outside a pass (the optimizer, the order of the windows,
  the recorded passes): predicts that a single pass repeats in every
  form and that two trainings still part.
- Refutes A alone: the PyTorch form parts as well. Refutes B: trainings
  stopped after their first updates give equal weights wherever single
  passes repeat.

Measure: `runs/hill/probe_repeat.py` on the training machine (not in
git), the saved model of `cobaye-0263`, random tokens, four repeats of
one pass, gradients compared bit for bit; no training.

Result: both hold, each in its own range of window lengths.

- Windows of 128 tokens (1,024 per pass): all 281 gradients repeat, in
  one process and across processes, with the Triton form and with the
  PyTorch form.
- Windows of 256, 512 and 2,048 tokens, Triton form: 153, 3 and 207 of
  281 gradients differ between four repeats, by up to 5e-3 of the
  largest value of a tensor. At 1,024 the four repeats happened to
  agree.
- Windows of 2,048 tokens, PyTorch form: 137 of 281 differ as well, and
  none differ once PyTorch is told to use only operations that repeat
  (`torch.use_deterministic_algorithms`). So the PyTorch form's own sum
  over the chosen rows (`index_add_`) is unordered too.
- Yet two trainings part before update 48, inside the first stage, whose
  windows are 128 tokens long: with compiled passes (train loss 10.1122
  and 10.1126) and without (10.1111 and 10.1120). So a second source
  acts where a single pass repeats: B holds as well.

**Question 2: where the second source is.** Measure: `cobaye:32`
trained twice without compiled passes and stopped after its first
updates (`--stop-after-updates`), the two checkpoints compared tensor by
tensor. Predictions: if the weights already differ after two updates,
the source is in what one update does beyond a pass on random tokens
(the optimizer's step, the real windows, the losses a training pass adds
to the probe's); if they are equal after two updates and differ after
48, it builds up with something that happens between updates, and the
number of updates is cut in two until the first update that differs.

The first try of that measure told nothing: both runs were started at
the branch's own commit, where the dock already held the step
(`cobaye-0263`), and it gave the result back ("step 1 read-text:
reused"), so nothing trained and nothing stopped. They run again as
`cobaye-0267` and `cobaye-0268`, each at a commit of the same files and
another hash (`runs/hill/same-files-commits.txt` on the training
machine), through the queue `runs/hill/queue2.txt`.

**Question 3: the spread of the reference as it trains now.** The
reference changed twice since its spread was measured (the code, and the
machine's system), so the skill asks for the spread again, and every
later trial needs it to know the smallest gap it can show. Measure, in
the same queue: the reference (`cobaye:64`, rate 0.004) at seeds 1 and 2
(`cobaye-0269`, `cobaye-0270`), and a third time at its own seed
(`cobaye-0271`), each with the pretraining battery against
`cobaye-0260`. With `cobaye-0260` and `cobaye-0261` that gives three
runs at one seed and three seeds.

Written before they run:

- Hypothesis: once runs stop repeating, a second run at the same seed
  is one more draw of the same spread as another seed, because training
  amplifies any difference to the whole spread whatever its source.
- Predicted: the deviation of one run on the hand-written texts lies
  between 0.003 and 0.012 bits per byte for the three seeds and for the
  three runs at one seed alike, and between 0.008 and 0.03 on the
  held-out part.
- What each result changes: the deviation over the seeds sets the gap a
  trial must open at this reference (three times √2 times it at one
  seed). If the runs at one seed spread like the seeds, giving a trial
  its reference's seed buys nothing and the negative control can only be
  "the reference against itself stays inside the spread". If they spread
  several times less, the seed is worth keeping.
- Limit known in advance: three runs give a deviation to within a
  factor of about two, so only a ratio above about four between the two
  deviations would show. A smaller ratio is written as not shown.

**Question 4: does the verdict pass its two controls once it knows the
spread.** Earlier today `wpt eval --reference` without the seeds called
the reference's own repeat a trade-off, since it read each gap against
the error over its items alone. At the end of the same queue, the repeat
(`cobaye-0261`) and the known effect (`cobaye-0262`, a rate eight times
higher) are judged again against `cobaye-0260` with `--seeds` naming the
three new runs of the reference. Written before:

- Negative control, the repeat: predicted "not shown". Any score named
  as gained or lost refutes it, and the verdict then cannot judge a
  trial even with the spread.
- Positive control, the higher rate: predicted a gain on the
  cost-adjusted score (its gap on the hand-written texts was 0.096, far
  above three spreads). Losses named beside it are either real, which a
  second seed of the higher rate would say, or come from scores of few
  items whose spread three runs measure poorly.
- Doubt on the measure itself: one of the three runs given as seeds is a
  run at the reference's own seed. If the first question's hypothesis is
  wrong and such runs spread less than seeds, the spread given to the
  verdict is a little too small.

**Question 2, a sharper hypothesis found by reading the code, written
before its measure.** A sparse layer's attention has two ways to
compute, by rows and by tiles, and each process times both the first
time it meets a shape and keeps the faster
(`wpt_model.triton_kernels._faster`). The two ways sum in different
orders. So two processes whose timings fall on different sides give
different roundings from their first update, at any window length,
which is what the first stage shows. Measure, in the queue before the
long runs: the same probe with each way forced, then three times with
the timed choice, at windows of 128 and of 2,048 tokens. Predicted: at
128 tokens the two forced ways give different gradients, each repeating
in itself, and the three timed processes report choices that are not
all the same. Refuted if the two forced ways give the same gradients at
128 tokens: the choice then cannot part the first stage, and the source
is elsewhere.

Result of the first measure of question 2 (`cobaye-0267`,
`cobaye-0268`, each trained, stopped after its first update): the two
checkpoints are equal in all 903 tensors, weights and optimizer state.
So the first update repeats across processes, and the source acts
between update 2 and update 48. As written before, the number of updates
is cut: `cobaye-0272` and `cobaye-0273` train the same way to update 41
and keep their weights every 2 updates (`--points-every 2`), so one pair
gives the first update at which they differ. Predicted from the
timed-path hypothesis: if it is the source, the pair either stays equal
to the end (both processes timed the same way faster) or differs from
the first update at which a new shape is met, not gradually; a gap that
starts in a few tensors and spreads would point to something else.

Result of the first measure of question 2 (`cobaye-0267`,
`cobaye-0268`, each trained, stopped after its first update): the two
checkpoints are equal in all 903 tensors, weights and optimizer state.
So the first update repeats across processes, and the source acts
between update 2 and update 48. As written before, the number of updates
is cut: `cobaye-0272` and `cobaye-0273` train the same way to update 41
and keep their weights every 2 updates (`--points-every 2`), so one pair
gives the first update at which they differ. Predicted from the
timed-path hypothesis: if it is the source, the pair either stays equal
to the end (both processes timed the same way faster) or differs from
the first update at which a new shape is met, not gradually; a gap that
starts in a few tensors and spreads would point to something else.

A mistake of mine in the queue: the probe lines of question 2 first ran
with a `python` that was not the project's and failed in a second each,
before the long run started. They run again, with the two stopped runs,
after the training of `cobaye-0269` and before its evaluation.

Result of the timed-path probe (eight processes): the hypothesis is
refuted for the first stage and holds beyond it.

- At windows of 128 tokens no choice is timed at all: a layer with no
  chosen rows always takes the first way, and all three timed processes
  give the gradients of that way, bit for bit. The two ways do round
  differently there when forced (other loss, other gradients, each
  repeating), but the code never takes the second. So the timed choice
  cannot part the first stage, as the refutation clause said.
- The choice does flip between processes: on the small shape every
  process times when it starts, one process of eight kept the forward
  pass by tiles and seven by rows. At windows of 2,048 tokens a timed
  process gives a loss that neither forced way gives. So from the stage
  where rows are chosen, two runs can differ by their path as well as
  by their unordered sums.
- What parts the first stage is still not found. `cobaye-0272` and
  `cobaye-0273` answer next.

### The session is taken over (2026-12-08, 23:05)

I WAS WAITING. The agent that wrote the lines above ended its turn at
22:45 on "I am waiting for them", with the queue still running. A new
agent, given the same brief, goes on from this record. Nothing was lost
on the training machine: the queue went on by itself.

Result of `cobaye-0272` and `cobaye-0273` (stopped after update 40):
890 of the 903 tensors of the two checkpoints differ, with gaps of 1% to
15% of a tensor's largest value. The 13 equal ones are parts that never
train here (`canonical`, the `ttt` weights of two layers and the
optimizer state of those). So by update 40 the two runs are as far apart
as two seeds, not a rounding apart. The weights kept every two updates
did not survive: a run that is stopped drops its points with its
temporary folder, so the pair gives no first update. That is a lesson on
the instrument: `--points-every` and a stop do not go together.

**Question 2, next measure, written before it runs.** `cobaye:32`
trained twice to its end, without compiled passes, with
`--points-every 1` and no stop (`cobaye-0274`, `cobaye-0275`, each at a
commit of the same files and another hash). Each run leaves its weights
after every update of the 304, and the two series are compared update
by update. Rival hypotheses and what each predicts for the first update
at which the weights differ:

- R, a rounding source the one-pass probe missed (the probe used random
  tokens on trained weights; real text, or weights near their start,
  may take an unordered sum the probe did not): the first gap is at the
  level of rounding, about 1e-7 of a tensor's largest value, it starts
  in few tensors, and it grows by a steady factor per update until it
  saturates near 1e-1.
- D, the two runs do not read the same windows from some update on
  (a race in the reading): the first gap is large at once, 1e-3 or more,
  in nearly every tensor at the same update.
- O, the optimizer's step is the source (the first update repeats
  because its state starts empty): the first gap is at rounding level
  and shows in one family of tensors only, those of one of the two
  optimizers, before the others.
- Refuted, all three: the two series are equal to the end. Then the
  stop itself, or what a stop triggers, is where the runs part, and the
  next measure compares a stopped run with an unstopped one.

Predicted: R, first gap at update 2 or 3, growth by a factor of 1.3 to 2
per update (39 updates carried a rounding to 1e-1, which is a factor of
about 1.4 each). What each result changes: R or O name the operation to
look for and say whether a training can be made to repeat by ordering
one sum; D is a fault of the data reading, which every comparison made
so far would have suffered from, and stops everything else.

The same pair gives a second result for the map whatever the source:
the factor by which training multiplies a rounding per update, which
says after how many updates two runs of one seed are two seeds. That
number has no unit of size and belongs in
`docs/knowledge/run-to-run-spread.md`.

These two runs go into the queue before the reference's seed 2, since
their answer can change what the spread runs mean (under D they would
measure a fault, not a spread).

**A question for the person who started the work.** The skill says to
stop when the reference no longer repeats bit for bit. It has not
repeated since the first check today, and the cause is in the kernels'
unordered sums at least from the second stage on. Two ways out, and the
choice is not mine: (1) the framework is changed so a training repeats
(ordered sums, a forced path), which is a change outside the trials and
may cost speed; (2) the negative control becomes "the reference against
itself stays inside the spread between seeds", which the measures of
question 3 make possible. Until the answer, no trial is kept or
dropped; the work goes on with what both ways need: the cause, the
spread, and the verdict's two controls.

**Work that needs no compute, done while the queue runs** (refilled
before it empties):

1. Read the optimizer's step and the training pass for sums whose order
   is not fixed, and for what is exactly zero at the first update.
2. Read how `wpt eval --seeds` turns the seeds into the error of a
   score, before question 4's verdicts arrive.
3. Read the user's Notion base for what bears on pretraining.
4. From `docs/knowledge/`, list the bold changes whose predicted effect
   is above what one run can show at the reference, each said by its
   regime, so the compute has trials ready the day the instrument is
   settled.

**Question 4, a sharper prediction from counting, written before the
verdicts arrive (23:10).** Read in `apps/wpt/src/wpt/eval/verdict.py`
and `report.py`: with `--seeds`, a score's spread is the standard
deviation of its value over the reference and the runs named, and a
score moves when it passes the test over its items and its gap is at
least 3 times √2 times that spread. The rule of 3 assumes the spread is
known. Here it is estimated from 4 runs, and an estimate from so few
runs is often too small. Simulated (a million draws, no effect at all):
a gap passes "3 spreads" with probability 0.073 when 3 runs give the
spread, 0.038 with 4, 0.017 with 6, 0.0075 with 10, 0.004 with 20. A
known spread would give 0.003.

The test over the items does not protect against this: this afternoon
the reference's own repeat passed it on 10 scores of 127, because it
reads the noise of the texts and not the noise of training. So for the
repeat, about 10 scores reach the seeds' test with 0.038 each:

- Predicted: the repeat is called "not shown" with probability about
  0.7, and something else about 3 times in 10. The scores are not
  independent (several rest on the same texts), so a false move, when
  it comes, comes as a few scores together.
- What it changes: whatever this one verdict says, a verdict whose
  spread rests on 4 runs calls a run with no effect a move on some
  guardrail about 3 times in 10. Half of those are losses, so about 1
  truly better trial in 7 would be written "trade-off" for no reason,
  and with 3 runs 1 in 4. The spread needs about 10 runs of the
  reference before the rule of 3 means what it says, or the rule must
  count how few runs gave the spread (the quantile of Student's t in
  place of 3). The second is a change to the evaluation code, which a
  trial may not make: it goes to the person who started the work.
- The cheaper way inside the rules: every reference run made from now
  on is kept and named in `--seeds`. The queue already gives 4; the
  compute's idle slots go to more seeds of the reference until there
  are 10, since each one sharpens every later verdict.

### Question 2 answered without compute: the runs fall into a few exact variants (23:12)

Every run keeps its training loss of each update in its record on the
dock, to the last digit. Read for the 14 trainings of today
(`runs/hill/losses.py` on the training machine, no GPU):

- The losses differ from update 1, before any weight has moved, between
  runs of one seed without compiled passes: 12.8288536 (`0265`, `0272`),
  12.8290443 (`0266`), 12.8291883 (`0267` twice, `0268`, `0273`). Three
  values over seven runs, about 2e-4 apart, a hundred times a rounding
  of the sum.
- Two runs that start on the same value stay equal for as long as both
  ran: `0265` and `0272` give the same 40 losses to the last digit. The
  three runs stopped after one update all started on 12.8291883, which
  is why their checkpoints were equal: that pair did not show that the
  first update repeats, it showed three runs of one variant.
- At the reference's width the three runs of this afternoon give the
  same loss at update 1 and part at update 2 (gap 4.5e-4).
- Between two seeds the gap at update 1 is 9e-3, forty times larger, so
  the runs of one seed do read the same windows.

So the three hypotheses written above (a missed rounding, other
windows, the optimizer) are all refuted for the first stage, and the
two runs with a point at every update (`0274`, `0275`) are no longer
needed for their question. They stay in the queue only for the second
result they give, how fast two variants drift apart in their weights.

**Hypothesis T, from the code.** A run's result in the first stage is
set by choices its process makes once by timing, and nothing else.
The attention kernels' tile sizes are picked by an autotuner that times
each candidate and keeps the fastest; tiles of another size sum in
another order and round differently
(`wpt_model/triton_kernels.py`, whose own text says the choices are
kept on disk "so the rounding that depends on them does not change from
run to run"). The disk in question is a folder the run creates anew
each time, filled from the dock before the first kernel, unless the run
is started with `--no-compile-cache`. Every run of today was started
with `--no-compile-cache`. So each of them timed its tiles again, and
landed on one of a few sets of tiles.

Measure: `cobaye:32` three times with the compile cache left on (the
default), without compiled passes like the pairs above, each at a
commit of the same files and another hash (`cobaye-0276`, `0277`,
`0278`). The first fills the dock's cache for this machine if it is
empty, so the second and third are the pair that counts. Read from
their losses on the dock, no weights needed.

- Predicted under T: `0277` and `0278` give equal losses over the whole
  first stage (updates 1 to 48). From the second stage on they may
  part, since the sums by atomic additions and the timed choice between
  rows and tiles act there (both measured earlier this evening); a
  first gap there would be at rounding level, 1e-5 or less on the loss.
- Refutes T: `0277` and `0278` differ at update 1 or 2.
- What it changes: under T the way out of the instrument's fault is in
  how runs are started, not in the framework: no run of a comparison
  gets `--no-compile-cache`. It also says how far a run can repeat at
  all with the kernels as they are, which decides between the two ways
  out asked above.

These three go into the queue before the reference's seed 2. The
spread runs after them keep `--no-compile-cache`, as the reference
`0260` had it, so the spread is measured under one condition; if T
holds, the spread without it is a question of its own.

Change to the queue (23:15): the two runs with a point at every update
(`0274`, `0275`) had not started and are taken out. Their only result
left was how fast two variants drift apart in their weights, and no
decision depends on it: the spread runs say what two variants differ by
where it counts, at the end. The three runs of hypothesis T take their
place.

Two more facts for hypothesis T, read without compute (23:13). The
folder a run keeps its tuned choices in is created for the run and
removed after it: one such folder exists on the training machine, the
running command's. And the one-pass probe of this evening did not use
that folder but Triton's own, which stays from one process to the
next, with 251 saved choices in it: that is why the probe repeated
across processes at 128 tokens while the trainings did not.

### What the old journal settled, and the trials ready for the day the instrument is (23:14)

A helper agent read the journal above and `docs/knowledge/` and sorted
them (read-only, no compute). Its full answer is in this session's
transcript; what the work needs from it:

**The reference, in ratios.** 37 tokens read per parameter; about 811
updates; 1,024 windows per update in the first stage down to 4 in the
last; 256 vocabulary entries per dimension of width; the tied table
holds about 36% of the parameters and the routed experts about 37%,
each expert at work on 1 token in 8; depth over width 0.17; peak rate
an eighth of the best one measured.

**Read as it stands, most of the old journal is unreadable.** Of 30
hypotheses, the gaps of about 15 lie under what their runs could show.
Shown: the rate (8 times higher: 0.070 ± 0.007 lower over three seeds,
the matrices' rate alone carrying it, and the gain shrinking one width
step up); width for depth at equal footprint where the table has 256
entries per dimension (0.024 ± 0.007, five seeds); each doubling of the
tokens at fixed size (0.116, 0.055, 0.055). Shown as no gain: the
straight fall of the rate, two exact groups, grouped experts. Open with
a lead: the first layer's values given to every layer (0.037 ± 0.017,
one seed in three failing), Engram's rows, DeltaNet at twice the
tokens. Queued once and never read: null experts, differential
attention, expert pools, the depths 7, 17 and 23, the decayed loop.

**Trials ready, each one bold change, none started.** By what its
answer would teach for its compute:

1. The feed-forward parts removed, as three runs: shared experts
   emptied, routed experts emptied, both. Rivals: "a parameter at work
   on every token is worth more than one at work on 1 token in 8"
   predicts the shared part costs more to remove (0.05 to 0.15) than
   the routed one (0.02 to 0.05) though it is four times smaller.
   Refuted if the routed part costs more. If the routed part costs
   under 0.03, 37% of the model can go: a gain on the cost-adjusted
   score of about 0.04 by footprint alone.
2. The size of an update at both extremes at a fixed rate (a quarter
   and four times). Rivals: the number of updates binds (the large
   update loses 0.05 or more), or the windows per update bind in the
   last stage, where 4 become 1 (the small update loses, the large one
   does not).
3. The first layer's values in every layer, on three seeds no choice
   used. Predicted 0.035 lower; refuted above -0.015 or if more than
   one seed in three fails.
4. The stages of windows removed: one stage of 2,048 tokens, and one of
   32,768. Predicted: the short one within 0.03 for several times less
   training compute, since the tokens whose context dictates them are
   5% of the text and 0.7% of the loss.
5. Depth at both extremes at equal footprint (5 layers, 23 layers).
6. The matrices under AdamW in place of the orthogonalized update
   (needs a setting written).
7. The sparse layers' long reach removed.
8. Ten times the rows of the held-only memory, to read the slope of its
   log law.

**A confound that touches every one of them, and a question for the
person who started the work.** The family's reference trains at an
eighth of the rate measured best for it. Any change that makes the
effective step larger then shows part of the rate's 0.07 to 0.10 as its
own gain. The journal also measured that the best rate multiplies the
spread between seeds by about five (0.0026 against 0.0125 on the
hand-written texts), so the reference at the low rate is the sharper
instrument and the worse model. Three ways: keep the order's reference
and run every candidate at both rates, which doubles the compute and
reads the interaction; move the reference to the best rate and accept
that one run shows only gaps above about 0.05; or keep the low rate and
write every gain as "not separated from the rate". Until an answer the
work takes the first, since it changes nothing that cannot be undone
and its interaction is a result for the map.

**Pages that contradict each other**, to settle when their subject
comes up: `learning-rate.md` gives a spread of 0.003 where
`run-to-run-spread.md` gives 0.015 (the rate explains it, neither page
says so); `choices-by-size.md` and `batch-and-updates.md` recommend
small updates for small models where the one measure here lost 0.134
(the rate moved with it); `choices-by-size.md` lists the first layer's
values under "pay only on large models" where the journal's largest
lead is at the smallest size; `size-and-tokens.md` still states as
proved a fading of the data term (each doubling 0.78 of the last) that
the measure contradicts (1.0 from 46 to 183 tokens per parameter).

Rows written for the first three ready trials (23:16), in
`data/orders/cobaye.json`, not committed, none run: `64-noshared`,
`64-norouted`, `64-noffn`, `64-b524k`, each also at the rate 0.032,
with `64-vres` and `64-b32k-lr3.2e-2` to complete the pairs. Each
builds on the training machine's CPU: 2,903,914 parameters for the
reference, 2,613,610 without the shared experts (10% fewer), 1,763,287
without the routed ones (39% fewer), 1,472,983 without both. They read
the reference's tokens, as a trial must, so the tokens read per
parameter rise from 37 to 41, 60 and 72: the ablations' gaps are read
with that written beside them.

A fact against hypothesis T, found in this journal after it was
written (23:17), and why the measure still runs. On 2026-12-05
("The setup no longer repeats bit for bit") one run with the dock's
compile cache and one without both differed from an older run and from
each other at the end of training, and the cache was cleared of blame.
That compared final weights of single runs, which the later stages'
unordered sums part anyway, and the run with the cache was compared
with a run that had tuned its own tiles. It did not compare two runs
that both read one settled cache, update by update, which is what
`0277` against `0278` does. T's prediction is about the first stage
only; a full repeat is not predicted.

One more reading of the history, as a lead: runs repeated bit for bit
to the end on 2026-12-04, with the same atomic additions in the
kernels (they date from November). An atomic sum of two terms is
exact whatever their order, and it is with three or more that the
order shows, so whether a pass repeats depends on how many blocks add
into one place, which the tuned tile size sets. This would tie the two
sources together: the tiles decide both the variant and whether the
unordered sums show at a given window length. Guess, not measured.

Started (23:17): a second helper agent, read-only, on the
method's second task. It reads this journal's probes of where the model
loses its bits, the knowledge pages and the papers table of the user's
Notion base, and returns mechanisms that would add an axis the model
does not have, each with the cheapest measure that could refute it.

A count that corrects the prediction for question 4 (23:17,
still before its verdicts): in the repeat's report, 18 of the 103
scores that have a gap and an error are flagged as standing beyond
their items after the correction, not 10 (10 is what the verdict named
once it left the diagnostics out). If all 18 reach the seeds' test, a
false move on at least one comes about 1 time in 2 with a spread from 4
runs. The known effect's report has the same shape with real moves
among them: the higher rate gains 0.096 on the hand-written texts and
loses on the calibration of its first choice (+0.039 ± 0.002) and on
copying a sequence, so its "trade-off" may be a true one.

**Hypothesis T made sharper by counting, before its runs end
(23:18).** The candidates the autotuner picks among, read in
`triton_kernels.py`: the exact layer's forward pass takes its keys in
tiles of 32, 64 or 128, and its backward pass in tiles of 64 or 128.

- The forward pass adds a query's scores tile after tile in a fixed
  order, so each tile size gives its own rounding and no more: three
  sizes, three values. Seven runs gave exactly three values of the
  first loss. This was counted after seeing the three values, so it is
  a fit and not a prediction; the prediction it gives is that no fourth
  value of the first loss ever shows at this width without compiled
  passes, however many runs are made.
- The backward pass adds each block of keys' share of a query's
  gradient by atomic additions. A sum of two terms does not depend on
  its order, and one of three or more does. Windows of 128 tokens make
  2 blocks of 64 or 1 of 128: exact, which is why a variant repeats
  through the first stage. Windows of 256 make 4 blocks of 64 or 2 of
  128, and windows of 512 make 4 or more whatever the tile.
- So for `0277` against `0278`, if both read the same tiles:
  equal losses through updates 1 to 48; through the second stage
  (updates 49 to 80, windows of 256) equal only if the kept backward
  tile is 128; and parted by the third stage (from update 81, windows
  of 512) whatever the tile, unless the GPU happens to run its blocks
  in the same order each time, as it must have on 2026-12-04 when runs
  repeated to the end. A first gap, when it comes, at rounding level.
- If this holds, a run of this model repeats to the last bit only
  while no more than two blocks of keys add into one query's gradient,
  that is, for windows up to twice the backward tile. Past that, the
  kernels as written give no repeat, and only a change to them could
  (blocks summed in a fixed order, at a cost in speed their own notes
  give as about 7 products per tile against 5).

**Where a run's minutes go (23:19), since the GPU is the scarce
resource.** Read from the queue's record and the runs' own records: a
run's record on the dock opens 5 to 8 minutes after its command starts
(7 for `0260`, 6 for `0263`, 5.4 for `0272`, 8.2 for `0273`),
and the GPU does nothing in that time. A width-32 run stopped after 40
updates takes 10 minutes of which 15 seconds train. At the reference's
width, 7 of a run's 22 minutes. Read in the code, the only work before
the record opens is finding the corpus on the dock from the short id
the command gives, which reads every delivery the dock holds. A measure
without the GPU times that search with the short id, the full id and
no id (the order's own data part then names the corpus directly):
`runs/hill/tfind.py` on the training machine, running now.

- Predicted: the short id and the full id both take minutes, and no id
  takes seconds and finds the same corpus, 130415e9.
- What it changes: if so, every later run drops the id and the GPU
  gets back about a third of its time at this width. If no id finds
  another corpus, or all three are fast, the minutes are elsewhere and
  the next look is at Python's start on that machine.

**Question 3, first reading (23:20): another seed lies several
times further from the reference than its own repeat does.** The
reference at seed 1 (`cobaye-0269`) against the reference
(`cobaye-0260`), beside the repeat's gaps (`cobaye-0261`), each
with its error over the items:

- held-out part: -0.0527 ± 0.0055 against +0.0121 ± 0.0025;
- depot fixed texts: -0.0705 ± 0.0052 against +0.0084 ± 0.0021;
- hand-written texts: -0.0140 ± 0.0021 against +0.0074 ± 0.0007.

Over the 137 scores both reports compare, the median ratio of the two
gaps is 1.0, so the scores of few items move alike; it is the three
large measures of bits per byte that part, by 2 to 8 times. One run of
each kind, so this is a lean: the prediction written before (a rerun at
one seed is one more draw of the spread between seeds, 0.008 to 0.03 on
the held-out part) fails on the held-out part for the seed, which lands
at 0.053, and holds for the rerun. The same seed was also the lower one
at the high rate in the old journal (2.2907 against 2.3151 and 2.3089),
which a seed that only reshuffled noise would not do twice.

What it would change if `0270` and `0271` confirm it: the seed is
worth keeping. A trial and its reference at one seed then differ by the
spread between reruns, about 0.01, and not by the spread between seeds,
about 0.05 on the held-out part; and the spread `wpt eval --seeds`
computes, which mixes seeds, is several times too wide for a gap
between two runs of one seed and too narrow for one between two seeds.
The spread that fits a same-seed gap is that of reruns at one seed,
which the queue's `0271` starts (three runs with `0260` and
`0261`). It would also contradict, for this regime, the published
statement in `run-to-run-spread.md` that one seed for two models
removes little of the spread.

### Mechanisms that would add an axis (23:22, from the second helper, nothing run)

Read from this journal's probes, the knowledge pages and the papers
table of the user's Notion base. Every published figure is unchecked:
the helper read summaries, not the papers. Where the model loses its
bits, as measured above: 92% of the loss is on tokens whose context
never appeared earlier in the text, so what is short is knowledge held
in the weights; the routed experts are a memory keyed by the token and
earn little for what they hold; the output rank does not bind.

Candidates, by the quantity each would let someone set that no part
sets today, with the cheapest measure that could refute it:

1. **A store of plain text read at use and never trained**: store
   tokens per model parameter. Exact counts of the longest matching
   context, mixed into the next-token scores with one weight; the store
   can be changed after training. It spends disk and a lookup, and no
   active parameter. Refuted without training: build the counts on the
   training corpus, mix them with a saved model's probabilities on the
   hand-written texts, fit the weight on a held part; under 0.016 bits
   per byte, dropped. How the store's bytes count in the usage
   footprint is a ruling the person who started the work must give.
2. **Facts taken out of the loss and asked for**: the share of
   loss-bearing tokens handed to a lookup. Refuted by a count that
   trains nothing: the share of the loss on numbers and proper names in
   the hand-written texts; a few percent, and it cannot move bits per
   byte.
3. **Blocks of weights fetched once per text**: parameters on disk over
   parameters in memory, chosen per text where the experts choose per
   token. Borderline with the held-against-active axis.
4. **Fast weights that outlive one text**: tokens of use kept in the
   weights. First check, no training: zero the rate of the in-place
   update the model already has and read the loss by position; if
   nothing changes, today's fast weights carry nothing and there is
   nothing to make last. That ablation is missing from the map anyway.
5. **Tries per answer with a check that picks one**: does not move
   bits per byte, so it is outside what the battery judges here.
6. **Several sizes nested in one training**: worth about 0.013 by the
   score, under what one run shows; a product feature, not a trial.

Rejected because the map already has their axis: a teacher's
distribution, bits per weight, bytes and learned cuts, passes chosen
per token, a larger input vocabulary, a memory read by meaning, state
layers.

The first and the fourth each start with a measure on a saved model,
no training: they are the next pieces of work that need little or no
GPU, after the instrument's own.

### The session is taken over again (2026-12-08, 23:31)

The agent that wrote the lines above ended its turn at 23:22 with the
queue running. A new agent, given the same brief, goes on from this
record. Nothing was lost on the training machine but the output of the
timing of the corpus search, which was tied to the ended connection: it
is started again, detached, with its output in a log.

**What the compute runs** (queue `runs/hill/queue2.txt`, in order):
`0276` (running, update 208 of 304), `0277`, `0278` for hypothesis T;
the reference at seed 2 (`0270`) and a third time at its own seed
(`0271`), each with the battery; the two verdicts of question 4. About
two and a half hours. What comes after them is added to the end of the
queue before it empties, from the list of ready trials above, once the
spread says which of them one run can show.

**What I do while it runs** (no GPU; refilled before it empties):

1. Time the corpus search without the id (started again), and if it is
   as predicted, drop the id from every later line of the queue.
2. Candidate 4 of the mechanisms: the rate of the in-place update set to
   zero on the saved reference, loss read by position. A measure on a
   saved model, on a processor, no training.
3. Candidate 1: counts of the longest matching context on the training
   corpus, mixed with the saved reference's probabilities. On a
   processor, no training.
4. Candidate 2: the share of the loss on numbers and proper names in the
   hand-written texts, from the same per-token losses.
5. Read `0276` to `0278`'s losses from the dock when each ends, for T.
6. The four contradictions between knowledge pages listed above,
   settled where today's measures allow.

### Three measures on the saved reference, written before they run (23:33)

All three read one file: the loss of every token of the hand-written
texts under the saved reference (`cobaye-0260`), each text read as the
battery reads it (END, its tokens, END, in one window), on the training
machine's processor so the GPU's runs are not touched. No training.
Script `runs/hill/tokloss.py` there, not in git. The processor takes the
PyTorch form of the attention, so its figures may sit a little off the
battery's; each comparison below is made inside this one form.

**A. The in-place update switched off at use (candidate 4).** The
update changes the shared experts' down projection once per chunk of
1,024 tokens, in two layers. Counted first: a token reads a changed
matrix only past its text's first 1,024 tokens. About 35 to 45% of the
hand-written texts' bytes lie there (median text 4,585 bytes). In
training, the four stages of windows up to 1,024 tokens never read a
change, and the five longer ones read one on at most 1/2, 3/4, 7/8,
15/16 and 31/32 of their tokens, less wherever a document ends: at most
45% of the tokens read.

- Hypothesis: the update carries nothing the attention does not already
  carry, because what a text's first chunk can teach about its later
  tokens is what earlier tokens say, and 92% of the loss is on tokens
  whose context never appeared before.
- Predicted: with the update's rate at zero, bits per byte on the
  tokens past position 1,024 rise by less than 0.005, and the tokens
  before it do not move at all (they must not: that part is the
  measure's own negative control).
- Refuted: a rise of 0.02 or more past position 1,024. Then the fast
  weights carry something, and making them last past one text
  (candidate 4) has something to prolong.
- What each changes: under 0.005, the update is written on the map as
  carrying nothing in this regime, candidate 4 is closed here, and a
  trial that removes the part at training (a footprint and compute
  saving, small) joins the ready list. Above 0.02, candidate 4 gets its
  first training trial. A model trained with a part can lean on it, so
  this bounds what the part carries from above, not what a model
  trained without it would lose.

**B. The share of the loss on numbers and proper names (candidate 2).**
From the same losses, each token classed by the text it spells: a token
with a digit; a token inside a word that starts with a capital and does
not open a sentence (Latin, Greek and Cyrillic scripts only; the texts
in Arabic, Chinese, Japanese and Korean have no capitals and are left
out of the share). A rough class, enough for an order of magnitude.

- Predicted: 10 to 25% of the loss in bits, on 5 to 12% of the bytes.
- What each changes: under 5%, handing facts to a lookup cannot move
  bits per byte and candidate 2 is closed. Above 15%, a lookup that
  halved the loss on those tokens would gain 0.15 bits per byte or
  more, far above what one run shows, and candidate 2 gets a design.

**C. A store of plain text read at use (candidate 1).** Counts of what
followed each context of 1 to 8 tokens in the tokens the reference was
trained on, the longest context found giving a distribution over the
next token, mixed with the model's by one weight per context length,
fitted on half the texts and read on the other half.

- Rivals: (1) the model already holds what the counts hold, since it
  read those same tokens: the mix gains under 0.016. (2) The model is
  short of parameters to hold what it read (37 tokens per parameter,
  the loss on tokens no context dictates): the counts hold what the
  weights could not, and the mix gains 0.05 or more.
- Predicted: (2), a gain of 0.05 to 0.15 bits per byte, most of it on
  contexts of 3 tokens and more.
- Dose: the store built on a sixteenth, a quarter and all of the
  tokens. Under (2) the gain grows with each step, and its slope per
  doubling of the store is the first point of a law of its own: store
  tokens per model parameter against bits gained.
- Refuted: under 0.016 at the full store. Dropped, as its entry says.
- A confound to name: the store here is the text the model trained on.
  A gain says the weights did not keep it, not that new text helps;
  a store of text the model never read is the next step if this passes.
- How the store's bytes count in the usage footprint is still the
  ruling asked of the person who started the work. The measure does not
  need it; reading it as a gain on the cost-adjusted score does.

### The corpus search: the prediction fails, the minutes are the dock's delivery notes (23:38)

Result of the timing (`runs/hill/tfind.py`, with a copy that prints
where it stands every 45 seconds):

- Without an id the search does not find the corpus at all. It fails
  after about four minutes with "no fresh corpus of snapshot ... at the
  size": the dock holds no corpus delivery under the key the order's
  data part gives at this size. So the id stays in every line. The
  prediction ("no id takes seconds and finds the same corpus") is
  refuted on both counts.
- Where the minutes go: listing the dock's deliveries reads every
  delivery's note with one request each, one after another, and the
  search asks for that list more than once (for the vocabulary's key,
  then for the corpus). The time grows with the number of deliveries
  the dock holds and not with the corpus.
- What it changes: nothing a line of the queue can do. Keeping the list
  for the length of one process, or beside the file cache, would give
  back about five of a run's 22 minutes at the reference's width. That
  is a change to the framework outside any trial, so it is written here
  for the person who started the work and not made.
- Read in the same logs: with the compile cache left on, a run spends
  three more minutes fetching 60,817 files from the dock before its
  first kernel. A width-32 run then trains for 5 of its 14 minutes.

**The count of three variants fails at once.** `cobaye-0276`, the first
run with the compile cache on, opens on a first loss of 12.8287563, a
fourth value beside 12.8288536, 12.8290443 and 12.8291883. The entry
above predicted that no fourth value would ever show at this width
without compiled passes. Either the cache's tiles are a set no run of
today timed for itself, or the count of forward tiles was a fit to
seven runs and nothing more. Hypothesis T's own test is unchanged:
`0277` against `0278`, which both read the cache `0276` filled.

### Question 3 from runs already made: does a seed carry its own level? (23:42)

A count on the old journal's runs, no compute. Twelve settings were each
trained at the family's seed, seed 1 and seed 2 at the reference's
width (the reference, the high rate, the linear fall, the held rate,
the soft cap, the longer average, width 80, the first layer's values,
two groups, groups of experts, the END windows with and without the
values). Each score is split into its setting's mean, its seed's mean
and a rest (a two-way layout without repeats).

- Hypothesis from this evening's first reading: a seed carries a level
  of its own across settings, because the seed fixes the windows read
  and the start of the shared parts, and some draws of those are easier.
- Predicted: seed 1 below the other two on the held-out part in at
  least 9 settings of 12, and the seeds' share of the variance left
  after the settings above a half there. On the hand-written texts the
  share is smaller, since those texts do not come from the windows.
- Refuted: seed 1 lower in 7 settings or fewer, or an F ratio for the
  seeds under about 3.4 (the 5% point for 2 and 22 degrees of freedom).
- What each changes: if the seeds carry a level, a trial is compared
  with its reference at the same seed and the gap's noise is the rest,
  not the spread between seeds; the knowledge page's statement that one
  seed for two models buys nothing is then replaced. If not, the seed
  buys nothing and any reference run serves any trial.

Result (23:44), 36 old runs read from their kept reports: the
prediction fails as written, and what the runs show instead is an
interaction.

- Over the twelve settings, seed 1 is the lowest of the three in 7 on
  the held-out part, 6 on the hand-written texts and 7 on the depot's
  fixed texts. The F ratio of the seeds is 2.96, 3.37 and 1.80, under
  or at the 5% point, and the seeds carry 21%, 23% and 14% of the
  variance the settings leave, where more than half was predicted. The
  rest has a deviation of 0.015 bits per byte on the held-out part and
  0.023 on the hand-written texts, hardly under the plain deviation
  between seeds (0.016 and 0.025). So over all settings, the same seed
  buys almost nothing.
- Seen after the count, so a lead and not a result: the six settings
  that change the training only (the reference, the rate, its two
  schedules, the cap, the average) have seed 1 lowest 6 times of 6 on
  the held-out part, by 0.017 to 0.033. The six that change the model's
  parts or its windows have it lowest once. A setting that leaves every
  part's shape alone starts from the same weights, to the last one,
  and reads the same windows; a change of shape draws other weights from
  the same seed. If that is the cause, the level belongs to the draw of
  the starting weights, and a seed is worth keeping exactly for the
  trials that change no shape.
- What it changes now: a trial that changes the architecture is read
  against the spread between seeds whatever seed it has, as the
  knowledge page says. A trial that changes the training only may be
  read against a smaller spread at its reference's seed, which the
  reruns of the reference at one seed (`0260`, `0261`, `0271`) will
  size. The six-of-six needs a test it did not choose: the next
  training-only settings run at three seeds predict seed 1 lowest again.
- Also read: the reference of today at the family's seed (1.7238 and
  1.7359 held-out, 2.3916 and 2.3989 hand-written) lies above the
  journal's at the same seed (1.6888, 2.3791), by two deviations of the
  old spread on the held-out part and five on the hand-written texts.
  Seed 1 moved less (1.6712 and 2.3775 against 1.6558 and 2.3739). The
  code between them changed the windows (each now opens by END) and the
  machine's system changed, so the old table of the reference at the
  top of this file no longer describes the reference that trains now.

## Session of 2026-12-11: the finished queue read, and the spread runs started (11:30)

The queue `runs/hill/queue2.txt` ended on 2026-12-09 at 00:49 with all
forty-three of its commands done and none failed. This record stopped at
23:44 the evening before, so four results had been written nowhere and
read by nobody. They are read now from the runs' logs on the training
machine. Nothing had run there since: no process alive, the worktree
clean at `45d926ca2a`, two commits of the evening on this branch not yet
sent to it. They are pushed as `ac8bedf948`, so the machine now holds
what this file says.

**The two verdicts of question 4, read late.** Both were predicted at
23:10 and 23:17, before either ran.

- **Negative control, the repeat against the reference, with four runs
  giving the spread: "worse than", losing on `probes.hidden_keys.level`
  alone.** The counting predicted "not shown" 7 times in 10 and a false
  move 3 times in 10, so this is the 3 in 10, and the control fails as
  the counting said it would: a spread estimated from four runs lets a
  run with no effect move about one score in ten. The verdict therefore
  cannot judge a trial yet, and no trial has been kept or dropped.
- **Positive control, the rate eight times higher (`cobaye-0262`): a
  trade-off.** It gains on the cost-adjusted score, on the held-out and
  depot bits per byte, and on the three context curves; it loses on
  `continuations.openings.greedy.python` and on the two
  `copying.sequence` scores, which the entry of 23:17 said might be real
  losses of the higher rate. So the instrument finds a known effect
  where there is one, and fails only at staying quiet where there is
  none.

**Question 3's three other runs, each a trade-off against the
reference on its own** (`cobaye-0269` at seed 1, `cobaye-0270` at seed
2, `cobaye-0271`, the reference again). A spread of this size makes
that ordinary, and what matters is the numbers they carry, read below.

**The spread runs, and why six more of them.** The negative control can
only be "the reference against itself stays inside the spread", since
two runs at one seed no longer repeat (the kernels' unordered sums, at
least from the second stage on), so the spread is the instrument. The
counting of 23:10 sized the cost of a spread estimated from few runs: a
run with no effect passes the seeds' test 3.8 times in 100 with four
runs, 0.75 with ten, 0.3 with twenty. The record then wrote the way to
carry it inside the rules: every reference run made from now on is kept
and named in `--seeds`, and the compute's idle slots go to more runs of
the reference until there are ten.

Queued now (`runs/hill/queue3.txt`), six runs of the reference at size
64 with the pretraining battery each, the compile cache off as
`cobaye-0260` had it, about four hours in all:

- seed 3 and seed 4, never trained (`cobaye-0283`, `cobaye-0284`), which
  bring the seeds to five;
- four more runs at the family's own seed, each at a commit of the same
  files and another hash (`cobaye-0279` to `0282` at `7175983ae4`,
  `516f823b59`, `8a1ae46d5f` and `3713aaf443`), which bring the reruns
  at one seed to six beside `0260`, `0261` and `0271`.

With them the two spreads reach a size where each is known to about a
third, and the total of reference runs to eleven.

Written before they run:

- **Hypothesis.** The reference's spread has two parts, and the seed's
  level carries one of them: two runs at one seed share their starting
  weights and their windows, so they differ only by what a training
  amplifies at rounding level, while two seeds differ by the draw
  itself.
- **Predicted.** On the hand-written texts, the deviation of one run
  over the five seeds lies between 0.003 and 0.012 bits per byte, and
  the deviation over the six reruns at the family's seed is two to five
  times smaller. The gap of the verdicts follows: a trial compared with
  its reference at the same seed is read against the reruns' deviation
  when it changes no shape, and against the seeds' when it changes one.
- **Refuted.** The two deviations lie within a factor of two of each
  other. Then the seed buys nothing, the smaller spread the earlier
  count saw for training-only settings is a reading of few runs, and
  every trial of any kind is read against the seeds' spread.
- **What each result changes.** The threshold every later trial is read
  against, which the top of this file still gives from the old spread:
  0.032 bits per byte at one seed on the hand-written texts. Under the
  prediction, a training-only trial at the reference's seed needs about
  0.019, and an architecture trial the same 0.032.
- **Known limit.** Six reruns give a deviation to within about a third,
  so a ratio under about 1.8 will not show, and the answer is written as
  "under 1.8, not shown" whatever the numbers.

**What I do while they run** (no GPU, this session):

1. Read hypothesis T's pair (`0277` against `0278`, and `0276` beside
   them) from the runs' per-update losses on the dock, and write down
   whether the compile cache makes a run repeat through the first stage.
2. Read the three measures A, B and C taken on the saved reference on
   8/12 at 23:33 (the in-place update at zero rate, the share of the
   loss on numbers and names, the plain-text store) from what they left
   on the training machine, and write what each gave, including the
   ones that did not finish.
3. Settle the four contradictions between knowledge pages listed on
   8/12 as far as today's measures allow, and write the doubts where
   they stay open.
4. Find whether a verdict can be judged from the reports already kept,
   without training or re-reading the battery: every verdict from now on
   needs eleven runs in `--seeds`, and paying 17 minutes per run each
   time would cost more than the runs themselves.
5. Order the ready trials of 8/12 by what each teaches for the hours it
   takes, and write the queue lines for the first three, so that trials
   start the moment the instrument's question is answered.

**Still a question for the person who started the work**, written on
8/12 at 23:05 and unanswered since: the framework repeats nowhere past
two blocks of keys adding into one query's gradient, so the strictest
negative control can never pass again with the kernels as they are. Two
ways out, and the choice is not mine. (1) Change the framework so a
training repeats: sums in a fixed order, which the kernels' own notes
cost as about 7 products per tile against 5. (2) Let the negative
control be "the reference against itself stays inside the spread", which
the eleven runs now give. The first makes the instrument whole and may
cost speed on every run; the second costs nothing and leaves every
comparison read against a spread several times wider than a clean setup
would need.

### What the evening of 8/12 left, read at last (2026-12-11, 13:00)

**Hypothesis T holds, and further than it predicted** (read from the
runs' per-update losses on the dock, `runs/hill/cmp_t.py` on the
training machine).

- `cobaye-0277` and `cobaye-0278`, both reading the compile cache that
  `0276` filled, give **equal losses on every update of the first two
  stages** (updates 1 to 80, gap 0.0 to the last digit) and equal
  values into the third stage, up to update 88. The first gap is at
  update 89: 1.1e-4 on a loss of 9.26, that is 1.2e-5 of its value,
  which is rounding seen after eight updates of the long-window stage.
  From there 215 of the 224 remaining updates differ, up to 4.2e-2.
- The prediction said "equal through updates 1 to 48, may part at the
  second stage at rounding level". It holds for the first stage, holds
  further across the second, and fails on where the third stage parts
  by nine updates.
- Two runs without the cache (`cobaye-0265`, `0266`) differ from update
  1, by 1.9e-4 on the loss, which is the same order as the gap between
  the three variants of the first loss counted on 8/12. So the cache is
  what makes one run one variant, exactly as hypothesis T said.
- The count of 8/12 that a fourth value of the first loss could never
  show was therefore a fit to seven runs: `0276` opens on a fourth
  value, and it is the value the cache's tiles give.
- What it changes: the instrument's fault is localised. With the
  compile cache read from the dock, a run repeats to the last bit
  through two of its three stage lengths and parts only where more than
  two blocks of keys add into one query's gradient. Outside a comparison
  of two runs, nothing is lost by that; inside one, the third stage
  carries the whole difference to the end.

**Measure A, the in-place fast-weight update at use** (`runs/hill/tokloss.py`
and `a-positions.py` on the saved `cobaye-0260`, processor only; the two
files the measure reads were made on 8/12 at 23:55 and 23:57, after the
record was written, and are the update at its trained rate 0.3 and at
rate 0):

| positions | share of bytes | rate 0.3 | rate 0 | gap, off minus on |
| --- | --- | --- | --- | --- |
| 1 to 1,024 | 46.7% | 2.43688 | 2.43688 | +0.000000 ± 0.000000 |
| 1,025 to 2,048 | 27.4% | 2.31831 | 2.32275 | +0.004432 ± 0.000164 |
| past 2,048 | 25.8% | 2.38675 | 2.39544 | +0.008690 ± 0.000578 |
| past 1,024 | 53.3% | 2.35150 | 2.35800 | +0.006497 ± 0.000324 |
| all tokens | 100% | 2.39139 | 2.39485 | +0.003462 ± 0.000193 |

- Prediction: under 0.005 past position 1,024; refuted at 0.02 or more.
  Measured 0.0065, thirty per cent above the prediction and a third of
  the refutation, 4.6 times its own error. So the prediction failed and
  the refutation did not: the update carries a little, not nothing and
  not much. It is written on the map as "under a hundredth of a bit per
  byte" and candidate 4 (fast weights made to outlive one text) stays
  closed here: there is too little in it to prolong.
- The negative control is exact in the aggregate and only there: 48% of
  the tokens before position 1,024 move in their last digits (mean 8e-7
  bits, 0.57 bits over all of them), because the arithmetic is the same
  with a constant changed. The aggregate gap is 0.000000 ± 0.000000,
  which is what the control asks.

**Measure B, the share of the loss on numbers and on capitalised
words.** Over the 707 hand-written texts (4.17M bytes):

| texts | share of the bits | share of the bytes |
| --- | --- | --- |
| the five cased languages (en, fr, de, es, pt) | 8.6% | 7.3% |
| numbers alone | 0.9% | 0.6% |
| capitalised inside a sentence, those five | 7.7% | 6.7% |
| en, fr, es, pt only | 4.9% | 3.9% |
| German alone | 31.7% | 30.0% |

- Prediction: 10 to 25% of the bits on 5 to 12% of the bytes; under 5%
  closes candidate 2. Measured 8.6% on 7.3%: under the predicted share
  of bits, inside the predicted share of bytes, and above the closing
  line. Candidate 2 is not closed and does not open either: a lookup
  that halved the loss on those tokens would gain 0.04 bits per byte.
- The classifier cannot serve German: it capitalises its nouns, so 30%
  of German bits land in the class. Any later version of this count
  needs a part-of-speech test, not a capital.
- A fault in the tool, found by the same run: `analyze_ab.py`'s B
  section compares the stored language names ("English", "French") with
  two-letter codes, so it printed nothing and a `nan`. A's section is
  not affected. The tool stays as it is until someone needs B again.

**Measure C, a store of plain text read at use, never trained.** Counts
of what followed each context of 1 to 8 tokens over the tokens the
reference trained on, mixed with the saved model's probabilities by a
weight per context length, fitted on half the texts and read on the
other half:

| store | training tokens | mixed bits per byte | gain |
| --- | --- | --- | --- |
| 1/16 | 6,645,893 | 2.3863 | +0.0051 ± 0.0004 |
| 1/4 | 26,583,573 | 2.3203 | +0.0711 ± 0.0019 |
| 1/1 | 106,334,292 | 2.2591 | +0.1323 ± 0.0033 |

- The model alone gives 2.3914 on the same tokens. The prediction was
  two rivals: under 0.016 the model already holds what the counts hold,
  0.05 and more that it does not. The sixteenth store lands on the
  first, the quarter and the full one on the second, and the gain
  between them is the first point of a dose: the slope per doubling of
  the store is about 0.066 and 0.061 bits, not yet falling.
  **Correction (12/12):** the stores differ by a factor of four, not
  two, so those are slopes per quadrupling; per doubling the slope is
  about 0.033 and 0.031 bits.
- A confound, named before the measure: the store is the text the model
  trained on. The gain says the weights did not keep what they read, not
  that text the model never read helps. A store built from text outside
  the corpus is the next step if this passes.
- How the store's bytes count in the usage footprint is still a ruling
  the person who started the work has not given, and it decides whether
  a gain like this is a gain at all on the cost-adjusted score.

**The two spreads, three runs each** (from the five kept reports; a
standard deviation over n = 3 is known to about a factor of two):

| score | between the three seeds | between the three runs at the family's seed | ratio |
| --- | --- | --- | --- |
| held-out bits per byte | 0.0322 | 0.0106 | 3.04 |
| hand-written texts | 0.0093 | 0.0049 | 1.89 |
| depot fixed texts | 0.0405 | 0.0151 | 2.69 |
| cost-adjusted score | 0.0093 | 0.0049 | 1.89 |

- The prediction of 8/12 (reruns two to five times tighter, on the
  hand-written texts) holds at the edge of its band on that score (1.89,
  just above the 1.8 the estimate could show) and holds inside it on the
  other two scores.
- Seeds 1 and 2 lie below the family's seed on all three measures of
  bits, by 0.052 and 0.058 on the held-out part and by 0.014 and 0.018
  on the hand-written texts, while the two reruns at the family's seed
  lie 0.012 and 0.009 away. So a seed carries a level, and the family's
  seed is the worse one, which the count on the old runs saw six times
  in six for training-only settings.
- The threshold this gives a trial: a gap of three times √2 times the
  spread of one run, so 0.021 bits per byte on the hand-written texts
  for one seed and a change that keeps every shape, and 0.039 for one
  that changes a shape. The figures at the top of this file, 0.032 and
  0.019, were read at the high rate and no longer describe this
  reference.

### Two decisions from the person who started the work (13:05)

1. **The instrument: make a training repeat.** The framework is changed
   so that the sums whose order the GPU picks go in a fixed order, and
   so that the choice the autotuner makes by timing is fixed in the
   code. The strictest negative control then has to pass again, bit for
   bit, at one seed. If it cannot be had for a cost worth paying, the
   fallback is the second way out: the control is "the reference
   against itself stays inside the spread".
2. **The rate: the reference moves to 0.032.** The family's reference
   trains at an eighth of the best rate measured for it, and that
   confounds every gain: a change that enlarges the effective step shows
   part of the rate's 0.07 bits per byte as its own. The reference is
   the rate 0.032 from here on, one rate per trial, and the noise it
   brings (about 2.5 times the spread at 0.004) is read against more
   seeds where a trial needs it.

### What the work does next, and why six runs were stopped (13:10)

The six runs queued at 11:30 (`cobaye-0279` to `0284`: seeds 3 and 4,
and four reruns at the family's seed) measured the spread of a reference
that these two decisions replace, and under the first decision the
reruns' spread goes to zero. So they change nothing a decision rests on,
and the queue is stopped after its first command.

What runs instead, while the framework is changed by hand: the rate
0.032 at seeds 1, 2 and 3 (`cobaye-0285`, `0286`, `0287`), which is the
spread the new reference will have to be read against, and which no
choice about the kernels changes, since a seed's level comes from the
draw of its starting weights and its windows. `cobaye-0262` already
gives the family's seed at that rate.

Then, in this order:

1. The framework: sums in a fixed order where more than two blocks add
   into one place, and the tile and path chosen once in the code rather
   than timed per process. Tests for both, and the speed measured
   before and after on one step.
2. The negative control again, bit for bit, at size 32 and then at 64,
   each at a commit of the same files and another hash, and each read in
   its log as trained rather than reused.
3. The new reference: `cobaye` at the rate 0.032, trained at three
   seeds, its spread measured, and the top of this file rewritten to
   describe it.
4. The trials, on the reference that results, at one rate.

## Ideas from a talk with the user (2026-12-11)

The user asked for changes that lower the bits per byte of one training
without touching its settings, and for ideas large enough to matter. Nothing
below is queued, predicted or run. Published figures were read from the
abstracts alone, so they are unchecked.

- **A tokenization that varies at each reading** (BPE-dropout, arXiv
  1804.10959): one text gives several token sequences, so more distinct data
  for the same bytes. It needs the corpus tokenized on the fly.
- **An auxiliary loss that writes the next token**: its characters are
  predicted from the hidden state by a head shared by every token, where the
  table's rare rows learn little.
- **The tied table started from vectors learned on the corpus's
  co-occurrence counts**, before any update.
- **Schedule-free optimization** (arXiv 2405.15668): the model read at any
  point of the run is a mix of the averaged and the current weights.
- Dropped by the user: masking attention between the texts of one window, as
  too specific to what the battery measures.

### The same question with endless text (2026-12-11)

The user then asked the question at the ceiling: with more text than a size
can read, what makes a size keep more of it? Nothing below is queued or run.

- **A reading of the trials already made, not a new trial.** Every change
  that added capacity led early and ended level on few tokens: Engram, the word
  gram, DeltaNet at twice the tokens, the first layer's values, the memory
  head, the four facets, the key memory. On few tokens that is what unfilled
  capacity looks like. On endless text the same changes are the candidates for
  a lower ceiling. The ceiling map above, never run, is what would tell.
- **Plasticity over a long run.** A network trains for a long time loses part
  of its ability to learn (*Weight Decay Improves Language Model Plasticity*,
  2026, arXiv 2602.11137, read from its abstract: the effect is measured on
  adaptation after pretraining, not on the pretraining loss). Whether a long
  pretraining loses plasticity in its own loss is a hypothesis with no source
  read. It cannot be measured at the lengths read here.
- **The input table's size against the rate.** *Selective Weight Decay Opens
  Two Mismatches Between a Language Model and its Embedding Table* (2026,
  arXiv 2611.40743, abstract only): a table exempt from weight decay grows
  during pretraining, so a fixed rate is a shrinking step relative to it. A
  measure that trains nothing would read the tied table's norm across the
  checkpoints of a saved run.
- **The vocabulary's size, for its parameters.** The question of a vocabulary
  under 16,384 was withdrawn because the head's rank does not bind. At the
  ceiling the reason changes: the table holds about 36% of a cobaye at width
  64, and a smaller one moves those parameters into the body. The choice is
  the user's.

### Ideas of the assistant's own, at the ceiling (2026-12-11)

Reasoned from this file's measures, with no paper behind them. Hypotheses,
nothing queued, predicted or run.

- **A loss at every layer.** The tied head would read each layer's output and
  predict the next token, the losses summed with equal weights, as the last
  layer's loss is today. Mechanism: at 64 the first three layers carry most of
  the loss removed (+1.50, +1.40, +0.85 nats) and the sixth +0.02, so part of
  the later layers holds little; a loss on every layer asks each one to carry
  what predicts the next token. No parameter; at width 64 the head takes most
  of the compute, so training would cost two to three times more and use
  nothing more. Rival: at 96 the sparse layers weigh +1.16, so the later
  layers do work there and the gain should be smaller at 96 than at 64.
- **How far each layer moves.** A measure that trains nothing: between two
  checkpoints of a saved run, the norm of each layer's change over the norm of
  its weights. A layer that barely moves gets little from its parameters, and
  its rate relative to its weights is the quantity to set, by part and by
  layer, where trial 5 set it by part.
- **A plain feed-forward part against a gated one, at equal parameters.** At
  a width of 32 an expert spends a matrix on its gate; whether the gate earns
  what it holds is not measured at this width.
- Imagined and dropped because the map already holds them: weights of a layer
  made from the token (the hash-routed layers), a memory written by counting
  (measure C's store), a wider stream between narrow layers (Attention
  Residuals, the variable-width track), an untied head through one shared
  matrix (low-rank heads lose, `docs/knowledge/layer-changes.md`).

### More ideas of the assistant's own (2026-12-11)

Same standing as the three above: hypotheses from this file's measures,
nothing queued, predicted or run.

- **Keys and queries that read the token's row.** In each attention the
  queries and the keys would be computed from the stream joined to the token's
  own row in the tied table, while the values keep reading the stream alone.
  Mechanism: matching an earlier occurrence of a token needs its identity, and
  by the fourth layer the stream has mixed it; the first layer's values gave
  every layer that identity for the values, and this gives it for the matching.
  It should show on the tokens whose pair with the token before appeared
  earlier in the text (2.057 nats at 64, 1.830 at 96, where a size step gains
  under half what it gains elsewhere). A gain elsewhere, or none there, says
  the mechanism is wrong. About 0.4% more parameters at width 64 (my count:
  the matrices of the queries and keys grow from 64 to 128 rows).
- **The learned routers removed.** The token's id explains 87 to 99% of the
  first expert a router chooses. This trial routes every routed layer by a
  hash of the token, as the three hash-routed layers already are, and drops the
  routers and the balancing loss. Rivals: the learned routers add nothing to
  the token's identity at this size, and the loss stays level with less compute;
  or they add a share by context, and the loss rises where the context
  dictates the token. `0219` took the token's row out of what a router reads;
  I did not find a trial that removes the routers. The gain, if any, is on the
  cost-adjusted score.
- **The word so far, given and not looked up.** To each token's input the sum
  of the rows of the tokens since the last one that starts a word, with no
  table and no parameter. Mechanism: 59% of the tokens sit inside a word and
  take 71% of what a size step gains, and the model recomputes the word so far
  at each of them through layers of width 64. Doubt: the spelling given to the
  rows lost (`0240`, `0243`), and Engram's word gram added 0.003; the summed
  rows differ from a hashed count, but the same result is likely.

## Session of 2026-12-12: the spread at the rate 0.032, and the framework made to repeat

The queue `runs/hill/queue4.txt` ended on 2026-12-11 at 14:20 with its six
commands done, none failed. Nothing ran on the training machine after it, so
its GPU stood idle for about a day: no line of this record handed it a next
task before the session ended. That is the fault the method names, and from
here every queue gets its next lines before the last one starts.

**The reference at the rate 0.032, four seeds** (`cobaye-0262` at the family's
seed, `0285`, `0286`, `0287` at seeds 1, 2 and 3; read from their reports):

| score | seed 0 | seed 1 | seed 2 | seed 3 | deviation | at 0.004, three seeds |
| --- | --- | --- | --- | --- | --- | --- |
| held-out bits per byte | 1.5869 | 1.5876 | 1.5870 | 1.5841 | 0.0016 | 0.0322 |
| hand-written texts | 2.2960 | 2.3088 | 2.3029 | 2.3013 | 0.0053 | 0.0093 |
| depot fixed texts | 1.8644 | 1.8698 | 1.8626 | 1.8891 | 0.0122 | 0.0405 |

- The decision of 13:05 expected the rate 0.032 to bring about 2.5 times the
  spread of 0.004. It brings less on all three scores: 1.8 times less on the
  hand-written texts, 3.3 times less on the depot's, 20 times less on the
  held-out part. So the prediction is refuted, and the cost the decision
  accepted is not paid. A guess at the mechanism, not measured: at the low rate
  a run ends far from where its loss would settle, so where it ends still
  depends on its draw; at the best rate each seed comes closer to the same
  level.
- Each of the three verdicts against `0262` is a trade-off on one seed, as a
  spread read from three runs at the old rate makes ordinary. They judge
  nothing.
- The threshold for a trial at one seed, three times √2 times the deviation
  of one run: 0.022 bits per byte on the hand-written texts, 0.007 on the
  held-out part, 0.052 on the depot's texts. Four runs give a deviation to
  within about 40%.

**Queued now** (`runs/hill/queue5.txt`): seeds 4 and 5 at the rate 0.032
(`cobaye-0288`, `0289`), each with the battery read against `0262` and the
three other seeds, about 80 minutes.

- **Hypothesis.** The deviation of four seeds is the reference's, not a low
  draw of it.
- **Predicted.** With six seeds, the hand-written texts' deviation lies
  between 0.003 and 0.008, and the held-out part's under 0.004.
- **Refuted.** Above 0.010 on the hand-written texts: four seeds then
  underestimated the spread, and every threshold above is too low.
- **What each result changes.** Under 0.004 on the hand-written texts, a trial
  at one seed can be read for a gap of 0.017 or more, which opens the bold
  trials of 8/12 to one seed each; above 0.008, every trial needs three seeds
  before its verdict means anything, and the queue is planned at three times
  the hours.

**What I do while they run** (no GPU): step 1 of the plan of 13:10, the
framework changed so that a training repeats. The sums the GPU orders by
itself go in a fixed order where more than two blocks of keys add into one
query's gradient, and the tile and path the autotuner picks by timing are
fixed in the code. Tests for both, then the speed of one step measured before
and after on the training machine, between two runs of the queue.

### The framework made to repeat, and its control written before it runs (2026-12-12)

Done without the GPU while seeds 4 and 5 trained: `wpt train --repeat`, the
default, tells PyTorch to use only operations that repeat, gives cuBLAS a
fixed workspace and puts Inductor in its deterministic mode, which chooses
kernels without timing them. The Triton attention kernels read the same
switch: the queries' gradients of exact attention and of the sparse tiles are
summed per tile of queries over the keys in their order instead of by atomic
additions, the lists of each row's choosers are in the queries' order, the
sparse path is chosen by a rule on the shape (tiles up to 8,192 rows of the
table) instead of by timing, and each autotuned kernel takes its first config
that fits. On the training machine's GPU, each pass in that mode gives the
same bits three times running and the PyTorch form's result, at 2 and 4
heads, exact and both sparse paths (`test_triton_kernels.py`, 6 passed).

**The control, queued after seeds 4 and 5** (`runs/hill/queue5.txt`), every
run without the dock's compile cache, so that Inductor compiles from nothing
in each, which is the case that never repeated before:

- `cobaye:32` twice with `--repeat` (`cobaye-0290`, `0291`) and once with
  `--no-repeat` (`0292`), each at its own commit of the same files and another
  hash, then their weights compared tensor by tensor
  (`runs/hill/compare_weights.py`);
- `cobaye:64-lr3.2e-2` twice with `--repeat` (`0293`, `0294`), the same way,
  the first read by the battery against `0262` with the four other seeds.

Written before they run:

- **Hypothesis.** The sources that made two runs part were the four found in
  the kernels and Inductor's timed choices, and no other.
- **Predicted.** `0290` and `0291` are equal in every tensor, and `0293` and
  `0294` too. `0292` differs from both. The repeat costs 5 to 25% of the
  training time at size 32, read from the logs' tokens per second against
  `0292`: the exact layers' backward pass does 7 tile products where it did 5,
  and the configs are the first in each list rather than the fastest.
- **Refuted.** Any tensor differs between two runs with `--repeat`: a source
  is left. The runs are then trained again with `--points-every 2` to find the
  first update where they part, as on 8/12.
- **What each result changes.** Equal: the strictest negative control passes
  again, the reference at 0.032 is trained with `--repeat` from here, and
  `0293` is its run at the family's seed. A cost above 30%: the first config
  of each list is replaced by the one Triton's cache shows this GPU chose,
  which keeps the repeat and wins back the speed, and the cost goes to the
  person who started the work as a question.

**What I do while they run:** read the Triton cache on the training machine
for the configs this GPU chose, to have the faster first configs ready; then
order the trials of 8/12 and of the talk of 11/12 by what each teaches for
its hours, and write the queue lines and predictions of the first ones.

### First trials on the reference at 0.032: the feed-forward parts removed (written before they run)

Ready trial 1 of 8/12, moved to the new reference's rate: `64-noshared-lr3.2e-2`
(the shared expert emptied, 2,613,610 parameters, 10% fewer),
`64-norouted-lr3.2e-2` (the routed experts emptied, 1,763,287, 39% fewer) and
`64-noffn-lr3.2e-2` (both, 1,472,983). Each is `cobaye-0295` to `0297`, with
`--repeat`, read by the battery against `0293`, the reference at the family's
seed in the same mode, with the five other seeds as the spread. They read the
reference's tokens, so the tokens per parameter rise from 37 to 41, 60 and 72,
written beside each gap. Queued after the control, about two hours in all.

- **Hypothesis.** A parameter at work on every token is worth more than one at
  work on 1 token in 8, so per parameter the shared expert carries several
  times what the routed ones carry.
- **Predicted** (hand-written texts, bits per byte, worse by): without the
  shared expert 0.04 to 0.12; without the routed experts 0.02 to 0.06, though
  they hold four times the parameters; without both, about the sum. On the
  cost-adjusted score, the routed experts' removal comes out ahead of the
  reference by its footprint (about 0.04 by footprint alone, less its loss).
- **Refuted.** The routed experts cost more than the shared one to remove:
  then the routed parameters are worth at least as much each, and the reason
  to keep the experts is their capacity, not their compute.
- **What each result changes.** Routed removal under 0.03: the experts are
  footprint the regime does not use, the cost-adjusted score gains, and the
  next trial gives their parameters to width or depth. Above 0.06: they carry
  knowledge the dense part cannot, and the map gets a first point for their
  worth per parameter against tokens per parameter. A sum of the two removals
  far from the both-removed gap is an interaction between the parts, to place
  on the map.
- **Known limit.** One seed each: a gap under 0.022 on the hand-written texts
  is not shown.

A mistake of mine, caught before it cost a run: the three ablation rows at
0.032 already stood in `cobaye.json` since 8/12, identical, and I wrote them a
second time, which the order refuses ("named more than once"). Caught by the
family's count test in a separate checkout on the training machine
(a second clone of the repository on the GPU machine, made so that tests never run in the
worktree the queue switches between commits); the copies are removed. Two
failures of that test run are older than today and outside this work: a row
of another family whose latent does not split into its groups, and a test
that cannot write a git commit object on that machine.

### The routers at both extremes (written before they run)

`hash_layers` is now a model setting (3 before, fixed in the code): the
first layers whose experts are chosen by a hash of the token id, with no
router. Two trials bracket it on the reference at 0.032 with `--repeat`:
`64-hash0-lr3.2e-2` (every layer routed by a learned router, `cobaye-0298`)
and `64-hashall-lr3.2e-2` (no router anywhere, `cobaye-0299`), each read
against `0293` with the five seeds. Queued after the ablations, 80 minutes.

- **Hypothesis.** At 37 tokens per parameter and width 64 a router learns
  the token's identity and little else (the token id explains 87 to 99% of
  the first expert chosen), so a learned router is a hash that costs
  balancing and compute.
- **Predicted.** Both within 0.022 bits per byte of the reference on the
  hand-written texts; the no-router model a little ahead on the cost-adjusted
  score, by its routers' footprint only (under 1% of the parameters).
- **Refuted.** No router worse by 0.03 or more: the share of choices the
  context makes (1 to 13%) carries what the token cannot, and routing by
  context is an axis that already pays at this size.
- **What each result changes.** Level: the routed experts are, in this
  regime, a table indexed by the token, which a lookup could hold with no
  product at all; the next trial replaces them with one and reads the
  footprint and the compute it frees. Worse without routers: the map gets a
  first point where routing by context pays, and the next measure is the
  same pair at width 96 to see whether it pays more as the model widens. All
  routers better than three hashed layers: the 3 fixed in the code was wrong
  for this regime.

### The size of an update at both extremes (written before they run)

Ready trial 2 of 8/12, rows already in the family: `64-b32k-lr3.2e-2` (a
quarter of the tokens per update, four times the updates, `cobaye-0300`) and
`64-b524k-lr3.2e-2` (four times the tokens, a quarter of the updates,
`cobaye-0301`), at the rate 0.032, with `--repeat`, read against `0293` with
the five seeds. Queued after the routers, 80 minutes.

- **Rival hypotheses.** (a) The number of updates binds: the reference makes
  about 811, and a quarter of them (about 200) leaves the matrices short of
  steps. (b) The windows per update bind in the last stages, where the
  reference has 4 windows of 32,768 tokens per update; the small update
  takes 1, and its gradient over one text is noisier.
- **Predicted.** Under (a) the large update loses 0.05 or more on the
  hand-written texts and the small one gains up to 0.03. Under (b) the small
  update loses and the large one does not. Under both, the reference sits
  near the best and both lose.
- **Refuted.** Both within 0.022: the update's size is not a lever in this
  regime, and the batch's question leaves the map's open list for this size.
- **What each result changes.** (a) holds: the regime is short of steps, the
  map gets the number of updates as the binding constraint at 37 tokens per
  parameter, and the next trial halves the update with the rate set by the
  square-root rule. (b) holds: the stages, not the update, set the noise, and
  the next trial keeps the update and gives the long stages more windows.

### Queries and keys that read the token's row (written before it runs)

Built today, a model setting `token_matching`: in every window, exact and
sparse layer, the queries (and the keys where the layer makes them) add a
product of the token's own row of the tied table, RMS-normalized, to what
they read of the stream. The products start at zero, so the model starts as
the reference (`test_model.py`, and the cache reads it as the whole text
does, `test_cache.py`). The idea of 11/12 gave it "about 0.4% more
parameters"; the count is 139,264, 4.8% (`64-qkrow-lr3.2e-2`: 3,043,178
against 2,903,914), because the heads are 128 wide on a stream of 64, so
each query or key product of the row is as large as the layer's own.

`cobaye-0302`, one seed, `--repeat`, read against `0293` with the five seeds,
queued after the update sizes.

- **Hypothesis.** Matching an earlier occurrence of a token needs its
  identity, which by the fourth layer the stream has mixed away; the first
  layer's values gave every layer that identity for what is read, and this
  gives it for where to look.
- **Predicted.** The gain sits on what is read from the context: the copying
  scores and the context curves past 128 tokens move most, the first 16
  tokens' curve least. On the hand-written texts about 0.015 bits per byte
  (my count: the tokens whose pair with the token before appeared earlier
  in the text, at 2.06 nats each, losing a tenth of their loss), which is
  under the 0.022 one seed can show. So this run only sorts: it says
  whether the gain shows where the mechanism puts it, and three seeds
  follow only if it does.
- **Refuted.** A gain spread evenly over the context curves, or none on
  copying: the identity was not what the matching lacked. A loss on the
  cost-adjusted score is expected either way, from 4.8% more footprint, and
  is not the refutation.
- **What each result changes.** Shown where predicted: the map gets an axis,
  how much of the token's identity the matching keeps, and the next trial
  gives it at a lower cost (a product into a smaller space, or the queries
  only). Not shown: the stream keeps the identity well enough at this depth,
  and the idea is written closed for this regime, open for deeper models.

### The first four commands failed, two faults of mine (2026-12-12, 14:40)

Read from the queue's record once seeds 4 and 5 should have ended:

- **Seed 4 (`cobaye-0288`) crashed in stage 8, twice** (the job restarts
  once by itself). Its worker started five minutes after the command, after
  the repeat mode was pushed, so it trained with `--repeat` on. In stage 8
  (windows of 16,384 tokens) the sparse layers take the path by rows, whose
  ordered lists of choosers I had built with a boolean mask and a
  `bincount`; both wait on the host, which a pass recorded as a CUDA graph
  forbids ("operation not permitted when stream is capturing"). The six
  kernel tests had passed because none recorded a graph. Fixed at
  `b6e4a76ffb`: the pairs are sorted with the empty ones past every row, and
  each list's start is found by `searchsorted`, with nothing read back; a
  test now records the lists in a CUDA graph and compares them with the
  queries' order.
- **Seed 5 (`cobaye-0289`) was refused** by the order: the ablation rows I
  had written twice. Fixed earlier (`83d1b16308`).
- Both evaluations failed for want of their model.
- A lesson for the queue: a push to the branch changes what a queued command
  runs as soon as its worker starts, which can be minutes after the command.
  From here, a change of code reaches the queue only through commands that
  name a commit.

The control runs `0290` to `0292` were made from commits with the fault and
are replaced; the queue from its line 7 is rewritten on commits of the fixed
code. New numbers, so no folder is reused: the control at size 32 is
`0303` and `0304` (`--repeat`) and `0305` (`--no-repeat`); the control at 64
keeps `0293` and `0294`; seeds 4 and 5 are trained again with `--repeat` as
`0306` and `0307`, since the reference trains in that mode from now on;
then `0293` is read against `0262` with the five seeds, and the trials
`0295` to `0302` follow as written above, each read against `0293` with
seeds 1 to 5. The spread mixes three seeds trained without the repeat and
two with it; the mode changes only roundings, so it should not move a
seed's level, a guess that the two groups' levels will test.

## Ideas of the talk of 11/12, built (2026-12-12, afternoon)

The person who started the work asked to go on with the ideas of the talk.
Where each stands:

- **How far each layer moves, and the tied table's norm**: measures that
  train nothing, on points of a saved run. The rerun of seed 4 (`0306`) now
  keeps its weights every 50 updates (`--points-every 50`, an option that
  changes nothing computed), so both are read from it once it ends. Not put
  on `0293`, whose weights the control compares bit for bit.
- **A loss at every layer**: built (`layer_losses`), queued below.
- **A tokenization that varies at each reading (BPE-dropout)**: not built.
  It changes the tokens a run reads, which the rules of a trial forbid; it
  is a change to the corpus, the person's to decide. Question written for
  them.
- **The tied table started from the corpus's co-occurrence counts**: not
  built yet. The way in is an order's start model, but a start model made by
  a script carries no training compute in its provenance, so the battery
  would give it no cost-adjusted score; the count of what the init costs
  has to be written first.
- **Schedule-free optimization**: not built; its published results put it
  level with a schedule that holds then falls, which the old journal
  measured level here too, so its expected gain is under what one seed shows.
- **The word so far, given as a sum of rows**: not built; the spelling given
  to the rows lost twice and Engram's word gram gained 0.003, so the same
  result is likely.

**Still a question for the person who started the work, the largest gain
measured so far**: the store of plain text read at use (measure C of 8/12)
lowers the bits per byte by 0.13 with the whole corpus as its store, ten
times any trial's gap. Whether it counts depends on how its bytes count in
the usage footprint, which only they can rule.

### A loss at every layer (written before it runs)

`64-layerloss-lr3.2e-2` (`cobaye-0308`): in training, the next-token loss is
also read at each of the ten layers before the last, through the final norm
and the tied head, each at weight 1, as the last layer's; validation and the
battery read the last layer alone. No parameter added; the head is read
eleven times per token in training, so its training compute is about five
times the reference's (counted). `--repeat`, read against `0293`.

- **My hypothesis.** At width 64 the first three layers remove most of the
  loss (+1.50, +1.40, +0.85 nats) and the sixth +0.02, so later layers hold
  capacity no signal asks them to use; a loss at each one asks every layer
  to carry what predicts the next token.
- **The rival, from published work** (deep supervision and early exits in
  language models, e.g. LayerSkip, arXiv 2404.16710, read from its abstract
  only): pulling every layer's output toward the vocabulary leaves less room
  for what later layers need, and the last layer's loss gets a little worse.
- **Predicted, by the rival, which I hold the likelier:** the hand-written
  texts worse by 0.01 to 0.05 bits per byte, the cost-adjusted score worse
  still by the compute.
- **Refuted.** A gain of 0.022 or more on the hand-written texts: then the
  later layers were short of a signal, and the next trial brackets the weight
  (0.1 and 3) and reads where along the depth the gain comes from.
- **What a loss changes.** The idea closes for this regime, and the map gets
  that this model's later layers are not under-used for want of a signal: the
  small share of loss they remove is what they can remove.

**The tied table from co-occurrence counts: the cheapest measure first.**
Before building the counts, a bracket that bounds what any start of the
table can give: the reference started with its table taken from a trained
run of another seed (`0285`), every other weight drawn as usual. No start
made from counts can beat a table already trained on the same corpus, so a
gain under 0.022 for this oracle closes the idea in this regime, and a large
one says the table's start is worth building. The way in is an order's start
model (`wpt train --start` a local folder), which the family can only give
per size through columns `start.model` and `start.sha256`; whether a column
may be empty for the other sizes, and how the battery counts a start model
that no training made, are to be read in the code before anything is built.
Not queued.


### The control passes: two whole trainings give the same weights (15:05)

`0303` and `0304` (`cobaye:32`, `--repeat`, two commits of the same files,
both logs show they trained) give the same 307 tensors bit for bit, and the
same losses at every evaluation. `0305` (`--no-repeat`) parts from them at
the first evaluation (train loss 10.1137 against 10.1104) and ends 0.0056
above them in validation loss, inside the spread. The strictest negative
control holds again, as the decision of 11/12 asked.

The speed, against the prediction (repeat costs 5 to 25% of tokens/s):

- Over the whole run, repeat is **faster**: 576 and 574 s against 620 s.
  The first three stages take 159 s against 229 s, because the run
  without repeat times every candidate kernel (`--no-compile-cache`)
  and the ordered one takes the first. So the prediction fails on the
  whole run, for a reason it did not name: timing the candidates costs
  more than it saves in a run this short.
- At long windows the ordered sums cost what was predicted and more:
  stage 8 (16,384 tokens) 93 s against 68 s, +37%; stage 9 (32,768)
  108 s against 89 s, +21%; stages 5 to 7 within 3 s of each other. The
  cost sits in the attention's backward pass, where a tile of queries
  now loops over every block of keys instead of each block adding into
  the queries.
- What it changes: repeat stays on by default. At this size a run is
  shorter with it, and every comparison gets a control that is exact. At
  sizes where the long-window stages dominate, the cost is up to a third
  of those stages; `--no-repeat` is there for runs that are not compared.

### The tokenization that varies at each reading: kept as a track

The person who started the work rules (12/12): BPE-dropout is kept as a
track, not run now. Written here so a later session finds it: it changes
the tokens a run reads, so it is measured against a reference that reads
the same varied tokens, or as a change of the corpus the person decides.

### The store of plain text: ways to count it, asked of the person

The person asked for solutions to how the store counts in the usage
footprint. The reference holds 2,903,914 parameters and computes with
1,957,738 per token (footprint 2.38M, their geometric mean). The full
store of measure C is 106M tokens; kept as the tokens and a suffix array,
6 bytes a token, it is 638 MB, about 319M parameters at 2 bytes each.

1. **Counted as held parameters, at their bytes.** The held count grows
   111 times, the footprint 10.5 times, which costs 0.34 bits per byte
   against a gain of 0.13: a loss of 0.21. Since the footprint is a
   geometric mean, once the store dominates, each doubling of it costs
   0.05 and gains about 0.032 (the corrected slope), so no store size
   pays. It would pay only at about 0.3 bytes per corpus token, a
   compression no known store reaches with its gain intact.
2. **A term of its own for what sits on disk.** The Pocket series runs
   short of memory and compute, not of disk, and a store read by a few
   lookups per token can stay on disk. It would get its own weight per
   doubling of its bytes, set by the person, and its lookups would count
   in the time to use. This is a ruling on value, not a measure.
3. **Not fused at all.** The model is judged without the store, as now,
   and the store is written on the map as a trade-off of its own: bits
   gained against bytes on disk and lookups per token. The instrument
   does not change.
4. **The store as a teacher in training, gone at use.** Measure C says the
   weights did not keep what they read. The counts can instead be given to
   training as soft targets mixed into the next-token loss, so the model
   is pushed to keep them and nothing is added at use: the footprint is
   unchanged and only the training compute grows. This needs no ruling,
   and it is a trial like any other.

My recommendation: 3 for the store itself, and 4 as the next trial, since
it turns the finding into a change of the objective that the score
already knows how to judge.

### Where the store's gain sits, and the store pruned (written before it runs)

From measure C's own output (`ngram-0260.json`), full store: 70% of the
gain comes from tokens whose longest context found is 2 or 3 tokens
(37% and 34%; median counts of those contexts 25 and 4), 15% from 4
tokens, 3% from 1 token, 11% from 5 to 8. So what the weights did not
keep is mostly word pairs and triples seen a few times, not long
passages.

**Measure C2** (`runs/hill/ngram_prune.py`, on the Windows processor,
beside the queue): contexts of 1 to 4 tokens over the whole store, only
the (context, next token) pairs seen at least m times kept, m = 1, 2, 4,
8, 32; gain per m with the same fitting on half the texts, and the
entries kept.

- Predicted: at m = 1, about 0.11 (the 88% of the gain that contexts of
  1 to 4 carry), with some 150M entries; at m = 8, under 0.04 with some
  10M. Under the strict count (an entry at 8 bytes, 4 parameters' worth
  at 2 bytes each), the store costs 0.05 × log2(1 + 4E / 2.9M) bits, so
  no m pays: 0.19 at E = 10M.
- Refuted: an m whose gain beats that cost. Then strict counting is
  enough for a pruned store to win, and solution 1 needs no ruling of
  value, only the bytes of a real store.
- What it changes either way: the gain against the entries is the curve
  any ruling of the person would be applied to, so it is measured before
  they rule.

### The store against the weights, per doubling of the footprint

The size step 64 to 96 (the curve of 12/5) gains 0.231 bits per byte on
the hand-written texts for about twice the parameters, the step's tokens
growing with them. The full store gains 0.132 for about 10.5 times the
footprint under the strict count, about 0.04 per doubling. So per
doubling of the footprint the weights give about six times what the
store gives (**inferred** from two measures; confound: the size step
also reads twice the tokens, the store reads none). Whatever ruling
counts the store's bytes, it loses to a larger model of the same bytes.
Its worth lies in what weights lack: it can change after training, it
holds rare sequences exactly from one reading, and it can hold text the
model never read. That is what solution 3 would judge it on.

### New candidates (12/12), after removing what is held

Seven candidates removed because the record or `docs/knowledge` holds
them: Engram's rows at another rate (`table_lr_factor`, written 12/5,
never run), the memory head, coarse weights at an equal number of bytes
(`bits-and-parameters.md`), a larger teacher (`teachers-and-specialists.md`),
repeated readings (`reading-scarce-text.md`), early exit at use (a
follow-up of `0308`, if the losses at every layer cost little), and the
store itself. What remains:

1. **The share of the vocabulary a generated token scores.** The tied
   output head is 1,048,576 of the reference's 1,957,738 parameters one
   token computes with: more than half the active count. A head that
   scores a group of tokens first, then the tokens of one group (a
   hierarchical or adaptive output, Grave et al. 2017, arXiv 1609.04309),
   reads 2,048 frequent tokens and one group of the rest, about 250K
   parameters instead of 1.05M. Active falls to about 1.15M, the
   footprint by a factor 0.77: 0.038 bits on the cost-adjusted score if
   the bits per byte cost nothing, and the published result is a small
   loss or none. Axis: the share of the vocabulary read per generated
   token. **Needs a ruling**: the score adds the whole head to the active
   count in the evaluation code, which a trial may not change.
2. **Width in training only, folded at use.** Each matrix trained as a
   product of two (inner width four times), multiplied back into one
   matrix when the model is saved (linear over-parameterization,
   ExpandNets, arXiv 1811.10495). Footprint unchanged; training compute
   about four times the layers'. Axis: the training-only width ratio.
   The published gains are on image models trained by SGD; an optimizer
   that orthogonalizes each update, as here, may remove the acceleration
   a product gives, so predicted: within the spread.
3. **The counts as soft targets in training** (solution 4 above). Axis:
   how much of each token's target comes from counts. Predicted 0.01 to
   0.03, since at 37 tokens per parameter the data term weighs as much as
   the size term (12/6), and a full distribution per token is more signal
   per token.

### The person's view on the store (12/12)

The store is a lookup that can live on disk or in the system's memory,
not in the accelerator's memory, and it costs a few lookups per token,
not compute. So it should count in the usage footprint mostly as disk,
not as parameters held. This answers the comparison above: weights and
store do not cost the same kind of bytes, so "per doubling of the
footprint" compares two currencies. Being worked out: a disk term with
its own weight, and the lookups counted in the time per token.

### Measure C2: the store pruned keeps most of its gain (15:12)

| pairs kept | entries | gain (bits per byte) |
| --- | --- | --- |
| all (m = 1) | 170,331,871 | 0.1342 ± 0.0034 |
| seen 2+ times | 34,996,640 | 0.1236 ± 0.0032 |
| 4+ | 11,825,894 | 0.1012 ± 0.0028 |
| 8+ | 5,030,408 | 0.0775 ± 0.0022 |
| 32+ | 1,072,021 | 0.0342 ± 0.0010 |

- The prediction fails on the gain: at m = 8 it predicted under 0.04
  and the store keeps 0.078; a fifth of the entries (m = 2) keeps 92%
  of the gain. The entries matched the prediction (170M at m = 1). So
  the pairs seen once carry little: what the weights miss is pairs seen
  a few times, not once.
- Under the strict count (an entry as 4 parameters held) every m still
  loses: at m = 32, 0.065 of cost against 0.034. As predicted.
- The person proposes (12/12) to split the footprint into tiers: what
  must sit in fast memory for compute (attention, experts), and what is
  read by a few slower lookups (system memory, disk). With a rate per
  tier, from what a byte of each costs, the store counts at its tier's
  rate. At a disk rate of 1/100 of fast memory, m = 2 to 4 nets about
  +0.09 on the cost-adjusted score; at a system-memory rate of 1/4,
  only m = 32 nets anything (+0.011). The tier decides.

### The instrument changes: a storage tier in the footprint (15:20)

Ruled by the person who started the work (12/12), on main as
`77647c5939` and here as `da9b5aa74f`: what a model reads from storage
by a few lookups per token, its folder's `store/`, counts among the
parameters held at 0.01 of a byte of memory per byte, two bytes a
parameter, and nothing per token. System memory counts as memory, since
on unified memory (phones, many laptops) it is the one memory the
processors share. A model without a store scores as before to the last
digit, so no control is run again for it. Rates provisional, to be set
again against real devices.

Next, built on this branch: the pruned store as a part of the model
folder, built from the tokens a step trained on, its mixing weights
fitted on the corpus's held-out part (never on the battery's texts), and
read by the battery like any model.

### The queue cut to large changes (ruled 12/12, 15:35)

The person who started the work found the queue full of details:
controls, extra seeds, settings moved inside their known range. Ruled:
the compute runs large changes and parts removed whole. Dropped before
they started: seed 5 (`0307`), `hash0`, `hashall`, `b32k`, `b524k`,
`qkrow` (`0298` to `0302`); their predictions above stay unanswered.
Kept: seed 4 (`0306`, already running, its kept points serve the layer
motion measure), the reference's evaluation, the three parts removed
whole (`0295` to `0297`) and the loss at every layer (`0308`). Seeds of
the trials' evaluations: `0285`, `0286`, `0287`, `0306`. Next on the
compute: the store as a part of the model, the counts as soft targets,
the hierarchical output, as each is built.

The control at the reference's size passes too: `0293` and `0294`
(`cobaye:64-lr3.2e-2`, two commits of the same files) give the same 307
tensors bit for bit, each run trained in about 22 minutes.

## The reference moves to size 32 at 100 tokens per parameter (ruled 12/12, 16:00)

Ruled by the person who started the work: every track starts at size 32,
and a run reads at least 100 tokens per parameter, since the corpus is
Pocket's and Pocket's models read that many and more. The rate is 0.032,
carried from size 64 by the optimizer's rule (updates orthogonalized, so
the best rate moves little with the width), not searched.

`32-t100`: `cobaye:32` (1,093,754 parameters) on 109,375,400 tokens, about
26 minutes a run. Reference `0309` at the family's seed, seeds 1 to 3
(`0310` to `0312`) for the spread, all with `--repeat`. No repeat control
is run for it: the code is the one whose control passed at sizes 32 and
64 today, and only the order's numbers change.

The four trials moved from size 64, each against `0309` with the three
seeds, reading the reference's tokens:

- `32-t100-noshared` (`0313`), `32-t100-norouted` (`0314`),
  `32-t100-noffn` (`0315`): the parts removed whole.
  **Already known**: a small mixture of experts at best ties a dense model
  of equal parameters and needs E/k times the tokens before it pays
  (`experts-and-loops.md`, published, agreed, measured from 44M up); with
  32 experts and 4 per token here, each routed expert reads an eighth of
  the tokens, so 12.5 per parameter of its own. Nothing measures removing
  either part at fixed tokens under 44M parameters, so the question is
  open in this regime.
  **Predicted**: the same signs as written for size 64, the shared
  expert's removal costing more per parameter than the routed ones'; at
  100 tokens per parameter the routed experts read more each, so their
  removal costs more than it would at 37: 0.03 to 0.08 on the
  hand-written texts. **Refuted**: the routed removal under 0.02, which
  would say they are footprint this regime does not use, or the shared
  removal costing less than the routed one.
- `32-t100-layerloss` (`0316`): the loss at every layer, prediction as
  written for `0308`. **Already known**: published early-exit training
  (LayerSkip) weighs the layers' losses lightly and reports the last
  layer's loss level or slightly worse; nothing at this size. Kept as a
  trial since weight 1 at every layer is far past the published range.

The 64 trials (`0295` to `0297`, `0308`) are taken out of the queue
before they start.

### The store as a part of the model (written before it runs)

Built (`wpt_model/store.py`, `scripts/build_store.py`): a model folder
gets a store of the (context, next token) pairs of 1 to 4 tokens seen at
least twice in the tokens it trained on, in `store/ngram.safetensors`
(16 bytes a context, 6 a continuation). Every scoring pass mixes the
longest context's distribution into the model's, by one weight per order
and bucket of the context's count, fitted on the first 2M tokens of the
corpus's held-out part, never on the battery's texts. The usage
footprint counts the file at the storage rate (0.01 of memory per byte).

Trial `32-t100` + store against `32-t100` alone, at each of the four
seeds (`0309` to `0312`, each read against its own model without a
store): one store per trained model, so the gap is read on four seeds.

- **Already known**: measure C and C2 here (gain 0.124 at size 64 and
  37 tokens per parameter for contexts of 1 to 4 seen twice); published
  work mixes counted N-grams with neural models and gains most where the
  model is small (infini-gram, arXiv 2401.17377, from its abstract). Not
  measured: a smaller model at 100 tokens per parameter, scored with its
  footprint counted.
- **Hypothesis**: a model of 1.1M parameters keeps less of the word
  pairs and triples it read than one of 2.9M, even at 100 tokens per
  parameter, so the store gives at least what it gave at 64.
- **Predicted**: hand-written texts better by 0.12 to 0.20 bits per
  byte; the store about 400 MB (some 12M contexts and 35M continuations),
  the footprint times 1.7, a cost of about 0.08; so the cost-adjusted
  score better by 0.04 to 0.12. Held-out and depot texts better too.
- **Refuted**: a bits per byte gain under 0.06, or a cost-adjusted gain
  under 0.022 on the paired seeds. Then the store does not pay at this
  storage rate in this regime, and the next measure is the pruning that
  maximizes the net (m = 4, 8).
- **Confound**: the held-out score reads the corpus's held-out part, the
  start of which fitted the ~25 mixing weights; it never decides alone.

### How far each layer moves, and the table's norm (seed 4's kept points)

`runs/hill/motion.py` on `0306` (64 at 0.032, points every 50 updates),
the relative change |ΔW|/|W| of each layer's attention and experts
between points, matrices only:

- Every layer moves about as much as every other, at every point: 1.1
  to 1.3 over updates 50 to 100, 0.28 to 0.33 per 50 updates from 400 to
  650, 0.11 after the rate's first drop, 0.04 after the second. No layer
  settles before the others; the later layers, which remove a few
  hundredths of a nat of loss, change as fast as the first ones.
- At update 650, under the full rate, the weights still change by about
  30% of their norm every 50 updates: the high-rate phase ends before the
  weights settle, and the drops of the rate do the settling.
- The tied table's mean square grows from 0.23 (update 50) to 0.56
  (650), then falls back to 0.54 as the rate drops (weight decay with
  smaller updates).
- What it changes: nothing about the loss at every layer, against what
  I first wrote here. The optimizer orthogonalizes each matrix's update
  and scales it to a fixed size, so every matrix moves by about the rate
  times its own scale whatever its gradient: equal motion across depth
  follows from the optimizer (**proved**, by its definition) and says
  nothing of how much signal a layer gets. A measure of the signal would
  read the gradients' norms before the orthogonalization, which the kept
  points do not hold.

### Next to build: the counts as soft targets (no store at use)

The store built before training (same counts, contexts of 1 to 4 seen
twice, each context's continuations cut to its 16 most frequent), read by
the training method: at each place whose context the store holds, the
loss adds β times the cross-entropy against the store's distribution,
Σₑ qₑ (log Σ exp s − sₑ) over the context's continuations e. That needs
the scores at the continuations only (the hidden state times each
continuation's row of the tied table) and the log-sum-exp the next-token
loss already computes, so the scores of the whole vocabulary are never
held. The store is dropped when the model is saved: footprint unchanged,
training compute up by the sparse products (16 per token, small against
the head's 16,384).

- **Already known**: distillation from a teacher helps most when the
  student reads few tokens (`teachers-and-specialists.md`); an N-gram
  teacher is the cheapest teacher there is, with no training compute of
  its own. Nothing here measures it.
- To write before it runs: the prediction against `32-t100` and β at both
  ends (0.1 and 1), as a dose.

The build checked end to end on `0303` (size 32, 40M tokens, a control
run): 6,842,587 contexts and 13,270,067 continuations, counted in 58 s;
on the 2M held-out tokens the fitted mix gives 7.40 bits per token
against 9.05 for the model alone; `wpt eval` loads the folder with its
store, ships the store's file to the GPU's process and reads every test
(hand-written texts 3.19 with the store; `0303` alone was never
evaluated, so no gap from this check). Two faults of mine found by it and
fixed before the queue reaches the builds: the build first counted the
family's whole corpus (856M tokens) instead of the 40M the step read,
and fitted on the processor, too slow; it now reads `prefix_tokens` from
the provenance and fits on the GPU.

### Cycle time: the same answers sooner, on the same GPU (2026-12-12)

The person asked for the same information sooner without renting GPUs.
Measured on queue 5: training a `32-t100` takes 28 min, the whole
`pretraining` battery 21 min (the probes alone about 10), so the
battery was half of the queue's 8 hours while the method gives sorting
to the bits per byte. Ruled by the person: sort with
`bits_per_byte fixed_depot_texts fixed_written_texts` (the cost-adjusted
score follows from them; no test changes, only fewer run); the whole
battery only for the reference and for a trial that passes the sort.
Queue 5's later evaluations are cut that way (the reference `0309`
keeps the whole battery).

Training: stages 1 to 4 take about 75 s each for the same 12.6M tokens
whether a window holds 128 or 1,024 tokens, about 168k tokens/s, about
1 TFLOP/s of model compute on a GPU that does tens: the time is a fixed
cost per update, not the model's arithmetic. Each stage also compiles
anew (600 to 1,400 new compile files sent per stage). A profiled update
(`--profile-update 50 --stop-after-updates 60`, stage 1) is queued right
after `0310`.

- Prediction: no single model kernel takes most of the update; the time
  goes to many small kernels (layers × experts' dispatch, the optimizer's
  per-matrix steps) and to the host between them. Refuted if one kernel
  takes over half of the update's GPU time, or if the GPU is idle over
  half of it.
- What each result changes: many small kernels → fuse or batch them (the
  optimizer over stacked matrices, the experts' dispatch), worth 2 to 5
  times on every trial; one kernel → rewrite or replace that kernel; an
  idle GPU → the host or the data loading, to overlap.

**Where a run's time went, and two faults of mine (2026-12-12).** A
`32-t100` run of 28 min spends about 6 min finding its corpus (the
freight read the dock's 1,192 delivery notes one after the other) and
3 to 4 min unpacking the compile cache (70k to 79k files from 17 to 25
archives, one more archive per run), so about 17 min train. The notes are
now read 16 at a time: 12 s for the 1,192 (b430d82a83, and on the
queue's pin as 5c17feec2d, which is `85ba851169` plus that change only,
so the seeds and trials keep the reference's training code). The freight
tests fail the same 3 on Windows with and without it.

Faults: the test evaluation of the store ran on the GPU beside the
training of `0310`; its first stage took 924 s against 75 s for
`0309`'s, likely from the GPU's memory spilling into the machine's
memory, and the run then went silent 20 min in its third stage until the
queue stopped it (checkpoint at update 284, resumed later in the queue).
Nothing else runs on the GPU beside a training from now on. Then I took
the profile run's 4 silent minutes of start for a hang and stopped it;
it is queued again after `0311`.

The compile cache: each run's local worker had a temporary folder, so it
fetched and unpacked every archive of the dock's cache again (3 to 4
min). A local worker now keeps its compile cache in the machine's cache
folder and fetches only the archives it never unpacked (7fc6456d2a and
770c38532a on the queue's pin, which adds to `85ba851169` only the two
start fixes: no model or training code). The first run on it fetches
everything once. Expected: a run's start falls from about 10 min to
about 1, so a `32-t100` from 28 min to about 19. To check on the next
runs' logs: the time from the queue's start of a run to its first stage.

**The store as a model part: kept on 3 seeds, 1 to come (2026-12-12).**
Built on `0309`, `0311` and `0312` (contexts of 1 to 4 tokens seen at
least twice in the 109M tokens the model read: 17.6M contexts, 36.0M
continuations, 498 MB, built in under 4 min), each evaluated with the
sorting tests against its own model, the two others as seeds:

- hand-written texts: -0.165, -0.172, -0.164 bits per byte;
- held-out: -0.230, -0.239, -0.217;
- footprint term +0.086 (held 1.09M → 3.58M parameter-equivalents at the
  storage rate; active unchanged);
- cost-adjusted score: -0.079, -0.086, -0.079 (each ± 0.004); verdict
  "better" on every compared score, no loss.

Against the prediction written before (+0.12 to +0.20 bits per byte, net
+0.04 to +0.12): inside both, in the upper half for bits per byte. The
gap between seeds (0.008) is a tenth of the gain. `0310` (seed 1) is
trained again at the end of queue 5, its resume having been refused
(the checkpoint's settings differed), with its store. Open: the whole
battery on a store model (its guardrails, recall and copying above
all), the store's size against its gain (min count 4 or 8 halves the
disk for part of the gain, measure C2), and whether a store read during
training (counts as soft targets) adds to it.

**`0313` (no shared expert), sorted on one seed: worse.** Hand-written
texts +0.033 bits per byte against `0309`, footprint term -0.011,
cost-adjusted +0.021 ± 0.001; verdict "worse" (bits per byte and end of
text). Removing the shared expert's 71k parameters (6.5% of the model)
costs more than they weigh in the footprint. Read against the routed
removal (`0314`) for the prediction's second half.

### Five parts taken out, at low priority (written before they run, 2026-12-12)

The person recalls these removals as tried, each "much worse for as much
compute"; no record, commit, issue or Notion page holds them, and the
code had no switch for three of them, so none ran on the current model
(since `ae41b10375`). Queued at the end of queue 5, after anything else
added before they start. Each against `0309`, one seed, sorting tests.
One seed's noise on the hand-written texts is about 0.024 (`0309`,
`0311`, `0312`: 2.505, 2.552, 2.523), so a single run sees a loss of
0.05 or more, which is what "much worse" means; smaller effects need
seeds.

- `32-t100-nottt`: In-Place TTT out of layers 1 and 7 (2,368 parameters,
  0.2%). Mechanism: its update needs chunks of 1,000 tokens, so it acts
  only on long windows, and a model this narrow has little to adapt.
  Predicted: within ±0.02 on the hand-written texts. Refuted: worse by
  0.05 or more.
- `32-t100-oneresidual`: Attention Residuals with one group: each
  sublayer reads a learned mix of the embedding and the running sum of
  every output, the nearest the code has to a plain residual stream (a
  confound: a two-source softmax mix, not a plain sum). Predicted: worse
  by 0.01 to 0.05 (*DepthBench* finds depth pays less without the full
  form). Refuted: better, or worse by more than 0.10.
- `32-t100-constant`: the rate held to the end, no drops, the average
  of the last states kept (issue #109's plan). Predicted: worse by 0.02
  to 0.06, the average undoing part of the drops' work (trial 12).
  Refuted: level or better, which would make the drops useless here.
- `32-t100-muon`: NorMuon's row normalization out (plain Muon's update).
  Predicted: within ±0.02. Refuted: worse by 0.05 or more.
- `32-t100-plaindecay`: the decay everywhere instead of only where it
  agrees with the update. Predicted: within ±0.02. Refuted: worse by
  0.05 or more.

What each changes: a part within its noise and cheaper without is a
candidate to drop, measured then on seeds; a part much worse without
confirms the person's memory and closes it on the map.

The paper the person added (*MuonGS*, arXiv 2610.37647, read from its
Notion note): Muon's update with its component along the weights taken
out, no decay, the weights' norm then growing like √t; 7 to 15% fewer
tokens for the same loss at 160M and 400M, extrapolated from a fitted
curve. At this size 10% of the tokens is worth under 0.01 bits per byte
(our size-and-tokens slope), under one seed's noise, and the optimizer
measure above comes first; kept as a track, not queued.

**`32-t100-delta2` (written before it runs).** Gated DeltaNet in window
layers 2 and 5, at 100 tokens per parameter. **Already known**: at size
96 and the usual tokens (`0248`) it led early and ended level; at 4
times the tokens (`0252`) it still led at the end in validation loss
(-0.032), its bits per byte never measured (the run failed in its
sample); published hybrids gain from about 300M, not below 200M
(`layer-changes.md`). The person's paper (*Flash-GDN2*, arXiv
2612.14177) is about Gated DeltaNet-2's stability and kernels, no
architecture of its own; version 2 is not in the code. Mechanism: a
matrix state per head reads every earlier token at a fixed cost, where a
window of 128 reads only the last ones; that capacity shows only once
the model has read enough to fill it. Predicted: hand-written texts
-0.01 to -0.04 against `0309`, cost-adjusted about the same (same
footprint, compute a little lower). Refuted: worse by 0.02 or more,
which would close DeltaNet at this size whatever the tokens. Queued
before the five removals, by the person's choice; version 2 is built
only if this gains.

### Large architecture changes, asked for by the person (2026-12-12, evening)

The person's aim from the start is the architecture. Reasoned from what
this record measured: half of a `32-t100`'s parameters are the tied
vocabulary table; counts of 2- and 3-token contexts mixed in at use gain
0.16 bits per byte, so the weights do not keep what short contexts
dictate; the routed experts route by the token's id (87 to 99%); and
the usage footprint now counts what a model reads from storage at a
hundredth. Eleven candidates removed as already held here or in
`docs/knowledge` (Engram as built, hash-routed layers, the vocabulary's
size, compute where tokens are hard, loops, the counts as soft targets,
a longer store, hierarchical output, learned chunking, a memory read by
meaning, width folded at use). What remains, none built, predicted or
run:

1. **The model trained through the store.** Training's loss reads the
   mix of the store and the model (the mix the store already computes at
   use), so the model's gradient is only what the counts fail to
   predict, and its weights are free for what short contexts do not
   dictate. Axis: the division of labour between counted storage and
   weights, which no part sets (today the weights learn everything, then
   the counts are added on top). Opposite to the soft targets, which push
   the weights to copy the counts. Published near it: residual learning
   of a neural model over an N-gram model (2022, arXiv 2210.14431,
   unchecked). Cost: the store built before training, its lookups in
   every training pass; use as the store model. Expected: on top of the
   store's 0.16, 0.03 to 0.08 more on the hand-written texts.
2. **The store's prediction given to the model as input.** Each token's
   input also receives the rows of the store's likeliest continuations,
   weighted by their counts, through the tied table and a gate starting
   at zero, so every layer knows what the counts predict and computes the
   correction. Axis: counted storage reaching the computation, not only
   the output. Cost: a few row reads per token, nothing held but the
   store. Expected: 0.02 to 0.06 beyond the store mixed at the output.
3. **Tables keyed by the last tokens' ids, moved to storage and grown
   about 100 times.** Engram's rows are known before the model runs
   (`lookup-memory.md`, proved), so they can live where the store does
   and count at the storage rate; the gain grows with the logarithm of
   the rows (published, agreed), and no measure went past a few
   million rows. A known axis pushed far past its range. Expected:
   0.02 to 0.05, the least sure of the three.

Weighed and dropped: hidden states of every training token kept for a
nearest-neighbour read (*kNN-LM*): at width 32 and 109M tokens, 7 GB,
whose footprint cost (about 0.25 bits per byte at the storage rate) is
above any gain published.

### The person's premise: dense parameters refined by more compute (2026-12-12, evening)

The person rules out memory-based ideas for now and proposes: on today's
hardware a small model is limited by memory bandwidth and by its size,
so each parameter must do the most, for example through compute steps
that refine on top of the same weights. Read against the premise:

- **Where it holds.** Writing one token at batch 1 reads every active
  weight once for about 2 operations per weight, while devices sustain
  tens to hundreds of operations per byte, so extra passes over weights
  already read are nearly free in time (**proved**, arithmetic
  intensity). This holds once the weights do not fit in the chip's
  caches.
- **Where it fails.** (1) The smallest Pocket models fit in a chip's last
  cache (a 15M model at 4 bits is 7.5 MB; phones' system caches hold 8 to
  32 MB, a laptop GPU's L2 64 MB), where decoding is bound by compute and
  launch costs, so extra passes cost time in full. (2) Reading a prompt is
  compute-bound, and each loop repeats it; a looped model also repeats
  its attention's keys and values per loop unless they are shared
  (*Nanbeige 4.2 on Apple Silicon*, arXiv 2608.13987, from its abstract;
  `loop_kv` here shares them). (3) At equal training compute a loop is
  worth about half a layer of its own (`experts-and-loops.md`,
  published, agreed), so the gain is bought with training compute. (4)
  The usage footprint does not count compute at use at all, so the score
  already rewards this direction, through the bits per byte only.
- **Measured here.** One loop over all 11 layers at 2.9M (`0063`), same
  parameters, 1.82 times the training compute: -0.009 at one seed,
  inside noise. That framing kept the parameters and added compute; the
  published framing that wins halves the parameters at the same depth.
- **Published.** *Hyperloop Transformers* (2026, arXiv 2604.21254, from
  summaries): unshared first and last quarters, the middle half looped 3
  times with hyper-connections, beats a Transformer of the same depth
  with about half its parameters, at 240M to 2B, through weight
  quantization. *MobileLLM* (2024, arXiv 2402.14905): each block run
  twice in a row, the weights still in cache, so the second pass reads no
  new weight; gains at 125M and 350M (`experts-and-loops.md`).

Candidates from it, none built:

1. **Hyperloop's shape on the cobaye**: first and last layers unshared,
   the middle looped, at the reference's depth and about half its
   parameters. Attention Residuals already give the hyper-connections'
   role. Axis: the ratio of depth to unique parameters at fixed depth.
   Footprint about halved, so the score pays it 0.10 if bits per byte
   hold. Needs a loop of middle layers (the code loops leading layers).
2. **Each layer run twice in a row** (*MobileLLM*): the purest form of
   the premise, no new weight read on the second pass. Same parameters,
   twice the compute. Needs a per-layer repeat.
3. **Small models released in 2026** (*Olmicro*, Ai2, 275M to 2.7B,
   Gated DeltaNet to attention 4 to 1; *Qwen3.5* small, Gated DeltaNet
   and gated attention; *Gemma 4* E2B, per-layer embeddings kept off the
   accelerator): the hybrid with Gated DeltaNet is the common choice of
   2026; `32-t100-delta2` is queued and measures its first point here.

**`32-t100-half` and `32-t100-hyperloop` (written before they run).**
`half`: 6 layers instead of 11 (848,965 parameters against 1,093,754:
the vocabulary table, 524k, stays whole), no loop. `hyperloop`: the same
6 layers, its first 3 (window, exact, window) run 3 times and the other
3 once, 12 layer applications against the reference's 11, so about the
reference's compute for 78% of its parameters. Hyperloop's own shape
has an unlooped first block, which the code cannot express yet; this is
the nearest. `half` is the control that tells the loop's share from the
depth removed.

- Predicted: `half` worse than `0309` by 0.03 to 0.07 on the
  hand-written texts (5 layers out of 11), its footprint term -0.04;
  `hyperloop` gives back at least half of what `half` lost, so its
  cost-adjusted score is level with `0309` or better.
- Refuted: `hyperloop` no better than `half` (within 0.01), which says a
  pass over the same weights does not stand in for a layer at this size,
  as `0063` hinted; or `half` level with `0309`, which says the
  reference's last layers add nothing (then the loop has nothing to
  give back).
- What it changes: a loop that gives back depth for its parameters opens
  the shape the person asked for (dense weights refined by compute), and
  the per-layer repeat (*MobileLLM*) is built next; a loop that gives
  nothing closes it at this size.

### The person's question: would a better tokenizer help a small model? (2026-12-12, evening)

Asked without hashed tables and without bytes. What is held already:
the vocabulary sweep by width is open in `choices-by-size.md` ("The
vocabulary by size"); BPE-dropout is a track; a narrow model takes a
small vocabulary (`width-and-vocabulary.md`, measured at 256 and 512).

Read against the cobaye: 16,384 entries at a width of 32 is 512 entries
per dimension, the table is 48% of the parameters, and every rare
token's row is trained only when that token appears. The knowledge
places such a model far past its floor of width. So the first question
is the size of the vocabulary, not its algorithm: the gains published
for changing the algorithm at a fixed size (SuperBPE, arXiv 2503.13423,
fewer tokens per byte, lower bits per byte at 680M; unchecked) are
smaller than what the size moves here.

Released models of 2026 read: *Inkling 2 Mini* (26B, 3 to 5B active)
keeps a 200k vocabulary and loops its layers 6 to 17 three times,
Hyperloop's shape in a released model; *Qwen4* (third-party pages only,
unchecked) keeps Qwen3.5's 248k; *MNN-Pocket-0.3B* (arXiv 2611.12311)
claims an architecture and tokenizer designed together at 0.3B with
65,536 entries (third-party), not read yet. Large models keep large
vocabularies; none of them says what a model of 1M wants.

Candidate, not built: bracketing the vocabulary at the cobaye's width,
4,096 and 65,536 against 16,384, each with a tokenizer trained on the
same snapshot, compared at the same bytes read (not the same tokens).
It changes the corpus, which the person decides. Predicted: 4,096 gains
on the cost-adjusted score through the footprint (1.09M to 0.70M
parameters, about -0.06) and loses less than that in bits per byte;
65,536 loses on both. Refuted if 4,096 loses more than 0.06 in bits per
byte.

**`32-t100-v4k` and `32-t100-v64k`, how they run (the person agreed, 12/12).**
Each learns its vocabulary from the same snapshot, shares and 10 GB
sample as the family's 16,384 (`wpt build-resources`, queued after the
loops). Each then trains on the reference's own corpus delivery
(`wpt train --corpus c5f8360e`), its extracted texts made into the new
tokens, so all three read the same texts in the same order. Their
`total_tokens` (140M and 95M now, guesses) is set from each vocabulary's
measured bytes per token, so each reads the reference's bytes: the
compute per byte changes with the vocabulary, which the cost-adjusted
score counts. The fixed texts are scored per byte, so the three compare
directly. Predictions as written above.

**Results of `0314` (routed experts removed) and `0315` (both feed-forward
parts removed), against `0309` with seeds `0311` and `0312`.**

- `0314`: bits per byte +0.045, footprint term -0.027 (805,079
  parameters, -26%), cost-adjusted +0.018 ± 0.0014: worse. Inside the
  prediction (0.03 to 0.08); not refuted (the routed removal costs more
  than 0.02).
- Per share of the footprint removed, the shared expert (`0313`: +0.033
  for about 7% of the footprint) costs about 0.45 bits per byte per unit
  share, the routed experts (+0.045 for 17%) about 0.27: the shared one
  is worth more per parameter, as predicted.
- `0315`: bits per byte +0.070, footprint term -0.040 (733,655, -33%),
  cost-adjusted +0.030 ± 0.0026: worse. The two removals alone add to
  +0.078, so the parts act nearly additively (sub-additive by about
  0.008, near one seed's spread).
- Doubt on the instrument: `wpt eval` gives `0315` the verdict "not
  shown" with no loss listed, while its cost-adjusted score is worse
  beyond its error by ten times and `0314`'s smaller gap is "worse".
  Check how the verdict reads the cost-adjusted row before relying on a
  verdict without reading its figures.
- What it changes: at 100 tokens per parameter both feed-forward parts
  pay for their footprint at this size; no removal is kept.

**Correction to the reading of `0314` and `0315` (same evening).** The
"±" written above is the error over the texts scored, not the spread
between seeds. Each trial ran one seed; `wpt eval`'s verdict counts a
gap only past three seed spreads of a difference (`SPREADS` in
`verdict.py`), and "not shown" for `0315` is correct, not a fault of the
instrument. With a seed spread of about 0.024 on the written texts, the
gaps (+0.033, +0.045, +0.070) are 1.0 to 2.1 spreads of a difference:
their direction agrees with the prediction, none is shown. The doubt
on the instrument is withdrawn. Lesson, also for every past reading in
this record: the "±" of the cost-adjusted score is not the threshold a
verdict uses; read the verdict's line, which counts the seed spread.

### A tokenizer cut by classes (asked by the person, 12/12, built at once)

The person asks for A (letters, single digits, punctuation apart) and B
(formatting units: indentation, line ends, runs of marks such as `**`,
`##`, `->`) together, ablations later. Built as the tokenizer rule
`classes`, named in the vocabulary file, so every older vocabulary keeps
its bytes. `32-t100-classes`: 16,384 entries learned by that rule from
the same 10 GB sample, trained on the reference's texts (`--corpus`) at
the reference's bytes, so it compares with `0309` directly.

- Mechanism: under whitespace-only chunks, merges are spent on chunks
  glued to punctuation ("word,", "word.", "foo(bar)") and on arbitrary
  number pieces; cutting by class frees those entries for whole words
  and gives numbers one consistent spelling.
- Predicted: written texts -0.02 to -0.05 bits per byte; bytes per
  token falls (single digits, punctuation apart), so compute per byte
  rises a little, which the score counts.
- Refuted: no gain beyond one seed spread of a difference (about 0.034)
  at three seeds, or a loss.
- What it changes: a gain makes `classes` the rule of the next
  vocabularies, the vocabulary-size trials included; no gain closes the
  pre-tokenizer as a lever at this size.

**The profile, read (`profile-32-t100b`, update 50 of stage 1, run record
`20261212T165338Z-wpt-train-130415e9-7bd8358a`, `profile.txt`).** One
update: 0.369 s of wall time, 0.295 s of GPU time, so the GPU is busy
about 80% of the update; the forward pass 0.18 s and the backward 0.11 s
run as recorded CUDA graphs, the optimizer step 0.046 s. The largest
single kernel is the deterministic backward of an index (the vocabulary
table's gradient, `indexing_backward_kernel`, with its radix sort and
gather): about 23% of the GPU time together; the optimizer 15%; the
fused head and loss 7%; the rest are small kernels of the layers.

- Prediction checked: no kernel takes half the update and the GPU is
  not idle half of it. Not refuted.
- What it gives: the table's gradient in repeat mode sorts the 131,072
  token ids of each update to add their rows in a fixed order. A dense
  product (the one-hot of the ids against the gradient, 131,072 × 16,384
  × 32, about 0.07 TFLOP) would give the same sum in a fixed order with
  no sort, in a few milliseconds: about a fifth of the update to win, at
  every size where the table is large against the layers. Not built.
- The startup cost seen earlier (compile cache, corpus search) is gone:
  this run reached its first update 4 minutes after start because its
  compile cache was unpacked for the first time; later runs read it
  locally.

### The classes rule reads non-ASCII punctuation before its vocabulary is built

Read against the papers, the first `classes` rule counted every non-ASCII
byte as a letter, so `’`, `«`, `»`, `“`, `—` and the no-break space stuck
to the words beside them (`l’homme` one chunk), unlike the Unicode-class
rule of GPT-4 the papers measure. The rule now reads a fixed list of UTF-8
sequences as punctuation or spaces: the no-break space, `¡ § « ¶ · » ¿`,
U+2000 to U+206F and U+3000 to U+303F. The vocabulary of `32-t100-classes`
had not been built yet, so the trial keeps its prediction and is built from
this commit. Decided alone: the list, and keeping the name `classes`.

## Night of 12/12: what queue 5 gave, and three faults of mine (22:40)

**The GPU stood idle from 20:53 to 22:41, by my fault.** The line `uv sync`
I put in the queue to rebuild the tokenizer installs no torch (torch comes
with a group, `uv sync --group cuda` on this machine), so it removed torch,
and every training after it failed in one second. The vocabulary builds
also failed: `wpt build-resources` learns a vocabulary through the freight
from the depot, and this machine has neither a freight home nor the depot.
Torch is back (`2.14.1+cu130`, CUDA seen) and the five removals run again
in queue 6 from 22:41. The vocabularies go to the machine that holds the
depot. Any later `uv sync` in a queue is written `uv sync --group cuda`.

**`0316` layerloss: worse, far past its prediction.** Hand-written texts
+0.407 bits per byte against `0309` (2.9115 against 2.5047), held-out
+0.452, verdict "worse" on the cost-adjusted score and every bits per byte.
The rival hypothesis held in sign and missed its size eight times (+0.01 to
+0.05 written). A loss at weight 1 at every layer of an 11-layer model of
width 32 asks each layer to be read by the tied head as a finished
prediction, which leaves the layers no room for intermediate features.
Closed in this regime; a light weight (the published range) was not
measured and is not worth a run here, since the trial's premise (later
layers starved of signal) has nothing left to stand on.

**`0310` + store: the store's gain on its fourth seed.** Against `0310`
alone: hand-written -0.163, held-out -0.223, depot -0.087, cost-adjusted
-0.077, verdict "better" on every score. With seeds 0, 2 and 3 (-0.165,
-0.172, -0.164), four seeds within 0.009 of each other.

**`0323` half: as predicted.** Hand-written +0.046 against `0309`
(predicted +0.03 to +0.07), footprint term -0.031, cost-adjusted +0.001;
verdict "not shown" at one seed. Five of eleven layers removed cost about
what their footprint saves.

**`0324` hyperloop: refuted, and by my own design.** Hand-written +0.112
against `0309`, +0.066 against `half` (about 2 seed spreads of a
difference, one seed), so the loop over the first 3 layers did not give
back depth: it lost. But the trial ran a plain loop (`loop_decay` 1),
and `docs/knowledge/experts-and-loops.md` already said that every looped
model that wins in published work decays each pass toward the loop's
input (1/4) and has unshared layers before the loop, and that a plain
loop's extra passes see inputs outside the range its shared layers learned
(loss +0.25 to +0.45 past training, against +0.03 to +0.07 with the decay).
I read that file before and did not carry it into the row: the refutation
holds for a plain loop over the first layers, not for Hyperloop's shape.

**`32-t100-hyperloop-decay` (written before it runs).** The same 6 layers
and loop, each pass after the first starting from h0 + 0.25 (out - h0).
- Mechanism: the decay keeps the drift of a pass's input under D/3 for any
  number of passes, so the second and third passes read inputs like the
  first's, and the shared weights serve all three.
- Predicted: hand-written texts better than `0324` by 0.05 to 0.10, so
  level with `half` or better (2.50 to 2.55).
- Refuted: no better than `0324` by one seed spread of a difference
  (0.033): then the loop's loss here does not come from drift, and the
  next suspects are the looped first layer (the published shape keeps it
  unshared) and the shared weights' learning rate.
- What it changes: a gain reopens the loop at this size and sends the
  unshared first block to be built; no gain closes the loop over leading
  layers here.

**`0322` delta2: its evaluation failed, a fault of the trial's own
layers.** `wpt eval` times a pass and undoes it whole; a Gated DeltaNet's
matrix state could not be taken back at all, not even a whole pass. It
now gives back the value before the pass when a row keeps none of it
(`carry.State.undo`, with a test that fails without the change). The
evaluation runs again on the trained model.

### How the reference vocabulary's entries are used (counted, no training)

Counted on the 109M tokens `0309` trained on: 30 learned entries never
seen, 296 (1.9%) seen at most 100 times; the rarest half of the learned
entries carries 8.7% of the tokens. Pruning dead entries and merge
stepping stones (*Picky BPE*) would free about 2% of the table, a
footprint gain near 0.001 on the cost-adjusted score: under any seed
spread, so not run. The lever is the size (the `v4k` trial). Among the
never-seen entries are `\r\n` line ends: the vocabulary's sample holds
them and the corpus texts do not, so the vocabulary job and the corpus do
not read line ends alike (a doubt on the pipeline, not checked further).
The bytes per token on the training texts is 3.359; the vocabulary
trials' total_tokens will be set from each new vocabulary's bytes per
token on these same texts, so they read 367,423,007 bytes as `0309` did.
Written into `docs/knowledge/vocabulary-tables.md`, with the layer loss
(`training-recipe.md`), the plain loop and the half depth
(`experts-and-loops.md`) and the store's fourth seed
(`counted-ngram-store.md`).

### The vocabularies wait for the depot's machine (12/12, 23:38)

The person ruled: nothing of this work runs on the depot's server while
its own job runs there. The vocabulary job started there was stopped at
once (the first start had failed on a `six.py` in the home folder that
shadowed the module; the second ran two minutes). Learning a vocabulary
reads the depot, which only that server holds, so the three vocabulary
trials wait for the person's word that the server is free. The checkout
`~/wpt-hill` and `~/freight-home-hill` stay there, idle. Meanwhile the GPU
runs two more seeds of `32-t100-half` (`0326`, `0327`), so the half depth's
trade-off (+0.046 bits per byte for -0.031 of footprint, one seed) is read
on three seeds: a cost-adjusted gap that stays within 0.02 of zero says
the reference's last five layers are worth about what they weigh.

### Three training methods being built, asked for by the person (12/12, near midnight)

Kept from a search for large changes, after about twenty candidates were
removed as already held here or in `docs/knowledge` (distillation,
multi-token prediction, Rho-1, the counts as soft targets, a loss at every
layer, optimizer variants, rate schedules, BPE-dropout, among others). The
person chose all three; each is built on a branch of its own (`hill-through`,
`hill-vocab`, `hill-grow`, from `hill-climb`), tested on the processor, then
merged here. Each trial's prediction is written below before it runs.

0. **The model trained through the store** (`hill-through`; candidate 1 of
   "Large architecture changes", held but never built). The training loss
   is the loss of the mix of store and model, -log((1 - λ) p_model(y) +
   λ q_store(y)), so the weights learn only what the counts miss. Since the
   store counts the very tokens trained on, each place's own occurrence is
   left out of its counts (leave-one-out); λ per order and bucket fixed
   from the store built for `0309`. Compared with `0309` + its store
   (-0.165 on hand-written texts). Axis: the division of labour between
   counted storage and weights.
1. **A vocabulary that grows during training** (`hill-vocab`). From
   tonight's count: the rarest half of the entries holds about a quarter
   of the parameters for 8.7% of the tokens, each such row seen at most
   about 1,000 times. First the cheap test, `32-t100-parts`: each learned
   row starts from the rows of the two tokens its merge joins. Then the
   curriculum, `32-t100-vocabgrow`: the first 4,096 entries for about 30%
   of the updates (larger tokens unmerged into them, the inactive rows
   kept out of the softmax), then all 16,384, each new row made from its
   parts' current rows; the same bytes read as `0309`. Axis: the
   vocabulary's size as a function of training time (*Scaling LLM
   Pre-training with Vocabulary Curriculum*, 2025, arXiv 2502.17910, cited
   from memory, unchecked).
2. **A model grown in depth during training** (`hill-grow`,
   `32-t100-grow`): fewer layers for the first share of the updates, then
   copied to the reference's 11 (*Stacking your transformers*, 2024, arXiv
   2405.15319). Expected to move speed rather than the ceiling, so its gain
   should be small at 100 tokens per parameter (a guess, to be written as
   a prediction before it runs).

State at 23:50: queue 6 on the PC runs the removals (`0317` to `0319`
done, `0320` running), then the `0322` delta2 evaluation, `0325`
hyperloop-decay, `0326` and `0327` half seeds, about 01:00. The three
vocabulary trials wait for the depot's server.

**`32-t100-through` (written before it runs).** Merged from `hill-through`.
The order sets `through_store: 4`: at the step's start the method counts
the step's own training tokens into a store (contexts of 1 to 4, pairs
seen twice, the `store.build` rule), and every training place's loss is
-log((1 - λ) e^-ce + λ q), q leave-one-out. Two departures from the plan,
both the builder's, kept: the store is counted from the tokens at the
step's start instead of read from `0309`'s folder (an option of `wpt
train` may not change what the model learns, and an order cannot name a
local file), and λ per order and bucket follows the model by EM during
training (from 0.3, each cell moving 0.05 of the way to its places' mean
posterior after each update) instead of `0309`'s fitted values. At use,
`scripts/build_store.py` refits λ for the trained model as for any store
model. Side effect: the new default setting enters every resolved order,
so every order's fingerprint changes and the dock reuses no earlier step.
- Mechanism: the gradient at a place the store predicts well shrinks by
  1 - r (r the store's posterior share), so a width-32 model spends its
  capacity on what short contexts do not dictate.
- Predicted: hand-written texts 0.03 to 0.08 bits per byte better than
  `0309` + its store, footprint the same; the model alone clearly worse
  than `0309` alone (expected, not the verdict). Training 1.3 to 1.8
  times slower per update (lookups on the processor, the head not fused).
- Refuted: no gain over `0309` + store past one seed spread of a
  difference (0.034), or a loss: the weights hold little the store
  duplicates, or the mix trained with EM weights does not match the mix
  refit at use.

**`32-t100-parts` and `32-t100-vocabgrow` (written before they run).**
Merged from `hill-vocab`. A token's row is made from its merge's parts,
0.8 · left + 0.6 · right (norm kept, order told apart). `parts`: at the
first update each learned row turns halfway from its random draw toward
its parts' combination, its norm kept. `vocabgrow`: for the first 30% of
the updates (to update 250 of 834) rows 4,096 and up are not free but
remade from the first 4,096 after every update, their gradient handed to
the rows they are made of; then every row is free, each starting from its
parts' trained rows. **Departure from the plan, the builder's, kept**: the
windows are not unmerged into the 4,096 prefix and no row is kept out of
the softmax; the rows are tied instead, so text, tokens, bytes and updates
are exactly `0309`'s. It keeps the mechanism (rare rows' gradients train
their parts early, freed rows start trained) and drops what the published
curriculum also does (a stage that reads and predicts a smaller
vocabulary), so a null result here does not close the published version.
- `parts` predicted: hand-written texts level with `0309`, at most -0.01
  (a start mostly washed out by 100 tokens per parameter). Refuted: a gap
  of 0.034 or more either way.
- `vocabgrow` predicted: -0.01 to -0.04 against `0309`, a sample
  efficiency gain on text of rare tokens, footprint and compute unchanged.
  Refuted: no gain past 0.034 at 3 seeds, or worse by 0.02 or more (30% of
  training with 4,096 free rows costs more than the start gives back).

**`32-t100-grow` (written before it runs).** Merged from `hill-grow`. The
reference trained first on the layers of the half layout (layers 1, 2, 3,
6, 7, 8 of the 11) for 1/9 of the updates (93 of 834, about the published
9% of tokens before growth), then grown kind by kind by stacking (G_stack,
arXiv 2405.15319, figures checked against its text): w0 w1 e0 w0 w1 e1 s0
s1 s0 s1 s0, every shared weight and residual mix copied, the copies'
optimizer state fresh, layers 4 and 5 with fresh routers (their sources
route by hash), TTT not copied to layers that have none. Growth factor
about 1.75 in non-table parameters, under the paper's 2 to 4.
- Mechanism: the last 89% of updates start from layers already trained
  together, each copy repeating a trained stage; the compute saved is
  about 1% of the run.
- Term: speed, which should fade at 100 tokens per parameter and g 1.75.
- Predicted: hand-written texts 0.00 to -0.03 against `0309`, cost-adjusted
  the same way. Refuted: worse by 0.034 or more (a 6-layer start harms the
  11-layer model here), or better by 0.05 or more (growth lowers the
  ceiling, not only the time to reach it). Under one seed's minimum gap,
  so 3 seeds are needed for a verdict.

**The three methods merged and queued (13/12, 00:35).** Merge commit
c6e488dcbb; the training, model, worker and app suites pass on the
processor (854 passed, 100 skipped for want of a GPU). The family count
test, failing on `hill-climb` before the merges, now skips the variants a
size cannot have (a removal's latent width of 1 split into groups, a pool
or null experts on a model with no router, a loop on a model with layer
losses or growth). Queue 6 runs `0328` through (train, its store, eval
against `0309`'s store), `0329` parts, `0330` vocabgrow, `0331` grow, each
evaluated against `0309` with seeds 2 and 3, from about 00:40.

### Results of queue 6 (read 13/12, 10:20)

Each against `0309` (2.5047 bits per byte on the hand-written texts)
with seeds `0311` and `0312`, one seed, unless said. The verdict is `wpt
eval`'s, which counts a gap only past three seed spreads of a difference.

**I WAS WAITING, in effect: the GPU sat idle from 02:00 to 10:19.** Queue
6 ended at 01:59 with nothing after it, because I ended the night's turn
without lines past the four new trials. The queue is the place to keep
long: from now on its last lines are seeds of the open trials, which
always teach something.

- **Removals, all as predicted, none refuted.** `0317` no TTT +0.003,
  `0320` plain Muon +0.004, `0321` decay everywhere +0.004 (each
  predicted within ±0.02); `0318` one residual group +0.031 (predicted
  worse by 0.01 to 0.05); `0319` constant rate with averaging +0.055
  (predicted worse by 0.02 to 0.06). All "not shown" at one seed. TTT,
  NorMuon's row normalization and the selective decay each do nothing
  visible here, and none saves enough footprint or compute to move the
  cost-adjusted score (TTT's 2,368 parameters: under 0.001), so dropping
  them is not run on seeds: what it would change is under any seed spread.
- **`0325` hyperloop with decay 1/4: refuted.** 2.624, +0.119 against
  `0309` and +0.007 against the plain loop `0324` (predicted 0.05 to 0.10
  better than `0324`). Verdict: worse than `0309`. The loop's loss here
  does not come from the drift of a pass's input. As written before it
  ran, the loop over leading layers is closed at this size; the
  remaining suspects (the looped first layer, the shared weights' rate)
  are not worth a run while a loop costs 0.11 and the half depth it
  replaces costs 0.03.
- **`32-t100-half` on three seeds (`0323`, `0326`, `0327`).** Bits per
  byte against the same seed's reference: +0.046, +0.049, +0.008, mean
  +0.034; cost-adjusted: +0.001, +0.004, -0.037, mean -0.011. Predicted:
  cost-adjusted within 0.02 of zero. Held. Seed 2's verdict is "worse",
  on the end-of-text score alone. The last five (sparse) layers of the
  reference are worth about what they weigh on the cost-adjusted score:
  the reference's depth is not kept for its score, and a half-depth
  reference is a trade-off, not a gain.
- **`0328` through the store: refuted, a loss.** With its store (built
  and fit as any store model) 2.4188 against `0309` + store 2.3399,
  +0.079 (predicted 0.03 to 0.08 better). "Not shown" at one seed, but
  at 2.3 seed spreads the wrong way. Rival readings: (a) the EM λ during
  training sat far from the λ refit at use, so the weights learned to
  lean on a mix they do not get; (b) leave-one-out counts at training
  are weaker than the full counts the store gives at use on texts it
  never counted, so the model learned to cover what the store will
  cover; (c) the weights simply lost what they had to hold alone. The
  model alone, evaluated in queue 7, sorts them: alone much worse than
  `0309` alone (by 0.1 or more) fits (a) or (b); alone level with `0309`
  says the store gradient did not move the weights and the loss is in
  the mix.
- **`0329` parts: as predicted.** 2.4938, -0.011 (predicted level, at
  most -0.01). Starting a merged token's row from its parts helps at most
  by about a hundredth at 100 tokens per parameter; not run on seeds,
  since three seeds would not see 0.011.
- **`0330` vocabgrow: outside its prediction, the wrong way.** 2.5200,
  +0.015 (predicted -0.01 to -0.04). Not refuted by its written rule
  (worse by 0.02, or no gain at 3 seeds): seeds 1 and 2 in queue 7.
- **`0331` grow: just outside its prediction.** 2.5170, +0.012
  (predicted 0.00 to -0.03). Seeds 1 and 2 in queue 7.
- **`0322` delta2: the evaluation failed again**, on a second limit of
  the trial's own layer: `wpt eval` reads texts of different lengths in
  one pass, and a Gated DeltaNet's state could only be kept when every
  row read all the pass's tokens. The padding after a row's own tokens
  now changes nothing, so each row leaves its own state (commit
  2a1352769a, with a test that fails without it). Its evaluation is the
  last line of queue 7.

**Queue 7 (started 10:19, about 80 minutes).** `0328`'s model alone
against `0309`; `32-t100-grow` seeds 1 and 2 (`0332`, `0333`);
`32-t100-vocabgrow` seeds 1 and 2 (`0334`, `0335`), each against the
reference of its own seed; then the `0322` delta2 evaluation.

**`0328` sorted from its own files, before queue 7 reads it.** The store
fit (`store-build.json`) gives on 2M held-out tokens: `0328` alone 6.855
bits per token, mixed 5.492; `0309` alone 6.252, mixed 5.335. The refit λ
are close to `0309`'s (a few hundredths higher). So the weights did lean
on the store (alone +0.60 bits per token) and the mix at use does not
give it back (+0.16). The training loss says why: through-store training
losses end near 3.0 to 3.6 nats (mixed, leave-one-out), while the same
mix on held-out text is 3.81 nats, and a plain run's training loss sits
at its validation loss. The store counted on the training tokens predicts
them better than new text even with each place's own count left out:
repeats within a document and near-copies across documents stay counted.
Reading (b) above, as a hypothesis with this evidence; (a) is unlikely,
since the refit λ barely moved. Next: cross-fitting, the store that a
place is trained through counted only on the other half of the tokens
(split by document, so no text counts for itself), so training sees the
store as new text does.

**`32-t100-through-split` (written before it runs).** The training
tokens are cut in two at the end of a document nearest their middle,
each half counted into a store of its own (contexts of 1 to 4, pairs seen
twice), and each training place reads the store of the half it is not
in; the environment gives each pass the places of its windows in the
tokens. No place is left out of a count, since no text counts for itself.
λ follows the model by EM as in `0328`. At use, `scripts/build_store.py`
counts and fits the full store as for any store model.
- Mechanism: in `0328` the store read through training predicted the
  training text better than new text (mixed training loss 3.0 to 3.6 nats
  against 3.81 on held-out text), because a document's repeats and the
  corpus's near-copies stay counted under leave-one-out; the weights gave
  up what the store seemed to cover, and the store does not cover it on
  new text. Cross-fitting makes the store a place reads as foreign to it
  as the eval texts are; each half store holds half the counts, so in
  training the store is a little weaker than at use, the safe side.
- Predicted: with its store, hand-written texts better than `0309` +
  store (2.3399) by 0.00 to 0.05; the model alone worse than `0309` alone.
  Training a little slower than `0328` (two stores looked up).
- Refuted: worse than `0309` + store by 0.034 or more, which closes
  training through the store at this size (the weights hold little the
  store duplicates, or the EM mix does not match the mix refit at use).
- What each result changes: a gain past one seed spread sends it to
  seeds and makes the store a part trained with the model, not added
  after; level with `0309` + store says the leak was `0328`'s whole loss
  and the method buys nothing here; a loss closes it.

**The loop's gap against training time (asked by the person, 13/12).**
Does the loop learn slower and end lower, so that a longer run would let
it catch up? The validation curves already say no. The decayed loop
(`0325`) against `0309`, in nats per token at updates 96, 192, 256, 288,
384, 480, 576, 672, 752, 832: +0.17, +0.08, -0.03, -0.05, +0.08, +0.13,
+0.23, +0.30, +0.38, +0.41. The half depth (`0323`): 0.00, +0.05, +0.11,
+0.22, +0.21, +0.13, +0.16, +0.13, +0.13, +0.13. The loop leads the
reference near update 256, then falls behind more and more, already
before the rate's drops, while the half depth's gap settles. A model
that is only slower closes its gap as it reads; this one opens it, so a
longer run is not run (it would widen the gap, by the curve).

**`32-t100-hyperloop-decay-lr4` (written before it runs).** The decayed
loop at a quarter of the rate (0.008 in place of 0.032), every other
value the same.
- Mechanism: a shared weight sums the gradients of its 3 passes, and the
  update rules normalize the step per matrix, not per use, so each pass's
  share of the change is pushed by the other two; the effective step on
  what one pass computes is about 3 times the reference's. That fits an
  early lead (large steps help at first) and a later loss (they keep the
  model from settling).
- Predicted: the final validation loss within 0.05 nats of `0309`, and
  hand-written texts within 0.05 bits per byte of `0309` (2.50 to 2.56),
  so about 0.07 better than `0325`.
- Refuted: no better than `0325` by one seed spread of a difference
  (0.034). Then the rate is not the cause, the loop closes at this size,
  and the confound is named: the whole model's rate moved, not only the
  shared weights'.
- What it changes: a gain says shared weights need their rate divided by
  their number of uses (a rule to build per group, then test at the
  reference's rate elsewhere); no gain closes the loop here.

**The loop's positive control (written before it runs, 13/12).** The
loop lost on text at both decays, and even against the same 6 layers run
once, where published loops gain most at small sizes. Before reading that
as a property of text at this size, the loop's code and setup are checked
on a task where depth is known to help: tracking the composition of
permutations of 3 elements, each token a permutation, the target at every
position the product so far (`scripts/loop_control.py`, CPU, width 32,
the cobaye family's settings: experts, hash routing on the first 3
layers, TTT, Attention Residuals). Arms: `half` (6 layers once), `loop`
(the first 3 run 3 times), `decay` (loop with 1/4), `deep` (the 11 layers
of `32-t100` once), `plain` (loop with one residual group and no routed
layer), each at three AdamW rates and two seeds, the best rate per arm
kept; accuracy on the last quarter of 64 positions, chance 1/6.
- Predicted, if the loop code works: `deep` beats `half` (the task needs
  depth), and `loop` and `decay` beat `half` clearly and come near `deep`.
- Refuted, the loop is suspect: `deep` beats `half` while `loop` and
  `decay` are no better than `half`. Then `plain` says whether the
  residual mix or the experts are the cause: `plain` gaining where `loop`
  does not points at them.
- Void: `deep` no better than `half`; the task does not separate depth at
  this length and steps, and is resized before any reading.

**The control's task changed before any arm was read.** The permutation
task stayed at chance past the fourth position for the 6 layers (and for
the loop) after 600 updates, too hard for a control that must run in
minutes. Replaced by p-hop induction (*Reasoning with Latent Thoughts: On
the Power of Looped Transformers*, 2025, arXiv 2502.17416, where a looped
model matches the deeper one): 8 symbols, 64 positions, at each position
the symbol reached by p hops, a hop going to the position after the last
earlier occurrence of the current symbol; chance 1/8. p is set by a
calibration of `half` and `deep` alone (2 and 4 hops), the one where
`deep` beats `half` clearly. The prediction and its refutation stand as
written above.

**Calibration (one seed, rate 3e-3, 1,200 updates of 32 sequences).** At
2 hops, accuracy past the first quarter: `half` 0.674, `deep` 0.901
(positions 32 to 63: 0.643 against 0.878). At 4 hops both stay near
0.36 (positions 32 to 63: 0.33), too hard at this budget. The control
runs at 2 hops: every arm, rates 1e-3, 3e-3 and 1e-2, seeds 0 and 1,
one process per arm on the laptop's processor, from 11:00.

**Results of the loop's positive control (13/12, about 13:00).** 2 hops,
accuracy past the first quarter, best rate per arm by its mean over seeds
0 and 1 (each seed's figure in brackets):
- `half` (6 layers once): 0.677 at 1e-2 (0.691, 0.663);
- `loop` (first 3 run 3 times): 0.947 at 3e-3 (0.981, 0.913);
- `decay` (loop, 1/4): 0.928 at 3e-3 (0.857, 0.999);
- `deep` (11 layers once): 0.976 at 1e-2 (0.956, 0.997);
- `plain` (loop, one residual group, no routed layer): 1.000 at 1e-2
  (1.000, 1.000), and at least 0.999 at every rate but one seed of 1e-3.

As predicted: `deep` beats `half`, and `loop` and `decay` beat `half` by
about 0.27 and come within 0.03 to 0.05 of `deep`, at the parameters of
`half`. **The loop's code works**: on a task that needs depth, the
same 6 layers looped give back most of what 5 more layers give. So the
loop's loss on text at this size is not a fault of its passes, its
decay or its sums.

What else it shows, one task and two seeds, so a lead and not a law:
- At the highest rate (1e-2), `loop` and `decay` each collapsed on seed 0
  (0.348 and 0.350, the floor of positions answered by copying) and
  reached 1.000 on seed 1, while `half`, `deep` and `plain` trained at
  that rate on both seeds. A looped model with the family's residual mix
  and routed experts is the one that breaks at a high rate, which fits
  the reading of the text curves (the loop leads early, then falls
  behind) and is what `32-t100-hyperloop-decay-lr4` tests on text.
- `plain` beats every arm, `deep` included, and never collapses. It
  changes two things at once (one residual group, and every layer's
  experts chosen by hash in place of a router), so which of the two makes
  the loop stable is not told apart; a loop with one of them each would.
- What it changes: the loop stays open on text at this size, under two
  leads: the rate (the queued lr4 trial), and the residual mix or the
  routers (a text trial of `plain`'s loop, worth running if lr4 does not
  close the gap).

### Results of queue 7 (read 13/12, 12:50)

**The GPU sat idle again from 11:15 to 12:55**: queue 7 ended on `0337`
with nothing after it while I waited on the synthetic control. Its tail
now always holds seeds of an open trial.

- **`32-t100-grow` on three seeds** (`0331`, `0332`, `0333`, each against
  the reference of its seed): +0.012, +0.016, -0.045, mean -0.006, every
  verdict "not shown". Predicted 0.00 to -0.03: the mean sits inside, and
  no effect is seen. Growing in depth after 1/9 of the updates neither
  harms nor helps at 100 tokens per parameter; as a speed gain it should
  show only at fewer tokens per parameter. Closed here.
- **`32-t100-vocabgrow` on three seeds** (`0330`, `0334`, `0335`): +0.015,
  -0.008, -0.052, mean -0.015, every verdict "not shown". Predicted -0.01
  to -0.04: the mean sits inside, but the written rule (a gain past 0.034
  at 3 seeds) is not met, so no gain is shown. The tied-rows version is
  closed; the published curriculum (a stage that reads and predicts the
  smaller vocabulary) is not tested by it.
- **`0322` delta2** (two window layers made Gated DeltaNets): +0.004,
  cost-adjusted +0.001, "not shown". Neutral at this size and window.
- **`0328` through, the model alone**: +0.173, "worse", as predicted
  (alone clearly worse); it fits readings (a) and (b).
- **`0336` through, cross-fitted**: with its store 2.3679 against `0309`
  + store 2.3399, +0.028, "not shown". Predicted -0.00 to -0.05: missed.
  Refuted only past +0.034: not met. Cross-fitting took back 0.051 of the
  0.079 lost, which confirms the leak as most of the cause, but the
  weights trained through a store do no better than weights trained
  alone and given the store after. Seeds 1 and 2 run next, so the trial
  closes on its written rule.
- **`0337` the decayed loop at a quarter of the rate**: 2.6015, -0.022
  against `0325` (predicted about -0.07; refuted under -0.034). Refuted:
  the rate is not what makes the loop lose on text.

**The synthetic control (above) and `0337` together.** The loop code works
(on 2-hop induction it gives back almost all the depth it replaces), and a
lower rate does not save it on text. Its best arm in the control had one
residual group and every expert routed by hash. Two readings remain:
(a) Attention Residuals' learned mix or the learned routers make the
loop's passes disagree, which the control's best arm removes; (b) at
about 0.5M parameters outside the table, the loss on text is bound by
what the weights can store, and a loop adds computation, not storage, so
it cannot help there, while the control's task needs computation only.

**`32-t100-half-plain` and `32-t100-hyperloop-plain` (written before they
run).** `-half` and `-hyperloop` (plain loop) with one residual group and
every layer's experts routed by hash; the loop against the half at equal
parameters, each with the same change.
- Predicted, if (a): the loop beats the half by 0.034 or more.
- Predicted, if (b): the loop no better than the half, or worse, as under
  Attention Residuals (+0.066).
- Refuted (a) when the loop is not better than the half by one seed
  spread of a difference; then (b) stands as the reading, and the loop
  is closed on text below the sizes where its published gain was seen.

### Everything paused while the work turns to loops (asked by the person, 13/12, ~13:00)

The person asks to put every other track on pause and to dig into loops:
if a loop gives back the depth it replaces, it must win on the
cost-adjusted score, since it weighs less (the 6-layer loop's footprint
term is 0.031 below the reference's). On 2-hop induction it does; on text
it does not (+0.112). The seeds of `32-t100-through-split` were taken out
of queue 8 before they started. What each paused track holds, so that
none is lost:

1. **The vocabulary trials** (`32-t100-v4k`, `32-t100-v64k`,
   `32-t100-classes`). Wait for the person's word that the depot's server
   is free. Then: learn each vocabulary there with `~/wpt-hill-tools/
   learn.py` (nice, `taskset -c 2-7,10-15`), from the family's snapshot,
   shares and 10 GB sample; set `total_tokens` from each vocabulary's
   bytes per token on the training texts so each reads 367,423,007 bytes
   (the reference: 3.359 bytes per token); queue with `--corpus
   c5f8360e`. Predictions written above (4,096 gains on the cost-adjusted
   score; 65,536 loses on both; classes -0.02 to -0.05). Side doubt: the
   vocabulary's sample holds `\r\n` line ends the corpus texts do not.
2. **Training through the store, cross-fitted** (`32-t100-through-split`,
   `0336`): +0.028 against `0309` + store, one seed, after +0.079 with
   leave-one-out (`0328`). To close it on its written rule: seeds 1 and
   2 (train with `--seed 1`/`--seed 2`, `scripts/build_store.py`, eval
   against `cobaye-0310-32-t100-seed1-store` and
   `cobaye-0311-32-t100-seed2-store` with the other stores as seeds).
   Reading left open: what the weights give up for the store costs as
   much as the store gives back.
3. **The store's prediction given to the model as input** and **tables
   keyed by the last tokens' ids moved to storage and grown 100 times**
   (candidates 2 and 3 of "Large architecture changes"): never built.
   Ruled out by the person for now, with the other memory ideas.
4. **The store's own open questions** (`counted-ngram-store.md`, Open):
   the whole battery on a store model, a second size, the store as soft
   targets, the pruned store under the storage rate.
5. **The vocabulary curriculum as published** (a first stage that reads
   and predicts the smaller vocabulary, arXiv 2502.17910, unchecked):
   our tied-rows version showed nothing (mean -0.015 on three seeds); the
   published one is not tested.
6. **The start of rows from their parts** (`0329`, -0.011, one seed) and
   **growth in depth** (mean -0.006 on three seeds): both read as speed
   gains washed out at 100 tokens per parameter; to test where a model
   reads few tokens per parameter (for example 10 to 20).
7. **The half depth** (mean cost-adjusted -0.011 on three seeds): a
   trade-off, not a gain; it becomes a candidate reference only if the
   loops or another change make the deeper model pay.
8. **The removals with no visible effect** (TTT, NorMuon's row
   normalization, the selective decay; one seed each): candidates to drop
   only if they cost compute that shows; none does now.
9. **Gated DeltaNet** (`0322`, +0.004): neutral here; version 2 built
   only if version 1 gains, and published gains start near 300M.
10. **Hyperloop's remaining suspects** (the looped first layer kept
    unshared): now part of the loop track below.

What the loop track starts from: the code works (synthetic control), the
rate is not the cause (`0337`), the decay is not (`0325`), and queue 8
runs the half and the loop with one residual group and hashed experts
(`0338`, `0339`) to test reading (a) against (b). A search of the
published loop work is running; its findings and the next loop trials
are written here before they run.

**`32-t100-ouro-plain` (written before it runs).** All 6 layers of
`32-t100-half-plain` run twice (Ouro's shape, the most common looped LM:
every layer shared, the whole model repeated), 12 layer applications,
the same parameters as the half.
- Mechanism: under (a), a loop whose passes each see the whole model's
  output, with a plain residual stream, refines the same representation
  the head reads; the second pass reads text with every layer already
  run once, where the leading-layers loop re-reads early features.
- Predicted: against `32-t100-half-plain` (`0338`), better by 0.02 to
  0.06 bits per byte if (a); level or worse if (b).
- Refuted (a): no better than `0338` by one seed spread of a difference
  (0.034), together with `0339`.

### What the published loops say, and the Loopback trial (13/12, afternoon)

A search of the published loop work (sources read in full text unless
marked; the figures are the search's reading, unchecked against our own
reading of the papers):
- At equal parameters, a looped model beats the same layers run once on
  perplexity: *Reasoning with Latent Thoughts* (2025, arXiv 2502.17416,
  1B on the Pile) 8.16 to 7.90 for 12 layers looped twice; *Parcae*
  (2026, arXiv 2604.12946) 21.48 to 19.06 at 140M; *MoEUT* (2024, arXiv
  2405.16039) 18.97 to 18.30 at 44M. Our 6-layer loop's loss against the
  same 6 layers run once (+0.066) goes against all of them, so something
  in our shape, not the idea, is suspect.
- At equal depth (equal compute), no published loop beats the standard
  model except with a prelude, a coda and passes decayed toward the
  prelude's output: *Loopback* (2026, arXiv 2611.07226) at 191M ties the
  standard model (2.6220 against 2.6234 nats) with 40% of its
  non-embedding parameters, and gains 0.023 at 374M; its per-pass queries
  add 0.003. That is the only route to a better cost-adjusted score here:
  the depth kept, the stored layers cut.
- A loop adds computation, not storage: *Ouro* (2025, arXiv 2510.25741)
  measures about 2 bits per parameter, looped or not, at 1M to 40M
  parameters, our scale; looped models trail on knowledge tests and win
  on multi-step tasks (*Reasoning with Latent Thoughts*, *Closing the
  Loop*, 2026, arXiv 2610.00673). This is reading (b), and it explains a
  loop losing to more stored layers, not to the same layers run once.
- What breaks loops in published work: no unshared prelude, no input
  re-injected or decayed (*Closing the Loop*, *How Much Is One Recurrence
  Worth?*, 2026, arXiv 2604.21106, which values each extra pass at r^0.46
  blocks), post-norm, and the learning rate (lower in *Ouro* and Geiping
  et al., 2025, arXiv 2502.05171; three times higher in *Loopback*). Our
  leading-layer loop had no prelude and decayed toward the raw
  embedding. Shared expert routers are not a suspect: a looped MoE sends
  25 to 53% of tokens to other experts on its second pass (*Sparse Layers
  are Critical to Scaling Looped Language Models*, 2026, arXiv
  2605.09165, summary page only).

**Built: `loop_from` and `loop_own_mix`** (branch `hill-loopback`). The
first loop_from layers run once as a prelude, whose output is the loop's
first source and h0 of the decay; each pass after the first can read
Attention Residuals sums of its own, each starting, as the first pass's
do, with its query at zero, a plain average (Loopback starts its
per-pass queries at zero). Off by default; every existing order keeps its
fingerprint.

**`32-t100-loopback` and `32-t100-loopback-nomix` (written before they
run).** Seven stored layers, window, exact, window, exact, then 3 sparse:
the first window layer once (prelude), the exact and window layers after
it 3 times (the loop, each pass after the first from h0 + 0.25 (out -
h0)), then the exact layer and the 3 sparse layers once (coda): 1 + 6 +
4 = 11 layer applications, as the reference's 11. The layout keeps the
reference's mix of window and exact attention in the repeated part and
its sparse tail in the coda; the layer kinds' rule (window layers on
each side of an exact layer, then exact and sparse groups) allows no
prelude of two window layers with an 11-application total from 7 layers.
Residual groups 14, the full form at 7 layers; experts, TTT and rate as
the reference. Counted: 896,054 parameters against the reference's
1,093,754 (-18%), 220,726 active outside the table against 332,922;
`-nomix` 512 fewer (the two later passes' own sums); compute per token
within 0.1% of the reference's. The footprint term should fall by about
0.024 (from the footprint's mean of held and read parameters), so the
cost-adjusted score gains if bits per byte lose less than 0.024. (The
brief's figure of 0.01 to 0.04 better was written before the count; this
one replaces it.)
- Mechanism: the prelude gives the loop an input that is already a
  representation, not the raw embedding, and the decay keeps each pass's
  input near it, so the shared exact and window layers see inputs like
  those they learned on every pass; the coda keeps the reference's
  sparse layers. Per-pass sums let each pass weigh its sources its own
  way while the layers stay shared.
- Predicted: `loopback` hand-written texts +0.00 to +0.03 against `0309`
  (between the reference and the half's +0.046), cost-adjusted -0.024 to
  +0.006; `-nomix` worse than `loopback` by 0.00 to 0.01 (under any seed
  spread: it shows only if large).
- Refuted: `loopback` no better on the cost-adjusted score than `0309`
  (a bits-per-byte gap of +0.024 or more), which would say that at this
  size even Loopback's shape does not give back the depth its stored
  layers lose; one seed sorts, three decide (the predicted effect is
  under one seed's minimum gap of 0.034).
- What it changes: a win makes the loop a way to cut the footprint at
  equal depth, to measure on seeds and then on wider models; a loss
  beyond the prediction, with the synthetic control passing, leaves
  reading (b) as the cause at this size.

### Results of `0338`, `0339`, `0342` (read 13/12, ~14:30)

- **`0338` half-plain** (6 layers, one residual group, hashed experts):
  2.5859, +0.081 against `0309`; the half with Attention Residuals was
  +0.046, so the learned residual mix is worth about 0.035 bits per byte
  at this size (one seed each).
- **`0339` the first-layers loop, plain**: 2.5847 against `0338`'s
  2.5859, -0.001, "not shown"; validation loss 4.485 against 4.544 nats
  per token. Under Attention Residuals the same loop was 0.066 worse than
  its half; with a plain stream it is level. So the shared residual mix
  was what made the loop lose: reading (a) explains the loss. But the
  loop gains nothing on the hand-written texts (prediction under (a): a
  gain of 0.034 or more): refuted as a gain, which leaves (b), the loop
  adds computation and the loss here is bound by storage. The held-out
  validation loss leans the loop's way by 0.06 nats, one seed: a doubt
  written here, to be read on seeds if a loop shape is kept.
- **`0342` the whole half model looped twice, plain**: 2.8987, +0.313
  against `0338`, "worse". Its validation loss stalls from update 384
  (5.70, then 5.72, 5.63, 5.64, 5.53, 5.42, 5.34) while the half keeps
  falling to 4.54: training broke, not capacity. The shape has no input
  re-added and no decay between passes, and the published sources find
  exactly that: without injection a looped model fails to train
  (arXiv 2604.21106; 2610.00673). Not the instrument: a shape fault the
  literature predicts. Not rerun; the Loopback trials (`0343`, `0344`,
  queued) carry the injection.

### Inkling 2 Mini's loop, asked for by the person (13/12, afternoon)

Read and written in `docs/knowledge/experts-and-loops.md` (Evidence). It
uses Attention Residuals like our model, and its loop is shaped to fix
exactly what broke ours: each pass starts from the first block's output
(not the previous pass's output), the previous pass reaches it only as a
gated message, and the gate starts closed, so the looped model starts as
the plain one. Each looped layer has its own mixing queries (our
`loop_own_mix` is near that). Prelude, loop and coda are a quarter, a
half and a quarter of the layers, looped 3 times. Candidate after the
Loopback trials, written before it is built: `32-t100-inkling`, our
Loopback layout with each pass starting from the prelude's output and a
per-token gate on the previous pass's message (64-wide bottleneck, a
little under it at width 32), started closed, in place of the fixed
decay. Its prediction is written once `0343`/`0344` are read.

### Results of `0343` and `0344`, the Loopback shape (read 13/12, 14:30)

- **`0343` loopback** (1 window layer once, 2 layers looped 3 times with
  the decay 1/4 toward the prelude's output and each pass's own residual
  sums, then 4 layers once; 11 applications from 7 stored layers, -18%
  parameters): hand-written 2.5785, +0.074 against `0309`, footprint term
  -0.0245, cost-adjusted +0.049, "worse". Predicted +0.00 to +0.03 and
  -0.024 to +0.006: refuted, by 0.04 past the range at one seed.
- **`0344` without each pass's own sums**: 2.6113, +0.107, cost-adjusted
  +0.082, "worse". Each pass's own residual sums are worth 0.033 (about
  one seed spread of a difference, one seed), in the direction the
  plain-residual loop already showed.
- Against the half depth (6 layers once, +0.046 with a footprint 0.031
  lower): the Loopback model stores one layer more and runs 4 more
  applications, and reads 0.028 worse. On text at this size, the extra
  applications of shared layers did not buy what the layers they replace
  gave.
- What is left of the loop on text: the looped block here is layers 2
  and 3, still near the start (the layout rule would not take a prelude
  of two window layers with 11 applications from 7 layers), where every
  published shape loops the middle. `0345` (seed 1) runs; seed 2 was
  taken out of the queue, since one seed already lands 0.04 past the
  prediction and the queue's GPU time goes to the Inkling shape.
**`32-t100-inkling` (written before it runs).** `32-t100-loopback`'s
layout (a window layer once, the next exact and window layers 3 times,
the exact layer and 3 sparse layers once; 11 layer applications from 7
stored layers; each pass with Attention Residuals sums of its own), with
Inkling 2 Mini's gated message in place of the fixed decay
(`loop_message` 16): each pass after the first starts from h0, the
prelude's output, and takes the pass before's output m through a
per-token gate of its own, x' = (1 - tanh(F z)) h0 + tanh(G z) m, z = P
[RMSNorm(h0); RMSNorm(m)], F and G at zero, so the gate starts closed.
Departure from Inkling, the builder's: the message is the pass before's
output itself, not a learned mix of its blocks. 900,278 parameters:
4,224 more than `32-t100-loopback` (the two gates, 0.5%), 17.7% fewer
than `0309` (1,093,754); footprint term about -0.023 against `0309`.
- Mechanism: a closed gate keeps early training on the path of the
  plain model (each pass reading h0) and lets each pass choose, per token
  and per coordinate, how much of the pass before to take, where a fixed
  decay imposes 1/4 everywhere. The last gate must open before the first
  gets any gradient (what the first lets through reaches the head only
  through the second), so the passes join in from the last.
- Predicted (written knowing `0343`: 2.5785, +0.074 against `0309`,
  cost-adjusted +0.049): hand-written texts better than `0343` by 0.00 to
  0.03 bits per byte (2.55 to 2.58); against `0309`, +0.045 to +0.075
  bits per byte and a cost-adjusted score +0.02 to +0.05, so still worse
  than the reference.
- Refuted: worse than `0343` by 0.034 or more (the free gate costs more
  than the decay's fixed pull toward h0 gives).
- What it changes: a gain over `0343` makes the gated message the loop's
  rule here and sends a learned mix of the pass before's blocks (Inkling's
  full message) to be built; level says the pull toward h0, decayed or
  gated, is what matters, and the cheaper decay stays.

**`32-t100-inkling-middle` (written before it runs).** The Inkling shape
(`loop_message` 16, each pass's own sums, every pass from the prelude's
output) with the loop in the middle, as every published shape has it: 8
stored layers (w w e w w e s s), layers 1 and 2 (window) once, layers 3
to 5 (exact, window, window) twice, layers 6 to 8 (exact, sparse,
sparse) once: 11 applications like the reference. 960,071 parameters
(-12% against `0309`'s 1,093,754; 263,751 active against 332,922), so a
footprint term about 0.015 lower.
- Mechanism: the middle layers map a representation to one of the same
  kind, so a second pass composes the same operation, where `0343` and
  `0347` loop layers 2 and 3, still turning token rows into features.
- Predicted: against `0347` (`32-t100-inkling`, same gate, loop near the
  start), better by 0.02 to 0.06 bits per byte; against `0309`, +0.00 to
  +0.04, cost-adjusted -0.015 to +0.025.
- Refuted: no better than `0347` by one seed spread of a difference
  (0.034): then where the loop sits does not matter at this size, and
  the loop on text closes here with reading (b), storage-bound.

### Toward settings that transfer to 600M: the person's three asks (13/12, ~15:30)

The person's aim, restated: the best pretraining for a small model of up
to about 600M parameters, with its settings known by reasoning before
the run, never searched at 600M. Three asks, answered here as proposals.

**1. Bytes per parameter in the score.** Today the usage footprint counts
parameters and assumes two bytes each (`docs/evaluation.md`, the store at
a hundredth of a byte per byte). The precision a model is used at is
neither measured nor counted, so a model shipped at 4 bits gets no
credit, and the bits per byte are measured at full precision whatever the
model ships at. Proposed: the footprint in bytes (memory held at use, at
each tensor's precision at use, and bytes one token reads; the disk tier
as today), and the bits per byte measured with the weights at that
precision, so a coarse model pays for what it loses. The precision at use
is then a model setting like any other, and quantization becomes an axis.
Every earlier comparison stays valid, since every model so far is used at
16 bits. Waiting for the person's word on the definition.

**2. What the method and skills need for settings that transfer.**
Proposed, waiting for the person's word (skill changes are theirs):
- trials run on a ladder of sizes above the floor where laws hold (about
  4M parameters outside the tables, `small-to-large.md`), never at one
  size; the 1M cobaye stays for checks of faults and code;
- the nuisance settings follow a parametrization under which their best
  value does not move with width and depth (µP / CompleteP-style: per
  layer scales of initialization, of the output and of each matrix's
  rate), checked before any ladder by a coordinate check and a rate
  sweep at two widths that must give one best rate;
- a gain is written as a compute multiplier at each size and as its
  trend with size; kept for the target size only if the trend holds or
  grows toward it;
- a law is fitted on the smaller rungs and must predict the largest
  before it is trusted (out-of-sample), and it is trusted no further
  than that distance.
Nothing in `docs/knowledge` covers µP or its kin yet: a reading of the
published work (µP, depth-µP, CompleteP, u-µP, and what is known for
Muon-type optimizers) comes first, since the optimizer here normalizes
each matrix's update, which changes what must scale.

**3. A faster card, planned before it is bought or rented.** See the
plan in the person's report of 13/12; the record keeps its phases:
A. no GPU: footprint in bytes, the parametrization, the ladder's family;
B. the parametrization checked: rates at 2 to 3 widths, a few hours;
C. the reference on 4 to 5 rungs (about 3M to 50M outside the tables) at
   20 tokens per parameter, seeds on the small rungs, the largest
   predicted from the others;
D. the axes most likely to pay for a small model, each on 3 rungs: the
   vocabulary's size, the store, width against depth, tokens per
   parameter, the loop in the middle, precision at use;
E. the joint law over those axes, checked on a rung kept out.

**The person's answers (13/12, ~15:45).** The footprint in bytes is
approved (being built on `hill-bytes`); it also serves later to choose a
quantization for larger models. The parametrizations: a full search and
report first (running). The card: rented on RunPod, never bought; the
budget for this phase is **50 dollars**, since the final training's
budget must not be eaten. At about 2 to 3 dollars an hour for an H100
and about 1 dollar for a 5090, that is 15 to 50 hours: the plan above
(150 to 250 H100 hours) does not fit, and is cut once the parametrization
report says what is the least that must run on the faster card. The
first rented hour measures how fast our models of 3M to 50M run there.

### Results of `0345` and `0347` (read 13/12, 15:05)

- **`0345` Loopback, seed 1** (against `0310`): +0.057 bits per byte,
  cost-adjusted +0.033, "not shown". With `0343` (+0.074, +0.049): mean
  +0.066 and +0.041 on two seeds; the prediction (+0.00 to +0.03 and
  -0.024 to +0.006) is refuted on both.
- **`0347` Inkling's gate, loop near the start**: 2.6179, +0.113 against
  `0309`, cost-adjusted +0.090, "worse"; against `0343` (2.5785), +0.039.
  Predicted better than `0343` by 0.00 to 0.03; refuted (worse by 0.034
  or more). Each pass restarting from the prelude's output with a gate
  that opens slowly lost against a fixed pull of 1/4 toward it, at this
  size and with the loop on layers 2 and 3. A doubt on the reading: the
  builder found only the last gate gets gradient at the start, the first
  waiting for it to open, so in 834 updates the passes may have stayed
  near-copies of the first; the gates' values at the end of training,
  read from the model folder, would say how far they opened.
- `0348`, the same gate with the loop in the middle, ends near 15:20.
- **The doubt on `0347` settled from its weights** (runs/hill/gates.py on
  the PC, no training). For inputs of unit RMS, both gates' F·z and G·z
  have an RMS of 4.5 to 5.5, where tanh saturates: at the end the gates
  are wide open and nearly binary, each coordinate either dropping h0 (κ
  near 0) or doubling it (κ near 2) and taking or subtracting the whole
  message (γ near ±1). The passes did read each other; the gate learned
  a hard switch rather than a soft mix. Inkling's own bottleneck is 64 at
  width 2,304 and it trains far longer; whether a saturating gate helps
  at this size is not what this trial can say beyond its loss.
**The footprint in bytes, built (13/12, approved by the person).** The
usage footprint is the geometric mean of the bytes held at use and the
bytes one token reads; each weight counts the bytes of its precision at
use, which the model folder records in `precision.json` as the bits of
its vocabulary tables and of its body (`wpt_model.precision`; no file
means 16 bits everywhere); the store counts as before, a hundredth of a
byte of memory per byte. `wpt eval` rounds the weights to that precision
on the worker before the tests run (round to nearest, one scale per row,
vectors kept at 16 bits), so the bits per byte are those of the model as
it ships. Between two models at 16 bits every difference is what it was
(a test checks it): the earlier verdicts stand. What remains: training
aware of the precision (a model trained at 16 bits and rounded after
loses more than one trained for it), the vectors counted at the body's
bits though kept at 16 (under 1% of a model), Engram's lookup tables
counted with the body, `wpt chat` still loading the weights at full
precision, and the report's list of differences not naming a precision
that differs between the model and its reference.

### The ladder's sizes and the plan within 50 dollars (13/12, ~15:40)

**Sizes, counted** (`wpt_orders.counts`, the family's shape: 32 experts,
4 per token, inner widths grown with the width). Body = outside the
vocabulary's tables.

| width | layers | body | total | active per token |
| --- | --- | --- | --- | --- |
| 128 | 11 | 7.1M | 9.2M | 3.4M |
| 256 | 11 | 28M | 32M | 12.9M |
| 256 | 4 | 10.8M | 15M | 5.3M |
| 512 | 11 | 111M | 119M | 50M |
| 512 | 6 | 62M | 70M | 29M |
| 512 | 4 | 42M | 51M | 20M |

Correction of my estimate to the person: width 512 at 4 layers is 42M
in its body, not 21M (21M is its active part); at 20 tokens per
parameter it reads about 1B tokens, about 550 times the compute of
`32-t100`, of the order of 10 hours a run on an H100 (estimate), so 1 or
2 runs in 50 dollars, not a sweep.

**Option A, chosen by the person:** the rate sweeps run at about 5
tokens per parameter at every width (the same ratio at each), which
brings a run at 512 to about 2 to 3 hours on an H100, so a sweep of 5
rates fits the budget.

**The risk the person named, and how it is checked, not assumed.** µP
aligns the best rate across widths at an equal number of tokens per
parameter; its transfer along training time was only tested
empirically, and the best rate falls with the tokens read by an amount
that depends on the size (arXiv 2409.19913: D^(−0.70) at 50M, D^(−0.38)
at 350M; `settings-that-transfer.md`). So widths aligned at 5 tokens
per parameter may not stay aligned at 20. Check, on the person's GPU,
before the rented card: the rate swept at 5 and at 20 tokens per
parameter at width 128 (about 50 minutes a run at 20), and at 5 at
width 256. If the best rate moves by the same factor from 5 to 20 at
both widths, option A stands, with that factor applied; if not, the
rented budget goes instead to 2 or 3 runs at width 512 and 20 tokens per
parameter around the predicted best rate. Width 128 sits under the floor
of 256 where transfer is shown, so this check is indicative, and is
written as such.

**`0348` Inkling's gate with the loop in the middle (read 15:26).**
2.6079, +0.103 against `0309`, footprint term -0.016, cost-adjusted
+0.088, "not shown"; against `0347` (the same gate, loop near the start),
-0.010. Predicted better than `0347` by 0.02 to 0.06; refuted (not
better by one seed spread). Where the loop sits does not matter at this
size. **The loop on text closes here**, as written before the trial,
with reading (b): at about 1M parameters and 100 tokens per parameter
the loss on text is bound by what the weights store, and no shape of
loop tried (first layers, whole model, Loopback, Inkling's gate, the
middle) gives back the layers it replaces. Reopened only on the ladder
above the floor of 4M, where the published gains start.

The GPU is idle from 15:26 until the parametrization is merged and its
coordinate check passes: the runs that would fill it now are 1M trials
the new method no longer lets decide.

### Next on the GPU once "complete" is merged: the rate sweeps (written 13/12, before any run)

- **Width 128, 11 layers, "complete" with base width 256:** rates
  0.008, 0.016, 0.032, 0.064, 0.128 (a factor 2 grid), at 5 and at 20
  tokens per parameter of the body (about 36M and 143M tokens). Then
  **width 256**, same layers, the same grid at 5 tokens per parameter.
- **Prediction:** under "complete" the best rate at 256 falls within one
  step of the grid of the best at 128 at 5 tokens per parameter; from 5
  to 20 tokens per parameter the best rate falls by a factor about
  4^0.4 to 4^0.7, so 1.7 to 2.6, one step of the grid at both widths.
- **Refuted if** the best rate at 256 is two steps or more from 128's
  (the parametrization does not carry the rate: stop, and read the
  coordinate check's doubts first), or if the shift from 5 to 20 differs
  by two steps or more between widths (option A is unsafe, and the
  rented budget goes to runs at 20 tokens per parameter).
- What I do while they run: the ladder family's order (`data/orders/`),
  the rented card's setup (image, data on the card, a first hour that
  measures tokens per second), and the doubts of the coordinate check.

**The parametrization that carries settings across width and depth, built
and checked (13/12, branch `hill-transfer`).** `ModelConfig.parametrization`:
"standard" (the default) changes nothing, every existing order resolves
and trains bit for bit as before (start and 3 updates of a small model
compared between the two trees; `config.json` leaves the new settings out
when they are off, so no fingerprint changes). "complete"
(`wpt_model/transfer.py`, one rule read by the starting weights and the
optimizer), m_N = d_model / base_width (256), m_L = n_layer / base_depth
(11): hidden NorMuon matrices start at (1/√(3 fan_in))·min(1, √(fan_out /
fan_in)), rate × m_N^-1/2, weight decay × m_N; the output head reads its
input × 1/m_N; the vocabulary and Engram tables keep a constant rate
(`table_rate_exponent` 0, −0.5 the alternative); a tied table's rows start
at 1/√(3·256) and the embedding multiplies them by √(3·256), so the input
side's multiplier does not depend on the width (Cerebras' µP guide;
Tensor Programs V with tied tables); the queries of Attention Residuals
and the routers take rate × 1/m_N, a router starts × m_N^-1/2; AdamW's ε ×
1/m_N. `scripts/coordinate_check.py` measures it: for each kind of place,
the slope of log mean|x| against log width or log depth, at the start and
after each update, a kind passing within ±0.1. Cobaye shape, NorMuonAdamW
at 0.032, a Zipf Markov chain of 1,024 tokens, CPU.

- **Width, standard (64 to 1,024, 10 updates): fails, as expected.**
  Attention outputs reach slopes near +1, experts +0.6, scores +0.65,
  the embedding +0.47; the loss after 10 updates grows with width, 7.10
  at 64 to 13.1 at 1,024.
- **Width, complete, tied table fixed (same widths):** the loss after 10
  updates falls with width, 7.97 at 64 to 7.27 at 1,024. Flat: the
  embedding (≤ 0.09), the experts' outputs on average (≤ 0.07), the scores
  from the 4th update on (−0.11 to +0.00). As designed, not faults: the
  head's input at −1 (it is measured after the 1/m_N multiplier) and the
  scores at −0.50 at the start (µP's vanishing logits at init).
  Before the tied fix, the embedding drifted at +0.47 to +0.50, as the
  coupling of one table read by both sides predicted.
- **The rule for our residual stream across depth, measured: no factor
  of depth (`depth_scale` "none", the default under "complete").** 5, 9
  and 17 layers at width 256, 3 seeds, 15 updates. With CompleteP's
  branch multiplier 1/m_L ("branch"), 2 of 8 kinds within ±0.1: the stream
  the head's norm reads shrinks with depth at a slope near −1 from start
  to end (−1.35 to −0.78), the attention outputs at −0.36, the scores up
  to +0.35. With no factor ("none"), 4 of 8: the final stream starts at
  −0.57 and reaches +0.14 by update 15, the experts and the embedding stay
  flat. The mechanism: Attention Residuals give each sublayer a softmax
  average of its sources, near 1/(number of sources) each at the start,
  which is CompleteP's 1/L built in; a second 1/L lets the embedding
  dominate. Limits: not flat everywhere (the last attention layer +0.14 to
  +0.32, the scores −0.29 at the first update, the attention average −0.17
  at the end), and the depth was added with sparse layers only, so the
  per-kind averages mix the kinds of layer differently at each depth.
- **Doubt: the attention outputs across width.** −0.42 at the start under
  "complete"; likely cause, the one key-value head of fixed size 128: its
  projections go from the width to 128, so min(1, √(fan_out / fan_in))
  shrinks them as the width grows, where the spectral rule assumes both
  sides grow. Per layer, before the tied fix, they came back within
  ±0.13 by update 10; after it, the average over layers is still −0.20
  and the last layer's −0.28 at update 10 (change since start −0.20 and
  −0.28). µP's condition is on the updates' scale, and these do shrink
  with width: not settled.
- **Doubt: a late drift of some experts across width.** Before the tied
  fix, experts 6, 7 and 10 drifted to −0.17, −0.18 and −0.32 by update 10
  (change since start −0.14, −0.14, −0.29); after it, the experts'
  average is −0.07 and the last layer's −0.16 (change −0.13). The stream
  the head's norm reads also ends at −0.30. Cause not found.
- Next, as planned: a sweep of rates at two widths of 256 and more, which
  must give one best rate, before any ladder relies on "complete".

### Queue 9 started 13/12 15:57: the rate sweeps at width 128

- Rows `128-cT-lrR` (T = 5 then 20 tokens per parameter of the body,
  rates 0.032, 0.016, 0.064, 0.008, 0.128 in that order, so the middle of
  the grid comes first), each trained then read on bits per byte held
  out and on the hand-written texts. Prediction and refutation: the
  section "Next on the GPU" above.
- Rows `256-c5-lrR` are written (28,008,744 parameters in the body, 140M
  tokens each) and not queued: the first run of queue 9 gives the speed
  at width 128, from which the width 256 runs' hours are counted before
  they are queued, or moved to the rented card.
- The order schema did not know the parametrization's settings (the
  family check refused the rows); added to `model.schema.json`. Every
  existing row now resolves with `parametrization: standard` written,
  which trains the same weights bit for bit (the builder's check).
- While it runs: count the speed and the hours of each rung; write the
  rented card's setup; read the coordinate check's two doubts against
  the attention's shape (one key-value head of a fixed 128).

### Next, chosen by the person 13/12 (not started: the person first wants to talk about depth)

1. The attention's drift with width in the coordinate check: grow the
   key-value head (or the number of key-value heads) with the width and
   see whether the drift goes (laptop CPU).
2. Depth transfer with the layer kinds kept in proportion, not sparse
   layers alone (laptop CPU).
3. The precision to ship at: the reference and a width-128 model read at
   8 and 4 bits, rounding only (a few minutes of evaluation on the GPU).
4. The counted N-gram store on the ladder: how its gain moves with size.
5. Loops reopened on the ladder, above 4M.
The person's word: these mostly check what is already known; they want
large changes of architecture, and said so again ("j'en ai marre de me
répéter").

**The person's answers (13/12, ~16:45).** The model of 2 or 3 layers at
an equal footprint: yes, to prepare (depth bracketed at its floor, 1 or
2 exact layers, the parameters moved to width). The index of the whole
corpus with matches of any length: refused, "a hack", and the work
"gives memory too much weight"; the large changes the person asks for
are changes of the network's architecture, not stores beside it. The
rule that every list of next trials holds such a change went into the
skill (main).

### Tracks noted for later, at the person's word (13/12, ~17:15), not started

- **Token-Superposition Training** (*Efficient Pre-Training with Token
  Superposition*, 2026, arXiv 2605.06546; abstract only read): a first
  phase trains on bags of contiguous tokens with a multi-hot
  cross-entropy, then standard training; up to 2.5 times less
  pretraining time at equal loss on a 10B mixture of experts (1B
  active), evaluated at 270M and 600M, validated at 3B. Unread: the bag
  size, the phase's share, the trend with size. A training method, aimed
  at the final training's budget.
- **Latent thoughts in pretraining.** PonderLM-2 (arXiv 2509.23184,
  ICML 2026): each token's last-layer state is fed back as an extra
  position after it, trained in parallel by Jacobi iteration; +4.3
  zero-shot points at 410M and +4.4 at 1.4B at equal parameters.
  Adaptive latent chain of thought (arXiv 2602.08220): a router gives
  each token 0 to ℓmax latent steps; at 1.4B, 53.1 against 47.7, at
  3.4 times the vanilla training compute, above PonderLM-2's 52.3 at
  less than half its compute. Unlike our loops, a thought is a position
  attention can read again, and the compute goes where the token is
  hard. Unread: the losses at iso-compute.
- The person's direction: changes of the network's architecture and of
  the way it trains that reach a lower loss faster; not stores beside
  the model, not ideas from years ago that did not last.
- **Parallax** (arXiv 2605.29157, May 2026; formula read, tables from a
  summary only): attention whose weights are corrected per pair by a
  learned probe, t_ij = ρ_iᵀ(k_j − q_i) with ρ_i = W_R x_i, the weight
  w_ij·(1 − t_ij + t̄_i); about twice the attention's operations, the
  same memory read at generation. At 0.6B (78.6B tokens) and 1.7B
  (157.2B), under Muon, LAMBADA perplexity 22.15 → 18.56 and 13.07 →
  10.80 (about 16 to 17% at both sizes), WikiText 23.43 → 22.25 and
  18.11 → 17.08; a compute-matched Transformer does not close the gap;
  under AdamW the gain is "negligible or absent", which fits an
  optimizer of our kind. A change of the attention's formula, not a
  store.
- Read and set aside: *Learning Less Is More* (arXiv 2605.10504), the
  upper half's query and key rate times 0.25 early, 13% fewer tokens at
  270M, the gain falling from 2.2% to 0.7% of perplexity at 0.7B and
  largely gone with gated feed-forward layers; IMU-1 (arXiv 2602.02522),
  whose gains come from QK-norm, a normalized value residual, NorMuon
  and cautious decay, all already in or tried in this model.
- **Parallax, the person's doubt (13/12, ~17:40).** It changes the
  weights over every pair a query reads, the same family as
  differential attention and sigsoftmax tried here, which this record
  already judged (2026-12-05) to answer the noise of a full softmax
  that the sparse layers already cut. Its extra term ρ_iᵀk_j is one more
  dot product per pair, so it fits a flash kernel, but our exact
  attention runs in Triton and TileLang kernels of our own that would
  both need it, and its gain is shown only from 0.6B up. Kept low,
  behind the other tracks.
- **Future summary prediction** (arXiv 2510.14751; sections 1 to 3 not
  read): an extra head, dropped at inference, predicts a summary of the
  next τ tokens, either their bag of words (multi-hot, binary
  cross-entropy) or a reverse model's hidden state (about twice the
  training compute). At 8B and 1T tokens, against multi-token
  prediction: ARC-Easy 76.6% against 73.6%, GSM8K 70.5% against 67.8%; at
  3B, DeepSeek's multi-token prediction was stronger on most tasks. Its
  bag-of-words target is the same object as Token Superposition's
  multi-hot target: two papers that gain by asking the model for the
  set of coming tokens rather than their order. A track joined to Token
  Superposition: one mechanism, two uses.
- **Learnable multipliers** (arXiv 2601.04890; formulas not read): a
  learned scale per row and per column of some matrices, merged into the
  weights at inference; about +1.1 to +1.2 average points over a tuned
  µP Falcon-H1 0.5B, under Adam and Muon alike. Bears on the
  parametrization work: whether learned scales replace part of what
  "complete" sets by rule.
- **The person's reading (13/12, ~18:00): few parameters that steer the
  flow pay a lot at our size.** Evidence in this record: Attention
  Residuals' mixing queries, a few hundred numbers, cost +0.031 when
  taken out (`32-t100-oneresidual`) and 0.066 when shared between a
  loop's passes (`hyperloop` against `hyperloop-plain`). Mechanism,
  **hypothesis**: such parameters cost O(d) where a matrix costs O(d²),
  so they are almost free in the footprint, and they decide how much of
  each matrix's capacity reaches the output; at a small width, where
  every matrix is scarce, misdirected capacity is a larger share of the
  whole. Tracks of this kind, to bring together:
  - **Learnable multipliers** (arXiv 2601.04890), above.
  - **Multi-Gate Residuals** (arXiv 2605.23259; method and Table 1 read,
    sizes from a summary): n residual streams, each updated as
    s' = (1 − β)⊙s + β⊙F(h) with a competitive gate over the streams and
    a forget slot, the next input pooled from the streams by a learned
    query; two d-vectors and a few biases per layer. Validation loss at
    0.12B, 0.35B, 0.77B on about 10B tokens: PreNorm 2.9440, 2.7314,
    2.6213; full Attention Residuals 2.9066, 2.6947, 2.5920; MGR with 8
    streams 2.9020, 2.6908, 2.5857. So 0.004 to 0.006 better than
    Attention Residuals, no seeds given: small, but it is the one paper
    that sets our own residual design against a newer one.
- **Full-bandwidth transformer** (arXiv 2608.08888, 80% read): layer 0 at
  position t reads the previous position's top-layer state, gated by the
  token's embedding (u_t = W^U h^L_{t−1} ⊙ σ(W^G e_t)), trained in
  parallel by k passes over shifted states (75% one pass, 22% two, 3%
  three); at 1B, against a standard transformer at equal tokens, the
  mean gain falls from about 4.3 to 4.8 points at 200B tokens to 1.1 to
  2.4 at 400B: a gain of speed, not of ceiling, at about k times the
  training compute. No equal-compute comparison.
- **The person's word (13/12, ~18:15):** Multi-Gate Residuals and the
  full-bandwidth transformer are both to be tried. In the cost-adjusted
  score the latter costs about +0.0005 of footprint (two d × d matrices,
  about 2,000 parameters at width 32) and +0.007 of training compute
  (1.28 passes on average), so its gain has to clear about 0.008 plus
  the noise; its gain is one of speed, largest at the ladder's 5 to 20
  tokens per parameter, and expected to fade at 100.

**References of the papers read on 13/12** (titles as their pages give
them; arXiv identifiers):
- *Efficient Pre-Training with Token Superposition*, 2026, arXiv 2605.06546
- *PonderLM-2: Pretraining LLM with Latent Thoughts in Continuous Space*,
  2026 (ICML), arXiv 2509.23184
- *Pretraining with Token-Level Adaptive Latent Chain-of-Thought*, 2026,
  arXiv 2602.08220
- *Parallax*, 2026, arXiv 2605.29157
- *Learning Less Is More: Premature Upper-Layer Attention Specialization
  Hurts Language Model Pretraining*, 2026, arXiv 2605.10504
- *IMU-1: Sample-Efficient Pre-training of Small Language Models*, 2026,
  arXiv 2602.02522
- *Beyond Multi-Token Prediction: Pretraining LLMs with Future
  Summaries*, 2025, revised 2026, arXiv 2510.14751
- *Learnable Multipliers: Freeing the Scale of Language Model Matrix
  Layers*, 2026, arXiv 2601.04890
- *Multi-Gate Residuals*, 2026, arXiv 2605.23259
- *Full-bandwidth transformer*, 2026, arXiv 2608.08888
- Seen in search results only, not read: *Progressive Residual Warmup for
  Language Model Pretraining*, arXiv 2603.05369; *What Layers When:
  Learning to Skip Compute in LLMs with Residual Gates*, arXiv
  2510.13876; *Data-Constrained Language Model Pretraining: Improved
  Regularization and Scaling Laws*, arXiv 2606.06888; *Revisiting the
  16x Pretraining Compute Gap between Diffusion and Autoregressive
  Language Models*, arXiv 2610.17590.

### Papers of October to December 2026, read from the arXiv API (13/12, ~18:30)

505 papers from cs.CL and cs.LG (2026-10-01 to 2026-12-13) matching
pretraining, language model or architecture; titles filtered, 14
abstracts read (abstracts only). Kept as tracks:
- **Multi-Branch Transformer** (arXiv 2611.19800): shared first layers,
  then independent branches of full blocks in parallel, fused before
  shared last layers. At 0.8B to 2.1B total (mixture of experts), at
  matched parameters and training compute, 2-branch models beat the
  sequential ones; fitted curves say a standard transformer needs up to
  1.26 times the training compute for the same validation loss. A new
  axis: the number of branches, between width and depth.
- **Poisson-kernel attention initialization** (*Poisson-Kernel Attention
  Initialization for Sparse MoE Pretraining*, arXiv 2612.12933): routed
  experts in shallow layers stop learning early because their attention
  starts at a zero-gradient saddle and passes them single tokens; the
  fix starts each head's rotary query-key bias at its own lookback
  window, local to global, and rescales its output. At 5B (8 of 512
  experts), the 20k-step loss with 39% fewer tokens. Our model has
  routed experts in every layer; whether its shallow experts starve is
  measurable on a trained model (their updates and usage).
- **Weight scale rebalancing** (*Weight Scale Rebalancing: Transferable
  Training Recipes for Transformers*, arXiv 2611.32866): a diagonal D
  between paired matrices (U, V), rebalanced so U's columns and V's rows
  stay of unit norm; one setting transfers across sizes to 1.3B and
  matches a baseline swept on each model. Few parameters that steer the
  flow, and settings that transfer: both of today's questions.
Read and set aside: *Language Denoising Objectives Extend the Value of
Limited Data* (arXiv 2612.16107; helps under repeated data, which our
corpus is not); *Thoughtful Prediction for Data-Efficient Pretraining*
(arXiv 2612.05253; reinforcement learning, not now); *DepthGraft*
(arXiv 2611.03142; cross-layer KV sharing, which our second half
already does); *MuonGS* (arXiv 2610.37647; Muon's norm control, near
our cautious decay); *Bilateral Log-Linear Attention* (arXiv 2611.18974;
long-context recall); *State Space Attention* (arXiv 2611.33625;
bounded memory); *Manifold Pretraining Engineering* (arXiv 2611.38504;
concept priors with answer-bearing targets).
- **The person's word (13/12, ~18:40):** the Multi-Branch Transformer,
  the Poisson-kernel start of attention and weight scale rebalancing are
  to be tried. Brought back from "set aside": the denoising objectives
  (corpora are repeated at times, so their gain under repetition
  matters), MuonGS (the optimizer), Bilateral Log-Linear Attention (long
  context) and State Space Attention (bounded memory). All are tracks.

**Queue 9, width 128 at 5 tokens per parameter, "complete" (read 18:45).**
Hand-written texts, bits per byte (held-out in brackets): rate 0.008
2.9733 (2.1964); 0.016 **2.9590** (2.1556); 0.032 3.0140 (2.2374);
0.064 3.3647 (2.5424); 0.128 still running. The best rate at width 128
and 5 tokens per parameter is 0.016, with 0.008 next (+0.014 written,
+0.041 held-out); the bowl is steep above (+0.055 at 0.032, +0.406 at
0.064) and shallow below. One seed each. The prediction is judged only
when width 256 gives its own best rate (tomorrow); the shift from 5 to
20 tokens per parameter at width 128 ends about 22:00.

## Audit of knowledge against the record (2026-12-13)

Every trial and measure in this record, from its first line to queue 9,
was checked against `docs/knowledge`, so that none is run again without
its result being found there. 120 items had a result or a conclusion:
47 were already covered, 18 partly (now completed), 50 missing (now
written), 3 were readings of our machine or tools and stay out, and 2
have no readable result. Ten further groups of queued trials have no
result in this record (trials 21 to 26 at width 64, the `96h-*` rows of
trial 27, the value residual's later seeds, and others), and about
forty planned rows never ran; both lists are in the audit file.

The new knowledge went mostly to `run-to-run-spread.md` (the causes of
the non-repeat, reruns against seeds, the verdict's controls, the
winner's curse), `learning-rate.md`, `training-recipe.md`,
`layer-changes.md` and `experts-and-loops.md`; then
`counted-ngram-store.md`, `lookup-memory.md`, `width-and-vocabulary.md`,
`settings-that-transfer.md` (the coordinate check), `choices-by-size.md`,
`long-context.md`, `depth-and-width.md`, `batch-and-updates.md`,
`size-and-tokens.md`, `vocabulary-tables.md`, `training-speed.md`, and a
new file, `where-small-models-lose.md`, for what a size step buys. Two
figures already written were wrong and are corrected: the loop over
every layer at 2.9M lost 0.009 (it was written as a gain), and the
straight fall at 0.032 ends 0.008 above the one at 0.064 (written
0.004). The list, item by item, is `docs/hill-climb/knowledge-audit.md`.

**Queue 9, width 128 at 20 tokens per parameter (read 13/12 ~20:40).**
Hand-written texts (held-out): 0.008 **2.0964** (1.3738); 0.016 2.1115
(1.3945); 0.032 2.1191 (1.4009); 0.064 2.3718 (1.7857). Rate 0.128
diverged at both lengths (a device-side assert after the loss blew up,
queue lines 11 and 21; their evaluations failed for want of a model).
So from 5 to 20 tokens per parameter the best rate moves from 0.016 to
0.008 or lower: a factor of 2 or more, inside the predicted 1.7 to 2.6
if the bowl's floor is at 0.008, but 0.008 is the grid's lowest point,
so the floor is not bracketed. `128-c20-lr004` is added at the queue's
end to bracket it. One seed each.

## Screen of the new ideas at width 128 (13/12)

Written before any of it runs. Eleven ideas were built on branches of
their own, each an option off by default, and merged into this branch
(`feat-superposition` to `feat-muongs`). Off, the model is unchanged:
the smallest cobaye order, `cobaye:32` and `128-c5-lr016`, each built
and trained 3 updates on the CPU by the code of 7de69f5f8a and by this
commit, give the same weights bit for bit at the start and after the
updates.

**What the screen is.** One row per idea, `128-c5-lr016-IDEA`, which is
`128-c5-lr016` (width 128, parametrization complete, rate 0.016) with
that idea's settings alone turned on, at the papers' settings. Every row
reads exactly the base's tokens: `data.total_tokens` 35,703,460 (5 ×
7,140,692, five tokens per parameter of the base's body) and the base's
nine stages, checked on the resolved orders; a row whose body grows
reads fewer tokens per parameter of its own body (column "tokens per
parameter" below), and the cost-adjusted score counts its extra size.
Each row is judged against `cobaye-128-c5-lr016` (seed 195936478, the
run of queue 9: written 2.9590, held-out 2.1556) with the base's seeds 1
and 2 (`128-c5-lr016-seed1`, `-seed2`, new rows; the family's seed is
now a column, the same 195936478 on every earlier row) as `--seeds`.

**The screen sorts, it does not keep.** One seed, about 272 updates, and
width 128 sits under the floor of 256 where the ladder decides: a row
here says only whether an idea is worth its rungs at 256 and above. At
lr 0.004 the base's spread at 128 was 0.0100 written for one run, so a
one-seed gap stands at 3 standard errors only past about 0.042 written;
at the rate 0.016 the spread may be larger (five times at 64 at the high
rate), which seeds 1 and 2 measure. A gap under that is written as not
shown, either way.

Counts (`wpt_orders.counts`; the body is the parameters outside the
vocabulary's tables; compute is training FLOPs over the 35.7M tokens,
each stage at its window length; latent feedback's at its mean of
passes; superposition's bag phase at its places):

| row | body | × base | active | × base | tokens per parameter | compute × base |
| --- | --- | --- | --- | --- | --- | --- |
| `128-c5-lr016` (and `-seed1`, `-seed2`) | 7,140,692 | 1.000 | 3,355,988 | 1.000 | 5.00 | 1.000 (6.03e15) |
| `-superposition` | 7,140,692 | 1.000 | 3,355,988 | 1.000 | 5.00 | 0.957 |
| `-rebalance` | 7,140,692 | 1.000 | 3,355,988 | 1.000 | 5.00 | 1.000 |
| `-multipliers` | 7,314,772 | 1.024 | 3,411,796 | 1.017 | 4.88 | 1.002 |
| `-multigate` | 7,140,403 | 1.000 | 3,355,699 | 1.000 | 5.00 | 1.000 |
| `-futuresummary` | 7,370,710 | 1.032 | 3,586,006 | 1.069 | 4.84 | 1.083 |
| `-latentthoughts` | 7,140,821 | 1.000 | 3,356,117 | 1.000 | 5.00 | 7.962 |
| `-poissonstart` | 7,141,652 | 1.000 | 3,356,948 | 1.000 | 5.00 | 1.000 |
| `-branches` | 8,462,040 | 1.185 | 3,989,208 | 1.189 | 4.22 | 1.155 |
| `-fullbandwidth` | 7,173,716 | 1.005 | 3,389,012 | 1.010 | 4.98 | 1.257 |
| `-muongs` | 7,140,692 | 1.000 | 3,355,988 | 1.000 | 5.00 | 1.000 |
| `-combined` | 7,581,622 | 1.062 | 3,678,646 | 1.096 | 4.71 | 10.241 |

The latent steps' FLOPs count step k's attention k times, which the
32,768-token stages make dominant: 8.0 times the FLOPs; its time is
expected near 4 times the base's, the figure given when it was built.

Predictions, on the hand-written texts' bits per byte (written; lower is
better), from the papers and our regime (7M body, 5 tokens per
parameter, data-limited, 272 updates, one seed):

- `-seed1`, `-seed2`: the base again at seeds 1 and 2. Prediction: each
  within 0.03 of 2.9590. Refuted (the spread is larger than the 0.042
  threshold assumes) if either is more than 0.04 away.
- `-superposition`: Token-Superposition Training (arXiv 2605.06546),
  bags of 16 tokens for the first 30% of the updates, the paper's
  setting for mixtures of experts, then tokens. With our stages the bag
  phase covers the windows of 128, 256 and 512 tokens (8 to 32 places).
  Its gain in the paper is compute at the same data; ours is
  data-limited and keeps the tokens, so the bag phase trades 30% of the
  token-level reading for 4% less compute. Prediction: worse by about
  0.02 (from -0.01 to +0.05). Refuted if it gains more than 0.04, or
  loses more than 0.10. Bag 6 would not run here: 128, 256 and 512 are
  not multiples of 6, and the step refuses such stages; the safer bag
  under these stages is 8 (or 4), which keeps 16 places in the first
  windows.
- `-rebalance`: Weight Scale Rebalancing (arXiv 2611.32866), every
  update, the order's rates. Its claim is settings that transfer, at
  the quality of a tuned baseline; ours is tuned at this width.
  Prediction: no gap (within ±0.02). Refuted if it moves more than 0.04
  either way.
- `-multipliers`: learnable multipliers per row and column of every
  attention, shared, latent and routed matrix (arXiv 2601.04890), +2.4%
  body. Under NorMuon a matrix's norm is set by its updates and decay,
  and the multipliers hand the scale back to the loss. Prediction: a
  small gain, about -0.01 (0 to -0.03). Refuted if it loses more than
  0.03 or gains more than 0.06.
- `-multigate`: Multi-Gate Residuals over 4 streams (arXiv 2605.23259)
  in place of Attention Residuals, which already mix every earlier
  sublayer. Prediction: no gap (±0.02). Refuted beyond ±0.04.
- `-futuresummary`: Future Summary Prediction, bag of the tokens 2 to 12
  places ahead (arXiv 2510.14751), +3.2% body, +8.3% compute. Its gains
  are on reasoning at billions of parameters; at 7M and 5 tokens per
  parameter an extra loss competes for capacity. Prediction: slightly
  worse, about +0.01 (0 to +0.03). Refuted if it gains more than 0.03 or
  loses more than 0.06.
- `-latentthoughts`: 3 latent steps per token (arXiv 2602.08220), the
  same weights, 8 times the FLOPs. In a data-limited regime more
  compute per token read is what can help, as a loop does; a loop over
  every layer lost 0.009 at 2.9M, though. Prediction: a gain of about
  0.03 (from -0.01 to -0.08). Refuted if it does not gain (written at or
  above the base's).
- `-poissonstart`: window attention started from Poisson kernels (arXiv
  2612.12933). A better start matters most in a short training, and
  ours is 272 updates. Prediction: a small gain, about -0.015 (0 to
  -0.03). Refuted if it loses more than 0.03.
- `-branches`: 2 branches of layers 4 and 5 (the two window layers after
  the first exact layer), fused by concatenation and projection, then
  the 6 shared layers; the prelude is layers 1 to 3. The cut is where
  the layout rule allows nearest the paper's Wide-Shallow (block width
  kept, about a third of the blocks in branches, a quarter before them):
  a branch may not start on a sparse layer nor end before one, nor cut
  the second half's exact layers from the input they read. Unlike the
  paper's Wide-Shallow, which spreads the middle blocks so the parameters
  stay matched and the path gets shallower, this row keeps the 11
  sequential layers and adds 2: +18.5% body, +15.5% compute. The paper's
  2-branch gain is about 1.23 times compute at matched parameters.
  Prediction: a gain of about 0.03 (-0.01 to -0.05) on written, much of
  it from the extra parameters, which the cost-adjusted score charges.
  Refuted if it does not gain.
- `-fullbandwidth`: latent feedback (arXiv 2608.08888), 1, 2 and 3 passes
  in 75%, 22% and 3% of the updates, the paper's mix; +26% compute.
  Prediction: a small gain, about -0.015 (0 to -0.04). Refuted if it
  loses more than 0.03.
- `-muongs`: MuonGS (arXiv 2610.37647), the radial step taken out of the
  matrices' updates and their decay off. Near our cautious decay in what
  it controls. Prediction: no gap (±0.02). Refuted beyond ±0.04.
- `-combined`: every idea above the configs accept together: rebalance,
  multipliers, Multi-Gate Residuals, Future Summary Prediction, latent
  steps, the Poisson start, latent feedback and MuonGS. Left out:
  branches, which the model's config refuses with `residual_streams`
  ("residual_streams gives each run of the layers streams of its own,
  and the branches' parts are not such runs yet") and with
  `latent_steps` ("latent_steps runs every layer again for each step,
  and the branches run some of them side by side"); superposition, which
  the step refuses with `future_summary` and `latent_steps` (a place is
  a bag of tokens, and both read one token at each place); denoising,
  out of the whole screen (below). Gains do not add: prediction, about
  the latent steps' gain, -0.03 to -0.08. Refuted if it is worse than
  the best single row by more than 0.04 (the ideas then hurt each
  other).

Left out of the screen: denoising (arXiv 2612.16107, `feat-denoising`,
merged). It helps when the corpus repeats, and at 5 tokens per parameter
nothing repeats, so the screen could not see what it is for.

Order on the GPU (queue 9), right after the width-256 run in progress
(`256-c5-lr016`) and ahead of the three other width-256 runs and
`128-c20-lr004`: the base's two seeds first, then the ideas, the
combined row last; each run is read at once on held-out and hand-written
bits per byte against the base with the two seeds. About 6 hours of training and 40 minutes of evaluation
(base 17 minutes, the latent steps about 4 times, latent feedback 1.28
times, the combined row about 5.5 times). While it runs, a later pass
merges and screens `feat-parallax`, `feat-loglinear` and
`feat-statespaceattention`, built in parallel.

**The second screen: Parallax, State Space Attention, the Gated DeltaNet
and its log-linear form (written before any of it runs).** The three
branches are merged here, each off by default; off, the small model the
builders checked with (width 16, 5 layers) trained 3 updates on the CPU
by the code of 7de69f5f8a and by this commit gives the same weights bit
for bit at the start and after the updates.
Four rows, built as the ten above: the base's 35,703,460 tokens and its
nine stages, checked on the resolved orders, one seed, read against
`cobaye-128-c5-lr016` with seeds 1 and 2.

- `128-c5-lr016-parallax`: Parallax's probe (arXiv 2605.29157) in the
  window, exact and sparse layers, every attention of the model.
- `128-c5-lr016-ssa`: State Space Attention (arXiv 2611.33625), every
  window layer also reading `window_memory` 136 chunks of 16 tokens that
  its scorer keeps, with `memory_soft` 0.4. The paper's 400M runs read a
  budget of 36 chunks: the current one, a window of 1 and 34 kept, so
  memory is 34 of 36 chunks (544 of 576 tokens), 17 chunks kept for
  each chunk of window and current chunk. Our window layer reads 128
  tokens, 8 chunks with the current one, so 17 × 8 = 136 chunks (2,176
  tokens), a budget of 2,304 tokens of which memory is the same 94%. The
  soft phase is the paper's first 40% of the pretraining tokens
  (its Appendix E.1); our updates read equal tokens, so 40% of them.
- `128-c5-lr016-delta`: window layers 2 and 5 made Gated DeltaNets. The
  base has no such layer, so this row is the plain DeltaNet the
  log-linear row is read against, and is read itself against the base.
  A delta layer must be a window layer, here 1, 2, 4 and 5, in two
  pairs before the exact layers 3 and 6. One of each pair keeps both
  halves alike, each with one window attention layer and one DeltaNet;
  the second of each pair, 2 and 5, sits just before its exact layer and
  after a window layer, and these are the layers of `32-t100-delta2`
  and `96-delta2`, so this row extends measured ones to width 128.
- `128-c5-lr016-loglinear`: the same two layers in log-linear form
  (arXiv 2506.04761), bilateral (arXiv 2611.18974): levels of a Fenwick
  tree and a second hierarchy from the text's start.

| row | body | × base | active | × base | tokens per parameter | compute × base |
| --- | --- | --- | --- | --- | --- | --- |
| `128-c5-lr016` | 7,140,692 | 1.000 | 3,355,988 | 1.000 | 5.00 | 1.000 (6.03e15) |
| `-parallax` | 7,535,444 | 1.055 | 3,750,740 | 1.118 | 4.74 | 1.741 |
| `-ssa` | 7,359,892 | 1.031 | 3,425,620 | 1.021 | 4.85 | 2.009 |
| `-delta` | 7,213,144 | 1.010 | 3,428,440 | 1.022 | 4.95 | 0.883 |
| `-loglinear` | 7,231,204 | 1.013 | 3,446,500 | 1.027 | 4.94 | 1.051 |

Parallax counts each attention term twice, which the 32,768-token stages
make dominant. State Space Attention's compute is its scorer's, once per
chunk over the 136 kept chunks, the new context and the candidate; its
reader's extra keys are not counted, as no window layer's are. The
scorer is not active (a token does not run it). The DeltaNets take the
place of two attention terms, cheaper than attention at 32,768 tokens.

Times are not comparable with the base's. Parallax and State Space
Attention run their attention in plain PyTorch on the GPU: no kernel
computes the probe's correction, and the reader's attention over the
window and its memory is dense over the pass, its cost growing with the
square of the pass's tokens. The Gated DeltaNet and its log-linear form
are chunkwise PyTorch too, so those two rows compare in time with each
other only. State Space Attention's dense attention at the 16,384 and
32,768-token stages may not fit the GPU's memory (inferred from its
tensors, not measured): if it fails there, that is a fault of the
plain form, not a result.

Predictions, on the hand-written texts' bits per byte (written; lower is
better):

- `-parallax`: its gains are shown from 0.6B under Muon, about 16% of
  LAMBADA perplexity; the probe starts at zero, so the layer starts as
  softmax attention, and 272 updates leave it little time to move, in a
  model whose sparse layers already cut the softmax's noise.
  Prediction: no gap to a small gain, about -0.005 (from -0.02 to
  +0.02). Refuted if it gains more than 0.04 or loses more than 0.04.
- `-ssa`: the window layers gain a recall beyond 128 tokens that the
  exact and sparse layers already give the model over the whole window,
  and the scorer learns from the loss alone in about 109 soft updates.
  Prediction: no gap (±0.02). Refuted beyond ±0.04.
- `-delta`: the same change gave +0.004 at width 32 (one seed) and
  ended level at width 96 after leading early; at 5 tokens per
  parameter a lead early counts more. Prediction: no gap to a small
  gain, about -0.005 (from -0.02 to +0.02). Refuted beyond ±0.04.
- `-loglinear`, against `-delta`: its gains are on recall far back in
  long contexts, which bits per byte at 7M hardly weigh. Prediction: no
  gap against `-delta` (±0.02), and so the same as `-delta` against the
  base. Refuted if it differs from `-delta` by more than 0.04 either way.

### Screen results (read 14/12 12:20)

Hand-written bits per byte (held-out in brackets), one seed, against the
base at three seeds: 2.9590, 2.9283, 2.9450 (2.1556, 2.1780, 2.1845);
base spread 0.015 written.

- `-multigate` **2.5307** (1.7299), `-poissonstart` **2.5409** (1.7389),
  `-delta` **2.5669** (1.7570): about -0.40, more than twenty times the
  spread; final validation loss 4.10 to 4.17 nats against 5.20 to 5.22.
  Every prediction (±0.02 to ±0.04) is refuted by an order of magnitude.
  So the result is treated as surprising, and checked before it is read:
  the three at seeds 1 and 2 (queue 10, started 12:19), so that a
  three-seed gap exists. A gap that size at 272 updates and 5 tokens per
  parameter (the base ends at 5.2 nats, far from trained) may be a gain
  of speed, not of ceiling: the c20 base reaches 2.10, so a 20-token
  check of the winner follows.
- `-multipliers` 2.6834 (1.8910): -0.27, same caveat, also at seeds 1
  and 2 in queue 10.
- `-muongs` 3.0002, `-fullbandwidth` 3.0178, `-branches` 3.0319: +0.04 to
  +0.07, losses past the spread on one seed.
- `-superposition` 3.1837, `-rebalance` 3.1885: +0.22 to +0.23, losses.
- Failed, nothing read:
  - `-futuresummary`: out of GPU memory;
  - `-parallax`: the CUDA graph capture fails (its PyTorch path is
    captured where it should not be);
  - `-ssa`: refused by its own check (window_memory forbids segments,
    which the long stages use);
  - `-loglinear`: no pass fits memory at stage 7 (131,072 tokens);
  - `-latentthoughts`: stopped by the queue's 20-minute silence at update
    272 of 272, before saving (its checkpoint holds the end); about 83
    minutes of training;
  - `-combined`: training loss 60 and the passes' losses NaN from the
    start, stopped by silence at update 224: broken, not a result.
- Width 256: every run of the sweep but `256-c5-lr032` (2.0296) failed.
  `lr016` ran out of memory at once (13/12 21:05); `lr064`, `lr008` and
  `lr128` reached update 960 and stopped at stage 9: a pass of 131,072
  tokens is foreseen at 49 to 54 GiB, more than the 16 GiB card, even at
  one window. **The width-256 rung does not fit this GPU at the family's
  longest stage**: a fault of the instrument for the ladder, reported.
- `128-c20-lr004`: 2.1075 (1.3852), against 2.0964 at 0.008: the best
  rate at 20 tokens per parameter is 0.008, bracketed. From 5 to 20
  tokens per parameter the best rate halves (0.016 to 0.008), inside the
  predicted factor 1.7 to 2.6.
- The GPU sat idle from 07:44 to 12:19: the queue ran out and nothing
  was appended. I WAS WAITING.

### Speed or ceiling: the three that gained, at width 32 and 100 tokens per parameter (14/12)

Asked by the person: the 128 screen ran 272 updates at 5 tokens per
parameter, where the base ends at 5.2 nats, so a gain there can be one of
speed. At 100 tokens per parameter a gain of speed fades and a gain of
ceiling stays. Rows `32-t100-multigate` (4 streams), `-poissonstart`,
`-multipliers` (vector): `32-t100` (standard parametrization, the
record's reference, 2.5047 written, order `0309`) with the idea's one
setting. One seed each, judged against `0309` and its seeds.

The Gated DeltaNet is not run again: `32-t100-delta2` (order `0322`)
already gave +0.004 at 100 tokens per parameter, and `96-delta2` led by
0.34 nats at update 192 and ended level (3.1896 against 3.1862): a gain
of speed that fades. Its -0.38 at 128 and 5 tokens per parameter is the
same early lead, read before it fades.

Prediction: the same holds for the three others, since all three act on
how fast early training finds its path (the streams' gates, the start of
attention, the matrices' scales) and none adds capacity: each within
±0.02 of 2.5047. Refuted if one gains more than 0.03 (the spread at this
size is about 0.01): that one is a gain of ceiling and goes up the
ladder. A loss past 0.03 would say the idea costs once trained.

**Repairs (14/12).** Six of the screen's crashes were faults of their own
options, repaired on hill-climb (8b914d1d43 to 4e8126b263): the training's
CUDA graphs released before each evaluation (futuresummary, and the
evaluation crash of `256-c5-lr064`); no CUDA graphs with parallax; State
Space Attention read in blocks, memory linear in tokens; a leak in the
recomputed passes that kept every tensor of a pass that ran out of
memory, so each smaller try failed too (loglinear, and the whole width-256
sweep, whose recomputation would have fitted); a log line every 5 minutes
inside long updates (latentthoughts); the per-pass losses feedback never
records shown as `-`, not `nan` (fullbandwidth's 3.0178 stands). The
combined row turned out to pay for latent feedback that the latent steps
ignore: the config now refuses the two together, and `-combined` drops
feedback. The person chose to build next a combined row of the ideas
that still gain at 100 tokens per parameter. The five repaired ideas
(`-r2` runs) and the width-256 sweep (`-r2`) are appended to queue 10.

## Where things stand (14/12 13:15)

**The first large gains of this record.** At width 128, 5 tokens per
parameter, three ideas end about 0.40 bits per byte below the base on
hand-written texts (multi-gate residuals 2.531, Poisson start of window
attention 2.541, Gated DeltaNet in window layers 2 and 5 2.567, against
2.959 / 2.928 / 2.945 for the base's three seeds), and learnable
multipliers 0.27 below (2.683). The first repeat came back: multi-gate
residuals at seed 1 end at validation loss 4.116, against 4.096 at seed
0 and 5.20 for the base. Its battery is queued.

**What is open: speed or ceiling.** The base ends that screen at 5.2
nats, far from trained, so the gains may be of speed. The Gated
DeltaNet's own record says speed: +0.004 at width 32 and 100 tokens per
parameter (`0322`), and at width 96 a lead of 0.34 nats at update 192
that ended level. The person asked for the test that settles it: the
three others at width 32 and 100 tokens per parameter (section "Speed or
ceiling" above). A gain past 0.03 there goes up the ladder; a gain that
fades is written as a gain of speed, which still counts for the models
that read few tokens per parameter.

**Next, decided:** a combined row of the ideas that still gain at 100
tokens per parameter (the person's choice of 14/12).

**Queue 10 on the PC, in order** (started 12:19, commit by line):
1. `128-c5-lr016-multigate` seed 1: done (above).
2. `32-t100-multigate`, `-poissonstart`, `-multipliers` against `0309`
   and its seeds 1 to 3: running, about 15 minutes each.
3. Seeds 1 and 2 at width 128 of multigate (2), poissonstart, delta and
   multipliers: three seeds per idea at the screen's size.
4. The five repaired ideas, `-r2`: futuresummary, parallax, ssa,
   loglinear, latentthoughts (on 4e8126b263).
5. The width-256 rate sweep again, `-r2`, with the leak repaired: 0.016,
   0.064, 0.008, 0.128 (0.032 already read, 2.0296).
It should end around 2 or 3 in the night.

**Settled today.** The best rate at width 128 halves from 5 to 20 tokens
per parameter (0.016 to 0.008, bracketed by 0.004), as predicted.
Rebalancing and token superposition lose 0.22 to 0.23 at this size;
MuonGS, latent feedback and branches lose 0.04 to 0.07, on one seed.

**Found on the instrument.** The 19 minutes between the end of training
and the save of `128-c5-lr016-multigate` seed 1 were the compile cache
gathered into one archive (168,652 files, as `wpt.train.compile_cache`
does once the dock holds more than its bound of archives), not the
idea: a run pays it about once in thirty, whatever it trains, and each
gathering grows with the cache. Not changed; a candidate for later.

**Work beside the compute, to do while queue 10 runs:**
- write the screen's results into `docs/knowledge` (one seed, sorted
  not kept), with the speed-or-ceiling question open;
- prepare the combined row of the winners, to queue as soon as width 32
  answers;
- give the Poisson start and multi-gate residuals their mechanism: why
  either would speed early training by this much at this size.

**Done beside queue 10 (14/12 13:10).** The screen's results are in
`docs/knowledge` (`layer-changes.md`: the four gains, marked one seed,
with the open question of speed or ceiling; `training-recipe.md`: the
five methods that lost). Each winner's mechanism is written there: the
Poisson start breaks the saddle where positional attention has no
gradient at its start; multi-gate residuals keep the embedding a stream
of its own that reaches the output head nearly undiluted. Both predict a
gain at the first updates that the width-32 runs at 100 tokens per
parameter will show fading or not. The combined row is ready: the
config accepts every pair, triple and the four together of multigate,
poissonstart, multipliers and delta at both widths (checked by building
each config); it is written and queued once width 32 says which ideas
keep a gain.

### The losers at width 32 and 100 tokens per parameter (14/12)

The person asked that every idea tried keep a hypothesis of why it
failed, and of the size where it could help. Written in
`docs/knowledge/training-recipe.md` for the five that lost in the
screen. Four of those hypotheses say the loss comes from the regime (few
tokens per parameter, 272 updates), so they are tested cheaply where the
regime changes: `32-t100-superposition`, `-muongs`, `-fullbandwidth`,
`-branches`, the screen's settings on `32-t100`, against `0309` and its
seeds 1 to 3, appended to queue 10.

Prediction: superposition, MuonGS and latent feedback lose less than at
5 tokens per parameter, within ±0.02 of 2.5047; branches still lose a
little, about +0.01, since 32 is far from where depth binds. Refuted for
an idea if it gains more than 0.03 (the regime was the cause, the idea
goes up the ladder) or loses as much as at 5 tokens per parameter (the
cause is in the idea; its hypothesis is replaced). Rebalancing is left
out: its hypothesis needs a width far from the tuned one, which waits for
the width-256 sweep.

**`32-t100-multigate` (read 14/12 13:30): written 2.5043, held-out
1.7959, against `0309`'s 2.5047; verdict "not shown" against the
reference and its three seeds.** The -0.41 at 5 tokens per parameter
is gone at 100: multi-gate residuals give a gain of speed, not of
ceiling, as predicted. It still counts for models that read few tokens
per parameter. The four losers are moved ahead of the width-256 sweep in
queue 10, so they read before the night.

### Read 14/12 18:40: width 32 and the seeds at width 128

Results waited unread from 13:30 to 18:40: the person was away and I had
no turn to read them in. The GPU ran throughout.

- **Width 32, 100 tokens per parameter, against `0309` (written 2.5047,
  held-out 1.8102), verdict "not shown" for all three:** multi-gate
  2.5043 / 1.7959, Poisson start 2.5141 / 1.8129, multipliers 2.5409 /
  1.8489. None of the three keeps a gain once the model reads 100 tokens
  per parameter: all three are gains of speed, as predicted for multi-gate
  and against the prediction for the Poisson start, whose mechanism (a
  saddle broken at the start) was a speed mechanism too. Multipliers lean
  worse (+0.036 written), inside the noise of one run.
- **Width 128, 5 tokens per parameter, seeds 1 and 2 (base 2.959 /
  2.156; its seeds 2.928 and 2.945):** multi-gate 2.504 and 2.495
  written, 1.735 and 1.716 held-out; Poisson 2.529 and 2.546, 1.765 and
  1.733; delta 2.536 and 2.573, 1.772 and 1.791. Each is "better" on all
  four scores on every seed. The screen's gains hold on fresh seeds.
  Multipliers' two seeds ran out of memory at e1f146fdb8, before the
  leak's fix; queued again.
- **Repaired ideas:** loglinear attention 2.587 / 1.765, "better" on all
  four scores, a fourth winner of the same size. Future summary 3.379 /
  2.606, "worse" on all four. Parallax and SSA died on a bug of the
  leak's fix (`isinstance` on a dead weak proxy in the frame scan),
  repaired in 5dd55ee91b, and queued again.

**Why do four unrelated changes gain the same 0.4?** The validation
curves answer it. Up to update 128 (windows up to 1,024 tokens) the base
and every winner sit within 0.1 of one another (5.58 to 5.78 at update
96). From stage 5 (windows of 2,048) the base's validation loss rises,
5.58 to 5.81, while its training loss still falls (4.87 at update 160),
and it never makes the gap up (5.13 at the end). Multi-gate, Poisson and
delta keep falling through the same stages (5.28, 5.05, 4.61, 4.40, 4.16,
4.12 for multi-gate). So the winners do not learn faster in general:
they get past something the base trips on once the windows pass about
1,024 tokens, early in training.

Hypothesis (mine): early in training, the base's attention cannot use
windows longer than about 1,024 tokens, and lengthening them makes its
predictions worse; each winner changes how a position reads far tokens
(Poisson's positional start, delta layers' memory, loglinear's
hierarchy) or keeps the token's own embedding undiluted (multi-gate),
which survives the long windows. At 100 tokens per parameter the base has
time to learn long windows, so the gain fades, which fits width 32.

Two measures, written before they run:

1. `128-c5-lr016-short`: the base reading the same tokens in windows of
   128 to 1,024 only. Predicted: written about 2.6 or lower, near the
   winners, since the stall never comes. Refuted if it stays near 2.95:
   then the long stages are not the cause, and the winners help in
   another way. Confound: its fixed texts are read with a context of
   1,024 at most.
2. `128-c5-lr016-winners` (multi-gate, Poisson, delta together, the
   person's choice): predicted about 2.50, no better than multi-gate
   alone, if all four cure the same stall; below 2.45 would mean they
   add, and that the stall is not the whole story.

**Added at the person's word (14/12 ~18:55): `128-c5-lr016-winners-loglinear`**,
the three winners with loglinear attention. The loglinear row is built on
the delta layers (`delta_layers` [2, 5] plus `loglinear_layers` [2, 5],
bilateral), so it is delta made hierarchical, not a fourth independent
change: its 2.587 against delta's 2.567, 2.536 and 2.573 says the
hierarchy adds nothing over delta at 5 tokens per parameter. Predicted:
within ±0.03 of `-winners`. Below it by more than 0.03 would mean the
hierarchy helps once the other two are there.

### Read 15/12 10:45: the night's queue

**I WAS WAITING, in effect: queue 10 ended at 07:50 and the GPU stood
idle until 10:50.** The night's queue held no work past the width-256
sweep; it should have held the next measures before I stopped.

Width 128, 5 tokens per parameter, against the base (2.959 written /
2.156 held-out, seeds 2.928 and 2.945):

- `-short` (windows of 128 to 1,024 only): **2.803 / 2.079**, better by
  0.156. Predicted about 2.6: **refuted in size.** The long stages cost
  the base about 0.16, a third of the winners' 0.45; the rest of their
  gain is not the stall. Confound: its texts are read with 1,024 tokens
  of context at most.
- `-winners` (multi-gate, Poisson, delta): **2.514 / 1.703.** Predicted
  about 2.50, no better than multi-gate alone (2.504 and 2.495 on its
  seeds): **confirmed.** The three gains do not add. Its curve leaves the
  base's from update 96, earlier than any of the three alone.
- `-winners-loglinear`: **2.536 / 1.726**, within 0.03 of `-winners` as
  predicted: the hierarchy adds nothing.
- `-parallax-r3`: **2.566 / 1.781**, "better": a fifth change of the
  attention or residual path that gains about 0.4.
- `-ssa-r3`: 2.992 / 2.221, "worse" by 0.03 to 0.07.
- `-latentthoughts-r2`: 3.093 / 2.285, "worse" by 0.13.
- `-multipliers` seeds 1 and 2: out of memory again, in the sort of the
  expert dispatch (512 MiB asked, 105 MiB free), at the fixed commit; the
  screen's first run fit. Not run again: multipliers lean worse at width
  32 already.

Width 32, 100 tokens per parameter, against `0309` (2.5047 / 1.8102),
the four losers, with their predictions:

- superposition **2.794** (+0.29): predicted within ±0.02, **refuted**:
  it loses as much as at 5 tokens per parameter, so the cause is in the
  idea, not the regime. Its hypothesis is replaced in training-recipe.md.
- MuonGS **2.545** (+0.040): predicted within ±0.02, refuted: it loses
  as much as at 5 tokens per parameter (+0.04 at both), so the regime is
  not the cause.
- latent feedback (full bandwidth) **2.517** (+0.012): within ±0.02,
  confirmed: its loss shrinks from +0.06 to +0.01 with ten times the
  tokens per parameter.
- branches **2.568** (+0.063): predicted +0.01, refuted: they lose more
  at width 32, where depth binds even less.

Width 256, 5 tokens per parameter, rate sweep (one seed each): 0.008
**1.997** / 1.272, 0.016 **2.002** / 1.278, 0.032 2.030, 0.064 2.589,
0.128 2.905. The best rate is flat from 0.008 to 0.016 at width 256, as
0.016 is at width 128: under parametrization complete the rate transfers
from 128 to 256 within a factor of 2. The base at width 256 shows no
stall: its validation loss falls at every stage, over 1,072 updates
against 272 at width 128.

**What the five winners share.** Multi-gate, Poisson, delta, loglinear
(which is delta with levels) and parallax all change how a position reads
others or its own embedding; the eight that lost change the optimizer,
the objective or the schedule. Their gains do not add. At width 256 the
base needs no cure: same tokens per parameter, four times the updates.
Two readings remain: (a) the gain is a gain of updates, the winners
learning in 272 updates what the base needs more for, and it shrinks as
the updates grow, at any width; (b) it is a gain of small width, where
one head pair of 128 dimensions reads positions badly.

Queue 11, written before it runs:

1. `128-c5-lr016` again at the current commit (`-r2`): the negative
   control after two days of merges. Predicted 2.96 ± 0.03. If it lands
   near 2.5, the winners' gains are a fault of the instrument and
   everything above is void.
2. `256-c5-lr008-multigate` against `256-c5-lr008`: predicted under (a)
   a gain of 0.05 to 0.15 (a quarter of the updates' shortfall); under
   (b) under 0.03. Above 0.3 would refute both: the gain then holds at 5
   tokens per parameter whatever the width.
3. `256-c5-lr008` seed 1: the spread at width 256, which item 2 needs
   for a verdict.

Work beside the GPU: rewrite superposition's and branches' hypotheses in
training-recipe.md; write the rate transfer in settings-that-transfer.md;
write the winners' shared cause and the short-window result in
layer-changes.md.

### The screen at 5 tokens per parameter selects speed, not ceiling (15/12 ~11:00)

The person's need, in their words: improve the perplexity and what the
model can represent, at the same settings. Nothing measured so far does:
at 100 tokens per parameter no change beats `0309` beyond its noise.

My mistake of method: the screen at 5 tokens per parameter reads models
far from trained (validation loss 5.2 nats), where anything that speeds
the first updates wins large. It selected five gains of speed and may
have rejected ideas that pay late (latent feedback went from +0.06 to
+0.012 with ten times the tokens). From now on a screen for the ceiling
runs at `32-t100` (about 17 minutes a run, judged against `0309` and its
seeds 1 to 3), and an idea enters it only with a mechanism for what the
model can represent, not for how fast it learns. The person asked for
ideas first, with no change to the code until they choose.

### Queue 11, first read (15/12 11:10): the control ran out of memory

`128-c5-lr016-r2`, the base again at 56c5f7d5b6, ran out of memory at
stage 8 (windows of 16,384), in the sort of the expert dispatch, as the
multipliers' seeds did at e1f146fdb8 and 44f179daa9. The same row passed
stage 8 on 13/12. So it is a fault of the instrument, a memory regression
between the two, not of multipliers. Up to update 224 the control's
curve repeats the base's (5.5802 at update 128 against 5.5802; the rise
at stage 5 again, 5.77 at update 160): the base's stall is real, and the
winners' gains are not an artifact of the code. Not repaired: the person
asked for ideas, not code, this turn; reported to them.

### Ideas for the ceiling, at the same settings (15/12 ~11:20)

What the evidence says before any idea. **measured here** unless
marked. The model at width 32 is bound by storage, not by computing:
about 2 bits per parameter, loops add none, 88.6% of tokens and 92.4% of
the loss sit on 3-token contexts never seen earlier in the text; the
output rank does not bind (mixture of softmaxes and sigsoftmax end
level); the tied table is 48% of the parameters and its rarest half of
rows is seen 1,000 times or fewer; each doubling of tokens still gains
0.055, with no crossing found. And a published audit of 20 post-2021
changes at 1.2B and 3B under equal compute (arXiv 2605.20798, 2026,
**published, one source, unchecked**) finds only Softpick and QK-norm
lower the loss, by under 0.5%, about 0.01 nats: under the noise of a
3-seed verdict at width 32. So a change of how attention or a layer
computes will rarely lower the ceiling by an amount we can see. What can:
more knowledge per token read (the data term), and more of the footprint
spent where knowledge is stored (the table against the body).

Candidates, after removing 9 that the record or the knowledge base already
holds as a trial (copy head: copying is 0.7% of the loss; loops and
recurrent depth: storage-bound; Hourglass feed-forward: the experts are
already 16 wide; Softpick, ReLU², sandwich norm and HybridNorm each
under the noise alone; per-layer embeddings and engram-like tables: the
person set memory aside for now):

1. **Distillation from our own width-256 model** (in the knowledge base as
   "not run here"). The teacher `256-c5-lr008` is trained on the same
   corpus (1.997 written against 2.50 for width 32). Its full
   distribution on each token gives the student many bits per token where
   the corpus gives one sample: it attacks the data term, which still
   gains 0.055 per doubling. Mechanism: the soft target's entropy carries
   which tokens are near-equivalent, which a student of 0.57M body
   parameters otherwise learns from counts it never sees. Predicted:
   -0.05 to -0.15 written at 32-t100. Refuted if under 0.02. Cost: one
   teacher forward per token, about 13 minutes of the PC per run; no cost
   at use.
2. **Soft targets from the counted n-gram store** (designed as "solution
   4", not run). The same mechanism with a teacher that costs nothing:
   the store already gains 0.165 at use. Predicted: half of that as a
   ceiling gain of the weights alone, -0.04 to -0.08; refuted under 0.02.
3. **Smaller rows for rare tokens (adaptive input and output)** (listed as
   "needs a ruling"). The rarest half of the vocabulary carries 8.7% of
   tokens and about a quarter of the parameters at width 32; giving those
   rows 8 dimensions projected to 32 frees about 190,000 parameters, a
   third more body, at the same footprint. Mechanism: storage moves from
   rows seen under 1,000 times to experts every token trains. Predicted
   -0.02 to -0.05 at equal footprint; refuted if the rare tokens' loss
   rises more than the body's gain.
4. **Token-adaptive mixing of activations** (MoA, arXiv 2605.26647, 2026,
   **published, one source, unchecked**): each token mixes several
   activation functions in its feed-forward, a strict gain of
   expressivity at nearly no parameter. New here. Predicted -0.01 to
   -0.03; its source shows a lower terminal loss from 0.12B up, so at our
   size it may sit under the noise.
5. **The audit's survivors together** (Softpick in place of softmax, ReLU²
   in the experts, sandwich norm): one bold change from three small ones.
   Predicted -0.01 to -0.03; under 0.02 it says the published effects do
   not reach our size.

The vocabulary of 4,096 (already written, `v4k`, waits for the depot
server) stays the largest lever on the table's share; nothing runs on that
server while the person's own job runs there.

**The person's answer (15/12 ~11:30).** Distillation and soft targets are
already tried: out. Ideas 3 to 5 are real ideas. And the screen at width
32 optimizes a model of 1M parameters, which says nothing about the
Pocket sizes: what is wanted is architecture that gives a better
perplexity at the sizes the models ship at. So a candidate now needs
published evidence at 100M parameters or more, and our measure must say
how its gain moves with width (two widths at least, at 20 tokens per
parameter), not its value at width 32.

### Five ideas for the Pocket sizes, in one factorial design (15/12 ~11:45)

Chosen by the person: Parallax (2), token-adaptive activations, MoA (3),
the Forgetting Transformer's forget gate (4), smaller rows for rare
tokens (5), Softpick (6; queries and keys are already RMS-normalized, so
QK-norm is in the reference). The DeltaNet hybrid is out. First see on a
small model that each one trains; then spend the PC, and RunPod if the
person pays, so that each run teaches as much as it can.

**The person's hypothesis, to test:** Parallax wins at small size because
when parameters are few, parameters that change the flow with the input
beat the same fixed matrices for every token. MoA and the forget gate are
input-dependent too. Predicts: their gains shrink as the width grows,
while a static change (rare rows, Softpick) keeps its gain or grows.

**Design.** One run per idea against a reference spends a run on one
effect. A two-level fractional factorial 2^(5-1) of resolution V (16
runs, the fifth factor set by the product of the other four) estimates
the five main effects from 8 runs against 8, with every two-way
interaction unconfounded. Its error on a main effect is σ·√(1/8 + 1/8) =
σ/2: with the seed spread at width 128 (about 0.015), about 0.008, where
one run against a reference with 3 seeds gives about 0.017. So 16 runs
give five effects at twice the precision of 20 one-at-a-time runs, plus
the ten interactions. It needs the five to combine in any subset: each
build must accept the others.

**Ladder.** The same 16 runs at widths 64 and 128, 20 tokens per
parameter, parametrization complete, rate 0.008 (best at 128-c20, and the
rate held from 128 to 256). The slope of each main effect from 64 to 128
is what speaks for the Pocket sizes; the values themselves do not. Cost
measured this week: a 128-c20 run takes 25 minutes, so about 7 hours at
128 and about 3 at 64 (my estimate, a quarter of the tokens). Only the
ideas whose gain holds or grows from 64 to 128 go to RunPod, at 256 and
512, where the same design shrinks to those factors.

**Before:** each build is checked to train on a short run at width 32;
the memory regression that stops the base at width 128 (stage 8, the
experts' sort) is repaired, since the ladder runs through 128.

**While the four builds run (15/12 ~12:00): the reference at 20 tokens per
parameter, and Parallax on two widths.** Queued after queue 11:
`64-c20-lr008` (new; 1,855,338 parameters outside the tables, 37,106,760
tokens) at seeds 0, 1 and 2; `128-c20-lr008` at seeds 1 and 2 (seed 0
exists, 2.0964); `64-c20-lr008-parallax` and `128-c20-lr008-parallax`.
The seeds give σ at both rungs, which the factorial's error needs.

Prediction for Parallax, from the person's hypothesis (input-dependent
weights pay most where parameters are few): a gain at both widths, larger
at 64 than at 128, of the order of 0.02 to 0.05. Refuted if the gain
grows from 64 to 128 (then it is not a small-model effect, and it is the
best candidate for Pocket), or if there is none at either (the −0.39 at
5 tokens per parameter was speed only).

**The width-128 memory fault, found (15/12 ~12:30).** No code regression:
a reading of every diff from 7d00b886d4 to 56c5f7d5b6 finds the base's
path unchanged, and a small model of its shape peaks the same on CPU at
the three commits. The out-of-memory error names process 13704 as
holding memory, and `nvidia-smi` shows it: a `llama-server.exe` (llama.cpp)
resident on the GPU, beside the training. The pass chosen at stage 8 is
foreseen at about 12.8 GiB against about 13.1 GiB usable, so a few
hundred MiB held by another process is enough to fail it. The pass is
chosen by a trial pass that runs uncompiled, while training records it as
CUDA graphs, which take about 1.3 GiB more: a margin worth widening in
the code, later. Also corrected: the sort that ran out is in the sparse
attention's backward pass (`_choosers`), not in the experts' dispatch.
The server is the person's; asked them, not stopped.

**The four builds are done (15/12 ~12:00)**, each tested on CPU, merging
now: Softpick (`model.softpick`; exact and sparse attention in a PyTorch
form), the forget gate (`model.forget_gate`, per kind of layer; PyTorch
forms with hand-written gradients), MoA (`model.mixed_activations` 7:
identity, GELU, SiLU, ReLU, LeakyReLU, ReLU², tanh mixed per token by
sigmoid gates; 0.8% of the body at width 64, 0.4% at 128; the experts'
activation leaves the fused kernel), smaller rows for rare tokens
(`model.table_bands` [0.5], `table_factor` 4: the rarer half of the ids,
rarer by merge order, at d/4; saves 392,192 parameters at width 64 and
782,336 at 128). A test of the wpt eval battery
(`test_the_pretraining_battery_runs_each_of_its_tests_once...[named]`)
already fails on hill-climb without these changes; to look at.

**The design, fixed before any run.** Factors A Parallax, B Softpick, C
forget gate, D MoA, E rare rows; E = ABCD (in ±1 coding), resolution V:
the 5 main effects and 10 two-way interactions are orthogonal (checked:
the 16 × 16 matrix of their columns is 16·I). The run with every factor
off is the reference itself, so 15 new runs per width. No degree of
freedom is left for error inside the design: the error of an effect is
σ/2 from the seeds of the reference at each width (queued).

Level "on" of E keeps the footprint: the parameters the bands free go
back to the body (the shared expert's width), so E measures moving
storage from rare rows to the body, not a smaller model.

Predictions, written before: A (Parallax) and C (forget gate) and D (MoA),
input-dependent, gain 0.01 to 0.04 at width 64 and less at 128 if the
person's hypothesis holds; B (Softpick) under 0.01 at both (its published
effect is under 0.5% at 1.2B); E gains 0.02 to 0.05 at width 64, where
rare rows are a larger share, and less at 128. Interactions: B×C
(Softpick with the gate's bias) and A×C (both reshape the weights) are
the ones most likely to be non-zero. A refutation that matters: any
effect that grows from 64 to 128, which would make it the first
candidate for RunPod.

Merged into hill-climb at 33bdc526ad: the five options combine in every
one of the 32 subsets, a step with all five compiled matches the
uncompiled one, and generation with the cache matches the full pass (CPU
only; the GPU paths are untested). Softpick with the forget gate adds
the gate's bias to the scores before Softpick weighs them. Known gap: the
drafter's attention ignores the forget gate (the drafter is off in these
runs). The eval test that failed before passes on the merged branch.
Times in this record from 15/12 10:45 to here were my guesses and ran
about an hour late; the PC's clock read 11:50 after the merge.

Rows written: `64-c20-lr008-fABCDE` and `128-c20-lr008-fABCDE`, 15 each.
Keeping E's footprint widens the shared expert from 64 to 149 at width 64
(2,903,402 parameters against the base's 2,903,914) and from 128 to 213
at width 128 (9,238,868 against 9,237,844). Queue order: at width 64,
first `f11110` (Parallax, Softpick, gate and MoA together: every new GPU
path at once, the check on a small model the person asked for), then the
14 others; then the 15 at width 128. (The bands alone, `f00001`, is not a
point of the design; a line for it slipped into the queue and was taken
out before it ran.) The single Parallax rows queued earlier are dropped: the design
measures A at both widths with twice their precision.

### Read 15/12 14:25 (PC clock): width 256, the width-64 reference, and a fault in the factorial

**Multigate at width 256, 5 tokens per parameter, rate 0.008.** Written
texts 1.9615 against the reference's two seeds 1.9968 and 2.0059 (mean
2.0014): a gain of 0.040, four times the gap between the two seeds.
Held-out 1.2402 against 1.2722 and 1.2837: a gain of 0.038. The battery's
verdict is "better" on two reference seeds, the trial on one. Against the
prediction: a gain of updates gave 0.05 to 0.15, a gain of small width
under 0.03. The result falls between them, so it does not choose a
reading. What it settles: the gain of width 128 (0.43) was mostly the
repair of a base that broke at stage 5 with rate 0.016; at width 256
with the stable rate the gain is a tenth of it, and real.

**The width-64 reference at 20 tokens per parameter, three seeds.**
Written 3.0205, 3.0512, 3.0102 (σ about 0.021); held-out 2.3002,
2.3075, 2.2466 (σ about 0.033). A main effect of the factorial then
carries an error of about 0.011 on the written texts.

**Fault: every factorial run with mixed activations failed.** f11110 and
f00011 stopped after five minutes: the activation gates come out in
float32, so the mixed activation made the hidden units float32, and the
grouped kernel of the down projection refused them beside bfloat16
weights. The merge's tests run on the CPU, where the grouped kernel is
not used, so they could not see it. Fixed in 9e6b6d490b with a test
that fails before the fix. The queue now checks it out after f00101 and
reruns both as `-r2`.

**The forget gate's PyTorch path is slow.** f00101 (forget gate and
table bands) reached update 128 in 1,597 s, where the reference takes
about 600 s for the whole run: about five times slower. Twelve of the
fifteen design points carry Softpick or the forget gate, so the width-64
half takes about twelve hours and the width-128 half does not fit in
the night. Next work that needs no GPU: a fused path for the forget
gate's bias (and Softpick's) so that the factorial costs what the
reference costs.

### Does multigate fit the person's hypothesis? Prediction, written 15/12 14:40

The person reads multigate as a case of their hypothesis: parameters
that depend on the input (here gates computed from each token, which
mix four residual streams) beat fixed matrices when parameters are few,
so the gain should shrink as the width grows. Multigate is such a part.
But the size trend so far points the other way, with a confound: no gain
at width 32 with 100 tokens per parameter (2.5043 against 2.5047), and
0.040 at width 256 with 5 tokens per parameter. The two differ in
tokens per parameter as much as in width, so they cannot settle it.

Rival reading: at small width the binding constraint is storage
(about 2 bits per parameter, the table half the model at width 32); the
gates add almost no parameters, so they cannot help where storage binds,
and their gain grows with width.

Measure: `64-c20-lr008-multigate` and `128-c20-lr008-multigate`, one
seed each, against the references' three seeds at the same regime.
- The person's hypothesis predicts gain(64) above gain(128) by 0.02 or
  more, both positive.
- The storage reading predicts gain(64) under 0.015 and gain(128) above
  it, the gain growing with width.
- Refutes both: equal gains within 0.02 (a gain that does not move with
  width, a constant compute multiplier).
The error of one gain is about 0.024 at width 64 (one trial seed against
three reference seeds), so a difference between the two gains under
0.03 is not shown; a second seed of each follows if they land close.

### A direction for the architecture: storage and flow (15/12 15:00)

From the person's reading of multigate: a model has two resources,
storage (about 2 bits per parameter, a floor no architecture lifts at
equal parameters) and flow (how each token is routed through what is
stored, from general to specialized). Input-dependent parts act on the
flow and add almost no storage. Written as a frame with its rival
readings and what tells them apart in `docs/knowledge/storage-and-flow.md`.
The multigate ladder above and the factorial at two widths are its
first tests.

### The forget gate inside the Triton kernels (15/12 15:30)

Merged as 2c0b8d89a0. The bias cᵢ − cⱼ is added inside the eleven Triton
kernels that compute scores (exact, row choice, sparse, both their
backward passes); FlexAttention was ruled out because exact attention
returns each query's chosen rows from inside its kernels and sparse
attention reads only the chosen rows. On the CPU, through Triton's
interpreter in float32, the kernels match the PyTorch form within
1.8e-6 and choose the same rows. Not yet compiled or timed on a GPU:
the queue runs the GPU tests of the kernels and the cache after the
multigate ladder, then the factorial goes on with them. Softpick still
has no kernel, so the eight design points with B stay slow.
Confound to keep in mind: f00101 ran on the PyTorch form, every later
design point with C on the kernels; the two agree to float tolerance on
the CPU, and bfloat16 rounding differs between them.

### Storage or flow: two tests chosen by the person (15/12 15:45)

The person chose two of the three tests of the storage and flow frame
(`docs/knowledge/storage-and-flow.md`): the split of the loss by kind of
token, and two synthetic tasks. A larger or removed Engram table is
left for later: the person counts it as a change of settings, not of
architecture.

**Test 1, the loss split.** The width-256 models at 5 tokens per
parameter: `cobaye-256-c5-lr008-multigate` against the reference's two
seeds (`-r2`, `-s1`), every token's loss on the hand-written texts, on
the laptop's processor. Classes: storage tokens (numbers, capitalized
names, rare ids above 4,096, tokens inside a word) and flow tokens
(frequent word starts, tokens whose three-token context already appeared
in the text).
- The frame predicts the gain per flow token at least 1.5 times the gain
  per storage token, and the flow tokens' share of the gain above their
  share of the loss.
- Refutes it: a gain per storage token equal to or above the gain per
  flow token, beyond the spread between the two reference seeds.
- Reads as neither: each class gains in proportion to its loss (a speed
  gain spread evenly, which 5 tokens per parameter makes likely).

**Test 2, two synthetic tasks.** Tiny models, with and without
multi-gate residuals (4 streams), at two widths.
- A storage task: synthetic biographies, each a few facts, too many to
  hold. The frame predicts the bits stored per parameter equal with and
  without gates, within 10%. Refutes it: gates raise them beyond 10%.
- A flow task: chains of pointers to follow over k hops, few facts. The
  frame predicts gates reach a higher accuracy at equal parameters for
  k of 2 and more, and a gap that grows with k. Refutes it: no gain,
  or a gain that does not grow with k.
If the gates help the flow task and not the storage task, the frame
stands for this part and says it acts on flow; if they help both, the
split into two resources does not describe them.
