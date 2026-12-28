# Which parametrization keeps a model's best settings as it grows?

This file asks one question: how to scale initialization, learning rates
and multipliers with width and depth so that the best settings found on
a small model stay the best on a large one, which settings carry over
that way, and which must be set by a rule of their own.

## Answer

- **Width transfer is established.** Under µP, the best learning rate,
  initialization and multipliers found at a small width stay the best
  as the width grows, for Adam-type and Muon-type optimizers alike, once
  every group of parameters follows its own scaling: hidden matrices'
  initialization variance 1/fan_in and, with Adam, their rate ∝
  1/width; the output logits multiplied by 1/m (m the width over a base
  width); the embedding's rate constant. **published, agreed** (arXiv
  2203.03466, 2407.05872, 2407.17465, 2512.05620). Under the standard
  parametrization the best rate moves with the width, which is why a
  rate tuned on a small model misleads a large one.
- **Any parametrization transfers if each layer's rate has the right
  exponent.** The standard parametrization with per-layer rates (the
  embedding's constant, hidden and readout ∝ 1/width) and tuned
  constants matched or beat µP up to 26.8B parameters. **published, one
  source** (arXiv 2407.05872). Adam's ε is part of the parametrization:
  gradients shrink with width and fall under a fixed ε, so ε must shrink
  with width (1/m), or be removed (Adam-atan2). **published, agreed**
- **Depth transfer needs each residual branch scaled by 1/L.** CompleteP
  (α = 1): branch multiplier 1/L, no change of the hidden rate with
  depth, weight decay ∝ width so that rate × decay stays constant; it
  keeps the best settings from depth 2 to 128 and saves 12 to 34% of the
  compute at 1.5B by making deep narrow shapes usable. A 1/√L branch
  (depth-µP) is proven optimal only for one-layer blocks and leaves the
  layers lazy in a Transformer. **published, one source** each (arXiv
  2505.01618, 2310.02244).
- **For Muon-type optimizers the natural rule is spectral.** Each
  update's spectral norm should be ∝ √(fan_out/fan_in); with that rule
  the hidden matrices' rate needs no width exponent, the embedding's
  rises as √width and the readout's falls as 1/√width, and the rate
  needs no depth factor under 1/L branches. Matching the update's RMS to
  AdamW's (0.2·√max(m, n), Moonshot's rule) does not transfer.
  **published, one source** (arXiv 2512.05620, 2310.17813). An update
  rescaled to a fixed RMS of 0.2 has spectral norm 0.2·√max(m, n), so
  under that rescaling the rate must fall as 1/√m for every hidden
  matrix whose shape keeps its aspect ratio as the width grows.
  **proved**, from the two norms; that it is what makes such a rate
  transfer is a **hypothesis** to measure.
- **Mixtures of experts transfer at a fixed granularity.** Router as an
  output layer (initialization ∝ 1/d, rate ∝ 1/d), experts as hidden
  layers, the down projection scaled by the expert width's multiplier:
  rate and initialization carry over width, depth and the number of
  experts from 51M to 2B; changing top-k or the experts' width breaks
  it. **published, agreed**, two sources (arXiv 2508.09752, 2601.20205).
  A shared expert is in neither; as a dense hidden layer it should
  follow the hidden rule. **hypothesis**
- **Under CompleteP with Kimi-scaled Muon, the width rule decides
  transfer at short horizons.** Tarlton (arXiv 2612.32809, 2026): with
  the Muon-paper hidden rate `1/m`, the optimum drifts +0.03 octaves per
  width doubling at 1k steps (widths 128-1024), while the spectral
  `1/sqrt(m)` rule drifts -0.35; from 8k-11k steps the spectral rule
  catches up and is slightly ahead within seed noise. CompleteP's
  `alpha=1` with no depth factor on Muon's rate transfers from depth 4
  to 32; a 2-layer proxy sits about half an octave low. The optimal rate
  falls about 0.86 octaves per doubling of steps early on and more
  slowly later, fitted by `log2(lr*) = a + b t + q t^2 + (d + s t) log2 m`
  with `t = log2(steps/1000)`, `m = width/128` and coefficients
  `(b,q,d,s) = (-1.02, 0.049, 0.05, 0.015)` for the `1/m` rule and
  `(-1.13, 0.071, -0.35, 0.096)` for the spectral rule. This is 1,242
  GPT-style models of 1.5M-59M parameters on FineWeb-edu; the law's
  out-of-domain test on credit-card transactions held in 3 of 8
  registered predictions. **published, one source**.
- **What no parametrization carries.** The best rate falls with the
  tokens read: about D^(−0.32) at a fixed size from 760M, more steeply
  at small sizes (D^(−0.70) at 50M), and µP does not remove it.
  **published, one source** (arXiv 2409.19913). Weight decay is set by a
  timescale: the weights average about B/(η·λ·D) of training, whose best
  value falls as (tokens per parameter)^(−0.5). **published, one source**
  (arXiv 2505.13738; arXiv 2405.13698 agrees on the averaging view). The
  best batch grows about as D^0.38, the critical batch as D^0.5; when the
  batch changes, the decay moves, not the rate. **published, one source**.
  No source gives a rule for the warm-up.
- **Transfer is shown only from a base width of about 256.** Every
  validated base is 256 or wider, µP gives width 256, depth 4 and 5,000
  steps as the floor of reliable transfer, and a base of width 512 and 8
  layers was too noisy for u-µP. **published, agreed**. Below 256 (widths 32
  to 128, for example) a coordinate check can show a fault, but a
  sweep of rates cannot be trusted to transfer.
- **From width 128 to 256, the best rate held under CompleteP with
  NorMuon.** At 5 tokens per parameter, the best rate is flat from 0.008
  to 0.016 at width 256, and 0.016 is best at width 128.
  **measured here**, one seed per rate. One doubling of width, under the
  floor the sources give, and a sweep in steps of 2: it bounds the drift
  to a factor of 2 over one doubling, no finer.
- **A sweep at few tokens per parameter stands in for one at more only if
  the best rate moves by the same factor at both widths.** A width
  parametrization lines the best rate up across widths at an equal number
  of tokens per parameter, not across token counts. At width 128 under
  CompleteP with NorMuon, going from 5 to 20 tokens per parameter outside
  the vocabulary's tables halves the best rate (0.016 to 0.008, bracketed
  by 0.004 and 0.016). **measured here**, one seed per rate. Whether it
  halves at width 256 too is not measured, so the stand-in is not yet
  supported. Doubt: at 5 tokens per parameter the model's loss rose when
  its windows passed 1,024 tokens at rate 0.016, so its best rate may be
  set by that instability.
- **With a learned softmax mix of earlier outputs, the residual branches
  need no depth factor.** In a coordinate check at 5, 9 and 17 layers
  (width 256, three seeds, 15 updates), CompleteP's branch multiplier
  1/m_L on top of the mix left 2 of 8 kinds of activation flat within
  ±0.1 in the slope of log size against log depth: the stream the head
  reads shrank at a slope near −1 and the embedding came to dominate. With
  no depth factor, 4 of 8 were flat and the final stream went from −0.57
  at the start to +0.14 by update 15. **measured here**, one check; the
  depth was added with layers of one kind only, and the last attention
  layer (+0.14 to +0.32) and the scores (−0.29 at the first update) were
  not flat.
- **A learned mix of earlier outputs scales like a readout.** A residual
  mix whose weights come from a softmax over a query's scores sums over
  the width, as a readout does, so its query's rate should fall as 1/m.
  With every sublayer's output a source, the softmax at a zero query
  weighs each by about 1/L, close to CompleteP's 1/L, so a second 1/L
  counts it twice; sources that are sums of L/G outputs grow with L/G.
  **hypothesis**, by analogy; no source treats this mix. It predicts that
  no depth factor is needed, which the coordinate check above found.
- **Measured: a µP-type rule makes a mixture-of-experts model with
  normalized updates flat across width, and the standard rule does
  not.** Coordinate check from width 64 to 1,024, 10 updates, at one
  rate: under the standard parametrization attention outputs grew at a
  slope near +1, the scores at +0.65, the experts at +0.6, and the loss
  after 10 updates rose with width (7.10 to 13.1); under a rule with
  hidden rates × m^−1/2, hidden starts at (1/√(3·fan_in))·min(1,
  √(fan_out/fan_in)), the head's input × 1/m and routers and mixing
  queries treated as readouts, the embedding and experts stayed within
  ±0.1 and the loss fell with width (7.97 to 7.27). **measured here**,
  one check. The rule in full, m the width over a base width of 256:
  hidden matrices updated by NorMuon start at (1/√(3·fan_in))·min(1,
  √(fan_out/fan_in)), take the rate × m^−1/2 and a weight decay × m; the
  output head reads its input × 1/m; the vocabulary's and the n-gram
  memory's tables keep a constant rate; the mixing queries and the
  routers take the rate × 1/m, a router's start is × m^−1/2; and AdamW's
  ε is × 1/m. The check read 10 updates of activations, so it says that
  the sizes stay flat, not that the decay or ε are at their best values.
  Two slopes away from zero are what such a rule is built to give, not
  faults: the head's input, read after its 1/m multiplier, falls with
  width at a slope of -1, and the output scores at the start fall at
  -0.5 (µP's scores vanish at initialization), before coming back within
  -0.11 to 0.00 from the fourth update on. **measured here**, one check.
  A table read by both the input and the tied head must keep
  a multiplier on the input side that does not depend on the width (rows
  started at 1/√(3·base) and multiplied back by √(3·base)); without it the
  embedding drifted at +0.47 to +0.50, as the coupling of one table read
  by both sides predicts. **measured here**. Doubts: attention
  outputs at −0.42 at the start and −0.20 on average at update 10, with a
  likely cause in a key-value head of fixed size 128 (min(1,
  √(fan_out/fan_in)) then shrinks it as the width grows, where the
  spectral rule assumes both sides grow); and a late drift of some
  experts (−0.07 on average, −0.16 in the last layer), of unknown cause.
- **Frobenius-sphere projection (MuonH) eliminates hidden-matrix weight
  decay to first order, but still requires depth scaling and data-scaling
  LR decay.** Projecting each hidden matrix back onto its initial
  Frobenius sphere $c_W = \|W_0\|_F$ after normalizing its orthogonalized
  update to $c_W$ gives $W^+ - W = -\eta \Pi_T(G) + O(\eta^2)$, making
  weight decay a first-order no-op (**proved**, *Scaling Hypersphere
  Optimization / HyperP*, 2026, arXiv 2603.28743). Contrary to earlier
  claims, MuonH is not automatically depth-transferable: without
  Depth-µP/CompleteP depth scaling, $\eta^*$ drifts from 0.016 at $d=8$
  to 0.008 at $d=24$. Optimal LR under MuonH obeys the same
  data-scaling power law $\eta^* \propto D^{-0.32}$ observed for AdamW,
  and delivers 1.58x compute efficiency with bounded instability metrics
  up to 13.3B MoE models. `AdamH` on the output head breaks tied
  input/output vocabulary tables, so tied tables stay in AdamW; `SqrtGate`
  gives negligible gain (-0.0001 nat at `top_k=4`) when routed outputs
  are already RMS-normalized. **published, one source**.
  Measured here at 20 tokens per parameter on a 26-layer hybrid with
  Gated DeltaNet and In-Place TTT (width 256, 60.5M body parameters,
  `radial="sphere"`, `lr=0.016`, `weight_decay=0`): validation loss
  degrades by +0.335 nats against the NorMuon anchor at update 4,618
  (3.2066 vs 2.8712; 2.4290 final at 9,232). **measured here**, one run
  at `lr=0.016` (not swept at lower `lr=0.008` in this pass; the gap is
  far beyond seed noise, showing that `lr=0.016` is far too high or
  interacts poorly with CompleteP/NorMuon + Gated DeltaNet at depth 26
  without re-tuning the sphere radius and rate).

## Evidence

- *Tensor Programs V* (2022, arXiv 2203.03466). Rules per group for Adam
  (its Table 3); readout and query zero at start; Adam ε ∝ 1/fan_in.
  Settings tuned at 13M carried to BERT-large (350M), and at 40M to
  GPT-3 6.7B for 7% of the pretraining's compute. Weight decay and
  dropout do not transfer; the paper leaves the decay unresolved.
  Validation by coordinate check: each activation's mean size over a few
  steps must stay flat as the width varies.
- *Scaling Exponents Across Parameterizations and Optimizers* (2024,
  arXiv 2407.05872). 14 widths from 9.9M to 26.8B, depth 8, no decay.
  Standard parametrization with per-layer rates: loss 2.572 against
  µP's 2.599 at 26.8B. ε lowered from 1e-8 to 1e-15 helped at 4.6B
  (citing Wortsman et al. 2023).
- *CompleteP* (2025, arXiv 2505.01618). Its Table 1 rules with base
  width 256, base depth 2. 75M to 1.9B at 20 tokens per parameter, 50M
  and 300M at 200. Compute saved over µP at 1.5B: 11.8% at the best
  shape (width 1984, 32 layers), 34.4% at width 832 and 179 layers.
- *u-µP* (2024, arXiv 2407.17465). Unit variance at start, scales in
  the forward pass; a rate sweep alone (9 runs) near the optimum, against
  a few hundred runs for a µP search. 1B to 7B on 300B tokens, width 256
  to 4096, FP8 without tuning. The base of width 512 and 8 layers was
  too noisy and was widened.
- *A Spectral Condition for Feature Learning* (2023, arXiv 2310.17813):
  spectral norms ∝ √(fan_out/fan_in). *Muon is Scalable* (2025, arXiv
  2502.16982): RMS matching 0.2·√max(A, B), AdamW for norms, embedding
  and head, about 2× the compute efficiency of AdamW. arXiv 2512.05620
  (2025): exponents 0 hidden, 1/2 embedding, −1/2 readout under Muon;
  RMS matching and 1/d_in do not transfer (its Appendix G); decay ∝
  1/width near best; Adam for embedding and readout beats Muon there;
  about 1.4× AdamW from 190M to 1.4B. *NorMuon* (arXiv 2510.05491)
  rescales to RMS 0.2 after its row normalization and uses depth-µP with
  rate ∝ 1/√depth.
- arXiv 2409.19913 (2024). LR* = C·N^(−0.23)·D^(−0.32) from 760M; the
  exponent of D 0.70 at 50M, 0.65 at 125M, 0.38 at 350M.
- *Power Lines* (2025, arXiv 2505.13738). τ = B/(η·λ·D) best ∝
  (tokens per parameter)^(−0.5), about 1.0 at 1 and 0.01 at 1,000;
  111M to 3.3B, 20 to 1,280 tokens per parameter. B_opt ∝ D^~0.38.
- arXiv 2508.09752 (2025) and arXiv 2601.20205 (2026), mixtures of
  experts as above; the second builds on CompleteP and leaves batch,
  betas and schedule unstudied.
- Rate sweeps (orders `cobaye:128-cT-lrR` and `cobaye:256-c5-lrR`,
  T tokens per parameter, rate 0.R), hand-written texts in bits per byte at
  width 128: at 5 tokens per parameter 2.973, 2.959 and 3.014 at rates
  0.008, 0.016 and 0.032; at 20, 2.108, 2.096 and 2.112 at 0.004, 0.008
  and 0.016. At width 256 and 5 tokens per parameter: 1.997, 2.002,
  2.030, 2.589 and 2.905 at 0.008, 0.016, 0.032, 0.064 and 0.128.
- *MiniCPM* (2024, arXiv 2404.06395). Tuned at 9M on 10 tokens per
  parameter; the best rate stayed near 0.01 from 40M to 0.5B and held at
  2.1B. **unchecked**: its depth multiplier's form.
- Ajroldi et al., "Deriving Scaling Laws for OpenEuroLLM Models: Learning
  Rate, Batch Size and Loss" (2026, arXiv 2608.28308): 47.6M-1.71B dense
  GPT-style models, Nemotron-CC, AdamW with WSD, up to 300B tokens. It
  distinguishes jointly optimal LR/batch (η rises with D, as Step Law)
  from optimal LR at fixed batch (η falls with D, as Bjorck et al.),
  fitting both and validating at a held-out 1.7B model.
- Tarlton, "Hyperparameter Transfer for Muon under CompleteP: Width,
  Depth, and Training Length at Small Scale" (2026, arXiv 2612.32809):
  1,242 runs, 1.5M-59M parameters, width 128-1024, depth 2-32, 1k-11k
  steps, FineWeb-edu, Kimi-scaled Muon plus AdamW under CompleteP. The
  optimal log2 base rate at width 128 falls from -5.35 at 1k steps to
  -7.29 at 4k, -7.93 at 8k and -8.37 at 11k; width drift +0.03 octaves
  per doubling for the `1/m` rule at 1k and -0.35 for the spectral rule,
  the latter rising to -0.11 at 4k. Depth 4 to 32 transfers under
  `alpha=1` with no depth factor. Tuned NorMuon beats Muon by about 0.01
  nats at depths 8-16 but not 4.
- The coordinate checks (`scripts/coordinate_check.py`,
  processor): the cobaye shape (NorMuon on matrices,
  AdamW on vectors, rate 0.032, 32 routed experts with 4 per token,
  Attention Residuals) on a Zipf Markov chain of 1,024 tokens; base width
  256 and base depth 11; for each kind of place, the slope of log
  mean|x| against log width or log depth, at the start and after each
  update, a kind passing within ±0.1.
- The figures of the published sources in this file are **unchecked**:
  they have not been compared with the papers' text. Two sources that bear
  on this question are not read for it: Essential AI's µP with Muon (arXiv
  2505.02222) and the Attention Residuals paper (arXiv 2603.15031).

- **Whether the optimal rate rises or falls with tokens depends on whether
  the batch is tuned with it.** OpenEuroLLM (Ajroldi et al., 2026,
  arXiv 2608.28308) fits dense AdamW models of 47.6M-1.71B parameters on
  Nemotron-CC with WSD: jointly optimal `η* = 0.371396 N^-0.417 D^0.0862`
  and `b* = 9.9e-5 N^0.145 D^0.460` (positive exponent on D, like Step
  Law), but at a fixed batch size,
  `log η* = -6.60 + 0.80 log b - 0.53 log N - 0.24 log D - 0.06 log N log D + 0.08 log D log b`
  (negative exponent on D, like Bjorck et al.); they report MAPE 28% on
  η and 10% on b at a held-out 1.7B model. The two published signs are
  therefore not directly comparable unless the batch rule is held fixed.
  **published, one source**
- *Scaling Hypersphere Optimization / HyperP* (2026, arXiv 2603.28743,
  directly audited): MuonH ($\lambda=0$, $\eta^*=0.0155$, val loss 2.475)
  matches tuned Muon ($\lambda=10^{-3}$, $\eta^*=0.0222$, val loss 2.479);
  depth sweep $d \in \{8, 12, 16, 20, 24\}$ at 10.4B tokens shows stable
  $\eta^* \approx 0.014\text{--}0.016$ with Depth-µP vs drift to 0.008
  without; batch scaling $\eta^* \propto B^{0.558}$; data scaling
  $\eta^* \propto D^{-0.32}$; 913M to 13.3B MoE models show bounded
  Z-values and activation outliers.
- Measured here (`cobaye:256-26l-4k-c20-muonh-lr016`, width 256, 26
  layers with Gated DeltaNet and In-Place TTT, `radial="sphere"`,
  `lr=0.016`, `weight_decay=0`, `seed 0`, A100-80GB-SXM, commit
  `d93789601f`, one run): val loss 3.7096 at 1,540, 3.3923 at 3,080,
  3.2066 at 4,618, 3.0904 at 6,156, 2.6875 at 7,694, 2.4290 at 9,232,
  against 3.4650, 3.0813 and 2.8712 for the NorMuon anchor
  (`256-26l-4k-c20`, `lr=0.008`). At 5 tokens per parameter
  (`256-26l-4k-c5-muonh-lr016`, 2,308 updates): 2.7150 final.

## Open

- Whether the best rate moves by the same factor from 5 to 20 tokens per
  parameter at width 256 as at width 128 (a factor of 2): rates in steps
  of 2 at both token counts at width 256 would show it.
- NorMuon under a 1/√m rate for hidden matrices: whether the best
  rate lines up across widths 256, 512, 1024, measured by a sweep of
  about 6 rates at each.
- The tied table's rate: constant (µP, CompleteP) or ∝ 1/√width (Muon's
  spectral rule, u-µP); one sweep settles it for NorMuon.
- Attention Residuals across depth with the layer kinds kept in
  proportion: the check above added depth with one kind of layer only.
- The attention outputs' drift with width: a key-value head grown with
  the width (or more key-value heads) says whether the fixed head size
  causes it.
- How far the rate still falls with the tokens read under a
  parametrization that carries width: fitted across model sizes at a
  fixed number of tokens per parameter, not assumed.
