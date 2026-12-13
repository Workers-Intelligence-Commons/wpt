# At small sizes, are parameters better spent on experts or compute on loops?

This file asks one question: for a small model, how far the number of
routed experts can go down, and whether passing the text through the same
layers several times gives back what the experts gave.

## Answer

The question is open at small sizes: published sources measure each half
of it, and none crosses the number of experts with the number of loops by
model size. What they say goes half with the idea of fewer experts and more
loops at small sizes, and half against it.

- At an equal number of parameters, a model that loops beats one that does
  not, and pays for it in compute: a model run in P passes does P times the
  work per token of the model run once. **published, agreed**; the cost in
  compute is **proved**, by counting.
- In the one source that measures it at four sizes with 8 loops, the gain
  at equal parameters falls as the model grows, then stops falling: 0.12
  nats at 140M, 0.086 at 370M, 0.046 at 770M and 0.045 at 1.3B, a fall of
  about 2.6 times over a factor of 5.5 in size, then none over the next
  factor of 1.7. **published, one source**. Doubt: other sources do not
  show the gain growing as the model shrinks. *MobileLLM* gains 0.7 point
  at 125M and 0.8 at 350M; a model of 97M looped 4 times gains 0.01 of
  held-out loss, which its source does not find significant; and a looped
  mixture gains about 0.31 nats at 100M with 12 loops and 0.30 at 350M
  with 9. They differ from the first source by the number of loops, the
  measure, the tokens (100M words at 97M) and, for the last, by experts,
  so they do not refute it either. One source training a grid of sizes by
  numbers of loops on one measure would settle it.
- At about 1M parameters and 100 tokens per parameter, removing the
  routed experts (26% of the parameters) costs 0.045 bits per byte and
  removing the shared expert (about 7%) 0.033, so the shared expert is
  worth about 1.7 times more per parameter; removing both costs 0.070,
  close to the sum. **measured here**, one seed of each trial against a
  reference of three seeds. Doubt: the seed spread of the reference on
  these texts is about 0.024, so a difference of two runs spreads by
  about 0.034, and these gaps are 1.0 to 2.1 times that: their direction
  agrees with every removal measured at larger sizes, but none is shown
  beyond seed noise. Two more seeds of each trial would settle it.
- Routed experts that compute at a latent half the model's width are not
  short of width: at a width of 96 and about 23 tokens per footprint
  parameter, letting them work at the full width (1.26 times the
  footprint) gains 0.006 bits per byte on hand-written texts and 0.007
  on the held-out part, on or above the curve of loss against footprint
  once the added parameters are paid. **measured here**, one run
  (`cobaye-0202` against `0200`, branch hill-climb), a gap within the
  spread between seeds. Their small worth per parameter held comes from
  what they hold, mostly a memory keyed by the current token
  ([lookup-memory.md](lookup-memory.md)), not from their width.
  **hypothesis**
- **Fewer experts at 2.9M parameters and 37 tokens per parameter.**
  With 32 routed experts of which 4 act per token as the reference: 16
  experts with 2 per token, the same active share, +0.009 bits per byte
  on hand-written texts (one seed); 2 experts with 1 per token, almost a
  dense layer, +0.020 on hand-written texts and +0.049 on the corpus's
  held-out part for a footprint 22% smaller, so its cost-adjusted score
  gains 0.017 (one seed); a near-dense layer at the reference's
  footprint (2 routed experts, shared experts 176 wide in place of 64),
  -0.0002 (one seed); that dense layer with two heads of 64 and no
  token-after-next loss together, +0.010 (one seed). **measured here**,
  each under one seed's noise (about 0.032 on hand-written texts and
  0.07 on the held-out part at this rate). So at this size, as far as
  one seed reads, the mixture and a dense layer of equal
  footprint end alike on text outside the corpus, and the 30 experts
  dropped from the smaller model cost it on the corpus's own held-out
  text more than twice what they cost on text outside it. That they hold the
  corpus's own facts and phrasings is a **hypothesis**, which agrees with
  the memory reading above.
- **Grouped experts at 2.9M**: the experts' latent of 32 cut into 2
  slices of 16, each with 30 experts and its own choice of 4 (*Grouped
  Mixture-of-Experts*, 2026, arXiv 2611.36205, read from its abstract,
  which reaches the fine-grained mixture's loss with 1.79 times less
  sparsity at 69B), at the same footprint: +0.007 over three seeds,
  error 0.012, and +0.006 held-out. **measured here**, three seeds, no
  gain. The mechanism, more combinations of experts per token at the
  same compute, did not pay with slices 16 wide; that an expert reading
  16 numbers tells too few things apart for the extra combinations to
  matter is a **hypothesis**, which predicts a gain growing with the
  slice's width.
- What a loop is compared with decides its verdict. Kept at the same
  parameters and given more compute, one loop over every layer of a
  2.9M model gained nothing beyond one seed's noise (it lost 0.009 bits
  per byte on hand-written texts, for 1.82 times the training compute). **measured here**, one run. Kept at the same
  depth with fewer unique parameters, a model whose middle half loops 3
  times beats a plain model of that depth with about half its
  parameters, from 240M to 2B (*Hyperloop Transformers*, 2026, arXiv
  2604.21254, read from summaries). **published, one source, unchecked**.
  So a loop pays where parameters are the binding constraint and
  compute is not, which is the regime of a model run at batch 1 on a
  device whose weights do not fit in its caches. **hypothesis**
- The premise that extra passes are free at use holds only while the
  weights do not fit in the chip's last cache: writing a token at batch 1
  does about 2 operations per weight read, far below the operations per
  byte a device sustains, so a second pass over weights already read
  costs little time. Once the weights fit in the cache, as a few-million
  parameter model does, decoding is bound by compute and each pass costs
  its full time; reading a prompt is compute-bound at any size, and each
  loop repeats it. **proved**, from arithmetic intensity
- At equal training compute, a model that loops with ordinary residual
  addition, each pass adding its change to what the passes before it
  left, loses to a deeper one, and loses more at small budgets. A loop is
  worth about half a layer of its own. **published, agreed**
- With ordinary addition, the loss given up at equal compute grows with the
  number of loops, by about 0.01 nats per loop: 0.045 at 2 loops, 0.065 at
  4 and 0.105 at 8, at the middles of the source's ranges, from 35M to
  1.14B. **published, one source**. A pass that gives about half of what
  its compute would give as a layer of its own leaves a shortfall that
  grows with every pass added, which agrees with that growth; no
  derivation turns the half layer into nats. **hypothesis**
- With ordinary addition, the loss given up at equal compute falls as the
  model grows, from 0.039 to 0.025 over sizes from 170M to 1.3B in *Ouro*.
  **published, one source**
- With another residual rule, one source finds the opposite. When the
  changes of all passes so far are multiplied by 1/4 at the end of each
  pass, toward the loop's input, a looped model has a validation loss at or
  under a standard model of the same executed depth on the same tokens, so
  at equal compute, from 191M to 3B; a small learned reweighting of the
  changes adds about 0.003 to the decay. The caveats are the source's own: at
  191M the gain is within the spread between seeds (-0.0047, +0.0011 and
  -0.0064 over three seeds); at 374M it is 0.023 against the standard
  model at its best depth, over two seeds; at 778M it is 0.002 to 0.004
  against that best depth, and its larger margins at 374M and 778M compare
  with standard models deeper than their best depth. Every looped model has
  unshared layers before and after the loop, and its own learning rate, up
  to 3 times the standard model's. **published, one source**
- The decay's gain over the plain loop falls as the model grows: 0.058 at
  191M and 0.042 at 374M, one run each. **published, one source**. Two
  sizes give a direction, not a law.
- The decay bounds how far a pass's input drifts from the loop's input. If
  each pass changes its input by at most D, ordinary addition lets the
  drift reach n·D after n passes, growing with every pass. A factor γ
  applied to the drift at the end of every pass keeps it under
  γ·D/(1 − γ) whatever the number of passes, D/3 at γ = 1/4. **proved**,
  derivation in the Evidence. Doubt: the source's wording can also be read
  as a single factor on the sum of the changes, not applied again at each
  pass; the drift then still grows with n, as n·D/4, four times slower
  than with ordinary addition. The paper's equation settles which.
- So a decayed loop's extra passes see inputs in the range its shared
  layers were trained on, and a plain loop's do not: that would be why
  extra passes past training raise the loss by 0.03 to 0.07 with the
  decay and by 0.25 to 0.45 without. **hypothesis**; the test is under
  Open.
- A loop can keep, while writing, the keys and values of one pass instead
  of one per pass. Each pass starts again from the embedding and reads the
  earlier tokens only through keys and values made from the previous
  pass's output (loop KV). Writing one pass per token then gives at token
  t exactly what an unrolled loop of at least t + 2 passes gives: **proved**
  by its source, for that architecture. The proof needs no assumption that
  the passes' keys and values are alike. It does not show equality with
  the 2 passes the model was trained with: that gap is measured, 0.0002 to
  0.0014 nats at 113M. **published, one source**
- At 113M with 2 passes, loop KV ties a plain loop, 3.291 to 3.308 against
  3.299, when each layer also reads its own key and value of the current
  token; without them it does no better than the model without loop,
  3.310 and 3.322 against 3.318. **published, one source**, one run each.
  Doubt: every run of that source shares one seed, and two runs of one
  model of 80M to 300M differ by about 0.01 nats
  ([run-to-run-spread.md](run-to-run-spread.md)); the plain loop's own
  gain over no loop, 0.019, and every gap in this bullet and the next are
  within two such spreads. Two seeds of each would say which gaps hold.
- When only the first layers loop, the layers after the loop do better
  when each projects the earlier tokens' keys and values from the looped
  half's normalized output than when each reads its own: by 0.014 to
  0.021 at 113M. **published, one source**, one run each, **unchecked**
- In loop KV, written one pass per token, each token's pass reads the
  memory its earlier tokens made in their own pass, so the passes of
  several new tokens run one after another. Checking a draft then costs
  one pass per drafted token in sequence, and speculative decoding saves
  no pass. **proved**: it follows from writing one pass per token, as
  *Mixture-of-Loops Transformer* (Appendix B) defines it. Reading the
  drafts with every pass at once, as training does, would give the scores
  of the trained passes, not those of the writing.
- A drafter trained on the features of the trained passes gets the same
  features from writing one pass per token only as far as the unrolled
  loop equals the trained passes: within 0.0002 to 0.0014 nats at 113M.
  **hypothesis**, resting on that published gap; no drafter is measured on
  loop KV.
- In loop KV, a prompt read with every pass at once followed by tokens
  written one pass per token gives those tokens what an unrolled loop
  holding the prompt fixed gives. The prompt's tokens get the trained
  passes and the written tokens the unrolled loop, so a token's scores
  depend on whether it was in the prompt or written after it, so on where
  the prompt ended. **proved**: a consequence of Corollary 2 of
  *Mixture-of-Loops Transformer*, which the paper names MoL-Hybrid
  decoding.
- Run with more passes than it was trained with, a looped model does not
  lower its loss. **published, agreed**. With ordinary addition the loss
  rises by 0.25 to 0.45 from 191M to 1.4B; with the decay above by 0.03
  to 0.07. **published, one source**. With ordinary addition the rise is
  largest at the smallest size, 0.45 at 191M against 0.27 at 374M and 0.25
  at 1.4B, but the 191M model goes from 4 passes to 8 and the others from
  2 to 4: size and the passes added change together, a confound.
- What a model can hold grows with its stored parameters, about 2 bits of
  knowledge per parameter, and does not grow with its passes; what loops
  add shows on reasoning, such as arithmetic. **published, agreed**. That a
  loop cannot raise the bound follows from counting: running the same
  weights again adds no stored bit. **proved**
- A small mixture of experts beats a dense model of equal compute and at
  best ties one of equal parameters, and it needs more training before it
  pays. **published, agreed**. Against a dense model of equal total
  parameters the sources range from a win of 0.016 nats at 295M to a loss
  of 0.145 at 76M; the win is one run, within two published spreads
  between seeds of about 0.01 nats each, so it does not contradict the
  tie.
- The loss of a mixture falls about in a straight line with the logarithm
  of its number of experts: at a base of 124M with 2 experts per token,
  about 0.08 nats per doubling from 2 to 6 experts. **published, one
  source**. Each added expert then gives about 1.44/E of what a doubling
  gives, since the slope of log₂ E is 1/(E·ln 2), less than the one before, which agrees with a source from 15M to
  1.3B and 2 to 512 experts. **proved** from the straight line. The total
  parameters grow with the experts, a confound: the gain is that of
  experts and parameters together, at a fixed compute per token.
- With balanced routing, k experts per token out of E, each routed expert
  is trained on k/E of the tokens, so it takes E/k times the tokens to give
  each expert as many as a dense layer of the same shape reads. **proved**,
  by counting. That this is why a mixture pays only after more training,
  and needs about 4.6 times more distinct data at equal compute from 2B to
  7B, is a **hypothesis**: it predicts that the tokens a mixture needs
  before it passes the dense model of equal compute grow in proportion to
  E/k.
- The best share of parameters active per token is about 20% and does not
  move with size from 2B to 7B. **published, one source**. Nothing measures
  it under 2B.
- Shared layers with many small experts beat a dense model of equal
  parameters by a gain that falls as the model grows, 0.036 nats at 44M
  and 0.012 at 244M, for about 1.7 times the training time. **published,
  one source**. At equal compute, a second source finds the same model
  loses to the dense one by 0.038 nats at its smallest size, in a range
  from 114M.
- At 700M, a model whose first half loops twice reaches the final loss of
  a standard model of the same layers with 1.7 times fewer tokens, for
  2.01 times the compute per token, so 1.17 times the standard model's
  total compute. A loop there spends compute to spare data. **published,
  one source**, one run each
- At a width of 256 with one shared vocabulary table, adding 2 loops and a
  lookup table of 13.0M parameters lowers the validation loss by 0.14,
  from 2.79 to 2.65, on the same 1.18B tokens, for 3 times the compute per
  token. The model copies from its context less well, 84% of the tokens of
  a repeated sequence against 95%. It also writes a number its context
  states in fewer prompts, 32% and 36% against 84% and 90% in English and
  French, though it still ranks that number likeliest of four in every
  prompt. The measure does not separate the loops from the table. The two
  runs share their seed, so their validation windows. The gap in copying,
  11 points, is within the 13 points two seeds of one order show, and the
  gap in writing a stated number, about 50 points, is only a little over
  the 40 points they show ([run-to-run-spread.md](run-to-run-spread.md)).
  The gap in loss, 0.14, is over a hundred times the 0.001 that two runs
  of the model without loop differ by on these tokens, so it holds; it
  belongs to the loops and the table together, with 12.9M more parameters
  and 3 times the compute per token, so it is a gain at neither equal
  parameters nor equal compute. **measured here**, one run each
- A learned share between 0 and 1, by token, of what each extra pass
  changes does not lower the loss: 2.67 against 2.65 without it, on the
  same windows, a gap of 0.017 that is over ten times the spread of 0.001
  measured for the model without loop on these tokens. The share kept
  falls with the pass's rank: 98% of the second pass and 42% of the third.
  **measured here**, one run each. Doubt: the spread of a looped model on
  these tokens is not measured, so the gate's loss is worse only if it is
  as small.
- A model that loops, trained with every pass reading its own keys and
  values of the earlier tokens and with the loss on the last pass alone,
  cannot read a text through the last pass's keys and values alone: read
  token by token that way from its first token, a text costs 8.32 nats per
  token against 2.50 at a width of 512 with 1 loop, and 5.34 against 2.71
  at a width of 256 with 2 loops, and what the model writes is no longer
  words. The cost grows with the share of the text read that way: reading
  only the first half through the last pass's keys and values raises the
  loss by 0.73 and 0.41 instead of 5.82 and 2.63. **measured here**, one
  text of 39 tokens on each of two models. The wider model loses more, but
  it differs from the other by its width, its loops and its tokens, so the
  measure gives no relation with size.
- In a model of 4 passes trained with a loss on every pass, the tokens it
  writes can keep the last pass's keys and values alone, every pass
  reading them, at almost no loss: 78.85 against 78.92 on GSM8K, 80.40
  against 82.40 on MATH-500. The average of the four passes' keys and
  values does about as well, 78.73 and 78.52; the first pass's alone does
  not, 18.73 and 8.43. The prompt cannot: read that way it loses
  more than 10 points on GSM8K, so every pass keeps its own keys and values
  of the prompt. **published, one source**
- So a model that loops by passing each pass's output to the next keeps
  each pass's keys and values of its prompt, which multiplies what it keeps
  of the prompt by the number of passes; loop KV, above, does not.
  For the tokens it writes, the last pass's may be enough; the measure
  above read the prompt through them too, so it does not test this.
  **published, one source**, and the measure above agrees on the prompt
- More experts and more loops add up more than they replace each other:
  going from 8 to 16 experts, with 2 per token, gains 0.019 with 4 loops
  and 0.003 with 2, so the gain of experts grows with the loops.
  **published, one source**. Doubt: the source's number of runs is not in
  this file, and 0.003 is under the published spread between seeds.
- A token sent through P passes chooses k experts per layer at each pass,
  so it can use up to P·k distinct experts of a layer, against k without
  loop. **proved**, by counting. That loops let a token use more of the
  experts, and so make more experts worth more, is a **hypothesis**: it
  predicts that the distinct experts a token uses grow with the passes,
  and that the gain of more experts stops growing with the loops once P·k
  reaches E.
- A model that loops trains with the normalization before each layer and
  one more at the end; with the normalization after each layer, its loss
  stays near 7.4 at 1.4B. A depth of 8 passes gains nothing over 4 there.
  **published, one source**, one seed
- So the idea holds where the limit is the size of the model, its memory or
  its file. Where the limit is training time it fails with ordinary
  addition between passes, and holds only if the decay between passes
  gains under 191M, which nothing measures. **hypothesis**
- The two numbers do not trade the same thing. With k experts run per
  token, the number of experts E changes the stored parameters, in a
  straight line, and not the work per token, which k sets. The number of
  passes P changes the work per token, P times one pass, and not the
  stored parameters. Fewer experts and more loops is a smaller model that
  computes more. **proved**, by counting.
- A routed expert that is a gated feed-forward layer holds 3·w·h
  parameters per layer, for an input width w and a hidden width h. When
  both follow the model's width, an expert grows with the square of the
  width: four times as many parameters at twice the width. **proved**, by
  counting. In the shapes counted below, an expert is about 2.2M over 11
  layers at a width of 512 and 0.55M at 256.
- Where the routed experts are most of the body, the number of experts is
  the strongest lever on the stored size after the vocabulary, and its
  weight grows with the width when the rest of the body grows slower than
  the experts. In the shapes counted below, 32 experts are 43% of the body
  at a width of 256 and 56% at 512, since the rest grows 2.3 times for
  twice the width; going from 32 experts to 8 takes 32% off the body at
  256 and 42% at 512. **proved**, by counting, for those shapes

- **A plain loop over a model's first layers, at half its depth, loses
  to no loop at all.** A model of 6 layers whose first 3 run 3 times
  without decay (12 layer applications, 78% of the reference's
  parameters) read hand-written texts 0.066 bits per byte worse than the
  same 6 layers run once, and 0.112 worse than the 11-layer reference, at
  about 1M parameters, width 32 and 100 tokens per parameter. **measured
  here**, one seed each; the gap to the 6 layers run once is about 2 seed
  spreads of a difference, so its sign is likely and its size not
  settled. It agrees with the drift bound above: with no decay, the
  second and third passes see inputs the shared layers never saw in the
  first, and the extra compute harms instead of helping. **refuted** as
  the cause at this size: the same loop with each extra pass decayed
  toward the loop's input by 1/4, Hyperloop's decay, read the same texts
  0.007 worse than the plain loop (predicted 0.05 to 0.10 better), one
  seed. So below about 1M parameters and width 32, a loop over the first
  layers loses whether or not its passes drift, and the loss comes from
  sharing itself: the looped first layer, or the shared weights' rate.
  **measured here**, one seed each; the cause left is a **hypothesis**.
- **A lower learning rate does not save that loop.** A shared weight
  sums the gradients of its passes while a normalized update sets the
  step per matrix, not per use, so its effective step on what one pass
  computes is about P times a layer's own (**hypothesis**). The decayed
  loop trained at a quarter of the rate read hand-written texts only
  0.022 bits per byte better than at the full rate (predicted about 0.07,
  refuted under 0.034), still about 0.10 worse than the deeper
  reference, at about 1M parameters, width 32 and 100 tokens per
  parameter. **measured here**, one seed; the whole model's rate moved,
  not only the shared weights', a confound. So the rate is not what
  makes a first-layers loop lose on text at that size.
- **That loop's gap to the deeper model opens as training goes on; it
  is not a slower learner that catches up.** In validation loss the
  decayed loop led the 11-layer reference near a third of training
  (-0.05 nats), then fell behind more and more, to +0.41 nats at the
  end, already before the rate's drops; the half depth's gap, run once,
  settled near +0.13. **measured here**, one seed each, at about 1M
  parameters and 100 tokens per parameter. A model that only learns more
  slowly closes its gap as it reads, so more tokens per parameter would
  widen this gap, not close it (choices-by-size.md has the relation).
- **On a task that needs depth, a loop gives back most of the depth it
  replaces, even at about 300,000 parameters.** On 2-hop induction (8
  symbols, 64 positions), 6 layers of width 32 reached 0.68 accuracy run
  once, 0.95 with their first 3 run 3 times (0.93 with the decay of 1/4),
  and 0.98 as 11 layers run once; the loop adds no parameter, the 11
  layers 73% more. **measured here**, two seeds per arm, the best of three
  rates each. So a loop that loses on text at that size does not lose by
  a fault of looping: the text, at that size and 100 tokens per
  parameter, asks less of sequential depth than of stored knowledge,
  which a loop does not add. **hypothesis** for that last step.
- **A looped model with a learned mix of residual sources and routed
  experts is fragile at a high learning rate.** At the highest rate
  tried, the looped arms collapsed on one seed of two, while the same
  model run once, the deeper model, and the loop with one residual group
  and hash-chosen experts trained on both. **measured here**, one task,
  two seeds: a lead, not a law. The shared weights take the summed
  gradient of every pass, so their effective step grows with the number
  of passes, and a learned mix or a router amplifies a large step.
  **hypothesis**
- **Half the depth of a small model costs about what its footprint
  saves.** Removing 5 of 11 layers (43% of the parameters outside the
  vocabulary table, which stays) raised hand-written bits per byte by 0.046
  and lowered the footprint term by 0.031, so the cost-adjusted score
  moved by 0.001, at about 1M parameters and 100 tokens per parameter.
  On three seeds, each against the reference of its own seed: bits per
  byte +0.046, +0.049, +0.008 (mean +0.034), cost-adjusted +0.001,
  +0.004, -0.037 (mean -0.011). **measured here**, three seeds. At 100
  tokens per parameter the last layers of a small model are worth about
  what they weigh, so depth there is a trade-off on the cost-adjusted
  score, not a gain.

- **On a cost-adjusted score, a loop can win only by keeping the depth
  it runs and storing fewer layers, not by adding passes to the same
  layers.** With the score bits per byte + 0.10·log2(footprint) +
  0.02·log2(compute), a second pass over the same parameters doubles the
  compute, so it must gain at least 0.02 bits per byte; the published
  gains at equal parameters on perplexity are near 0.013 bits per byte
  (8.16 to 7.90 perplexity at about 1B, arXiv 2502.17416, at an assumed
  3.5 bytes per token). A loop that runs the same number of layer
  applications from 40% of the non-table parameters (Loopback's shape)
  saves 0.10·log2 of the footprint ratio, about 0.05 at about 1M
  parameters where half the parameters are the table, and Loopback
  loses no loss doing so at 191M. **proved**, the arithmetic; the gains
  it uses are **published, one source** each. Measured at about 1M
  parameters and 100 tokens per parameter, Loopback's shape (a prelude
  layer, 2 layers run 3 times decayed toward its output, 4 layers once:
  11 applications from 7 stored layers, 18% fewer parameters) saved
  0.024 on the footprint term and lost 0.057 and 0.074 bits per byte on
  hand-written texts, so the cost-adjusted score lost 0.033 and 0.049
  (mean +0.041), against a prediction of -0.024 to +0.006. **measured
  here**, two seeds. It also read 0.028 worse than the plain half depth,
  which stores one layer fewer and runs 4 fewer applications: there the
  shared applications did not buy what the stored layers they replace
  gave.
- **A loop adds computation, not storage.** Looped and plain models of 1M
  to 40M parameters store about 2 bits per parameter alike, while the
  looped one wins far on a task that composes stored facts (*Ouro*,
  2025, arXiv 2510.25741, its capacity section, figures unchecked
  here); every source that separates the two finds the knowledge
  benchmarks follow the stored size and the reasoning ones gain from the
  loop (arXiv 2502.17416, 2610.00673, 2604.21106). **published,
  agreed**. Where text loss is bound by storage, as it should be at
  about 0.5M parameters outside the table, a loop's gain on text is
  small at best. **hypothesis** for that regime.
- **A loop that loses at equal parameters is a fault of its shape, not of
  looping.** Every published loop trained from scratch with ordinary
  layers gains over the same layers run once (2502.17416, Parcae,
  MoEUT at 44M), so our first-layers loop losing 0.066 against the same
  six layers run once is an anomaly. What the published working shapes
  have and ours lacked: an unshared prelude whose output the passes
  start from or are pulled back to, the input re-injected each pass, and
  mixing weights of the residual stream kept apart for each pass
  (Loopback's per-application queries, Hyperloop's per-loop embedding).
  **hypothesis**, tested at about 1M parameters and 100 tokens per
  parameter, where it did not hold: with a prelude and the decay toward
  its output (Loopback), with Inkling's gate, and with the loop moved to
  the middle, every loop that stores fewer layers than the reference
  read hand-written texts 0.07 to 0.11 bits per byte worse, the middle
  no better than the start (-0.010). **measured here**, one or two seeds
  each. So at that size the published shapes do not rescue the loop,
  which fits a loss bound by storage there. Measured
  here for the mixing weights: with one plain residual stream the same
  first-layers loop reads hand-written texts level with its six layers
  run once (-0.001), where with Attention Residuals' mix shared across
  passes it lost 0.066, at about 1M parameters and 100 tokens per
  parameter, one seed each. A mix of earlier outputs learned once and
  read by passes whose inputs differ is what broke the loop. **measured
  here**
- **A loop with no input re-added and no decay between passes can stop
  learning.** The whole six-layer model run twice, its second pass
  reading only the first's output, stalled from a third of training and
  ended 0.31 bits per byte behind the same layers run once. **measured
  here**, one seed; the published sources report the same failure
  without injection (arXiv 2604.21106, 2610.00673).
- **Loop the middle of the stack, not its start or its end.** Every
  shape that wins keeps unshared layers before and after the loop: a
  quarter, a half looped, a quarter in *Inkling 2 Mini* (2026), 2 + 4 + 2
  in *Recurrent depth* (arXiv 2502.05171), *Loopback* and *Hyperloop*;
  *Mixture-of-Recursions* (arXiv 2507.10524) finds middle sharing with
  unshared ends the best. In *Inkling 2 Mini*, looping the middle 12 of
  24 layers is worth 1.5 to 1.9 times the compute of the plain model,
  looping the last 12 only 1.2 to 1.4. **published, agreed** on the
  shape; the multipliers **published, one source**. Mechanism, a
  **hypothesis**: the first layers turn token ids into features and the
  last ones turn features into a distribution over the vocabulary, each
  a one-way change of kind, while the middle layers map a representation
  to one of the same kind, so applying them again composes the same
  operation; a loop over the first layers asks them to read both raw
  embeddings and their own outputs. Our first-layers loop, the one shape
  no source uses, is the one that lost.
- **A loop should start as the plain model and open its passes as it
  trains.** *Inkling 2 Mini*'s gate on the previous pass's message starts
  closed, so each pass at first reads only the prelude's output; *Closing
  the Loop* (arXiv 2610.00673) starts its mix 0.99 toward the input;
  *Loopback*'s per-pass queries start at zero. Without such a start, the
  later passes read inputs no layer was trained on: *Recurrent depth*'s
  first runs collapsed or learned to ignore the loop, and our whole-model
  loop with no injection stalled. **published, agreed**, with one
  measure here. Mechanism, **proved** at initialization: with the
  message gated to zero, pass k reads exactly pass 1's input, so the
  shared weights see one distribution of inputs and every pass gives the
  plain model's output; the path between passes then opens only as fast
  as the gradient finds it useful. Measured here at about 1M parameters,
  width 32 and 100 tokens per parameter, Inkling's closed gate (each
  pass from the prelude's output, the previous pass gated in per token)
  read hand-written texts 0.039 bits per byte worse than a fixed decay
  of 1/4 toward the prelude's output in the same layout (predicted 0.00
  to 0.03 better; refuted), one seed. Its weights after 834 updates show
  why the gate did not act as a soft mix: the gates' pre-activations
  had an RMS of 4.5 to 5.5 for inputs of unit RMS, where tanh saturates,
  so each coordinate ended as a hard switch that drops or doubles the
  prelude's output and takes or subtracts the whole message. **measured
  here**, one model. A gate whose pre-activation grows freely becomes a
  binary switch; whether a bounded or slower-opening gate helps at that
  size is not measured.
- **Each pass needs its own reading of the residual stream and its own
  keys and values.** *Inkling 2 Mini* gives each looped layer its own
  mixing queries and each pass its own keys, values and convolution
  state; *Loopback* gives each application its own queries; *Hyperloop*
  a per-loop embedding; *Ouro* loses 10 points when the prompt is read
  with shared keys and values. Measured here, a mix shared by every pass
  cost a first-layers loop 0.066 bits per byte, and taking the mix out
  made it level. In Loopback's shape, removing each pass's own residual
  sums (the passes sharing one set of mixing queries) cost 0.033 bits
  per byte on hand-written texts, about one seed spread of a difference,
  in the same direction. **published, agreed**, and **measured here**,
  one seed each.
  The parameters this needs are of the order of the width per layer and
  per pass, negligible against the layers' matrices, so they cost
  nothing on a footprint. **proved**, by counting.

## Evidence

### Counted from the model

Parameters of the body, without the vocabulary's two tables, for 11 layers
and 4 experts per token, counted from the model's code. At a width of 512
the body has 124.0M parameters with 32 experts, 89.4M with 16 and 72.0M
with 8; at 256, 41.0M, 32.3M and 27.9M. Each step of 8 experts removed
takes the same amount off at a given width, 17.3M to 17.4M at 512 and
about 4.4M at 256, so the body grows in a straight line with the number of
experts. Each routed expert holds 3·w·h parameters per layer, with w·h =
65,536 at a width of 512 and 16,384 at 256 (128 by 128 there): 2.16M and
0.54M over 11 layers. The 32 routed experts are 56% of the body at a width
of 512 and 43% at 256. The rest of the body is 54.8M at 512 and 23.7M at
256, 2.3 times for twice the width, against 4 times for the experts.
**proved**, by counting

### Published

All figures in this section are **unchecked**: they were read through an
automatic reader of the papers' pages. Each source exists on arXiv under
its id, with the subject given here. Three sets of figures were compared
with the papers' own text: those of *Ouro* on what the passes keep while
writing, under "Measured with WPT", and all those of *Mixture-of-Loops
Transformer* and *Loopback Transformer*, except the gap between the
"self" and "re-proj." decoders, marked **unchecked** where it stands.

#### Mixtures of experts in small models

- arXiv 2402.13089 (2024). A base of 124M parameters, about 6B tokens. 4
  experts with 2 per token, 295M in all: perplexity 9.91 against 10.07 for
  a dense model of 295M. With 2, 4 and 6 experts: 10.76, 9.91, 9.47.
  Leaving out the balancing loss costs nothing. Perplexity is the
  exponential of the loss per token, so these are losses of 2.376, 2.294
  and 2.248 nats: 0.082 from 2 experts to 4, one doubling, and 0.046 from
  4 to 6, 0.58 of a doubling, so about 0.08 per doubling both times. The
  win over the dense model of 295M is ln(10.07/9.91) = 0.016 nats.
- *CoSMoEs* (2025, arXiv 2503.00245). 8 experts, 2 per token. 377M in all,
  188M active: 43.22 against 39.90 for a dense model of 189M and 42.91 for
  one of 380M. At the size of a phone it loses to the dense model of equal
  parameters.
- arXiv 2604.14419 (2026). 76M parameters, 1.64B tokens. The mixture
  reaches 33.93 against 34.49 for the dense model of equal compute and
  29.36 for the one of equal parameters; it passes the first only after
  about 0.33B tokens.
- *Unified Scaling Laws for Routed Language Models* (2022, arXiv
  2202.01169). 15M to 1.3B, 2 to 512 experts, 130B tokens. Each added
  expert gives less than the one before.
- arXiv 2402.07871 (2024). 129M to 3.7B, 16B to 130B tokens. A mixture
  needs longer training to compete, and finer experts fail at a width of
  256.
- *Mixture of Parrots* (2024, arXiv 2410.19034). 8 to 64 experts, about 65B
  tokens. More experts raise what the model memorises; reasoning follows
  the active parameters.
- arXiv 2506.12119 (2025). 2B to 7B only. The best active share is about
  20% at every size, and a mixture needs about 4.6 times more distinct data
  at equal compute.

#### Loops and layers that share weights

- arXiv 2604.21106 (2026). 35M to 1.14B, 1 to 8 loops, 116 runs. One loop
  is worth 0.46 of a layer of its own. At equal training compute the looped
  model loses 0.03 to 0.06 nats with 2 loops, 0.05 to 0.08 with 4, 0.09 to
  0.12 with 8, and more at lower budgets.
- *Parcae* (2026, arXiv 2604.12946). 8 loops against a model of equal
  parameters, perplexity 19.06 against 21.48 at 140M, 14.49 against 15.79
  at 370M, 12.49 against 13.08 at 770M, 11.42 against 11.95 at 1.3B. As
  gaps in loss, the logarithms of these ratios: 0.120, 0.086, 0.046 and
  0.045 nats.
- arXiv 2502.17416 (2025). About 1B, 250B tokens. 12 layers: 8.16; the same
  looped twice: 7.90; 24 layers of their own: 7.40. The looped model wins
  on arithmetic.
- *Ouro* (2025, arXiv 2510.25741). 170M to 1.3B. The gain is steep up to 3
  loops and flat at 4; more loops than in training lower the quality. At
  equal compute the plain model wins at every size, by 0.039 falling to
  0.025 as size grows. About 2 bits of knowledge per parameter with or
  without loops. While writing, its passes can share the last pass's keys
  and values of the written tokens, not of the prompt (under "Measured
  with WPT", below).
- *MobileLLM* (2024, arXiv 2402.14905). Each block run twice: +0.7 point at
  125M and +0.8 at 350M, for about 2.6% more time on a phone. 3 or 4 times
  show no clear trend.
- *ALBERT* (2019, arXiv 1909.11942). Every layer shared: 79.8 at 31M
  against 82.3 at 108M without sharing.
- *Mixture-of-Recursions* (2025, arXiv 2507.10524). A shared block looped,
  a router giving each token 1 to 3 passes; 135M to 1.7B, 20B tokens. With
  2 passes and 167M parameters outside the tables: loss 2.7511, against
  2.7824 for a plain model of 315M and 2.8079 for a plain loop of 167M.
  With 3 passes and the other way of routing: 2.9163. The figures at 135M
  were not read.
- arXiv 2611.06206 (2026). 97M, 12 layers looped 4 times, 100M words, 3
  seeds. A grammar test at 76.16 against 75.21 for the same model without
  loop, a gap the source does not find significant; held-out loss 5.83
  against 5.84.
- arXiv 2602.11451 (2026). 1B to 3B, 25B tokens. A looped model at a
  perplexity of 10.28 against 9.49 for a dense one.
- arXiv 2610.00673 (2026). 1.4B, one seed. A looped model trains with the
  normalisation before each layer and a last one at the end; with it after
  the layer the loss stays near 7.4. A depth of 8 passes gains nothing
  over 4. A small matrix of its own for each pass moves the result by 2
  points at most.
- *Mixture-of-Loops Transformer* (2026, arXiv 2611.34923), its Tables 2,
  3, 6 and 11 and its Appendix B. Its small models have about 113M
  parameters: width 768, 12 layers, the GPT-2 tokenizer, windows of 1,024
  tokens, 3B tokens of FineWeb, the Muon optimizer, and one seed shared by
  every run. All of them have 2 passes, and every pass has a loss of equal
  weight, the plain loop included. Validation loss of the last pass:
  - No loop 3.318; plain loop 3.299: 0.019 better at an equal number of
    parameters, for twice the compute.
  - Loop KV, with each layer also reading at the current token its own key
    and value: 3.296 to 3.308. Adding those of the earlier layers of the
    current pass: 3.291 to 3.302. Adding those of the previous pass at the
    current token: 3.286 to 3.297, but then a token waits for its previous
    pass and cannot be written in one pass. Without the current token's
    keys and values: 3.310 and 3.322. Loop KV adds 1.8M to 3.5M parameters
    for the projections of the previous pass's output.
  - Looping only the first 6 layers, the other 6 running once on each
    pass's output and reading the earlier tokens only through keys and
    values made from it: 3.279 to 3.300 in the forms that can be written
    one pass per token, 3.279 to 3.282 when each of the 6 layers has its
    own projections of that output, 3.273 at best.
  - The layers after the half loop reading their own keys and values of
    the earlier tokens (the "self" decoder) against projecting them from
    the looped half's normalized output (the "re-proj." decoder, Eq. 6):
    "self" is 0.014 to 0.021 worse (Table 2). **unchecked**: read through
    WPT's documentation, not in the paper.
  - The loss weights of the two passes, on the form above (Table 3): 1 to
    1 gives 3.306 at the first pass and 3.279 at the last; 1 to 2 gives
    3.315 and 3.276; 1 to 4 gives 3.322 and 3.272. A weight of 0 on the
    first pass is not tried; the single-pass writing below assumes every
    pass has a loss.
  - Written one pass per token (Table 6), two other models of this size,
    trained without gradient between the passes, on 8 windows of a prompt
    of 128 tokens then 896 scored tokens: from an empty cache +0.0002
    against the 2 trained passes; with the prompt read with 1 pass, +0.0014
    and -0.0002 for the two models; with 2 passes, +0.0002 and -0.0005.
  - What Appendix B proves, for loop KV: written one pass per token from an
    empty cache, token t gets what an unrolled loop of at least t + 2
    passes gives; with the prompt read in parallel, the written tokens get
    what an unrolled loop gives that holds the prompt fixed. The keys and
    values kept while writing are one pass's, as many as a model without
    loop of the same layers keeps, against one set per pass for a loop
    that passes its output on.
  - What follows from Appendix B, for loop KV, by this file's reading: a
    verification of k drafted tokens written one pass per token costs k
    passes in sequence, and with a prompt read in parallel the written
    tokens' scores depend on where the prompt ends. Neither is measured
    in the paper.
  - At 700M (38 layers against 19 looped layers and 19 that read their
    output, 400B tokens, AdamW, one run each), the looped model reaches the
    standard model's final validation loss after 232.8B tokens, 1.7 times
    fewer, for 2.01 times the training compute per token: 1.17 times the
    standard model's total compute. At that total compute, 198.9B tokens,
    it has not reached it yet; the paper says an exact comparison at equal
    compute would need its own run.
  - Not measured: anything under 113M, more than 2 passes, a loss on the
    last pass alone, a second seed, and a deeper model of equal compute.
- *Loopback Transformer* (2026, arXiv 2611.07226), its Tables 2, 4, 5, 7,
  10 and 12. 191M to 3B, on ClimbMix, 20 tokens per parameter of the
  standard model, windows of 4,096 tokens, AdamW with no weight decay.
  Every looped model has 1 to 6 unshared layers before the loop and 1 to 6
  after it; at 191M, 2 layers, 4 layers looped 4 times, then 2. The decay:
  at the end of each pass, the loop's next input is its input plus a
  quarter of what the passes have changed so far, including after the last
  pass, before the unshared last layers. Only the factors 1/4 and 1 (no
  decay) are tried. A learned reader, one vector per layer application,
  then reweights the stored changes without changing their sum (11,520
  parameters at 191M).
  - Validation loss (Table 4a). At 191M: plain loop 2.6802, reader alone
    2.6621, decay alone 2.6220, both 2.6187; the standard model 2.6234. At
    374M with 24 layers: 2.4415, 2.4308, 2.3999, 2.3971; the standard
    model 2.4198. The decay gives almost all of the gain, and the reader
    adds about 0.003.
  - Against the standard model of equal executed depth (Tables 2 and 9),
    one run each: 2.6187 against 2.6234 at 191M with 20 layers, 2.4008
    against 2.4395 at 374M with 32 layers, 2.2404 against 2.2644 at 778M
    with 48 layers, 2.1073 against 2.1283 at 1.4B, 1.9849 against 2.0005
    at 3B. The looped models store 40% to 75% of the standard model's
    layer parameters.
  - Seeds (Table 10 and its text): at 191M the gap to the standard model
    is -0.0047, +0.0011 and -0.0064 over three seeds; at 374M with 24
    layers, -0.0227 and -0.0261 over two.
  - Depth at a fixed number of parameters (Table 12), 16 to 64 layers,
    always 2 passes: the standard model is best at 24 layers at 374M and
    at 778M. Against it there, the gap is -0.0227 at 374M; at 778M,
    -0.0016 at 24 layers and -0.0037 for the looped model's own best depth,
    48 layers. At 778M the standard model trained at a peak rate of 1e-3
    and the looped one at 1.5e-3; the standard model at 1.5e-3 does 0.0020
    better at 24 layers, as much as the gap there.
  - The plain loop of the same tables loses to the standard model of equal
    depth at 191M by 0.057, at 374M with 24 layers by 0.022, and at 778M at
    every depth; it wins at 374M only at 32 to 64 layers, where the
    standard model is past its best depth. At an equal number of stored
    parameters, a standard model of 8 layers reaches 2.7376 against 2.6802
    for the plain loop.
  - More passes than trained, without retraining: at 191M with 8 passes
    instead of 4 the loss rises by 0.060 with the decay and 0.454 for the
    plain loop; with 4 instead of 2, by 0.074 and 0.270 at 374M, 0.028 and
    0.248 at 1.4B. The paper says extra passes never lowered the loss.
  - The decay's gain over the plain loop, from Table 4a: 2.6802 − 2.6220 =
    0.058 at 191M, 2.4415 − 2.3999 = 0.042 at 374M.
  - The bound on the drift, derived here, not in the paper. Write r_n for
    the loop's input at pass n minus its input at the first pass, and Δ_n
    for the change pass n makes, with |Δ_n| ≤ D. Ordinary addition gives
    r_{n+1} = r_n + Δ_n, so |r_n| can reach n·D. A factor γ applied at
    the end of every pass gives r_{n+1} = γ·(r_n + Δ_n), so |r_{n+1}| ≤
    γ·(|r_n| + D); from r_1 = 0 the bound rises toward γ·D/(1 − γ) and
    never passes it, D/3 for γ = 1/4. A single factor on the sum gives
    r_{n+1} = γ·(Δ_1 + … + Δ_n), bounded by γ·n·D.
  - Learning rates: the looped models use 3e-3 at 191M against 1e-3 for
    the standard model, the best of four rates for it; the same 2e-3 at
    374M; 1.5e-3 against 1e-3 at 778M and 1.4B; the same 1e-3 at 3B.
  - Not measured: anything under 191M, a loop over all layers with no
    unshared layers, another factor of decay, and text other than
    ClimbMix. The configurations disagree between tables: Table 5 gives
    374M and 778M as 24 layers, [2, 10 looped twice, 2] and [2, 8 looped
    twice, 6], while Table 2 reports 32 and 48 layers at those sizes, and
    Table 12's 24-layer model at 778M is [2, 10 looped twice, 2], not the
    [2, 8 looped twice, 6] of Tables 5 and 15.
- Models of a few million parameters that loop over their own state solve
  puzzles (arXiv 2506.21734, arXiv 2510.04871) and are not models of
  language. The one model of language found built that way (arXiv
  2605.28919, 83M, 10B tokens) scores under dense models of 90M and 120M
  from the same source.

#### Both together

- *MoEUT* (2024, arXiv 2405.16039). Shared layers and 155 to 565 small
  experts, 44M to 1,040M. Against a dense model of equal parameters: 18.30
  against 18.97 at 44M, 13.24 against 13.40 at 244M, gaps of 0.036 and
  0.012 nats. Training is about 1.7 times slower.
- arXiv 2609.18176 (2026). 114M to 1.15B, 6.55B tokens. Here the model of
  the source above loses to a dense one of equal compute at the small size,
  16.94 against 16.30, 0.038 nats, and a plain mixture wins, 15.98.
- arXiv 2605.09165 (2026). 16M to 305M active, 10B tokens, 8 experts with 2
  per token. A looped dense model scales worse than a plain one; a looped
  mixture scales like it. Going from 8 to 16 experts helps more with 4
  loops, 3.5723 to 3.5537, than with 2, 3.5698 to 3.5664.
- arXiv 2610.01153 (2026). A looped mixture with no dense model beside it:
  at 100M and 5B tokens, perplexity 26.26 without loop and 19.26 with 12;
  at 350M and 10B tokens, 20.07 and 14.80 with 9: gaps of 0.31 and 0.30
  nats.
- arXiv 2606.16825 (2026). Sharing the experts over 4 layers costs 0.05 to
  0.07 of loss at about 0.5B and nothing at 7B.

#### What the sources dispute

- Where loops stop paying: 2 passes, 4, or 9 to 12, by source.
- Whether a looped model loses to a deeper one at equal compute. It does
  with ordinary addition between passes, in arXiv 2604.21106, *Ouro*, and
  the plain loop of *Loopback Transformer*. With the passes' changes
  decayed toward the loop's input, *Loopback Transformer* finds it does
  not from 191M to 3B, with unshared layers around the loop, by margins
  that are within the spread between seeds at 191M.
- Whether shared layers with many small experts beat a dense model.
- Whether the best share of active experts depends on the model's size.

### Measured with WPT

- The experts at 2.9M (cobaye size 64, `data/orders/cobaye.json`,
  branch `hill-climb`, 2026-12-04 and 05, peak rate 0.032, 107M tokens,
  against `64-lr3.2e-2` at 2.3151 bits per byte on hand-written texts at
  the first seed): `64-e16k2-lr3.2e-2` 2.3240; `64-e2k1-lr3.2e-2`
  2.3347, held-out +0.0488, footprint 1,857,821 against 2,384,345;
  `64-dense-sw176-lr3.2e-2` 2.3149; `64-combo-a-lr3.2e-2` 2.3246;
  `64-loop1-lr3.2e-2` 2.3242. `64-groups-of-experts-lr3.2e-2` at seeds
  195936478, 1 and 2: -0.0163, +0.0151, +0.0212 on hand-written texts,
  -0.0172, +0.0163, +0.0196 held-out, footprint 2,371,018.

Two models of width 256, 11 layers, 32 routed experts, a vocabulary of
65,536 and one shared vocabulary table, trained once each on the same
1.18B tokens with the same stages (windows of 2,048, 8,192 then 32,768
tokens, 8,990 updates of 131,072 tokens), the same seed and the same
optimizer, at commit b7dca7b2f7. One has no loop and no Engram memory
(44.8M parameters, RTX 5080 Laptop GPU). The other runs its layers 3 times
for each token (2 loops) and has an Engram memory of 13.0M parameters at
layer 2 (57.7M parameters, RTX 5090).

At the last update the model with the loops and the table has a validation
loss of 2.65 against 2.79, on the same windows. It copies less well: it
writes 84% of the tokens of a repeated sequence against 95%, and the whole
sequence in 72% of the prompts against 89%. It writes a number its context
states in 32% and 36% of the prompts in English and French, against 84%
and 90%, while both rank that number likeliest of four in every prompt. A
word its context states does not separate them: both write it in 12% to
30% of the prompts. The two models differ by the loops and by the table at
once, and by 12.9M parameters. With two vocabulary tables and no loop, the
same lookup table lowered the loss by 0.05
([lookup-memory.md](lookup-memory.md)); if it does the same here, the
loops give about 0.09. The copying figures are those of the `copying` test
of `wpt eval`, on 200 prompts each; the stated values were measured on the
processor, at commit 321bb02efa.

A third model is the model with the loops and the table, with a gate on
each extra pass: for each token, a share between 0 and 1 computed from the
token's state before the pass (one weight vector of the model's width and
one bias for each pass, 514 parameters), by which what the pass changes is
multiplied. The share starts at 0.98. Trained once the same way (commit
a067f3ba0d, RTX 5090).

On the same windows, the model with the gate ends at a validation loss of
2.671 against 2.654 without it, so the gate does not lower the loss. At the
end it keeps on average 0.98 of what the second pass changes and 0.42 of
what the third does; the share of the third pass stayed between 0.3 and
0.5 from update 5,000 to the end. It writes 95% of the tokens of a repeated
sequence, as the model without loop does, against 84% for the same model
without the gate: a gap within the spread between two runs of one recipe
([run-to-run-spread.md](run-to-run-spread.md)), which agrees with reading
the 11 points above as within that spread. Its stated values are not
comparable: `wpt eval` cannot load a model with a gate, and the count used
instead refuses most values written right.

A model that loops writes token by token through what it keeps of the
earlier tokens. Two trained models, the model above with the loops and the
table (width 256, 2 loops) and one of width 512 with 1 loop (196.0M
parameters, 3.72B tokens), read one English text of 39 tokens (processor,
commit bce0c7ab64 and the one before it). The loss is the mean over the
text's tokens. Read token by token with each pass reading its own values
of the earlier tokens, the loss equals that of the whole text read at
once, 2.71 at a width of 256 and 2.50 at 512, so writing token by token is
not what costs. Read token by token with every pass reading the last
pass's values, it rises to 5.34 and 8.32. Read in two halves, the second
reading the last pass's values of the first, it rises less, to 3.12 and
3.23.

Written through the last pass's values, both models give a few words then
single letters and digits.

*Ouro* (2025, arXiv 2510.25741), section 5.4.2 and its Table 14, read in
the paper's own text, tests what the passes of its model of 4 passes keep
of the earlier tokens while writing. With each pass reading its own keys
and values, the model keeps 4 times one pass's and scores 78.92 on GSM8K
and 82.40 on MATH-500. With every pass reading the last pass's, it keeps
one pass's and scores 78.85 and 80.40; with the average of the four
passes', 78.73 and 78.52. With the first pass's, it falls to 18.73 and
8.43, so the keys and values shared cannot be the first pass's.

- The sharing is tested only on the tokens the model writes. For the
  prompt, the paper says every pass needs its own keys and values, and
  that reusing them while reading the prompt loses more than 10 points on
  GSM8K, with no table.
- The section names "our 4-step model" and no size. Its first row equals
  the scores of Ouro-1.4B with 4 passes in the paper's table of base
  models, so the model is most likely Ouro-1.4B, trained on 7.7T tokens.
- The paper presents the sharing as a choice at inference: it does not say
  the model was trained with it. Its definition of the model, the stack of
  layers applied to the whole text once per pass, has every pass read its
  own pass's states of the earlier tokens in training.
- Each pass of Ouro's training has its own loss: the output head reads
  every pass, and the loss weighs each pass's loss by a learned
  probability of stopping there, kept spread by an entropy term. WPT's loss
  reads the last pass only, unless the order gives each pass a weight
  (`loop_losses`).

So the paper's setting has what the measure above did not: a prompt read
with each pass's own values, a loss on every pass, 4 passes, 1.4B
parameters and 7.7T tokens. The paper does not say which of these makes
the sharing work. That the loss on every pass does, by keeping each pass's
states close to what the output head reads, is a **hypothesis**. The row
of the measure above that reads the first half through the last pass's
values, 3.12 and 3.23 against 2.71 and 2.50, is the closest to the
paper's reading of the prompt that way, and both lose.

Loop KV (*Mixture-of-Loops Transformer*, above) keeps one pass's keys and
values by another route. In Ouro and in the models measured above, each
pass takes the previous pass's output at the same token, and every pass
has its own keys and values of the earlier tokens; reading the last
pass's instead is a substitution made at writing time, which works only
as far as the passes' keys and values happen to be alike. In loop KV,
each pass starts again from the embedding, and its layers read the
earlier tokens only through keys and values made from the previous pass's
output, in training as in writing. A token then never waits for its own
previous pass, and writing one pass per token is the architecture's own
computation, not a substitution: the proof that it equals an unrolled loop
of at least t + 2 passes needs no assumption about the passes' keys and
values. What remains measured is how far that unrolled loop is from the 2
passes trained, 0.0002 to 0.0014 nats at 113M.

- **The loops at half depth** (cobaye `32-t100`, `-half` and `-hyperloop`,
  orders `0309`, `0323`, `0324`, seed 0, RTX 5080 Laptop, commit
  3b6e8979af): hand-written texts 2.5047, 2.5505 and 2.6168 bits per
  byte; held-out 1.810, 1.862 and 1.948; footprint terms 1.989, 1.958
  and 1.958. With the decay 1/4 (`0325`, commit d9214dd7d6): 2.6240.
  The half depth's seeds 1 and 2 (`0326`, `0327`, against `0310` and
  `0311`): 2.5648 against 2.5162 and 2.5590 against 2.5515.

- The loop's positive control (`scripts/loop_control.py`, laptop
  processor, branch `hill-loopcontrol`, two seeds per arm, AdamW at 1e-3,
  3e-3 and 1e-2, 1,200 updates of 32 sequences of 64 positions): best
  mean accuracy past the first quarter, 6 layers once 0.677, looped 0.947,
  looped with the decay 0.928, 11 layers 0.976, looped with one residual
  group and hash-chosen experts 1.000; the looped arms at 1e-2: 0.348 and
  1.000, 0.350 and 1.000. Two tasks were set aside before any arm was
  read, as too hard for the budget: composing permutations of 3 elements
  stayed at chance past the fourth position after 600 updates, and
  4-hop induction left both 6 and 11 layers near 0.36. At 2 hops, 6
  layers reached 0.674 and 11 layers 0.901 in the calibration, one seed.

- **The loop shapes on text** (cobaye `32-t100`, one seed each against
  `0309`'s 2.5047 bits per byte on hand-written texts unless said):
  decayed loop at a quarter of the rate (`0337`) 2.6015 against `0325`'s
  2.6240; half depth with one residual group and hash-chosen experts
  (`0338`) 2.5859, its first 3 layers looped 3 times the same way
  (`0339`) 2.5847, the whole half run twice with nothing re-added
  (`0342`) 2.8987, its validation loss stalling near 5.5 nats from update
  384 while `0338`'s fell to 4.54; Loopback (`0343`) 2.5785, cost-adjusted
  +0.049, and seed 1 (`0345`, against `0310`) +0.057, cost-adjusted
  +0.033; Loopback without each pass's own sums (`0344`) 2.6113; Inkling's
  gate, loop on layers 2 and 3 (`0347`) 2.6179; the same gate with 3
  middle layers looped twice from 8 stored (`0348`) 2.6079, footprint
  term -0.016. The validation-loss gaps of `0325` and `0323` to `0309`
  at ten points of training are in the record of tracks.

- *Recurrent depth* (Geiping et al., 2025, arXiv 2502.05171). A prelude,
  a looped core, a coda ((2, 4, 2) at scale, (1, 4, 1) small); the
  embedding re-added every pass through a learned adapter, plain addition
  enough for small models; sandwich norm; the loop state started from
  noise. A first run with s + e at rate 4e-4 collapsed every token to
  one state, a second learned to ignore the loop; sandwich norm and the
  rate 4e-5 fixed it. No perplexity at equal parameters. (From a search
  agent's reading, unchecked here.)

- *Inkling 2 Mini* (Thinking Machines, 2026; thinkingmachines.ai/news/
  inkling-2-mini, huggingface.co/blog/inkling2mini, and Goodfire's
  *Interpreting Inkling 2 Mini*; read through a fetching agent, figures
  unchecked here). 26.4B parameters, 3.4B active, 24 layers in four
  blocks of six: the first runs once, the middle two (12 layers) run 3
  times with shared weights, the last once, 48 layer applications. No
  single residual stream: each layer reads a learned mix of the earlier
  blocks' outputs, RMS-normalized (depth-wise Attention Residuals), each
  looped layer with its own learned queries. Every pass starts from the
  first block's output; passes 2 and 3 also read a message, a softmax mix
  of the previous pass's blocks, through a per-token gate x' = κ⊙x + γ⊙m,
  κ = 1 − tanh(Fz), γ = tanh(Gz), z a 64-wide projection of the two
  normalized inputs; the gate starts closed, so the looped model starts
  as the plain one and opens the message as it trains. Each pass keeps
  its own keys, values and convolution state. Experts: 8 of 128 per
  token, every pass. Ablations: looping the middle 12 layers beat looping
  the last 12 on 27 of 28 evaluations; the plain model needed 1.51 to
  1.91 times the compute to match the middle loop, 1.24 to 1.36 times for
  the last loop. No comparison at equal parameters is given; the reasons
  given are serial depth without parameters, for local hardware.

## Open

- **What makes the loop stable: the residual mix or the routers.** A
  loop with one residual group and routed experts, and one with the full
  mix and hash-chosen experts, on the same task at the highest rate: the
  one that collapses names the cause.

- **Why a loop loses below 1M parameters.** The decay, a lower rate, a
  prelude, a gate and the middle position did not help (Answer); the
  reading left is a loss bound by storage. Not worth a run
  at this size while a loop costs about 0.11 bits per byte and the half
  depth it would replace costs 0.03; worth one at a size where the
  published gain holds (240M and up), to find where the crossover lies.

- **Sharing keys and values between passes on the tokens written.** A
  measure reads the prompt with each pass's own keys and values and the
  written tokens through the last pass's alone, on a model trained with the
  loss on the last pass only and on the same model trained with a loss on
  every pass, and compares each with every pass keeping its own. It would
  say whether the published result holds under 1.4B and with fewer than 4
  passes, and whether the loss on every pass is what makes it work.
- **One loop against two.** The gate keeps less than half of the third
  pass. A model with 1 loop, at two thirds of the compute of 2, measured
  against both.
- **Loops alone and the table alone on the model with one table**: the
  measure above gives their sum.
- **The same loss by a deeper model of equal compute.** A model that runs
  its layers 3 times costs the compute of one 3 times as deep. With
  ordinary addition between passes the published sources find the deeper
  one better; with the decay below, one source finds the loop at or ahead
  of it from 191M. The measure trains the deeper model beside the loops of
  the decay measure, on the same tokens, each at its own best learning
  rate.
- **Decay between passes, with no parameter, on a model that loops over
  all its layers.** *Loopback Transformer* measures the decay only with
  unshared layers before and after the loop; it never tests a model whose
  every layer loops and whose output head reads the last pass. A measure
  trains at 45M (width 256, 11 layers, 2 loops), on the same tokens: a
  plain loop; the same with each pass's input set to the embedding plus a
  quarter of what the passes have changed so far, with the last pass
  decayed; the same with the last pass not decayed; and the model without
  loop. Whether the last pass is decayed is a choice to measure, not a
  detail: decayed, the output head reads a quarter of the last pass's
  change. Two seeds of each. It closes when the gap to the plain loop is
  several times the spread between the two seeds of each model; the
  published gain, 0.04 to 0.06 at 191M and 374M, would be. If it gains,
  the same at about 120M.
- **A loss on every pass against the last pass alone.** At 45M with 2
  loops, on the same tokens: the loss on the last pass alone, the loss on
  every pass with equal weights, and with the last pass weighted 4 times
  the first. It compares the last pass's validation loss on the same
  windows, and gives the first passes' loss beside it. *Mixture-of-Loops
  Transformer* finds 1 to 4 better than 1 to 1 by 0.007 at 113M, one run
  each, and never tries the last pass alone. It closes when the gaps are
  read against two seeds of each.
- **Loop KV, written one pass per token.** At 45M, on the same tokens:
  a loop KV model with 2 loops and a loss on every pass, each layer
  reading its own key and value of the current token, against a plain
  loop with the same passes and the model without loop. It measures the
  validation loss with the trained passes, then the loss of texts written
  one pass per token, from an empty cache and after a prompt read with
  every pass, against the trained passes. It closes the question for that
  size if loop KV is within the spread between seeds of the plain loop and
  the writing one pass per token within 0.01 of the trained passes: a
  looped model would then keep one pass's keys and values while writing.
  The published measure stops at 113M and 2 passes.
- **Looping the first half of the layers only.** At 45M, on the same
  tokens: the first half looped, the second half run once on each pass's
  output, against all layers looped with the same passes and the model
  without loop, each with its compute per token beside its loss (1.5
  against 2 times one pass, with 2 passes). *Mixture-of-Loops Transformer*
  finds the half loop better by 0.01 to 0.03 at 113M, one run each, with a
  second half that reads the earlier tokens only through the looped half's
  output. It closes when the gap is read against two seeds of each.
- **A learning rate for looped models.** *Loopback Transformer* gives its
  looped models their own peak rate, 3 times the standard model's at
  191M, 1.5 times at 778M and 1.4B, and the same at 374M and 3B. A measure
  trains at 45M a model with 2 loops at 1, 1.5, 2 and 3 times the best
  rate of the model without loop, on the same tokens. It closes when the
  best rate is found and its loss is read against the loss at the
  no-loop model's rate and the spread between seeds; every comparison of a
  loop with another model then gives each its own best rate.
- **The validation loss at more passes than trained.** No training: the
  models of the measures above, trained with 2 loops, evaluated with 3
  and 4 loops on the same windows. The published loss rises with every
  extra pass, by 0.25 to 0.45 for a plain loop and 0.03 to 0.07 with the
  decay, from 191M to 1.4B. It closes when measured at 45M: whether the
  loss rises, by how much, and whether the decay or a loss on every pass
  holds it.

- **The number of experts a small model needs.** A measure trains one shape
  at a width of 256 or 512 with 32, 16 and 8 experts, 4 per token, on the
  same tokens, and compares the validation loss and the copying test of
  `wpt eval` (docs/evaluation.md). The time per update should not move.
- **Whether loops give back what the experts gave.** A measure compares, at
  an equal number of parameters, a model with 32 experts and no loop with a
  wider model of 8 experts and 1 to 3 loops, and gives each one's time per
  token beside its loss: a loop is paid in time at training and at
  generation.
- Whether the answer changes with size: experts may pay only once a model
  has enough tokens per expert to specialise them.
- Whether fewer than 4 experts per token is enough at small sizes, which
  lowers the work per token as well.
- **The crossing itself.** No source trains a grid of numbers of experts by
  numbers of loops at several sizes. A grid of 3 numbers of experts by 3
  numbers of loops at 2 widths would be the first.
- The tokens an expert needs before it pays, under 5B training tokens: the
  one source there finds 0.33B at 76M parameters.
- A looped mixture against a dense model at equal parameters under 100M.
- **A number of passes chosen for each token.** The one source that routes
  tokens through a loop finds the routing, not the loop, gives the gain. A
  soft share of each pass, measured above, gives none and saves no
  compute. A measure trains, at an equal number of parameters and equal
  compute, a plain model, a plain loop and a loop where a token that
  leaves does not run the later passes.
- **The drift of a pass's input.** No training: on a plain loop and a
  decayed loop, the distance between each pass's input and the loop's
  first input, measured pass by pass up to twice the trained passes. The
  hypothesis predicts it grows with every pass in the plain loop, stays
  under a third of the largest change in the decayed one, and that the
  rise in loss at extra passes follows it.
- **Tokens an expert needs.** The hypothesis that a mixture needs E/k
  times the tokens predicts that the tokens at which it passes the dense
  model of equal compute grow in proportion to E/k. Two mixtures of one
  width with E/k of 4 and 8, each beside its dense model of equal
  compute, with the loss read along training, would test it.
- **Experts used across passes.** In a looped mixture, the number of
  distinct experts a token uses in a layer, counted by pass. The
  hypothesis predicts it grows with the passes up to E, and that the gain
  of doubling the experts stops growing with the loops once P·k reaches E.
- The figures of the published sources above, to be compared with their
  texts, except those of *Ouro* on what the passes keep while writing and
  those of *Mixture-of-Loops Transformer* and *Loopback Transformer*; the
  gap between the "self" and "re-proj." decoders of the first is still to
  compare.
