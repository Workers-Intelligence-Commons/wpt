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
  worth about 3 times more per parameter, and about 1.7 times more per
  share of the usage footprint it takes (the routed experts are 17% of
  the footprint, the shared one about 7%); removing both costs 0.070,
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
  (`cobaye-0202` against `0200`), a gap within the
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
  2 to 4: size and the passes added change together, a confound. One
  published result goes further on one ability: a looped model keeps
  improving on chains of lookups out to ten passes (*Inkling 2 Mini*,
  Thinking Machines, 2026). **published, one source, unchecked**, not
  reproduced at 1.9M parameters, where later passes stay idle (below).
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
  **published, one source**. Doubt: the source's number of runs is not
  known here, and 0.003 is under the published spread between seeds.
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
  MoEUT at 44M), so the first-layers loop measured here, losing 0.066
  against the same six layers run once, is an anomaly. What the published
  working shapes have and that loop lacked: an unshared prelude whose output the passes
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
  Doubt: elsewhere, a plain first-layers loop level with its six layers
  run once on hand-written texts ended 0.06 nats per token under them
  in validation loss on the corpus's own text (4.485 against 4.544, one
  seed). Seeds would say whether a loop gains there.
- **Routers shared between passes do not by themselves break a looped
  mixture.** On its second pass a looped mixture of experts sends 25% to
  53% of tokens to other experts than on its first, so the shared router
  does choose anew at each pass, and such models still train and gain
  (*Sparse Layers are Critical to Scaling Looped Language Models*, 2026,
  arXiv 2605.09165). **published, one source**, **unchecked** (the
  shares were read from a summary page).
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
  embeddings and their own outputs. The first-layers loop measured here,
  the one shape no source uses, is the one that lost.
- **A loop should start as the plain model and open its passes as it
  trains.** *Inkling 2 Mini*'s gate on the previous pass's message starts
  closed, so each pass at first reads only the prelude's output; *Closing
  the Loop* (arXiv 2610.00673) starts its mix 0.99 toward the input;
  *Loopback*'s per-pass queries start at zero. Without such a start, the
  later passes read inputs no layer was trained on: *Recurrent depth*'s
  first runs collapsed or learned to ignore the loop, and a whole-model
  loop with no injection, measured here, stalled. **published, agreed**, with one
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
- **Gates closed at the start open from the last pass.** With one gate
  per pass, every gate at zero weights and three passes, only the last
  pass's gate receives a gradient: what an earlier gate lets through
  reaches the head only through the later one. So the passes join in
  from the last to the first. **proved**, from the form. A short run may
  end with its earlier passes near copies of the first. **hypothesis**
- **What a pass hands the next needs a bounded scale.** A message built
  from the previous pass's raw output can grow in norm pass after pass,
  the drift that destabilizes loops (FERN, in *Eliminating Implicit
  Clocks in Looped Language Models*). A mix of RMS-normalized sums, as
  *Inkling 2 Mini* passes, is bounded whatever the number of passes.
  **proved** for the bound of the normalized mix; that the raw form
  drifts in a given model is a **hypothesis**.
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

### On a task of chained lookups

A text of pairs "node next", then questions that follow the chain for k
hops, k from 1 to 6. It asks for serial depth and no stored knowledge.
The regime of every statement here: width 64, 11 layers, residuals in 4
streams, about 1.9M parameters, 4,000 updates, about 240 tokens per
parameter, the loss on the final answer alone unless said, and the loop
on 3 middle layers run 3 times unless said. "Reaches h hops" means exact
on 1 to h. "Leaves the plateau" means learns at least part of the 1-hop
question; training on this task jumps from chance to exact.

- **A loop gives no more hops than the same model run once, for more
  compute.** At the same seed it reaches as many hops or fewer in every
  form tried but one, a loss on every pass, whose gain sits in the first
  pass: a gain of training, not of looping at use. A loop of 3 layers run
  3 times costs about 1.5 times the compute per token. **measured here**,
  2 to 4 seeds per form. Doubt: one run without loop may have reached 4
  hops (Evidence), which would take the exception away too.
- **A loop over a residual of several streams must hand the streams over
  whole.** A loop built as separate runs of the layers that each end in
  one pool keeps 1/n of what n streams hold at every boundary. Handed
  over whole is needed and not enough: a plain loop stays at chance
  either way, and leaves it only with the streams whole and the rules of
  a gated loop (a gate on the previous pass's message, gated reads of the
  earlier sums with a normalized gate input, an anchor that normalizes
  each pass's input). **measured here**, 1 to 5 seeds per form. Which of
  the rules is needed is not known.
- **Where the loop sits decides whether the model learns at all.** A loop
  on layers 3 to 5, counted from 1, left the plateau in most runs; on
  layers 8 to 10, which a model without loop repeats at the least cost
  and which decode the answer (storage-and-flow.md), in 0 runs of 6, with
  or without a drawn number of passes; on one layer (the 4th or the 7th)
  or two (7th and 8th), in 0 runs of 6. The model without loop left it in
  7 runs of 7. **measured here**. Mechanism, a **hypothesis**: the
  decoding layers must turn what every pass gives them into an answer
  while the middle has not found one, so nothing below them is pushed
  toward the chain. How cheap a layer is to run twice in a trained model
  does not say where a loop helps.
- **Later passes change no answer because the first pass that is scored
  sets the latest pass by which the answer must be ready, and nothing
  rewards the passes after it.** With the number of passes drawn from 1
  to 5, the answer is in pass 1 and 0 runs of 9 use the later passes.
  Drawn from 5 to 10, the work is done by pass 4. A score of the final
  answer after every pass puts it in pass 1. A number of passes lowered
  to 1 during training moves it into pass 1. With a fixed number of
  passes, no draw and only the last pass scored, it is spread: 3 runs of
  3 that left the plateau at 3 passes used their later ones. It is a
  latest date and not a target: 6 fixed passes finish by pass 2 to 5.
  **measured here**, 1 to 9 runs of each way; the mechanism is a
  **hypothesis**.
- **A pass that changes no answer can still change its state a lot.** In
  loops with idle later passes the step from pass 1 to pass 2 is 0.5 to
  1.1 of the input's norm, and from pass 2 to pass 3 only 0.03 to 0.16.
  The size of a pass's change does not tell whether it changes answers.
  **measured here**, one look at each of several runs.
- **A changed answer between passes is not a used pass when the model is
  unsure.** In a loop with a score on every pass that had learned 1 hop
  only in part (0.39 exact), 10 to 26% of the 1-hop answers changed from
  pass to pass, while accuracy (0.39, 0.38, 0.37) and loss stayed level.
  So the share of answers changed is read beside each pass's accuracy.
  **measured here**, one run.
- **A gate that can ignore a pass makes the loop trainable by letting it
  be ignored.** In the gated loop that left the plateau, the gate on the
  previous pass's message kept about 1.9 on a range of 0 to 2 and took
  about 0 on average, at both later passes: the model answers in pass 1.
  **measured here**, one run; that this is why the gates help is a
  **hypothesis**.
- **A gated, anchored loop trained at a drawn number of passes is stable
  at other counts and gains nothing from them.** Run with 2, 3, 5 or 7
  passes it gives the same answers, neither drifting nor collapsing.
  **measured here**, 2 seeds.
- **A drawn number of passes trades the use of the passes against
  learning at all.** 4 runs of 5 with it left the plateau, 3 of 4 without
  it (one of them partly), and the seed that stayed stuck without it left
  with it. **measured here**; the counts are too close to give odds.
- **More passes reach no more hops at this length of training.** 6 fixed
  passes reach 2 hops and a draw of 5 to 10 reaches 3, where 3 fixed
  passes reach 3 at the same seed. Both 6-pass runs were still gaining at
  the end, so limited or slower is not separated. **measured here**, one
  seed each.
- **No signal from the final answer alone made later passes take hops
  that 3 fixed passes do not take**: a score after every pass, a number
  of passes raised or lowered during training, an exit chosen for each
  token, a mix of all earlier passes' states, and easy questions first.
  **measured here**, one or two seeds each.
- **A learned exit for each token, read as a mixture of the passes, kept
  the model from learning.** With a prior of stopping 0.3 per pass, the
  expected number of passes stayed at the prior's mean at every depth of
  question and the model stayed at chance. **measured here**, 2 seeds,
  one of them a seed every other middle loop with these rules left.
  Whether the exits follow the depth in a model that learns is open.
  Doubt: the prior (weight 0.01, stop 0.3 per pass) may alone set the
  exits; a run at a lower weight, on a model that leaves the plateau,
  would tell.
- **Easy questions first make every run leave the plateau and lower the
  depth reached**, with and without a loop. **measured here**, 2 seeds
  each. Confound: the learning rate falls from the start, so the deep
  questions are met at a lower rate.
- **A score on every pass raises the ceiling and lowers the reliability.**
  2 seeds of 6 reach 4 hops, already after pass 1; the 4 others stay at 1
  hop or under, one of them at chance on every hop. The model without loop
  reaches 2 or 3 hops at each of its 4 seeds. Three times the training
  compute without loop does not reach the 4th hop, so the extra compute
  alone does not explain the gain. **measured here**, 6 seeds with the
  score, 4 without loop. As a method, a score on every pass is a loss:
  one seed in three gains a hop, two in three lose two or more. Why a
  seed goes one way is not known.
  Leaving the 1-hop plateau reads as a chance event during training that
  the loop makes rarer. **hypothesis**: every run without loop learned
  the second hop, and when the first hop is learned does not decide it.
  Doubt: at one of the two seeds that reach 4 hops, a loop without the
  score had 4 hops (0.99) in its last weights, which the average of the
  last states lost ([training-recipe.md](training-recipe.md)); so 4 hops
  were within reach of that seed without the score.
- **The capacity of the passes is not what keeps them idle.** When each
  pass is also taught which node of the chain it must name, 3 passes
  reach 4 hops exactly, the last one taking two, and deeper hops arrive
  later in training. **measured here**, 2 seeds. The labels are
  information the model without loop does not get and that text does not
  give, so this is a diagnostic and not a method or a gain of the loop.
- **Whether a run leaves the plateau is a draw of its whole trajectory,
  not of its seed alone.** The same seed and code left chance near update
  700 of a 4,000-update run and never did in a run of 16,000, whose
  warm-up and decay are stretched with it. So one run per arm says little,
  and "does this rule make the loop trainable" is a rate of runs leaving
  the plateau, read against the rate of the model without loop.
  **measured here**, one pair of runs for the draw.

### Audited loop and horizontal-feedback mechanisms (14-PDF review)

- **Under weight sharing with Attention Residuals, unconstrained attention
  write norms destabilize depth routing.** Because Attention Residuals
  normalizes keys while summing raw values $v_i$, the routing logit
  gradient scales with $\alpha_{l \to i} \|v_i\|_2$; physical layers emit
  near-orthogonal pre-$W_O$ contexts ($\cos \approx 0.00$), whereas a
  looped block runs $R$ passes with aligned adjacent contexts
  ($\cos \approx 0.63\text{--}0.70$), inflating shared attention write RMS
  by 5.3x to 12.6x and collapsing $W_O$ rank by over half. **proved** for
  the gradient scaling, **published, one source** (*DeltaLoop*, 2026,
  arXiv 2612.22671). Controlling pre-$W_O$ writes by global unit-RMS
  normalization, soft per-head directional erasure
  $\beta \in (-1, 1)$ against the prior pass, and a bounded channel gate
  $g \in (0, 2)^d$ keeps write RMS strictly bounded ($< 4|s_\ell|$),
  restores Block Attention Residuals in looped models, and yields 1.51x
  iso-FLOP compute efficiency from 58M to 1.1B parameters. Hard
  orthogonalization ($\beta \equiv 1$, *OLT*, 2026, arXiv 2612.24410) is
  strictly dominated because early looped blocks need reinforcement
  ($\beta < 0$) and unbounded projections still destabilize depth routing.
  **published, one source**.
- **Measured here at 20 tokens per parameter (iso-parameter and iso-FLOP
  looped MoE, 60M body parameters, windows 128 to 4,096): DeltaLoop is
  the clear winner among looped-architecture mechanisms, while BRT and
  LoopLoRA are neutral and HelixLoop Local gives a small long-window gain.**
  Against an 18-layer looped MoE reference (`loopmoe`, 52 experts per
  layer, matching a 26-layer unlooped model without Gated DeltaNet or TTT
  within 0.4% in both parameters and FLOPs per token):
  - **DeltaLoop** (`delta_loop=16`) lowers validation loss by 0.026 to
    0.031 nats across every stage (2.3561 final vs 2.3862 for BRT and
    2.3912 for LoopLoRA), beats the 26-layer unlooped anchor by 0.010 to
    0.017 nats throughout training with 31% fewer stored layers and ~15%
    lower wall time, beats every other looped variant on all three
    bits-per-byte sets (-0.011 to -0.015 held-out, -0.017 to -0.028
    fixed depot texts, -0.011 to -0.015 fixed written texts), and jumps
    from 9.5-9.7 to **11.7 of 12** (98% overall; 97% at level 11 and 91%
    at level 12, past the 4,096-token training window, where the other
    looped variants collapse to 19-25%) on distant-fact recall, while
    also leading `said_once_recall` (4.4 vs 3.1-4.0) and `contradiction`
    (3.7 vs 3.0-3.1). **measured here**, one seed (`seed 0`). Mechanistic
    explanation: bounding pre-$W_O$ writes with directional erasure keeps
    Attention Residuals routing well-conditioned across passes and stops
    repeated passes from overwriting or swamping long-range attention
    entries.
  - **HelixLoop Local** (`helix_loop="local"`) beats the looped reference
    by a growing margin as windows lengthen (+0.0018 at 128-token stage 1,
    -0.0031 at 256, -0.0050 at 512, -0.0083 at 1,024; 2.3830 final),
    finishing second across all three bits-per-byte benchmarks (0.9928
    held-out, 1.3706 fixed depot, 1.6756 fixed written) and highest on
    `language_fidelity` (1.5 vs 0.8-1.1). **measured here**, one seed;
    small gap near single-seed noise, orthogonal to DeltaLoop.
  - **Block-contiguous looping (`loop_groups=2`, BRT)** and **Loop Matrix
    LoRA (`loop_lora=8`)** stay near the looped reference (-0.003 nats at
    stage 3-4; final 2.3862 and 2.3912; held-out 0.9945 and 0.9965 bpb)
    and trail DeltaLoop by +0.030 to +0.035 nats, showing that pass
    specialization and block-contiguous grouping do not fix the residual
    write bottleneck of looped Attention Residuals. **measured here**,
    one seed each. Exception: `brt2` leads `hidden_keys` choice (3.2 of
    17 vs 1.6 for DeltaLoop and 2.1 for HelixLoop) while trailing
    DeltaLoop on greedy written answers (31% vs 50%).
- **Measured here at 20 tokens per parameter across two seeds (width 256,
  60M body parameters, windows 128 to 4,096, commit `215a64ef0d`):
  keeping 26 unlooped layers with 8 Gated DeltaNet layers beats an
  18-layer looped hybrid (`DeltaLoop` + `HelixLoop Local`), while
  shrinking a looped core to add a recurrent prelude weakens DeltaLoop,
  and unnormalized Looped CED and asymmetric Recurloop both lose.**
  - **26-layer unlooped hybrid vs 18-layer looped hybrid (two seeds
    each).** Over two seeds (`seed 0` and `seed 1`), the 26-layer
    unlooped hybrid with 8 Gated DeltaNet layers and In-Place TTT
    (`256-26l-4k-c20`) beats an 18-layer looped hybrid with 3 Gated
    DeltaNet layers in the prelude and 7 looped attention/MoE/TTT layers
    using `DeltaLoop=16` plus `HelixLoop Local`
    (`256-26l-4k-c20-pocket-loop-deltaloop-helix`) on validation loss
    (mean 2.3506 vs 2.3633 nats), held-out bits per byte (0.9792 vs
    0.9850), fixed depot texts (1.3537 vs 1.3613), fixed written texts
    (1.6577 vs 1.6679), `distant_fact` (11.30 vs 10.65 of 12),
    `hidden_keys` (2.60 vs 2.00 of 17), and `language_fidelity` (1.15 vs
    0.95 of 14). The looped hybrid runs 19% faster with 31% fewer stored
    layers and edges slightly ahead on `said_once_recall` (4.65 vs 4.55)
    and `contradiction` (3.60 vs 3.45). **measured here**, two seeds
    each. Single-seed evaluation would have misled: on `seed 0` alone the
    looped hybrid trailed by only 0.0061 nats and tied on fixed depot
    texts, before jumping by +0.0207 nats on `seed 1` against +0.0075
    for the unlooped anchor ([run-to-run-spread.md](run-to-run-spread.md)).
  - **Shrinking and shifting the looped core behind a Gated DeltaNet
    prelude weakens DeltaLoop.** At the same 20 tokens per parameter,
    moving from the 8-layer pure-attention looped core starting at layer
    2 (`loopmoe-deltaloop`, `loop_from=1`, `loop_layers=8`, no Gated
    DeltaNet or TTT: 2.3561 val loss, `distant_fact` 11.7 of 12 with 91%
    at level 12, `seed 195936478`) to a 3-layer Gated DeltaNet prelude
    followed by a 7-layer looped core (`H1 nu`, `loop_from=5`,
    `loop_layers=7`, `ttt=True`, `seed 0`) degrades validation loss by
    +0.0178 nats (2.3739), held-out by +0.0079 bpb (0.9896 vs 0.9817),
    fixed depot by +0.0118 bpb (1.3659 vs 1.3541), and `distant_fact` to
    10.8 of 12 (31% at level 12). Adding `HelixLoop Local` on top of the
    7-layer hybrid recovers -0.0210 nats on `seed 0` (2.3529, held-out
    0.9802, `said_once_recall` 5.0 vs 4.2), but lands at 2.3736
    (held-out 0.9897) on `seed 1`, so the net gain of `HelixLoop Local`
    over `DeltaLoop` alone stays inside the hybrid's inter-seed spread.
    **measured here**, one seed for `loopmoe-deltaloop` and `H1 nu`, two
    seeds for `H1 + HelixLoop`. Confound: the two layouts also differ in
    Gated DeltaNet, In-Place TTT, `loop_from` (1 vs 5), and single-seed
    draw (`195936478` vs `0`).
  - **Unnormalized Looped CED over Gated DeltaNet layers collapses.**
    Looping 10 layers that include all 8 Gated DeltaNet layers under a
    stochastic pass draw of 1 to 7 passes (`loop_draw=[1,1,2,2,2,1,1]`,
    `loop_tbptt=4`, `loop_last_kv=True`) with no `loop_normed`,
    `loop_anchor`, or `DeltaLoop` write control diverges immediately
    (train loss 10.1750, worse than uniform random 9.70, and validation
    loss 8.3797 at update 768 against 3.7379 for the 26-layer anchor).
    **measured here**, one run (stopped at update 775). This shows that
    unbounded stochastic pass depth across recurrent layers breaks
    optimization without write control or anchoring.
  - **Asymmetric horizontal feedback (`Recurloop`) loses at iso-FLOPs
    at 20 tokens per parameter.** On the 26-layer anchor with
    `feedback_mode="asymmetric"`, `feedback_loss="later"`, and the 7:1
    periodic schedule (`[2x7, 3]`, 4,344 iso-FLOP updates), validation
    loss trails the 26-layer anchor by +0.294 nats at the end of stage 1
    (one sixth of total compute: 3.7593 at update 724 vs 3.4650 at
    update 1,540) and by about +0.26 nats early in stage 2 (3.5437 at
    update 768 vs ~3.28), pass 3 adds -0.0001 nats over pass 2 (3.7593
    vs 3.7594 and 3.5437 vs 3.5438), and activation memory forces 8
    micro-passes per update, more than doubling wall-clock time per
    equivalent FLOP. **measured here**, one run (stopped at update 939).
    Confound: measured at 20 tokens per parameter (1.21B tokens), far
    below the published 400M / 84B-token (~210 TPP) regime.
- **Wave-3 pure-loop follow-up on the 8-layer `DeltaLoop` core (60M
  body parameters, 20 tokens per parameter, windows 128 to 4,096,
  commits `d50ae1a7e1`, `6ac87db975`, and `8c4462bdd5`,
  `WPT_REPEAT=0`): pure `DeltaLoop` matches the 26-layer anchor's seed
  stability while running 33% faster, and adding sequential two-pass
  probability mixture (`loop_mixture=2`) beats the 26-layer Gated
  DeltaNet + TTT anchor on every modeling and recall metric across two
  seeds.**
  - **Pure 8-layer `DeltaLoop` across two seeds.** On `seed 1`, the
    18-layer pure-attention looped model (`loop_from=1`,
    `loop_layers=8`, `loops=1`, `delta_loop=16`, 52 experts, no Gated
    DeltaNet or TTT) reaches 2.3628 validation loss in 9,651 s (2 h 41,
    33% faster than the 26-layer anchor at 14,338 s), giving a two-seed
    mean of 2.3595 ± 0.0034 nats (with Wave-1 `seed 195936478` at
    2.3561). Its inter-seed spread (0.0067 nats) matches the 26-layer
    unlooped anchor (0.0075 nats) and is 3.1x tighter than the 7-layer
    recurrent-prelude hybrid (0.0207 nats;
    [run-to-run-spread.md](run-to-run-spread.md)). Across two seeds it
    trails the 26-layer anchor by +0.0089 nats (2.3595 vs 2.3506) and
    +0.0043 bpb held-out (0.9835 vs 0.9792), while surpassing it on
    `distant_fact` (mean 11.45 vs 11.30 of 12, and 84.5% vs 56% at
    level 12 beyond the 4k training window). **measured here**, two
    seeds. Confound: `seed 195936478` ran with `WPT_REPEAT=1` on commit
    `d93789601f` and `seed 1` with `WPT_REPEAT=0` on `d50ae1a7e1`.
  - **Two-pass sequential probability mixture (`loop_mixture=2`) on
    pure 8-layer `DeltaLoop` beats the 26-layer anchor across the
    board on two seeds.** Training and evaluating the same 18-layer
    pure `DeltaLoop` model with a uniform probability mixture over the
    two loop passes (`-log(0.5*(p_1 + p_2))`, Polyphase Eq. 5, fused
    into a single Triton head pass via `head_loss.mixture_loss`) drops
    validation loss to 2.3132 on `seed 0` (`195936478`) and 2.3135 on
    `seed 1`, a two-seed mean of 2.3134 nats (inter-seed spread 0.0003
    nats). That beats the 26-layer Gated DeltaNet + TTT anchor's
    two-seed mean (2.3506 nats, spread 0.0075) by -0.0372 nats
    (-0.0336 on `seed 0`, -0.0408 on `seed 1`, 5.0x the anchor's
    inter-seed spread) and pure `DeltaLoop` without the mixture
    (2.3595 nats) by -0.0461 nats. Every bits-per-byte measure beats
    the 26-layer anchor on both seeds, and every memory and reasoning
    probe leads on the two-seed mean (two-seed means against the
    26-layer anchor): held-out
    0.9631 vs 0.9792 bpb (-0.0161, 4.9x anchor spread), fixed depot
    1.3284 vs 1.3537 bpb (-0.0253, 14x anchor spread), fixed written
    1.6370 vs 1.6577 bpb (-0.0207, 5.8x anchor spread), `distant_fact`
    11.55 vs 11.30 of 12 (82.5% vs 56% at level 12, 94% written on
    both seeds), `said_once_recall` 5.05 vs 4.55 (5.1 and 5.0 vs 4.8
    and 4.3), `contradiction` 4.00 vs 3.45 (4.2 and 3.8 vs 3.6 and
    3.3), and `hidden_keys` 3.20 vs 2.60 (3.0 and 3.4 vs 2.6 and 2.6,
    beating the recurrent+TTT anchor without any Gated DeltaNet or
    In-Place TTT layer), with `language_fidelity` 0.95 vs 1.15 (within
    inter-seed spread: 1.0 and 0.9 vs 1.5 and 0.8) and 0 collapsed
    heads across all 18 layers on both seeds. It trains 8% to 13%
    faster (~3 h 25 and 3 h 40 vs 3 h 59) with 31% fewer stored
    layers. **measured here**, two seeds (`195936478` and `1`).
    Confounds: (1) under the default coda rule
    (`loop_mixture_coda="each"`), running the mixture over the two
    passes executes the 9-layer coda (layers 10 to 18) twice, for 35
    total layer applications (1 + 2 x 17) and 8 exact KV caches instead
    of 26 layer applications (717.0 vs 555.3 MFLOP/tok at 4k; still 8%
    to 13% faster in wall time than the 26-layer Gated DeltaNet + TTT
    anchor, but +35% more layer applications than pure 26-layer
    `DeltaLoop`, which explains the +32% wall-time increase from 2 h 41
    to 3 h 25–3 h 40); (2) the mixture both supervises pass 1 directly
    and ensembles two exit distributions (adding one vocabulary
    projection at inference); (3) `hash_layers=3` with `loop_from=1`
    kept routed experts fixed by token hash on looped layers 2 and 3
    across passes. Setting `loop_mixture_coda="last"` (true 26-layer
    iso-compute), comparing against `loop_losses=[0.5, 0.5]` with
    `loop_mixture_coda="last"` (pass-1 supervision without probability
    ensembling), and measuring decode latency at `pocket` vocabulary
    65,536 settle these confounds.
  - **Palier 4A iso-compute 26-layer ablations on pure 8-layer
    `DeltaLoop` (60M body, 20 tokens per parameter, `seed 195936478`,
    26 executed layers / 555.3 MFLOP/tok): exiting pass 1 before a
    long unshared coda hurts language modeling, and outer `CLR`
    double-counts `Attention Residuals`.**
    - **Skipping the 9-layer coda on pass 1 (`loop_mixture_coda="last"`)
      loses both to `mix2` with coda on each pass and to plain
      `DeltaLoop`.** With `1 + 8x2 + 9` (the 9-layer coda holds all
      three second-half exact+sparse attention groups), projecting pass
      1 straight from layer 9 into the shared `final_norm + head`
      beside pass 2's post-coda layer-18 output degrades validation
      loss by +0.0675 nats against 35-layer `mix2` (2.3807 vs 2.3132),
      by +0.0339 nats against the 26-layer Gated DeltaNet + TTT anchor
      (2.3468), and by +0.0246 nats against plain 26-layer `DeltaLoop`
      with no mixture at all (2.3561), and raises held-out (0.9912 vs
      0.9628 bpb), fixed depot (1.3601 vs 1.3276), and fixed written
      (1.6713 vs 1.6364), while running in 2 h 46 (~30% faster than the
      anchor). **measured here**, one seed (`195936478`). Mechanism,
      **hypothesis**: forcing the shared vocabulary head to decode both
      mid-network pre-coda features and post-coda features creates a
      representation-space mismatch that hurts both passes; this also
      settles the Wave-3 confound by showing that `mix2`'s -0.0461 nat
      gain over pure `DeltaLoop` came from executing the 9-layer coda
      on both passes (35 executed layers, 717.0 MFLOP/tok) and
      ensembling two full post-coda predictions, not from free
      mid-network pass-1 ensembling. Unexpectedly, `mix2-coda-last`
      still matched 35-layer `mix2` on `distant_fact` (11.6 of 12, 84%
      at level 12) and `contradiction` (4.1 of 12), and jumped to a new
      high on `hidden_keys` (4.8 ± 0.5 of 17, 69% written, vs 3.20 for
      35-layer `mix2` and 2.60 for the anchor), replicated by
      `mix2-clr` (4.5 ± 0.5 of 17, 75% written), suggesting that
      direct pass-1 vocabulary pressure sharpens early associative key
      readout even while harming next-token calibration.
    - **Direct cross-entropy on pass 1 before the coda
      (`loop_losses=[0.5, 0.5]`, `loop_mixture_coda="last"`) hurts more
      than twice as much as probability mixing.** At updates 1,540 and
      3,080, pass-1 direct supervision trailed pure `DeltaLoop` by
      +0.0457 and +0.0614 nats (3.5336 and 3.1596 vs 3.4879 and 3.0982)
      and trailed `mix2-coda-last` by +0.0447 and +0.0514 nats before
      early stop at update 3,080. **measured here**, one seed
      (`195936478`). Mechanism, **proved** from the loss form:
      `log(0.5*p1 + 0.5*p2)` can ignore a weak pre-coda pass-1 token
      whenever pass 2 is confident, whereas `0.5*CE(p1) + 0.5*CE(p2)`
      penalizes every token on pass 1 unconditionally and pulls the
      shared core away from pass-2 representation quality.
    - **Outer pre-norm Cross-Loop Residual (`loop_clr`, *OmegaLoop*
      Eqs. 3-4) hurts when `Attention Residuals` (`loop_own_mix=True`)
      is already present.** Added on top of `mix2-coda-last` at 2
      passes with fused Triton kernels (+0.6% wall time, 10,006 s vs
      9,944 s, 0 collapsed heads), `loop_clr=True` trailed
      `mix2-coda-last` at every stage (+0.0107 at 1,540, +0.0133 at
      3,080, +0.0135 at 4,618, +0.0165 at 6,156, +0.0181 at 7,694) and
      finished +0.0165 nats worse in validation loss (2.3972 vs
      2.3807), +0.0066 bpb held-out (0.9978 vs 0.9912), +0.0084 fixed
      depot (1.3685 vs 1.3601), and +0.0100 fixed written (1.6813 vs
      1.6713), while raising `copying` from 4.2 to 5.6 of 10.
      **measured here**, one seed (`195936478`). Mechanism,
      **hypothesis**: `Attention Residuals` already learns per-pass
      softmax reads over every earlier block output, so wrapping the
      looped core in a second outer `s + F(RMSNorm(s))` skip
      double-counts the identity path and interferes with `DeltaLoop`'s
      write control.
  - **Palier 4B clean ablations without `coda-last` or `CLR` (60M body,
    20 tokens per parameter, `seed 195936478`): `LOOM + hash_layers=1`
    costs +0.014 to +0.018 nats across both 26L and 35L while setting
    long-range recall records on `mix2`, 3-pass `FERN` loses to 2-pass
    `mix2` at matched compute, and parallel-decoding `SRP` ties
    `DeltaLoop` within one seed spread in loss while trading long-range
    exact lookup.**
    - **Per-pass MoE routers (`loop_own_router=True`, *LOOM*) paired
      with `hash_layers=1` improve expert load balance but degrade
      language-modeling loss by +0.014 to +0.018 nats at 20 tokens per
      parameter.** Tested on both pure 26-layer `DeltaLoop` (2.3704 vs
      2.3561, +0.0143 nats; held-out 0.9880, fixed depot 1.3712, fixed
      written 1.6709; 9,507 s) and 35-layer `mix2` (2.3313 vs 2.3132,
      +0.0181 nats; held-out 0.9708 vs 0.9628, fixed depot 1.3337 vs
      1.3276, fixed written 1.6490 vs 1.6364; 12,528 s), per-pass
      Quantile Balancing cut looped-layer expert dead share from
      20-30% to 0-5% and halved load variation (0.50-0.91 vs 1.1-1.6),
      yet raised loss identically at both depths. **measured here**,
      two paired architectures (`seed 195936478`). Confound:
      `hash_layers` was lowered from 3 to 1 alongside
      `loop_own_router=True` so layers 2 and 3 became routed across
      passes; at 20 tokens per parameter over 52 experts, losing
      deterministic token-hash lookup on layers 2-3 and halving the
      tokens seen by each pass's router slows token-level
      specialization (**hypothesis**; an ablation with
      `loop_own_router=True` and `hash_layers=3` kept would separate
      the two). Unexpectedly, on 35-layer `mix2` (where pass 1 receives
      direct vocabulary gradients), `LOOM` pushed long-range recall to
      new highs: `said_once_recall` 6.0 ± 0.4 of 12 (63%, vs 5.05 for
      `mix2` and 4.55 for the anchor) and `distant_fact` level 12 at
      94% (11.6 of 12 overall, vs 82.5% for `mix2` and 56% for the
      anchor).
    - **Three loop passes with `FERN` zero-homogeneous anchoring
      (`loops=2`, `loop_fern_anchor=True`, 34 executed layers) lose to
      two passes with a doubled coda (`mix2`, 35 executed layers) at
      matched compute and do not beat two passes at 26 layers.** With
      `LOOM` and `hash_layers=1` held equal, `3p-fern` reached 3.4977
      at update 1,540 and 3.1107 at 3,080 (early stop at update 3,328,
      2.9714), trailing compute-matched `mix2-loom` (3.4475 and 3.0614)
      by +0.0493 nats and even trailing 2-pass `deltaloop-loom` (3.4922
      and 3.1063, 26L) by +0.0044 nats. **measured here**, one seed
      (`195936478`). At 20 tokens per parameter and 60M body
      parameters, spending extra compute on a third pass through an
      8-layer shared core yields no loss gain over two passes, whereas
      spending that compute on post-coda pass-1 decoding (`mix2`) wins
      by ~0.05 nats.
    - **Shift-Residual Parallel (`loop_srp=True`, *OmegaLoop* Eqs.
      10-11, constant parallel decode latency) nearly matches
      sequential `DeltaLoop` in loss and speed while dropping deep
      exact-fact recall.** Compared head-to-head against matched
      26-layer `deltaloop-loom` (same `LOOM` + `hash_layers=1`, no
      `DeltaLoop`), `srp` ran 4.2% faster (9,109 s vs 9,507 s) with
      11.7% less activation VRAM (643 vs 728 KiB/tok), finished within
      one inter-seed spread in validation loss (2.3777 vs 2.3704,
      +0.0073 nats), held fixed depot within +0.0009 bpb (1.3721 vs
      1.3712) and held-out within +0.0026 bpb (0.9906 vs 0.9880), and
      beat `deltaloop-loom` on `said_once_recall` (3.8 vs 3.0 of 12)
      and `contradiction` (3.3 vs 3.0 of 12), but dropped on
      `distant_fact` (9.8 vs 10.7 of 12; level 12 fell from 81% to 22%)
      and `copying` (3.2 vs 3.9 of 10), with 0 collapsed heads.
      **measured here**, one seed (`195936478`). Mechanism,
      **hypothesis**: removing same-position `DeltaLoop` write control
      and shifting cross-loop state by one token (`t - 1`) eliminates
      serial decode dependence at minimal perplexity cost, but weakens
      same-position exact retrieval amplification over 512-1,024
      distractor sentences.
  - **Mini-Palier 4C clean `hash_layers=3` isolations on 35-layer
    `mix2` (60M body, 20 tokens per parameter, `seed 195936478`):
    keeping `hash_layers=3` recovers two-thirds of `LOOM`'s loss
    penalty while preserving its long-range recall records, and
    replacing `DeltaLoop` with `SRP` on `mix2` loses +0.0433 nats.**
    - **Separating `hash_layers=3 -> 1` from `loop_own_router=True`
      on 35-layer `mix2` (`mix2-loom-h3`, layers 4-9 per-pass routed,
      layers 1-3 kept hashed).** Restoring `hash_layers=3` improved
      `mix2-loom` by -0.0117 nats in validation loss (2.3196 vs 2.3313,
      now within one inter-seed spread of the single-router `mix2`
      champion at 2.3132), matched `mix2-seed1` on fixed depot (1.3294
      vs 1.3292 bpb) and fixed written (1.6378 vs 1.6376 bpb), kept
      held-out within +0.0027 bpb (0.9655 vs 0.9628), cut expert dead
      share on looped layers 4-5 to 1.9-3.8%, and replicated `LOOM`'s
      long-range recall gains: new overall record `distant_fact`
      11.7 ± 0.1 of 12 (98%, 94% at level 12), `said_once_recall`
      5.7 ± 0.4 of 12 (61%, vs 5.05 for `mix2` and 4.55 for the
      anchor), `language_fidelity` 1.1 of 14, and `copying` 4.9 of 10
      (75% at 128 words, 31% at 256), with `hidden_keys` at 2.3 of 17
      (vs 3.20 for `mix2`). **measured here**, one seed (`195936478`).
      This decomposes the Wave-4B `LOOM` penalty into +0.0117 nats
      from losing deterministic token-hash routing on layers 2-3 and
      only +0.0064 nats (inside one seed spread) from per-pass routers
      on layers 4-9, while showing that per-pass routing consistently
      boosts long-range rule and fact retrieval across both
      `hash_layers=1` and `hash_layers=3`.
    - **Replacing `DeltaLoop` with `Shift-Residual Parallel`
      (`loop_srp=True`) on 35-layer `mix2` (`srp-mix2-h3`,
      `hash_layers=3`, single router) degrades loss by +0.0433 nats.**
      Running in 12,410 s (virtually identical to `mix2-loom-h3` at
      12,443 s, 0 collapsed heads), `srp-mix2-h3` finished at 2.3565
      val loss (vs 2.3132 for `mix2` with `DeltaLoop`, and no better
      than 26-layer pure `DeltaLoop` at 2.3561 despite 35 executed
      layers), 0.9816 held-out bpb, 1.3482 fixed depot, 1.6601 fixed
      written, and dropped on `distant_fact` (10.4 of 12, level 12 44%
      vs 82.5% for `mix2` and 94% for `mix2-loom-h3`),
      `said_once_recall` (4.0 of 12), and `contradiction` (3.2 of 12),
      while reaching 3.5 of 17 on `hidden_keys`. **measured here**, one
      seed (`195936478`). Mechanism, **hypothesis**: `mix2`'s two-pass
      probability mixture relies on `DeltaLoop`'s same-position write
      erasure to make pass 2 refine token `t` beyond pass 1; shifting
      cross-loop input to `t - 1` under `SRP` removes that
      same-position refinement and eliminates almost the entire `mix2`
      advantage.
  - **Wave 5 layout, exact-attention ceiling, and 3-pass expert-sparsity
    ablations (60M body, 20 tokens per parameter, `seed 195936478`,
    commit `9a00896e70`): local sliding windows beat pure global exact
    attention inside the loop, keeping a deep 9-layer coda beats
    expanding the loop to 14 layers, and 12 layers x 3 passes with 86
    experts sets a copying record (`6.6 / 10`) while losing perplexity
    to 14-35% dead experts.**
    - **Pure global exact attention (`mix2-exactcore`, `W E W + 15xE`,
      `sparse_layers=0`, `1 + 14x2 + 3x2 = 35L`) versus inference-viable
      `HySparse2` (`mix2-core14`, `1 + 14x2 + 3x2 = 35L`) inside the
      loop.** At matched 35 executed layers, 18 stored layers, and
      59.1-59.5M body parameters, replacing the early 128-token local
      sliding windows and `HySparse2` sparse layers with 15 global exact
      attention layers degraded validation loss by +0.0289 nats at
      update 1,540 (3.4994 vs 3.4705) and +0.0321 nats at update 3,080
      (3.1172 vs 3.0851, +0.0585 behind champion `mix2` at 3.0587),
      while running 12% slower (4,833 s vs 4,328 s); cleanly early-stopped
      per pre-registered threshold (`>= 3.085`). **measured here**, one
      seed (`195936478`). Mechanistic explanation, **hypothesis**:
      early local sliding-window layers provide an active local
      inductive bias rather than a mere inference compromise; replacing
      them with global exact attention dilutes attention mass and hurts
      perplexity even before inference KV-cache constraints apply.
    - **Expanding the looped core from 8 to 14 layers at fixed 18 stored
      and 35 executed layers (`mix2-core14`, `1 + 14x2 + 3x2` vs
      champion `mix2`, `1 + 8x2 + 9x2`).** At identical 35 executed
      layers, 18 stored layers, and 8 exact KV passes, pulling two
      `HySparse2` groups into the loop and shrinking the un-looped coda
      from 9 layers to 3 degraded validation loss across 128-, 256-,
      and 512-token stages: +0.0164 nats at update 1,540 (3.4705 vs
      3.4541), +0.0264 at update 3,080 (3.0851 vs 3.0587), and +0.0277
      at update 3,328 on 512-token windows (2.9444 vs 2.9167), with no
      long-context catch-up; cleanly early-stopped per pre-registered
      threshold (`>= 3.085`). **measured here**, one seed (`195936478`).
      Mechanism, **hypothesis**: feeding deep global layer-14 states
      back into early token-hashed local layers (`hash_layers=3`) while
      cutting the dedicated post-loop coda from 9 layers to 3 degrades
      both early local feature extraction and late decoding.
    - **12 stored layers x 3 passes with 86 routed experts and 3-pass
      probability mixture (`12l-3p-e86-mix3`, `1 + 8x3 + 3x3 = 34L`,
      single router, `hash_layers=3`).** Running to completion in
      13,546 s (0 collapsed heads), `12l-3p-e86-mix3` beat the prior
      18L 3-pass run (`3p-fern`) by -0.0230 nats at update 3,080
      (3.0877 vs 3.1107) and finished at 2.3584 val loss (0.9818
      held-out bpb, 1.3475 fixed depot, 1.6566 fixed written), matching
      the 26-layer anchor (2.3506) with 54% fewer stored layers, though
      +0.0450 nats behind 18L `mix2` (2.3134). On behavioral probes it
      set a new overall `copying` record of 6.6 ± 0.3 of 10 (94% at 128
      words, 88% at 256 vs 31% for `mix2` and `mix2-loom-h3`, 56% at
      512 words) and lifted `language_fidelity` to 1.5 of 14, while
      scoring 11.2 of 12 on `distant_fact` (level 12 62%), 3.8 on
      `said_once_recall`, 3.8 on `contradiction`, and 2.3 on
      `hidden_keys`. Expert diagnostics showed 14.0-34.9% dead experts
      across routed layers 4-12 despite `P = 3` passes. **measured
      here**, one seed (`195936478`). Mechanism, **hypothesis**: at 20
      tokens per parameter with a single shared router, raising `E` to
      86 leaves ~25% of experts dead (wasting ~10M of the 60M body),
      which together with reducing unique layers from 18 to 12 costs
      +0.045 nats in perplexity, while looping two `HySparse2` groups
      across 3 passes strongly amplifies long-span exact copying.
  - **`Loop Connections` (`LT-LC`, 2026, arXiv 2612.48093): subtracting
    a layer's own previous-loop residual update bounds hidden-state
    norms and lowers language-modelling loss on standard pre-norm
    looped transformers.** In a standard additive pre-norm looped
    transformer, adding $\alpha_j^{(t)} f_j(\tilde{Z}_j^{(t)})$ to
    layer $j$'s input in loop $t+1$ (where $f_j(H) = B_j(H) - H$)
    learns negative coefficients near $-1$ (68 of 70 negative, 47 in
    $[-1.1, -0.9]$ at $T=8$), and fixing $\alpha_j^{(t)} = -1$ (zero
    extra parameters) replaces each layer's previous write while
    preserving other layers' writes, keeping hidden-state RMS flat
    (10.3-13.1 vs 13.0-31.4 in standard LT) and cutting NLL at 212M
    unique parameters over 10B FineWeb-Edu tokens from 3.048 to 2.997
    at $T=8$ (mean 5-benchmark accuracy 43.11% to 45.31%), 3.041 to
    3.003 at $T=6$, and 3.049 to 3.022 at $T=4$, while beating uniform
    $1/T$ residual scaling by 1.19% perplexity at $T=3$ for 1.3-1.4%
    latency overhead. **published, one source** (checked against paper
    text and Table 7). Interaction with WPT's softmax-weighted
    `Attention Residuals` (which already bound norms via non-negative
    weights, yet cannot express signed per-layer subtraction) is not
    measured in the paper.
    - **Signed learned `Loop Connections` (`loop_connection=True`, 8
      FP32 scalars initialized at `0`) on 35-layer `mix2` (`mix2-ltlc`,
      60M body, 20 tokens per parameter, `seed 195936478`, commit
      `ec5ad23362`).** At 2 passes on top of WPT's Block Attention
      Residuals and `DeltaLoop`, `mix2-ltlc` matched `mix2 s0` to the
      fourth decimal place in validation loss (2.3132 vs 2.3132;
      held-out 0.9626 vs 0.9631 bpb) for +3.2% training time (12,874 s,
      0 collapsed heads), while improving `fixed_depot` (1.3213 vs
      1.3284 bpb) and `fixed_written` (1.6327 vs 1.6370 bpb), setting
      a new `distant_fact` record (11.8 ± 0.1 of 12, 94% at level 12,
      100% written vs 11.55 / 82.5% / 94% for `mix2`), tying the
      `said_once_recall` record (6.0 ± 0.4 of 12 vs 5.05 for `mix2`),
      and preserving `hidden_keys` (3.3 of 17 vs 3.20), with a dip in
      `copying` (4.2 vs ~5.0) and `dead_share` unchanged (5.8-34.6%).
      Reading `loop_connection.alpha` from the saved weights showed
      `[+0.1295, -0.0776, +0.0029, +0.0158, +0.0666, +0.0151, +0.0367,
      +0.0076]` across looped layers 2-9: unlike vanilla pre-norm LT
      where 68/70 coefficients converge to `-1` to cancel additive norm
      growth, none approached `-1` under WPT's Attention Residuals
      (7 of 8 stayed small positive, with the largest magnitudes near
      loop entry and the exact-attention layer 5). **measured here**,
      one seed (`195936478`). Doubt: with validation loss tied to
      0.0000 nats and `|alpha| <= 0.13`, whether the `fixed_depot`,
      `distant_fact`, and `said_once_recall` gains hold over run-to-run
      spread requires a second seed before paying +3.2% training time
      at 2 passes.
  - **`HelixLoop Local` on pure 8-layer `DeltaLoop` hurts loss on
    `seed 1`.** Adding `HelixLoop Local` on top of the 8-layer pure
    `DeltaLoop` core (`-loopmoe-deltaloop-helix-seed1`) degrades
    validation loss by +0.0090 nats (2.3718 vs 2.3628), held-out by
    +0.0035 bpb (0.9887 vs 0.9852), fixed depot by +0.0036 bpb (1.3677
    vs 1.3641), and fixed written by +0.0042 bpb (1.6718 vs 1.6676),
    and adds ~11% training time (10,703 s vs 9,651 s), while lifting
    `said_once_recall` (4.0 vs 3.2) and `contradiction` (3.7 vs 2.9).
    **measured here**, one seed (`seed 1`).
- **Recurrent linear attention inside a looped core degrades exact
  associative recall.** Placing Gated DeltaNet layers inside a shared
  looped core drops 2k Passkey retrieval from 100% to 36-61%, whereas
  keeping attention blocks inside the looped core preserves recall.
  Token-local pass-exit transition blocks (*HelixLoop Local*, 2026, arXiv
  2612.24497) retroactively rescale each pass's residual blocks and match
  stateful recurrent transitions on deeper (8-layer) cores with zero
  sequence state. **published, one source**.
- **Most of a looped MoE's iso-parameter and iso-FLOP gain comes from
  capacity rebalancing, not iteration-conditioned norms.** Reinvesting
  parameters saved by looping into more experts or wider latents accounts
  for roughly 80% of *LoopMoE*'s gain at 3B, while iteration-conditioned
  AdaLN (`IterAdaLN`) adds only +0.16 points for +7 to +9 ms/tok decode
  latency (*LoopMoE*, 2026, arXiv 2606.04438). **published, one source**.
- **Stochastic pass counts break fixed-pass limit cycles and enable
  constant-memory KV caching across loops.** Training a looped encoder
  with fixed pass counts forms a limit cycle (+0.0317 BPB penalty);
  drawing pass counts per update lets representations converge across
  rounds so caching only the final round's KV at inference keeps KV
  memory constant across loops within 0.001 BPB of per-round KV, while
  truncating BPTT to the last $k$ passes bounds backward compute
  (*Looped CED*, 2026, arXiv 2611.13378). **published, one source**.
- **Block-contiguous looping (BRT) and pass-specific low-rank adapters
  (Loop Matrix LoRA).** Standalone block-contiguous looping underperforms
  at iso-FLOPs when undertrained (NLL 3.33 vs 3.24, MMLU near chance;
  *BRT*, 2026, arXiv 2610.24998). Adding zero-initialized pass-mixed
  low-rank adapters $W^{(\ell)} = W + \sum_j M_{\ell j} B_j A_j$ (rank
  $\le 8$) lets shared weights specialize per pass from step 0 without
  breaking identity initialization (*Scaling Laws for Looped LMs*, 2026,
  arXiv 2610.40325; its shifted PLT variant clashes with recurrent layers
  and degrades past 4 loops). **published, one source** each.
- **Horizontal cross-token feedback fails under single-stream
  multiplicative gating and 75% K=1 schedules, and recovers under
  asymmetric two-stream injection with a 7:1 periodic schedule.**
  Replacing the sole residual stream on pass 2+ with a multiplicatively
  gated feedback vector erases current-token identity, and running 75% of
  updates at $K=1$ starves the feedback matrices. Keeping an unperturbed
  token stream alongside an augmented stream $[e_t, e_t + 0.3 a_t]$ with
  stopgrad-RMS rescaling, computing loss only on passes $k \ge 2$, and
  training on a deterministic 7:1 periodic schedule (`[2x7, 3]`) removes
  both confounds and matches a looped baseline's terminal cross-entropy
  at 0.418x FLOPs (400M, 84B tokens), requiring $K$ parallel KV cache
  streams at inference so decoding matches training (*Recurloop*, 2026,
  arXiv 2612.03907). **published, one source**.
- **Sequential probability mixture loss beats parallel hypothesis
  branching without extra FLOPs or KV cache.** Training a looped model on
  $-\log(\frac{1}{K}\sum_k p(y \mid h_k))$ over the last $K$ sequential
  passes (no parallel branches) beats parallel *Polyphase* (2.5532 vs
  2.5676 validation CE; BBH 15.88 vs 12.18). *Polyphase*'s headline claim
  of iso-FLOP superiority over Parcae is confounded: parallel branching
  uses ~1.30x forward layers, 4x LM head evaluations, ~1.77x training
  FLOPs (full BPTT vs TBPTT=4), and 1.30x KV cache (*Polyphase*, 2026,
  arXiv 2612.39608). **published, one source**; compute mismatch
  **proved** by counting.
- **Additional loop mechanisms audited from full PDFs (8-paper second
  audit: `LOOM`, `OmegaLoop`, `FERN`, `Floodgates`, `LoopD`, `LoopFold`,
  `FlashLoop`, `Fixed-Point Self-Attention`).**
  - **Per-pass MoE routers (`loop_own_router`) decouple expert choice
    across passes without duplicating expert weights.** In a looped
    MoE, giving each pass its own linear router and Quantile Balancing
    biases while sharing the routed experts lets the same token route
    to different experts across passes for under 0.1% extra parameters
    (*LOOM*, 2026, arXiv 2610.01153; its headline gain is confounded by
    1.7x more tokens and uncompared compute, so only the per-pass
    router isolation is retained as a clean hypothesis). **published,
    one source**, **hypothesis** for iso-compute gain in WPT.
  - **Pre-norm Cross-Loop Residual (`loop_clr`) and Shift-Residual
    Parallel (`loop_srp`).** Wrapping the shared looped core in a
    pre-norm additive residual stream $s^{(k)} = s^{(k-1)} +
    F_\theta(\mathrm{RMSNorm}(s^{(k-1)}))$ preserves an identity
    gradient path from every pass readout back to the prelude and
    earlier passes for $+D$ parameters, beating gated step rules at
    100B tokens; replacing same-position cross-loop dependence with a
    1-token shifted state $s_{t-1}^{(k-1)}$ while keeping the
    same-position residual ($s_t^{(k)} = s_t^{(k-1)} + r_t^{(k)}$)
    enables constant-latency parallel decoding across $K$ passes
    (2.84x faster decode at $K=4$, batch 1) at the cost of forbidding
    same-position cross-loop state such as `DeltaLoop` (*OmegaLoop*,
    2026, arXiv 2612.35519; its Stochastic Loop Training loses +0.0194
    NLL at $K=2$ at iso-FLOPs and its ASD early-exit drafting is
    redundant with a dedicated drafter). **published, one source**.
  - **Zero-homogeneous state anchoring (`loop_fern_anchor`) removes
    implicit norm clocks at $K > 2$ passes.** Feeding pass $k \ge 1$
    with $x_0 + \mathrm{sg}(\mathrm{RMS}(x_0)) W_h(h_{k-1} /
    \mathrm{RMS}(h_{k-1}))$ makes the transition invariant to any
    positive rescaling $\alpha h_{k-1}$, eliminating runaway norm drift
    past the training depth (0.0000 NLL drift from $T=4$ to $T=64$ and
    $T=32,768$ at 125M, vs +0.16 nats drift in Ouro), whereas its
    dual-bank $-\ln 2$ KV cache yields marginal memory savings under
    sliding-window hybrid attention (*FERN*, 2026 preprint; note that
    FERN Bare trails iso-FLOP dense 125M by 0.61 points on AVG-6, so
    the anchor targets multi-pass stability at $K \ge 3$ rather than
    free perplexity at $K = 2$). **published, one source**.
  - **Wrong turns refuted on direct PDF audit (no code added).**
    *Floodgates* (2026, arXiv 2611.33896): token-wise halting on
    post-trained LoRA models without pretraining from scratch and with
    dense batch-padding inefficiency. *LoopD* (2026, arXiv 2612.03418):
    uncontrolled extra compute and architectural differences confound
    its depth-vs-loop comparison. *LoopFold* (2026, arXiv 2610.35556):
    inapplicable at $R=2$ and clashes with `DeltaLoop`'s same-position
    cache. *FlashLoop* (2026, arXiv 2609.29812): training-free
    inference pruning leaves passes 1 and 2 fully dense, so it saves
    nothing at $R=2$. *Fixed-Point Self-Attention* (2026, arXiv
    2611.40535): no autoregressive pretraining (BERT + 7B LoRA only),
    2.7x throughput drop, incompatible with causal FlashAttention and
    KV caching. **published, one source** each.
- **Wrong turns refuted on direct PDF audit (no code added).**
  *Final-Loop Mixtures* (2026, arXiv 2612.04683): equal-FLOP in-distribution
  gain shrinks to -0.01% at 500M / 15L, $K \ge 3$ worsens ID (+0.62%,
  +1.21%), QA/reasoning drops -0.22 pts at 500M, and the equal-FLOP
  baseline ran at floor LR. *Offline Recurrence / Sleep* (2026, arXiv
  2605.26099): zero general LM pretraining results and zero iso-FLOP
  comparisons (only Rule 110, Depo, and synthetic GSM-Infinite with
  question before context), at 1/N training speed plus -41% chunking
  overhead at $L=1\text{K}$. *ARLoop sliding window* (2026, arXiv
  2611.05234): breaks without Value Residuals and adds +3.13 PPL on
  non-looped backbones. **published, one source** each.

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

- arXiv 2604.21106 (2026). 35M to 1.14B, 1 to 8 loops, 116 runs. r
  passes count as r^0.46 times the layers of their own (the
  recurrence-equivalence exponent): at 4 passes, about 1.9 times, a
  looped model of 410M reading like a plain one of 580M. Truncated
  backpropagation gives an exponent of 0.38, hyper-connections 0.65. At
  equal training compute the looped model loses 0.03 to 0.06 nats with 2
  loops, 0.05 to 0.08 with 4, 0.09 to 0.12 with 8, and more at lower
  budgets.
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

- *Do Loops Count as Reasoning Steps? On the Nature of Recurrence in
  Pretrained Looped Language Models* (Zhu et al., 2026,
  https://www.alphaxiv.org/abs/2612.looped-language-models-reasoning, no
  arXiv id found; read from a note of its page, unchecked). Eight open
  looped models (Ouro-2.6B, Huginn, Inkling-F, Inkling-V, Dory, Parcae
  and two unnamed): loops after the first refine 42 to 68% of predictions
  and change the top token of only 3 to 22%. At equal compute, 9 settings
  of 10 with 3 or 5 loops are matched or beaten by a cheaper 1-loop
  setting (Inkling-V, 128 GSM8K questions). It describes the symptom, not
  its cause. **published, one source**
- *Scaling to Tens of Thousands of Test-Time Iterations with Loop-Native
  Attention Residuals* (InfiLoop, 2026, arXiv 2610.11570; read by an
  automatic reader, unchecked). 7M parameters, one shared block of 2
  layers, on Sudoku-Extreme, Maze-Hard and ARC, not language. A fixed
  number of passes, the final answer scored after each of 12 to 16
  segments with the state carried over, and the gradient through the last
  7 block applications of a segment only. Exact accuracy on
  Sudoku-Extreme: 86.5% at 936 layer evaluations, 90.9% at 1,872 (the
  training depth), 92.4% at 3,744, 92.74% at 24,960. TRM, a plain loop
  trained the same way, peaks then falls (62.2% at 468, 58.1% at 1,872),
  and turns 20.9% of its right answers wrong at least once, InfiLoop
  2.4%. InfiLoop's change: each pass's state is a content-weighted summary
  of the earlier states with an adaptive step size, about 0.40 while
  searching, 0.91 when the solution appears, then 0.56, for 513 parameters
  per looped axis. **published, one source**
- *Less is More: Recursive Reasoning with Tiny Networks* (TRM, 2025,
  arXiv 2510.04871; unchecked). 7M parameters, 2 layers, on puzzles. The
  final answer is scored after each of several supervision steps, the
  state carried from one to the next, with no intermediate labels, and
  the gradient is truncated to the last passes, which makes many passes
  cheap to train. **published, one source**
- *Interpreting Inkling 2 Mini* (Goodfire, 2026,
  https://www.goodfire.com/research/interpreting-inkling-2-mini/;
  unchecked). At width 2,304, late layers of each block tag their outputs
  through one dominant coordinate, about 46% of the squared norm, which
  says which block to read; reads across depth favour recent layers, and
  later loops mostly read the last looped block. **published, one
  source**
- *Inkling 2 Mini*'s announcement (Thinking Machines, 2026,
  https://thinkingmachines.ai/news/inkling-2-mini/; unchecked): N-hop
  lookup keeps improving out to ten passes.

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
- The learning rate of a looped model against the plain one. *Ouro* and
  *Recurrent depth* (arXiv 2502.05171) train it lower, *Loopback
  Transformer* up to 3 times higher at 191M and the same at 374M and 3B.
  **published**, **unchecked**

### Measured with WPT

- The experts at 2.9M (cobaye size 64, `data/orders/cobaye.json`, peak
  rate 0.032, 107M tokens). The reference, `64-lr3.2e-2`, reads hand-written
  texts at 2.3151 bits per byte at its first seed. At that seed, 16 experts
  with 2 per token (`64-e16k2-lr3.2e-2`) read them at 2.3240. 2 experts with
  1 per token (`64-e2k1-lr3.2e-2`) read 2.3347, with a held-out gap of
  +0.0488 and a footprint of 1,857,821 against 2,384,345. The near-dense
  layer (`64-dense-sw176-lr3.2e-2`) reads 2.3149, the dense layer with two
  heads of 64 and no token-after-next loss (`64-combo-a-lr3.2e-2`) 2.3246,
  and one loop over every layer (`64-loop1-lr3.2e-2`) 2.3242. Grouped
  experts (`64-groups-of-experts-lr3.2e-2`, footprint 2,371,018) differ from
  the reference, at seeds 195936478, 1 and 2, by -0.0163, +0.0151 and
  +0.0212 on hand-written texts and by -0.0172, +0.0163 and +0.0196 on the
  held-out part.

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
processor.

A third model is the model with the loops and the table, with a gate on
each extra pass: for each token, a share between 0 and 1 computed from the
token's state before the pass (one weight vector of the model's width and
one bias for each pass, 514 parameters), by which what the pass changes is
multiplied. The share starts at 0.98. Trained once the same way (RTX 5090).

On the same windows, the model with the gate ends at a validation loss of
2.671 against 2.654 without it, so the gate does not lower the loss. At the
end it keeps on average 0.98 of what the second pass changes and 0.42 of
what the third does; the share of the third pass stayed between 0.3 and
0.5 from update 5,000 to the end. It writes 95% of the tokens of a repeated
sequence, as the model without loop does, against 84% for the same model
without the gate: a gap within the spread between two runs of one recipe
([run-to-run-spread.md](run-to-run-spread.md)), which agrees with reading
the 11 points above as within that spread. Its share of stated values
written is not comparable with the two other models': it was counted
another way, one that refuses most values written right.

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
  probability of stopping there, kept spread by an entropy term. The models
  measured above were trained with the loss on the last pass only.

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

- **The loops at half depth** (cobaye size `32-t100`, seed 0, RTX 5080
  Laptop). On hand-written texts, the 11-layer reference (order `0309`)
  reads 2.5047 bits per byte, the 6 layers run once (`-half`, `0323`)
  2.5505, the plain loop on the first 3 of those 6 (`-hyperloop`, `0324`)
  2.6168, and that loop with the decay of 1/4 (`0325`) 2.6240. On the
  held-out part the first three read 1.810, 1.862 and 1.948, and their
  footprint terms are 1.989, 1.958 and 1.958. At seeds 1 and 2 the half
  depth (`0326`, `0327`) reads 2.5648 and 2.5590, against 2.5162 and 2.5515
  for the reference of the same seed (`0310`, `0311`).

- **The loop's positive control** (`scripts/loop_control.py`, laptop
  processor, two seeds per arm, AdamW at 1e-3, 3e-3 and 1e-2, 1,200
  updates of 32 sequences of 64 positions). The task is 2-hop induction
  (*Reasoning with Latent Thoughts: On the Power of Looped Transformers*,
  2025, arXiv 2502.17416): sequences of 8 random symbols, one hop going
  from a position to the one right after the last earlier occurrence of its
  symbol, the target the symbol reached after 2 hops, positions with no
  such chain left out; chance is 1/8. Fresh random sequences every update,
  the same for every arm; the rate warms up over 100 updates and drops to a
  tenth for the last 20%; accuracy over the positions past the first
  quarter of 4 held-out batches of 64. Each arm is a model of width 32 with
  the cobaye family's parts (32 routed experts, 4 per token, hash routing
  on the first 3 layers, In-Place TTT, Attention Residuals): 6 layers once
  (the layout of `32-t100-half`), the same with the first 3 layers run 3
  times, that loop with each later pass from h0 + 0.25 (out − h0), the 11
  layers of `32-t100` once, and the loop with one residual group and every
  layer's experts chosen by hash. At the best rate per arm by its mean over
  seeds, the mean accuracy is 0.677 for 6 layers once, 0.947 looped, 0.928
  looped with the decay, 0.976 for 11 layers and 1.000 looped with one
  residual group and hash-chosen experts. At a rate of 1e-2 the two seeds
  give 0.348 and 1.000 for the looped arm and 0.350 and 1.000 for the
  decayed one.
  Other tasks are too hard to compare arms at this budget: composing
  permutations of 3 elements stays at chance past the fourth position after
  600 updates, and 4-hop induction leaves both 6 and 11 layers near 0.36. At
  2 hops with one seed, 6 layers reach 0.674 and 11 layers 0.901.

- **The loop shapes on text** (cobaye size `32-t100`, one seed each,
  hand-written bits per byte, to be read against the 2.5047 of the reference
  `0309` unless said). The decayed loop at a quarter of the rate (`0337`)
  reads 2.6015, against 2.6240 at the full rate. With one residual group and
  hash-chosen experts, the half depth (`0338`) reads 2.5859, the same with
  its first 3 layers looped 3 times (`0339`) 2.5847, and the whole half run
  twice with nothing re-added (`0342`) 2.8987: its validation loss stalls
  near 5.5 nats from update 384 while that of the half depth run once falls
  to 4.54. Loopback's shape (`0343`) reads 2.5785, a cost-adjusted gap of
  +0.049; at seed 1 (`0345`, against the reference `0310`) the gap on
  hand-written texts is +0.057 and the cost-adjusted one +0.033. Loopback
  without each pass's own sums (`0344`) reads 2.6113. Inkling's gate reads
  2.6179 with the loop on layers 2 and 3 (`0347`), and 2.6079 with 3 middle
  layers looped twice from 8 stored (`0348`), for a footprint term of
  -0.016.

- *Recurrent depth* (Geiping et al., 2025, arXiv 2502.05171). A prelude,
  a looped core, a coda ((2, 4, 2) at scale, (1, 4, 1) small); the
  embedding re-added every pass through a learned adapter, plain addition
  enough for small models; sandwich norm; the loop state started from
  noise. A first run with s + e at rate 4e-4 collapsed every token to
  one state, a second learned to ignore the loop; sandwich norm and the
  rate 4e-5 fixed it. No perplexity at equal parameters. (Read by an
  automatic reader, unchecked here.)

- *Inkling 2 Mini* (Thinking Machines, 2026; thinkingmachines.ai/news/
  inkling-2-mini, huggingface.co/blog/inkling2mini, and Goodfire's
  *Interpreting Inkling 2 Mini*; read through an automatic reader, figures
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

#### The chaining task

`scripts/research/storage_flow.py`, task `flow`: width 64, 11 layers, 4 streams of residuals, 4,000
updates, about 459M tokens for 1.89M parameters, about 2,700 questions
per hop count. Commits: the rules of the gated loop 5f2ebc5d59, the
streams handed over 767b5e0249, the reads by pass bbcc75cce8, the late
loop a9bf954c01, no draw cce657bdb7, losses, curriculum and labelled
steps c694b603ef, halt and 6 fixed passes 375e5ef4ed, the history of
passes 78feb38f29, the schedules of passes 092e1aefdb. Layers are counted
from 1.

A model exact on h of the 6 hop counts and at chance (1/31) on the others
has a loss of (6 − h)/6 · ln 31 nats: 2.86, 2.29, 1.72 and 1.14 for h = 1
to 4. **proved**. So on this task a lower loss means one more hop, and
nothing finer.

Hops reached at seeds 0 to 3. Without loop: 3 and 3 at seeds 0 and 1, 2
and 3 at seeds 2 and 3. The gated loop on layers 3 to 5 with a draw of 1
to 5 passes: 1, 3, 1, 1. The same without the draw: partly 1 (0.22), 3,
2, chance. A loss on every pass: 0.41 on 1 hop, 4, 4, 1. 6 fixed passes:
2 at seed 1. With the history of passes: 1 and 2. Schedule of passes
rising from 1 to 5, or falling from 5 to 1: chance at seed 0, 1 at seed
1. Curriculum of depth with the loop: 1 and 1; without loop: 2 and 1.
Halt: chance at seeds 0 and 1. A draw of 5 to 10 passes: chance at seed
0, 3 at seed 1. The loop on layers 8 to 10: chance at seeds 0 to 3 with
the draw and 0 and 1 without. One or two layers looped: chance, 6 runs.

Doubt on the model without loop at seed 1: two readings of it disagree.
One, at an earlier commit, is 1.0 on 1 to 4 hops and 0.68 on 5
([storage-and-flow.md](storage-and-flow.md)). The comparisons above count 3
hops for it, a figure known only from a summary, not checked against the
run's results. If the first reading holds, a model without loop has passed
3 hops, the loops lose more at seed 1, and the scored loop's 4 hops are
within its reach. The run's own results settle it.

Trainability. A plain loop left the plateau in 0 runs of 4, 2 of them
with the streams handed over; on the split form, the model without loop
had 1 hop exact at 600 updates where the loop, on the middle or on every
layer, stayed at chance. With the streams split and the rules, chance
too. Removing the anchor alone from the rules left the training as it was
at one seed (1 hop, loss 2.863 as with it). Removing the draw alone left
the plateau partly and later. At 1,200 updates the full set of rules does
not leave the plateau either, so a removal read that early says nothing:
the other removals are not measured.

The use of the passes. In the drawn loop at seed 3 the answers' loss is
2.874, 2.872 and 2.871 nats at passes 1 to 3: later passes neither
change nor sharpen. Without the draw at seed 1, pass 2 answers 1 hop
exactly and pass 3 answers 1 to 4 on the last weights, 1 to 3 on their
average, changing 95% of pass 2's answers on 2 and 3 hops, at a training
loss of 1.16 nats against 1.68 to 2.27 without loop; at seed 2 pass 2
gives most of 2 hops and pass 3 completes them, so one hop per pass is
not the rule. In a draw of 5 to 10, passes after the 5th change 5 to 14%
of the answers and leave the loss as it is. Without labels or a score on
every pass, neither the drawn nor the fixed loop beats the model without
loop on hops at the same seed (3 and 3, 2 and 2, 0 and 3 without the
draw).

6 fixed passes at seed 1 reach 2 hops at a loss of 2.29 with or without
the history; 7 and 9 passes give the same answers. The history spreads
the work over more passes (exact on 2 hops after pass 5 against pass 3)
and trained about twice slower per token, at half the micro-batch, so
the gap is not the history's alone.

The middle gated loop's gate: kept share about 1.9, taken share about 0
(spread 0.35 over tokens), from update 800 on; the third pass changes the
second's output by 6 to 15%, the second the first's by 55 to 95%; one of
the 4 streams carries a norm of 22 to 28, the others 1 to 6.

Scored passes. The 4 hops at seed 2 are there after pass 1 (k = 4 at
0.994). The model without loop trained 3 times as long at seed 1 ends at
3 hops, loss 1.69. The gain to 4 hops was first seen at seed 1, so that
seed cannot test it: at seed 2, 4 hops were predicted and found, against 2
without loop; at seed 3, 4 were predicted and 1 found, against 3. Seed 4 is
at chance on every hop (loss 3.45) and seed 5 at 1 hop (loss 2.86); the
model without loop is not measured at these two seeds. The longer run also
stretches warm-up and decay and reads 3 times the windows, so it rules
out "more training is enough" and not which part of the training differs.
A scored run takes about 3 times the training time of the model without
loop on the same tokens. When the first hop is learned does not decide the
outcome: without loop the first is learned by update 500 and the second
starts between 1,000 and 1,500; the scored loops that reach 4 hops have
the first by 800, those that stay at 1 by 2,000 or never, and a drawn
loop that had it by 600 also stayed at 1.

Labelled steps. 3 passes, each scored against its node of the chain, give
1 to 4 hops exactly at seeds 0 and 1 (losses 1.15 and 1.18): pass 1 names
the first node on every question, pass 2 the second. 4 hops are exact
from update 800 at seed 1 and from 3,600 at seed 0, where they went 0.03,
0.51, 1.00 at updates 2,000, 2,800 and 3,600.

Halt: a router after each of up to 5 passes, the output reading the mix
of the passes by exit probability, and a divergence of weight 0.01 to a
truncated geometric prior of mean 2.77 passes (*PonderNet*, arXiv
2107.05407; *Adaptive Computation Time*, arXiv 1603.08983). Expected
passes 2.74 and 2.83 at the two seeds, the same at every hop count.

Schedules. Rising from 1 to 5 in equal fifths of training, at seed 1:
pass 2 takes the hop over once 2 passes are trained, pass 1 alone turns
unreliable (1 hop between 0.07 and 1.0 along the run), and passes 3 to 5
stay idle. Falling from 5 to 1, half the updates at 5: at the end one
pass reads best (2 hops 0.23, loss 2.82) and later passes lower it (0.05,
2.94).

The late loop's passes move their states (step from pass 1 to 2 of 0.5 to
0.96) on states that hold no node of the chain: its answers' loss is
3.445, ln 31 plus 0.01, and skipping any of layers 4 to 10 changes
nothing. In one late run a per-feature read gate had the same value at
every token at pass 3 (kept 1.75, taken 0.406, from a start of 1 and 0),
so it trained and its input did not vary.

### Directly audited loop and feedback PDFs (14-PDF review)

- *DeltaLoop: Controlling Residual Writes in Looped Transformers* (2026,
  arXiv 2612.22671): 58M to 1.1B unique parameters, $R=4$, FineWeb-Edu,
  $10^{18}$ to $10^{20}$ FLOPs; Full AttnRes without write control
  inflates shared attention write RMS 5.3x (636M) to 12.6x (1.1B) and
  cuts $W_O$ rank from 34.6%/31.4% to 13.7%/9.7%; DeltaLoop ($r_g=16$)
  adds 0.05-0.12% params and ~0.2% FLOPs for 1.51x compute efficiency.
- *Orthogonal Looped Transformers (OLT)* (2026, arXiv 2612.24410): hard
  $\beta=1$ projection adds 6-8% decode latency for -0.005 nat at 330M,
  hurts non-looped baselines, and breaks early-block reinforcement.
- *HelixLoop: Scaling Looped Transformers with Loop Transition Blocks*
  (2026, arXiv 2612.24497): 140M and 370M cores; Gated DeltaNet inside
  the looped core drops 2k Passkey from 100% to 36-61%; doubling core
  depth from 4 to 8 layers narrows Recurrent over Local transition from
  0.0089 to 0.0010 nats.
- *LoopMoE* (2026, arXiv 2606.04438): 3B ablation attributes ~80% of
  looped MoE gain to capacity rebalancing and +0.16 pt to `IterAdaLN` at
  +7-9 ms/tok latency.
- *Looped CED* (2026, arXiv 2611.13378): fixed pass count degrades by
  +0.0317 BPB vs stochastic draw; final-round shared KV stays within
  0.001 BPB of per-round KV with constant cache memory.
- *BRT* (2026, arXiv 2610.24998): iso-FLOP NLL 3.33 vs 3.24 when
  undertrained, MMLU near 25%. *Scaling Laws for Looped LMs* (2026,
  arXiv 2610.40325): 100M and 500M on DCLM, TPP 10 to 160; Loop Matrix
  LoRA rank $\le 8$.
- *Recurloop* (2026, arXiv 2612.03907): 113M four-axis ablations (Val
  CE 2.080, QA BPB 1.328 for gated RMS-rescaled asymmetric augmented
  streams at $\alpha=0.3$ and 7:1 periodic schedule); 400M on 84B tokens
  matches looped baseline at 0.418x FLOPs.
- *Polyphase Looped Language Models* (2026, arXiv 2612.39608): sequential
  Eq. 5 mixture ablation achieves 2.5532 CE and 15.88 BBH vs parallel
  Polyphase 2.5676 CE and 12.18 BBH; parallel Polyphase spends ~1.30x
  forward layers, 4x heads, and ~1.77x training FLOPs vs Parcae TBPTT=4.
- *Final-Loop Mixtures* (2026, arXiv 2612.04683): 500M / 15L equal-FLOP
  ID delta -0.01%, QA/reasoning -0.22 pts, $K \ge 3$ loses +0.62% to
  +1.21% ID. *Offline Recurrence / Sleep* (2026, arXiv 2605.26099):
  synthetic tasks only, -41% chunking overhead at $L=1\text{K}$.
  *ARLoop* (2026, arXiv 2611.05234): sliding window adds +3.13 PPL on
  non-looped backbones and requires Value Residuals.

### Measured with WPT at 20 tokens per parameter (iso-FLOP looped MoE, commit `d93789601f`)

- Single-variable ablations on `cobaye:256-26l-4k-c20-*` (width 256,
  vocab 16,384, windows 128 to 4,096, 1.21B trained tokens over 2
  readings of a 605M-token prefix, 9,232 updates, `seed 0`, A100-80GB-SXM,
  commit `d93789601f`, one run each; anchor runs hit budget cap before
  update 9,232 so anchor comparisons use matched milestones up to 6,156
  and 6,912). Unlooped 26-layer anchor without Gated DeltaNet or TTT
  (`256-26l-4k-c20-base`, 59.61M body, 308.5 MFLOP/tok): val loss 3.5005
  at 1,540, 3.1154 at 3,080, 2.9055 at 4,618, 2.7683 at 6,156. Looped
  18-layer 52-expert anchor (`256-26l-4k-c20-loopmoe`, 59.36M body,
  309.6 MFLOP/tok): 3.5198 at 1,540, 3.1288 at 3,080, 2.9193 at 4,618,
  2.7846 at 6,156, 2.6597 at 6,912.
- `loopmoe-deltaloop` (`delta_loop=16`): 3.4879, 3.0982, 2.8904, 2.7583,
  2.4921 at 7,694, 2.3561 at 9,232; held-out 0.9817 ± 0.0199 bpb, 810
  fixed depot texts 1.3541 ± 0.0324 bpb, 707 fixed written texts
  1.6646 ± 0.0156 bpb; `distant_fact` 11.7 ± 0.1 of 12 (98%; 97% at
  level 11, 91% at level 12), `said_once_recall` 4.4 ± 0.4 of 12,
  `contradiction` 3.7 ± 0.2 of 12, `hidden_keys` 1.6 ± 0.4 of 17
  (written 50%).
- `loopmoe-helix` (`helix_loop="local"`): 3.5216, 3.1257, 2.9143,
  2.7763, 2.5158 at 7,694, 2.3830 at 9,232; held-out 0.9928 ± 0.0200
  bpb, fixed depot 1.3706 ± 0.0321 bpb, fixed written 1.6756 ± 0.0157
  bpb; `distant_fact` 9.7 ± 0.2 of 12 (85%; 19% at level 11, 25% at
  level 12), `said_once_recall` 3.1 ± 0.4 of 12, `contradiction`
  3.1 ± 0.2 of 12, `language_fidelity` 1.5 ± 0.2 of 14.
- `loopmoe-brt2` (`loop_groups=2`): 3.5324, 3.1304, 2.9167, 2.7811,
  2.5174 at 7,694, 2.3862 at 9,232; held-out 0.9945 ± 0.0200 bpb, fixed
  depot 1.3776 ± 0.0319 bpb, fixed written 1.6793 ± 0.0157 bpb;
  `distant_fact` 9.5 ± 0.2 of 12 (84%; 25% / 22% at levels 11-12),
  `hidden_keys` 3.2 ± 0.5 of 17 (written 31%).
- `loopmoe-lora8` (`loop_lora=8`): 3.5108, 3.1234, 2.9169, 2.7814,
  2.5225 at 7,694, 2.3912 at 9,232; held-out 0.9965 ± 0.0200 bpb, fixed
  depot 1.3818 ± 0.0318 bpb, fixed written 1.6772 ± 0.0155 bpb (budget
  cap hit near end of probes).

### Measured with WPT at 20 tokens per parameter (Wave 2: full hybrid vs looped hybrid, CED, Recurloop, commit `215a64ef0d`)

- `cobaye:256-26l-4k-c20*` with fused Triton kernels for `DeltaLoop`,
  `HelixLoop Local`, `DepthMemory`, and `Feedback` (width 256, vocab
  16,384, windows 128 to 4,096, 1.21B trained tokens over 2 readings of
  a 605M-token prefix, 9,232 updates unless iso-FLOP adjusted,
  `WPT_DRAFTER=0`, A100-80GB-SXM, commit `215a64ef0d`; all five full
  runs finished with zero collapsed attention heads).
- Full 26-layer unlooped hybrid anchor with 8 Gated DeltaNet layers and
  In-Place TTT (`256-26l-4k-c20` and `-seed1`, 60.50M body): `seed 0`
  finished in 14,333 s with final val loss 2.3468, held-out
  0.9775 ± 0.0197 bpb, fixed depot 1.3528 ± 0.0319 bpb, fixed written
  1.6559 ± 0.0154 bpb, `distant_fact` 11.7 ± 0.1 of 12 (98%, 81% at
  level 12, written 100%), `said_once_recall` 4.8 ± 0.4,
  `contradiction` 3.6 ± 0.2, `hidden_keys` 2.6 ± 0.4 of 17, and
  `language_fidelity` 1.5 ± 0.2 of 14; `seed 1` finished in 14,338 s
  with final val loss 2.3543, held-out 0.9808 ± 0.0197 bpb, fixed depot
  1.3546 ± 0.0320 bpb, fixed written 1.6595 ± 0.0154 bpb, `distant_fact`
  10.9 ± 0.1 (93%, 31% at level 12, written 88%), `said_once_recall`
  4.3 ± 0.4, `contradiction` 3.3 ± 0.2, `hidden_keys` 2.6 ± 0.4, and
  `language_fidelity` 0.8 ± 0.1.
- 18-layer looped hybrid with 3 Gated DeltaNet prelude layers `[2,3,4]`
  and 7 looped attention/MoE/TTT layers `6..12` (`loop_from=5`,
  `loop_layers=7`, `loops=1`, `delta_loop=16`, 52 experts, ~60.5M body):
  with `HelixLoop Local` (`-pocket-loop-deltaloop-helix` and `-seed1`),
  `seed 0` finished training in 11,797 s with final val loss 2.3529,
  held-out 0.9802 ± 0.0200 bpb, fixed depot 1.3530 ± 0.0325 bpb, fixed
  written 1.6609 ± 0.0156 bpb, `distant_fact` 10.8 ± 0.2 (93%, 44% at
  level 12, written 75%), `said_once_recall` 5.0 ± 0.4, `contradiction`
  3.9 ± 0.2, `hidden_keys` 1.9 ± 0.4, and `language_fidelity` 1.3 ± 0.1
  (budget cap hit 12 s after the last evaluation table); `seed 1`
  finished in 11,307 s with final val loss 2.3736, held-out
  0.9897 ± 0.0200 bpb, fixed depot 1.3695 ± 0.0324 bpb, fixed written
  1.6749 ± 0.0159 bpb, `distant_fact` 10.5 ± 0.2 (90%, 41% at level 12,
  written 81%), `said_once_recall` 4.3 ± 0.4, `contradiction` 3.3 ± 0.2,
  `hidden_keys` 2.1 ± 0.4, and `language_fidelity` 0.6 ± 0.1. Without
  `HelixLoop Local` (`-pocket-loop-deltaloop`, `seed 0`), training
  finished in 11,357 s with final val loss 2.3739, held-out
  0.9896 ± 0.0200 bpb, fixed depot 1.3659 ± 0.0323 bpb, fixed written
  1.6715 ± 0.0157 bpb, `distant_fact` 10.8 ± 0.2 (92%, 31% at level 12,
  written 88%), `said_once_recall` 4.2 ± 0.4, `contradiction` 3.8 ± 0.2,
  `hidden_keys` 1.9 ± 0.4, and `language_fidelity` 1.4 ± 0.1.
- Early-stopped Wave 2 runs (`seed 0`): `256-26l-4k-c20-ced-delta`
  (`loop_layers=10`, `loop_draw=[1,1,2,2,2,1,1]`, `loop_tbptt=4`,
  `loop_last_kv=True`, 5,124 iso-FLOP updates) gave train/val loss
  9.4656 / 7.6763 at update 256, 10.2933 / 8.4576 at 512, and
  10.1750 / 8.3797 at 768 before graceful stop at update 775.
  `256-26l-4k-c20-recurloop-flops` (`feedback_mode="asymmetric"`,
  `feedback_loss="later"`, 4,344 iso-FLOP updates) gave val loss 4.3754
  at update 256 (passes 1/2/3: 4.3970 / 4.3755 / 4.3754), 3.9123 at 512,
  3.7593 at stage-1 end update 724 in 4,265 s (passes 3.7690 / 3.7594 /
  3.7593, vs 3.4650 in 2,373 s for the 26-layer anchor at stage-1 end
  update 1,540), and 3.5437 at update 768 (passes 3.5551 / 3.5438 /
  3.5437, 7.0 s/update in stage 2) before graceful stop at update 939.
- Wave 3 pure-loop runs (`cobaye:256-26l-4k-c20-loopmoe-deltaloop*`,
  18 stored layers, `loop_from=1`, `loop_layers=8`, `loops=1`,
  `delta_loop=16`, 52 experts, 59.42M body, 1.21B tokens, 9,232
  updates, windows 128 to 4,096, A100-80GB-SXM, `WPT_DRAFTER=0`,
  `WPT_REPEAT=0`, commits `d50ae1a7e1` and `6ac87db975`, 0 collapsed
  heads in all completed runs): `loopmoe-deltaloop-seed1` (`seed 1`)
  finished in 9,651 s with final val loss 2.3628, held-out 0.9852 ±
  0.0199 bpb, fixed depot 1.3641 ± 0.0320 bpb, fixed written 1.6676 ±
  0.0156 bpb, `distant_fact` 11.2 ± 0.2 (95%, 78% at level 12, written
  88%), `said_once_recall` 3.2 ± 0.4, `contradiction` 2.9 ± 0.2,
  `hidden_keys` 2.3 ± 0.4, and `language_fidelity` 1.3 ± 0.1.
  `loopmoe-deltaloop-helix-seed1` (`seed 1`, adding `HelixLoop Local`)
  finished in 10,703 s with final val loss 2.3718, held-out 0.9887 ±
  0.0199 bpb, fixed depot 1.3677 ± 0.0323 bpb, fixed written 1.6718 ±
  0.0156 bpb, `distant_fact` 11.1 ± 0.2 (95%, 78% at level 12, written
  81%), `said_once_recall` 4.0 ± 0.4, `contradiction` 3.7 ± 0.2,
  `hidden_keys` 2.0 ± 0.4, and `language_fidelity` 0.8 ± 0.1.
  `loopmoe-deltaloop-mix2` (`seed 195936478`, adding `loop_mixture=2`,
  resumed cleanly from S3 checkpoint at update 5,332 on the same commit
  `6ac87db975`) reached val loss 3.4541 at 1,540, 3.0587 at 3,080,
  2.8455 at 4,618, 2.7065 at 6,156, 2.4477 at 7,694, and final 2.3132
  at 9,232 (~12,424 s total training across segments), with held-out
  0.9628 ± 0.0196 bpb, fixed depot 1.3276 ± 0.0323 bpb, fixed written
  1.6364 ± 0.0153 bpb, `distant_fact` 11.5 ± 0.1 (97%, 81% at level 12,
  written 94%), `said_once_recall` 5.1 ± 0.4 (57%), `contradiction`
  4.2 ± 0.2 (64%), `hidden_keys` 3.0 ± 0.4 (38%), and
  `language_fidelity` 1.0 ± 0.1 (13%).
  `loopmoe-deltaloop-mix2-seed1` (`seed 1`, commit `8c4462bdd5`)
  finished in 13,210 s (full eval in 31 min) with val loss 3.4535 at
  1,540, 3.0636 at 3,080, 2.8593 at 4,618, 2.7039 at 6,156, 2.4496 at
  7,694, and final 2.3135 at 9,232, with held-out 0.9634 ± 0.0196 bpb
  (2.2751 ± 0.0319 nats/token), fixed depot 1.3292 ± 0.0321 bpb, fixed
  written 1.6376 ± 0.0153 bpb, `distant_fact` 11.6 ± 0.1 (98%, 84% at
  level 12, written 94%), `said_once_recall` 5.0 ± 0.4 (56%),
  `contradiction` 3.8 ± 0.2 (53%), `hidden_keys` 3.4 ± 0.4 (40%,
  written 56%), and `language_fidelity` 0.9 ± 0.1 (11%).
- Wave 4A iso-compute 26-layer ablations (`cobaye:256-26l-4k-c20-loopmoe-deltaloop-*`,
  18 stored layers, 26 executed layers, 555.3 MFLOP/tok, `seed 195936478`,
  1.21B tokens, 9,232 updates, A100-80GB-SXM, `WPT_DRAFTER=0`,
  `WPT_REPEAT=0`, commit `dae1f885ab`, 0 collapsed heads):
  `mix2-coda-last` (`loop_mixture=2`, `loop_mixture_coda="last"`)
  reached val loss 3.4889 at 1,540, 3.1082 at 3,080, 2.9032 at 4,618,
  2.7687 at 6,156, 2.5120 at 7,694, and final 2.3807 at 9,232 in
  9,944 s (214.3 min with full eval), with held-out 0.9912 ± 0.0201 bpb
  (2.3408 ± 0.0322 nats/token), fixed depot 1.3601 ± 0.0326 bpb, fixed
  written 1.6713 ± 0.0154 bpb, `distant_fact` 11.6 ± 0.1 (97%, 84% at
  level 12, written 94%), `hidden_keys` 4.8 ± 0.5 (46%, written 69%),
  `contradiction` 4.1 ± 0.2 (65%), `said_once_recall` 4.4 ± 0.4 (52%),
  `language_fidelity` 0.9 ± 0.1 (10%), and `copying` 4.2 ± 0.3 of 10.
  `losses-coda-last` (`loop_losses=[0.5, 0.5]`, `loop_mixture_coda="last"`)
  reached val loss 3.5336 at 1,540 (pass 1 3.5839, pass 2 3.5336,
  1,983 s) and 3.1596 at 3,080 (pass 1 3.2235, pass 2 3.1596, 3,870 s)
  before graceful early stop at update 3,163. `mix2-clr` (`loop_clr=True`
  on `mix2-coda-last`) reached val loss 3.4996 at 1,540, 3.1215 at
  3,080, 2.9167 at 4,618, 2.7852 at 6,156, 2.5301 at 7,694, and final
  2.3972 at 9,232 in 10,006 s (211.1 min with full eval), with held-out
  0.9978 ± 0.0203 bpb (2.3566 ± 0.0322 nats/token), fixed depot
  1.3685 ± 0.0325 bpb, fixed written 1.6813 ± 0.0156 bpb,
  `distant_fact` 11.3 ± 0.2 (96%, 91% at level 12, written 88%),
  `hidden_keys` 4.5 ± 0.5 (45%, written 75%), `contradiction` 4.0 ± 0.2
  (68%), `said_once_recall` 4.3 ± 0.4 (52%), `language_fidelity`
  0.8 ± 0.1 (10%), and `copying` 5.6 ± 0.3 of 10.
- Wave 4B clean ablations without `coda-last` or `CLR`
  (`cobaye:256-26l-4k-c20-loopmoe-*`, `seed 195936478`, 1.21B tokens,
  9,232 updates, A100-80GB-SXM, `WPT_DRAFTER=0`, `WPT_REPEAT=0`, commit
  `2234e9cce5`, 0 collapsed heads across all completed runs):
  `deltaloop-loom` (26L, `loop_own_router=True`, `hash_layers=1`)
  reached val loss 3.4922 at 1,540, 3.1063 at 3,080, 2.8952 at 4,618,
  2.7646 at 6,156, 2.5041 at 7,694, and final 2.3704 at 9,232 in
  9,507 s (220.0 min with full eval), with held-out 0.9880 ± 0.0199 bpb
  (2.3333 nats/token), fixed depot 1.3712 ± 0.0322 bpb, fixed written
  1.6709 ± 0.0157 bpb, `distant_fact` 10.7 ± 0.2 (92%, 81% at level 12,
  written 88%), `said_once_recall` 3.0 ± 0.4 (44%), `hidden_keys`
  2.8 ± 0.4 (38%, written 56%), `contradiction` 3.0 ± 0.2 (57%),
  `language_fidelity` 1.1 ± 0.1 (10%), and `copying` 3.9 ± 0.2 of 10.
  `mix2-loom` (35L, `loop_mixture=2`, `loop_mixture_coda="each"`,
  `loop_own_router=True`, `hash_layers=1`) reached val loss 3.4475 at
  1,540, 3.0614 at 3,080, 2.8583 at 4,618, 2.7264 at 6,156, 2.4651 at
  7,694, and final 2.3313 at 9,232 in 12,528 s (277.8 min with full
  eval), with held-out 0.9708 ± 0.0197 bpb (2.2926 nats/token), fixed
  depot 1.3337 ± 0.0325 bpb, fixed written 1.6490 ± 0.0155 bpb,
  `said_once_recall` 6.0 ± 0.4 (63%, en 8.6), `distant_fact` 11.6 ± 0.1
  (98%, 94% at level 12, written 94%), `contradiction` 4.1 ± 0.2 (64%),
  `hidden_keys` 2.8 ± 0.4 (37%, written 69%), `language_fidelity`
  0.7 ± 0.1 (9%), and `copying` 4.6 ± 0.2 of 10. `3p-fern` (34L,
  `loops=2`, `loop_fern_anchor=True`, `loop_own_router=True`,
  `hash_layers=1`) reached val loss 3.4977 at 1,540 (2,060 s), 3.1107
  at 3,080 (3,935 s), and 2.9714 at 3,328 before graceful early stop.
  `srp` (26L, `loop_srp=True`, `delta_loop=0`, `loop_own_router=True`,
  `hash_layers=1`) reached val loss 3.4897 at 1,540, 3.1110 at 3,080,
  2.9049 at 4,618, 2.7702 at 6,156, 2.5115 at 7,694, and final 2.3777
  at 9,232 in 9,109 s (643 KiB/tok activation VRAM), with held-out
  0.9906 ± 0.0201 bpb (2.3394 nats/token), fixed depot 1.3721 ± 0.0325
  bpb, fixed written 1.6758 ± 0.0155 bpb, `said_once_recall` 3.8 ± 0.4
  (49%), `distant_fact` 9.8 ± 0.2 (86%, 22% at level 12, written 94%),
  `hidden_keys` 2.6 ± 0.4 (36%, written 25%), `contradiction`
  3.3 ± 0.2 (63%), `language_fidelity` 1.1 ± 0.1 (11%), and `copying`
  3.2 ± 0.2 of 10.
- Mini-Palier 4C clean `hash_layers=3` isolations on 35-layer `mix2`
  (`cobaye:256-26l-4k-c20-loopmoe-*`, `seed 195936478`, 1.21B tokens,
  9,232 updates, A100-80GB-SXM, `WPT_DRAFTER=0`, `WPT_REPEAT=0`, commit
  `f3d517e97c`, 0 collapsed heads): `mix2-loom-h3` (`hash_layers=3`,
  `loop_own_router=True`, `delta_loop=16`, `loop_mixture=2`,
  `loop_mixture_coda="each"`) reached val loss 3.4643 at 1,540, 3.0658
  at 3,080, 2.8537 at 4,618, 2.7133 at 6,156, 2.4544 at 7,694, and
  final 2.3196 at 9,232 in 12,443 s (256.9 min with full eval), with
  held-out 0.9655 ± 0.0196 bpb (2.2801 nats/token), fixed depot
  1.3294 ± 0.0321 bpb, fixed written 1.6378 ± 0.0152 bpb,
  `distant_fact` 11.7 ± 0.1 (98%, 94% at level 12, written 88%),
  `said_once_recall` 5.7 ± 0.4 (61%, fr 4.6, en 6.8), `contradiction`
  3.9 ± 0.2 (64%), `hidden_keys` 2.3 ± 0.4 (35%, written 38%),
  `language_fidelity` 1.1 ± 0.1 (13%), and `copying` 4.9 ± 0.3 of 10
  (75% at 128 words, 31% at 256). `srp-mix2-h3` (`hash_layers=3`,
  single router, `loop_srp=True`, `delta_loop=0`, `loop_mixture=2`,
  `loop_mixture_coda="each"`) reached val loss 3.4859 at 1,540, 3.0981
  at 3,080, 2.8882 at 4,618, 2.7468 at 6,156, 2.4893 at 7,694, and
  final 2.3565 at 9,232 in 12,410 s (259.2 min with full eval), with
  held-out 0.9816 ± 0.0198 bpb (2.3182 nats/token), fixed depot
  1.3482 ± 0.0323 bpb, fixed written 1.6601 ± 0.0154 bpb,
  `distant_fact` 10.4 ± 0.2 (90%, 44% at level 12, written 94%),
  `said_once_recall` 4.0 ± 0.4 (50%), `hidden_keys` 3.5 ± 0.4 (40%,
  written 56%), `contradiction` 3.2 ± 0.2 (56%), `language_fidelity`
  0.9 ± 0.1 (7%), and `copying` 3.9 ± 0.2 of 10.
- Wave 5 layout, exact-attention ceiling, and 3-pass expert-sparsity
  ablations (`cobaye:256-26l-4k-c20-loopmoe-deltaloop-*`, `seed
  195936478`, 1.21B tokens, 9,232 updates, A100-80GB-SXM,
  `WPT_DRAFTER=0`, `WPT_REPEAT=0`, commit `9a00896e70`, 0 collapsed
  heads): `mix2-core14` (18L, `1 + 14x2 + 3x2 = 35L`, two `HySparse2`
  groups in loop, 59.48M body) reached val loss 3.4705 at 1,540,
  3.0851 at 3,080 (4,328 s), and 2.9444 at 3,328 on 512-token windows
  before clean early stop (`>= 3.085` criterion); `mix2-exactcore`
  (18L `W E W + 15xE`, `sparse_layers=0`, `1 + 14x2 + 3x2 = 35L`,
  59.09M body) reached val loss 3.4994 at 1,540 and 3.1172 at 3,080
  (4,833 s) before clean early stop (`>= 3.085` criterion);
  `12l-3p-e86-mix3` (12L `W E W E S S E S S E S S`, `1 + 8x3 + 3x3 =
  34L`, `n_experts=86`, `loop_mixture=3`, 59.81M body) ran full
  training in 13,546 s (val loss 3.4716 at 1,540, 3.0877 at 3,080,
  2.8822 at 4,618, 2.7427 at 6,156, 2.4873 at 7,694, final 2.3584 at
  9,232), with held-out 0.9818 ± 0.0198 bpb (2.3186 nats/token), fixed
  depot 1.3475 ± 0.0319 bpb, fixed written 1.6566 ± 0.0153 bpb,
  `copying` 6.6 ± 0.3 of 10 (128: 94%, 256: 88%, 512: 56%),
  `distant_fact` 11.2 ± 0.2 (95%, level 12 62%, written 94%),
  `said_once_recall` 3.8 ± 0.4 (49%), `contradiction` 3.8 ± 0.2 (62%),
  `hidden_keys` 2.3 ± 0.4 (35%, written 56%), `language_fidelity`
  1.5 ± 0.2 (14%), and `dead_share` 0.1395-0.3488 on routed layers
  4-12.
- *Loop Connections: Improving In-Context Learning with Layer-Wise
  Memory* (Chen, Chen, Xia, Dong, 2026, arXiv 2612.48093): 10 shared
  Llama layers (212M unique params, up to 1.04B effective at $T=8$),
  10B FineWeb-Edu tokens (Table 7 / Fig. 6-7): NLL 3.049 -> 3.029
  (learned) -> 3.022 (fixed -1) at $T=4$ (5-benchmark mean 44.33% ->
  44.36% -> 44.48%); 3.041 -> 3.014 -> 3.003 at $T=6$ (43.06% ->
  45.23% -> 45.19%); 3.048 -> 3.011 -> 2.997 at $T=8$ (43.11% ->
  44.70% -> 45.31%); hidden-state RMS 10.3-13.1 vs 13.0-31.4; separate
  $T=3$ 6B-token trial beats $1/T$ residual scaling by 1.19% perplexity
  (-0.0120 NLL); overhead +1.29-1.39% latency and +0.014-0.031 GiB.
- Wave 6A signed learned `Loop Connections` on 35-layer `mix2`
  (`cobaye:256-26l-4k-c20-loopmoe-deltaloop-mix2-ltlc`, `seed
  195936478`, 1.21B tokens, 9,232 updates, A100-80GB-SXM,
  `WPT_DRAFTER=0`, `WPT_REPEAT=0`, commit `ec5ad23362`, 0 collapsed
  heads): val loss 3.4484 at 1,540, 3.0636 at 3,080, 2.8518 at 4,618,
  2.7086 at 6,156, 2.4469 at 7,694, final 2.3132 at 9,232 in 12,874 s
  (264 min total), held-out 0.9626 ± 0.0196 bpb (2.2733 nats/token),
  fixed depot 1.3213 ± 0.0323 bpb, fixed written 1.6327 ± 0.0152 bpb,
  `distant_fact` 11.8 ± 0.1 of 12 (98%, 94% at level 12, 100% written),
  `said_once_recall` 6.0 ± 0.4 of 12 (62%, fr 4.6, en 7.3, margin
  +0.60), `hidden_keys` 3.3 ± 0.5 of 17 (40%, 44% written),
  `contradiction` 3.8 ± 0.2 of 12 (57%), `language_fidelity` 0.8 ± 0.1
  of 14, `copying` 4.2 ± 0.3 of 10 (128: 44%, 256: 12%), `dead_share`
  0.0577-0.3462 on routed layers 4-18, and saved FP32
  `loop_connection.alpha` = `[+0.1295, -0.0776, +0.0029, +0.0158,
  +0.0666, +0.0151, +0.0367, +0.0076]`.

## Open

- **Remaining post-Wave-6A questions (with 35L `mix2` at 2.3134 mean
  still overall champion, `mix2-ltlc` tied at 2.3132 with recall
  records on 1 seed, and `mix2-loom-h3` at 2.3196 co-champion on recall
  and expert health).** Wave 6A showed that on WPT's Attention
  Residuals at 2 passes, learned `Loop Connections` do not enter the
  `-1` erasure regime (7/8 small positive, max `|alpha| = 0.13`) and
  tie `mix2` on validation loss while lifting `fixed_depot`,
  `distant_fact`, and `said_once_recall` on one seed. Remaining open
  checks: (1) a second seed of `mix2-loom-h3` (`6B`, already ordered)
  to confirm whether per-pass routing on layers 4-9 reliably trades
  ~0.006 nats for +0.7 to +1.0 on `said_once_recall`, +11.5 pts on
  `distant_fact` L12, and 8x fewer dead experts; (2) a second seed of
  `mix2-ltlc` (or testing `LT-LC` at `P >= 4` passes) to separate real
  recall/bpb gains from 1-seed spread before paying +3.2% train time
  at 2 passes; (3) whether pairing per-pass routers (`LOOM`) or
  `null_experts` with higher `E` at 100+ tokens per parameter prevents
  the 14-35% expert death seen in `12l-3p-e86-mix3`; (4) measuring
  real decode latency of `mix2`'s second vocabulary projection, 8
  exact KV caches, and multi-pass drafter (`mix_passes=True`) at
  `pocket` vocabulary 65,536, plus an iso-wall-time 26L `DeltaLoop`
  control against the 26L anchor.
- **Looped CED with write control (`DeltaLoop`) and anchoring kept
  outside recurrent layers, and Recurloop at higher tokens per
  parameter.** Unnormalized CED over Gated DeltaNet layers collapsed and
  asymmetric Recurloop lost at 20 tokens per parameter; neither settles
  whether stabilized CED outside recurrent layers or Recurloop at 100+
  tokens per parameter pays.
- **Which rule makes the loop trainable on the chaining task.** Of the
  five (read gates, sums read apart by block, normalized messages, the
  gate on the message, the anchor), only the anchor is removed in a
  full-length run, and so is the draw of passes, one seed each. A rate of
  runs leaving the plateau over several seeds per removal would tell.
  **hypothesis**: the message gate and the anchor.
- **The odds of a scored loop leaving the 1-hop plateau.** 2 seeds of 6
  reach 4 hops. The model without loop at seeds 4 and 5, and 8 to 10 seeds
  per arm, would give the odds against it.
- **Whether a model trained with a score on every pass keeps its hops
  when built to run one pass.** The 4th hop is read after pass 1 inside
  the looped model, never in a model rebuilt with one pass. Building it and
  reading the same questions settles it.
- **Whether a pass too short to hold the chain makes the model use the
  next one.** Loops of one or two layers never left the plateau (6
  runs), so what their later passes do is not known. **hypothesis**: a pass
  that cannot hold the whole chain uses the next. It needs a short loop
  that learns, for example at more tokens or with a score on every pass,
  and then shows later passes changing answers on over 10% of the
  questions; unchanged answers on every run that learns refute it.
- **6 passes: limited, or slower to learn.** A run 2 to 4 times longer at
  6 passes, with and without the history of passes, would tell: the
  answer is slower if hops keep being added. With each pass labelled, a
  6-pass loop has no full-length reading; a capacity test would show
  whether it reaches 6 hops (hops equal passes) or stops at 3 or 4, the
  handoff from pass to pass decaying over the chain.
- **Loops at many tokens per parameter.** The published reading that a
  loop trained long and stably learns to reuse its passes is not tested:
  at 4,000 updates a run reads about 240 tokens per parameter, at 16,000
  about 970, and the one run that long had the draw and never left the
  plateau, which says nothing. A run without the draw that left the
  plateau at 4,000 updates, repeated at 16,000, would show the passes made
  useful if pass 2 changes over 10% of the answers or lowers their loss by
  over 0.05 nats. On text the gap of a loop to the deeper model grows as
  training goes on, so longer training is not expected to make it pay
  there.
- **Loop ideas not measured.** InfiLoop's whole recipe, the history of passes
  with a score on every segment; the gradient truncated to the last
  passes, to afford many; extrapolation, trained at 6 passes and read at 7
  to 12, where a gain would show that the passes compose past training; a
  draw of 2 to 5 passes, or a loss only at the drawn last pass, to keep a
  model usable at any count without idling its passes; a long run with no
  draw. Each closes on hops reached and the share of answers changed per
  pass, against 3 fixed passes at the same seeds.
- **A read gate that stops reading.** The late loop's gate with one value
  at every token at pass 3 asks whether the state there has collapsed:
  reading the gate's input on every pass would say. Low priority.
- **Whether a loop gives back removed layers.** On the chaining task, 8
  layers with 3 middle ones looped against the same 8 without, the
  11-layer model as the target: the looped model should reach more hops
  only if its later passes are used. On text, 8 layers with 3 looped
  against 11 without loop at equal parameters, which a small product model
  would need. Neither is measured.
- **What makes the loop stable: the residual mix or the routers.** A
  loop with one residual group and routed experts, and one with the full
  mix and hash-chosen experts, on the same task at the highest rate: the
  one that collapses names the cause.

- **Where the loop starts to pay.** The crossover may lie between 4M
  parameters, from where scaling laws hold
  ([small-to-large.md](small-to-large.md)), and the 44M of the smallest
  published gain: a ladder of sizes with the middle layers looped would
  find it.
- **The previous pass's message as a learned mix of its blocks' outputs**
  (*Inkling 2 Mini*'s whole form) is not measured. It is worth building
  where its gate alone beats the fixed decay, which it did not at about 1M
  parameters.
- **A rate per use for shared weights.** Only the shared weights' rate
  divided by their number of uses, the rest at the reference's. The whole
  model at a quarter of the rate gained 0.022 bits per byte on a looped
  model, so the trial must show over 0.034 from the rule per group.
- **Each layer run twice in a row** (*MobileLLM*) reads no new weight on
  the second pass, the purest form of refining with compute. Not measured
  here; it needs a repeat per layer.
- **Decayed passes at 2.9M parameters and with 3 loops.** One and three
  decayed loops against the plain loop, at equal parameters and at equal
  compute, are not measured. One decayed loop at about 1M parameters
  read 0.007 bits per byte worse than the plain loop, and the published
  decay matters most at many passes, at a size where a loop pays.
- **A model that reads its context twice.** Attention reads each earlier
  token once through one layer's keys, a limit no part of the model
  removes; a loop reads again at a fixed footprint. Whether it pays with
  learned paths between layers is not tested (the first plain loop:
  +0.009 bits per byte, one seed). **hypothesis**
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

- **8 routed experts with 2 per token at 2.9M**, between the measured 16
  and 2. Predicted +0.000 to +0.015 bits per byte on hand-written texts,
  with a lower cost-adjusted score from the footprint. Not measured.
- **Fewer, wider routed experts.** At width 64, 32 routed experts have a
  latent width of 32; at 4.7M of usage footprint, 16 experts twice as
  wide at equal held parameters are predicted +0.01 to +0.02 bits per
  byte if the width of each expert binds, on the size's loss curve if
  not. Fewer at the same width lost little or nothing. Not measured.
- **Parameters in expert width or in layers.** At about 2.4M footprint,
  9 layers with routed experts half again as wide against 11 layers, at
  equal footprint, and the same with fewer sparse attention layers and two
  heads of 64. Not measured.
- **The removals at width 64.** At 2.9M parameters, the routed experts,
  the shared ones and both removed and the model retrained: 39%, 10% and
  49% fewer parameters. If the routed part costs under 0.03 bits per
  byte, removing it gains about 0.04 on the cost-adjusted score by
  footprint alone. The fewer parameters also raise the tokens per
  parameter (from 37 to 60, 41 and 72), a confound to write beside each
  gap. Not measured.
- **A gated feed-forward part against a plain one at width 32**, at equal
  parameters: an expert spends one of its three matrices on the gate, and
  whether the gate earns it is not measured at such widths.
  **hypothesis**
- **Routers removed: every routed layer chooses by a hash of the token.**
  At about 37 tokens per parameter and width 64 the token id explains 87 to
  99% of the first expert chosen, so the hash model is predicted level
  within the seed spread, slightly ahead on footprint (routers under 1% of
  parameters). A loss of 0.03 bits per byte or more would show that routing
  by context carries what the token cannot, to be repeated at twice the
  width. If level, the routed experts are a table indexed by the token,
  which a lookup could hold with no product. Not measured.
- **Experts that compute nothing as router choices** (*MoE++*, arXiv
  2410.07348, unchecked). The router scores empty choices beside the
  experts, so a token uses 0 to k experts at the same parameters and
  compute goes where tokens are hard. A gain at equal compute that grows
  with the number of experts and with width is predicted. Not measured.
  **hypothesis**
- **Compute spent where tokens are hard** (*Mixture-of-Depths*, arXiv
  2404.02258, unchecked). A router sends half of the tokens through wider
  shared experts, at equal footprint. Near level at small widths, where the
  output head holds most of the compute, and a gain growing with size as
  the feed-forward share grows, where the choice halves it. A trial at two
  widths would show it. Not measured. **hypothesis**
- **Experts shared by neighbouring layers** (*MoRE: Mixture of Reused
  Experts*, 2026, arXiv 2609.18176, its abstract: lower perplexity than a
  plain mixture at equal parameters and compute from 114M to 1.15B). The
  choices a layer can make grow from C(n, k) to C(P·n, k) over a pool of P
  layers, and each expert trains on P layers' tokens. Pools of 1, 2, 4 and
  8 layers at equal footprint: predicted to gain with pairs and fours and
  fall at eight, since layers need different things. Not measured.
  **hypothesis**
- **A decaying loop and pooled experts at 4.7M of usage footprint**, each
  against the loss curve of footprint: neither is measured. The decaying
  loop costs 1.66 times the compute, so it needs to gain over 0.07 bits per
  byte to beat the compute slope.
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
