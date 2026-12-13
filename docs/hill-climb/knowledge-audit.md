# Audit of knowledge against the record of tracks (2026-12-13)

Every trial, measure or experiment in `tracks.md`, from its first line
to the rate sweep at width 128, checked against `docs/knowledge`. One
line per item: the item, its result as the record gives it, its status
before this audit, and the file of `docs/knowledge` that holds it now.

Statuses: **covered** (a statement in the Answer of the file of its
question, with its result and regime), **partly** (mentioned without
its result, regime or conclusion, now completed), **missing** (now
written), **unclear** (the record gives no result, nothing written),
**not run** (planned or weighed, never trained), **not knowledge** (a
reading of our machine or tools, or a check of code under the size
floor). Results are one seed unless said.

## Instrument and spread

- Trial 0, repeat checks (`0018`, `0027`, `0028`, `0094`, `0099` to `0101`) | runs stop repeating bit for bit; a cache of results can fake a repeat | covered | run-to-run-spread.md
- Compile cache as the cause of the non-repeat | ruled out | covered | run-to-run-spread.md
- Spread at rates 0.032 and 0.064 at 2.9M | about five times the spread at 0.004 | covered | run-to-run-spread.md, learning-rate.md
- Pairing two runs at one seed | removes no noise | covered | run-to-run-spread.md
- One-seed leads that were luck (linear 0.064, two heads of 64, two exact groups) | winner's curse, three cases | missing | run-to-run-spread.md
- Battery run twice on the same weights (`0130`, `0131`) | same figures to the last digit; a probe of six texts misled | missing | run-to-run-spread.md
- One-pass repeat probe | gradients differ at windows of 256 to 2,048 tokens through atomic additions and index-add; deterministic mode repeats | partly | run-to-run-spread.md
- `0267`/`0268`, stopped after one update | equal, same variant | covered | run-to-run-spread.md
- `0272`/`0273`, stopped at update 40 | 890 of 903 tensors differ by 1% to 15% | missing | run-to-run-spread.md
- Timed choice between rows and tiles, 8 processes | one process in eight flips | missing | run-to-run-spread.md
- First-loss variants read from the dock | three values over seven runs | covered | run-to-run-spread.md
- Timed choices read from a kept record (`0276` to `0278`) | equal losses to update 88; a fourth first-loss value | partly (was a hypothesis) | run-to-run-spread.md
- False-pass simulation by number of runs | 0.073 / 0.038 / 0.017 / 0.0075 / 0.004 | covered | run-to-run-spread.md
- The verdict's two controls | negative: one false move in about a hundred scores; positive: the effect found | partly | run-to-run-spread.md
- A seed against a rerun at one seed | the seed lies further than the rerun | partly | run-to-run-spread.md
- Two-way count, 12 settings by 3 seeds (36 runs) | seeds 14% to 23% of the variance, under the 5% point; lead six in six for training-only settings (hypothesis) | missing | run-to-run-spread.md
- Reference retrained at the later code | +0.035 to 0.047 held-out at the same seed | missing | run-to-run-spread.md
- Three reruns against three seeds | ratio 3.0 / 1.9 / 2.7 | missing | run-to-run-spread.md, choices-by-size.md
- Reference at rate 0.032, four seeds (`0262`, `0285` to `0287`) | spread smaller than at 0.004; the prediction of 2.5 times more refuted | covered | run-to-run-spread.md
- Seeds 4 and 5 (`0288`/`0289`, `0306`/`0307`) | `0288` crashed, `0307` dropped, `0306` read only for layer motion | unclear | none
- Ordered-form control at width 32 (`0303`/`0304`, `0305` without) | bit for bit; the run without parts at the first measure, +0.0056 | partly | run-to-run-spread.md
- Ordered-form control at width 64 (`0293`/`0294`) | bit for bit | missing | run-to-run-spread.md
- Speed cost of the ordered form | whole run 7% faster; slower at windows of 16k and 32k | covered | run-to-run-spread.md
- Spread at 1.1M and 100 tokens per parameter (`0309`, `0311`, `0312`) | 0.024 on hand-written texts | partly | run-to-run-spread.md
- Profile of one update at width 32 | update time set by fixed costs; table's ordered gradient 23%, optimizer 15% | missing | depth-and-width.md, run-to-run-spread.md
- Spread at 4 times the tokens (`0253`/`0254`) | 0.0047 | covered | run-to-run-spread.md
- Corpus search timing | minutes go to the dock's delivery notes | not knowledge | none
- `--points-every` with a stop loses the points | a tool fault | not knowledge | none
- RTX 5090 speed, a hang on stop, compile unrolling the chunk loop | machine readings and tool faults | not knowledge | none

## Learning rate, schedule, averaging, updates

- `64-lr8e-3`, `1.6e-2`, `3.2e-2`, `6.4e-2`, and `3.2e-2` at three seeds | a bowl, best near 0.026 to 0.032 | covered | learning-rate.md
- Trial 5, which parts take the high rate (`0048`, `0049`) | the gain is the orthogonalized matrices'; a high rate on the tables alone loses 0.12 | missing | learning-rate.md
- Trial 6, weight decay apart from the rate (`0050`, `0051`) | nothing; the gain is the rate's | missing | learning-rate.md
- `64-w80-l8` at 0.016 and 0.064 | its best rate stays 0.032 | missing | learning-rate.md
- `96-lr3.2e-2`, three seeds | -0.017 held-out shown, -0.009 written not shown | partly | learning-rate.md, choices-by-size.md
- 8 times the rate on the battery's guardrails | loses on copying and greedy continuation, not shown | missing | learning-rate.md
- Layer motion and table norm on `0306` | equal motion across depth; the drops of the rate do the settling | missing | learning-rate.md
- Queue 9, rate sweep at width 128 and 5 tokens per parameter | best 0.016, steep above, shallow below | missing | learning-rate.md
- `128-c5-lr0.128` | still running when the record ends | unclear | none
- Trial 4, linear fall at 0.032, 0.064 (three seeds) and 0.128 | linear at 0.064 equals steps at 0.032 | covered, one figure corrected | training-recipe.md
- `wsd-lr3.2e-2`, three seeds | -0.011, not shown | partly | training-recipe.md
- `wsd-lr6.4e-2` and `wsd0.8` | +0.010 and +0.024: holding the peak longer or higher does not help | missing | training-recipe.md
- Trial 12, no average of the last states (`0071`, `0072`) | nothing visible | missing | training-recipe.md
- Trial 16, `avg20`, three seeds | worse, spread not smaller: refuted | missing | training-recipe.md, run-to-run-spread.md
- `64-short-lr3.2e-2` (six window stages) | +0.025, not shown | missing | training-recipe.md
- `64-b32k-lr1.6e-2` (`0040`) | +0.134 | missing | batch-and-updates.md, learning-rate.md
- END fix on the reference at 64 | -0.014 over three seeds, within spread | missing | training-recipe.md
- END lean on the depot texts | covered | covered | training-recipe.md
- `0191`, half the windows opened by END | between never and always | missing | training-recipe.md
- Rho-1 with the model's own averaged weights as reference | set aside by reasoning | missing | training-recipe.md
- `0316` loss at every layer | +0.407, closed | covered | training-recipe.md
- `0317` no TTT, `0320` plain Muon, `0321` decay everywhere, `0318` one residual group, `0319` constant rate with averaging | +0.003 / +0.004 / +0.004 / +0.031 / +0.055 | covered | training-recipe.md
- `0338` half depth without Attention Residuals | Attention Residuals worth 0.035 at half depth | partly | training-recipe.md
- Measure A, In-Place TTT switched off at use | +0.0065 past position 1,024 | missing | long-context.md, choices-by-size.md

## Layers and attention

- `head64` +0.012, `head64-deep` -0.010, `h2x64` (two seeds, +0.003) | nothing shown | missing | layer-changes.md
- Trial 7, no multi-token loss | -0.006, not shown | missing | layer-changes.md
- Trial 13, Canon layers | -0.009, not shown | missing | layer-changes.md
- Trial 15, `cap15`, three seeds | -0.004, not shown | missing | layer-changes.md
- `groups2`, three seeds | +0.002 | missing | layer-changes.md
- Trial 11, value residual, three seeds with END first | -0.037, standard error 0.017; one seed keeps failing | missing | layer-changes.md
- Value residual breaks without END first (`0111` to `0115`) | covered | covered | training-recipe.md
- Trial 19, `vres-noavg` | refuted, the break grows | missing | training-recipe.md
- `0241`/`0242` layouts | a tweak | covered | layer-changes.md
- `0246`/`0248` DeltaNet at 2 times the tokens | led early, level at the end | partly | layer-changes.md
- `0252` DeltaNet at 4 times the tokens | -0.032 validation loss, bits per byte lost | missing | layer-changes.md, size-and-tokens.md
- `0322` two DeltaNet window layers | +0.004, neutral | missing | layer-changes.md, choices-by-size.md
- Removing parts after training at 64 and 96 | window attention weighs most, routed experts least | missing | where-small-models-lose.md
- Where the model is short (word start, three-token context, copying, position, rare tokens) | a size step buys word completion | missing | where-small-models-lose.md (new), choices-by-size.md
- Measure B, numbers and proper names | 8.6% of the bits on 7.3% of the bytes | missing | where-small-models-lose.md

## Experts and loops

- `e16k2` +0.009, `e2k1`, `dense-sw176` -0.0002, `combo-a` +0.010 | inside one seed's noise | missing | experts-and-loops.md, choices-by-size.md
- Trial 20, grouped experts, three seeds | +0.007 | missing | experts-and-loops.md
- Trial 10, `loop1` (`0063`) | +0.009, a loss | covered, sign corrected | experts-and-loops.md
- `0202` routed experts at full width | +0.006, on the curve | missing | experts-and-loops.md
- `0313` no shared, `0314` no routed, `0315` no feed-forward | +0.033 / +0.045 / +0.070, not shown | covered | experts-and-loops.md
- Premise: dense parameters refined by compute | reasoning and loop `0063` | covered | experts-and-loops.md
- `0323`, `0326`, `0327` half depth, three seeds | +0.034 bits, -0.011 cost-adjusted: a trade-off | covered | experts-and-loops.md
- `0324` hyperloop | +0.112 | covered | experts-and-loops.md
- `0325` hyperloop with decay | +0.119, refuted | covered | experts-and-loops.md
- Loop gap against training time | the gap opens with training | partly | experts-and-loops.md
- `0337` loop at a quarter of the rate | -0.022 against `0325`: the rate is not the cause | missing | experts-and-loops.md
- Loop positive control, two-hop induction | the loop's code works | covered | experts-and-loops.md
- `0339` plain loop | -0.001 against `0338` | covered | experts-and-loops.md
- `0342` whole model looped | +0.313, training stalls | covered | experts-and-loops.md
- `0343`/`0345` Loopback, two seeds | +0.074 / +0.057, cost-adjusted +0.041 | partly | experts-and-loops.md, choices-by-size.md
- `0344` Loopback without per-pass sums | +0.033 against `0343` | missing | experts-and-loops.md
- `0347` Inkling's gate | +0.039; gates end saturated | missing | experts-and-loops.md
- `0348` Inkling's gate, loop in the middle | -0.010 against `0347` | covered | experts-and-loops.md

## Width, depth, vocabulary, output

- Trial 17, `64-w80-l8` over five seeds and the other shapes | -0.024 | covered | width-and-vocabulary.md
- Best width near 80 to 96, turning at 112 | one seed each | partly | width-and-vocabulary.md
- `96-w120-l8`, three seeds | no gain | missing | width-and-vocabulary.md, choices-by-size.md
- Head probe, retrained heads | read nothing, overfit: a wrong turn | missing | width-and-vocabulary.md
- Effective ranks of the head | 60.1 of 64, 90.4 of 96 | partly | width-and-vocabulary.md
- `0215` sigsoftmax | nothing | covered | width-and-vocabulary.md
- `0216`/`0220` four facets | led early, level at the end | covered; fused-loss equality added | width-and-vocabulary.md, training-speed.md
- `0331`, `0332`, `0333` grown in depth, three seeds | -0.006 | covered | depth-and-width.md
- Coordinate check across width and depth | standard fails, "complete" flat; no branch factor beats 1/L under Attention Residuals | missing | settings-that-transfer.md
- Count of vocabulary entries used | 8.7% of tokens in the rarest half | covered | vocabulary-tables.md
- `0329` rows started from their parts | -0.011 | covered | vocabulary-tables.md
- `0330`, `0334`, `0335` vocabulary grown, three seeds | -0.015, not shown | covered | vocabulary-tables.md
- Leviathan, weighed | predicted to lose before its crossing | partly | vocabulary-tables.md
- `0244`/`0245`, 4 and 8 times the tokens | 0.055 per doubling, prediction refuted | covered | size-and-tokens.md

## Lookup memory and the counted store

- `0200`/`0201` Engram at 96 on half its tokens | +0.017, inside words | covered | lookup-memory.md
- `0211` word gram | +0.003 over Engram | covered | lookup-memory.md
- Routing keyed by the token, every size | 73% to 93% | covered | lookup-memory.md
- `0217` memory head | same as `0211` | covered | lookup-memory.md
- `0218` 16 experts plus 10k rows | tie | covered | lookup-memory.md
- `0219` routing by context | nothing | covered | lookup-memory.md
- `0221`, `0229`, `0235` product-key memory | loses or ties | missing | lookup-memory.md
- `0212` Engram up to 4-grams | same as the word gram | missing | lookup-memory.md
- `0213` Engram at layers 2 and 6 | +0.150 validation loss, stopped, then hung | missing, written with a doubt | lookup-memory.md
- The curve and the gains under it | every gain under a tenth of a size step | partly | lookup-memory.md
- `0250`/`0251` Engram and word gram at 4 times the tokens | -0.012 and -0.017 raw | missing | lookup-memory.md, size-and-tokens.md
- `0240`/`0243` spelling | refuted | covered | learned-chunking.md
- Measure C, plain-text store | about 0.032 per doubling | covered | counted-ngram-store.md
- Store gain by context length | 70% from contexts of 2 and 3 tokens | covered | counted-ngram-store.md
- Store against weights per doubling of the footprint | weights give about six times the store | partly | counted-ngram-store.md
- Measure C2, store pruned | 92% of the gain for 21% of the entries | covered | counted-ngram-store.md
- Net gain by storage rate | positive at 1/100, nearly gone at 1/4 | missing | counted-ngram-store.md
- Store as a part of the model, 32-t100, four seeds (with `0310`) | -0.163 to -0.172 | covered | counted-ngram-store.md
- `0328` training through the store | +0.079; the model alone +0.173 | covered | counted-ngram-store.md
- `0336` through-split | +0.028, one seed | partly | counted-ngram-store.md

## Results the record leaves unclear

- Trials 21 to 26 at width 64 (`0150` to `0189`: null experts, Differential attention, Mixture-of-Depths, MoRE pools, deep17 and shallow7, loops with decay): queued, no result and no word that they were dropped.
- `96h-deep17`, `96h-loop1-decay`, `96h-pool2`, `96h-vres`: predictions written, no result.
- Value residual at seeds 3 and 4 and at 96 with END first (`0174` to `0177`, `0145` to `0149`): announced, no result.
- Trial 18 `64-sigsoft` at 64, `64-vres` at 0.016 and 0.064, `64-vres-groups2`, `64-h2x64` at seed 2 (`0126`), `96-lr1.6e-2` and the rates at 128 (`0041`, `0043`, `0044`): planned or queued, no result.
- `0213`: whether its loss is the idea's effect or a fault.
- `0250`, `0251`, `0252`: "judged in the morning", no verdict found.
- The six-seed spread at rate 0.032 that seeds 4 and 5 were to give.
- `128-c5-lr0.128`, and width 128 at 20 tokens per parameter and width 256: not finished or not run, so the sweep's prediction is not judged.
- `0336` seeds 1 and 2 and `0345`'s third seed: removed from the queue.
- Whether the negative control's lone false move (`probes.hidden_keys.level`) is a real false move or a score of few items.

## Not run, so no knowledge

Planned, weighed or dropped before training: `64-lr2e-3`,
`64-b32k-lr2e-3`, `64-b32k`, both `64-beta2-0.99` rows, trial 14
(momentum and warm-up), `64-shallow-h4x64`, `64-e8k2`,
`64-shallow-ew48`, `64-sparse3-h2x64-ew48`, `96-linear-lr6.4e-2`,
`128-linear-lr6.4e-2`, `64-loop1-decay`, `128-w160-l8`, `96h-mos2`,
`96h-engram-big`, `96h-engram-l1`, `96h-e16w96`, the `0227` to `0239`
and `0249` rows, H-Net, the `0274`/`0275` pair, the ablations at 64
(`0295` to `0297`, `0308`), hash and update-size brackets and `qkrow`
(`0298` to `0302`), oracle and co-occurrence starts of the table,
BPE-dropout, schedule-free training, a word as a sum of rows, kNN-LM
(weighed by counting), hierarchical output, width folded at use, the
counts as soft targets, `32-t100-v4k`, `v64k` and `classes`, and the
papers of October to December 2026 kept as tracks. Code checks under
the size floor: `32-head64`, `32-head64-deep`, `32-e16k2`.
