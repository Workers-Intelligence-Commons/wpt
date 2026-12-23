# Does a part that sets its weights from the input gain more or less as the model grows?

This file asks one question: whether parts whose weights depend on each
token, such as gates that mix residual streams, token-chosen activations
or input-dependent projections, help a model more when it is small or
when it is large, and why. It splits what a model can do into two
resources, storage and flow, because the answer depends on which of the
two binds.

## Answer

The question is open. Below are a frame for reading measures of it, then
what holds in the regimes measured: multi-gate residuals gain far more
at the smaller of two widths (0.32 against 0.017 bits per byte), the
forget gate and Parallax gain at the smaller width and lose that gain at
twice the width, while mixed activations, which also depend on the
input, give nothing at either, and the gates store 16 to 22 % more facts
per parameter on a synthetic task (Evidence, each with its doubt).

### Two resources

- **Storage.** A language model stores at most about 2 bits of
  knowledge per parameter, whatever its architecture, as long as it has
  read each fact often enough. **published, one source**, figure
  **unchecked**. So the knowledge a model can hold grows linearly with
  its parameters, and no change of architecture that keeps the
  parameters lifts it: it is a floor on the part of the loss that comes
  from facts the model has not stored.
- **Flow.** How a model uses what it stores: which path each token
  takes through the layers, which weights act on it, and how its
  representation goes from general to specialized. A part whose weights
  depend on the input acts on the flow and adds almost no storage: the
  gates of multi-gate residuals add a few vectors per layer, not
  matrices. **proved** for the count of parameters; that it acts on the
  flow is a **hypothesis**.

### What the frame predicts

- When storage binds, a better flow has little to route, so a part
  acting on the flow gains little. Where storage does not bind, the
  split of the loss by kind of token gave no sign that the gates act on
  flow only (Evidence). Storage binds first in small models,
  where the embedding tables take a large share of the parameters and
  the model has read more facts than it can hold. **hypothesis**.
- When storage is plentiful, the flow becomes the limit, and a part
  acting on the flow gains more. So the gain of an input-dependent part
  would grow with the width, a change of exponent rather than of
  coefficient, and a scaling crossover with the plain model somewhere
  below the sizes where it starts to help. **hypothesis**.
- The rival reading: input-dependent weights help most when parameters
  are few, because they let a fixed number of weights act as many, so
  their gain shrinks with the width. **hypothesis**. The two readings
  predict opposite signs for how the gain moves with width, which a
  ladder of widths at one number of tokens per parameter tells apart.
- The passage from general to specialized representations, layer after
  layer, recalls the information bottleneck: each layer would keep less
  of the input and more of what predicts the next token. If the
  input-dependent parts act on the flow, they would make that passage
  sharper, which a measure of what each layer keeps of the input, with
  and without them, would show. **hypothesis**.

### Why a cheap steering part could matter most at small width

- A part that sets how a matrix's output is used (a mixing query over
  residual streams, a gate, a row or column multiplier) costs O(d)
  parameters at a width d where a matrix costs O(d²), so it is almost
  free in the parameter count and its share of it falls as 1/d.
  **proved**
- Such parts decide how much of each matrix's capacity reaches the
  output. At a small width, where every matrix is scarce, misdirected
  capacity would be a larger share of the whole, so a part costing O(d)
  would pay most there. **hypothesis**. What speaks for it is only that
  a few hundred parameters carry a visible share of the loss: learned
  queries that mix the residual sums cost 0.031 bits per byte when
  replaced by one stream ([training-recipe.md](training-recipe.md)), and
  0.066 when a loop's passes share one set of them
  ([experts-and-loops.md](experts-and-loops.md)), one seed each, at one
  size. No trial varies the width.

### What the gates change on synthetic tasks

- Far from capacity (0.1 to 0.36 bits stored per trained parameter,
  about 66 exposures per fact), gated streams learn facts about 1.8
  times faster at width 64; at width 32 too little is learned at that
  length to tell. **measured here**, two seeds per arm.
- At capacity (about 1,000 exposures per fact), the gated model stores
  16 to 22 % more bits per trained parameter. **measured here**, two
  seeds per arm; room or speed is open.
- On chains of lookups that mix depths, the gates make the circuit
  findable where the plain residual does not find it within twice the
  tokens. **measured here**, two seeds per arm, one size.

### Where a chaining model does what

Measured on one model that solves the chaining task to 3 hops
(Multi-Gate Residuals over 4 streams, 11 layers, width 64, about 1.9M
parameters, 4,000 updates of 115k tokens; one run; the layer effects are
known for this run only, not for other seeds of the order). **measured
here**, one run.

- Turning tokens into a representation takes one layer: the state's
  cosine with the token's own embedding falls from 1 at the first
  layer's input to -0.37 at the second's and stays near 0 after.
- Turning the representation into the answer takes the last layer:
  the answer is not readable through the output head at any layer's
  input before the last (0 to 5 %), and appears at the output. The
  answer is not built up gradually over depth; the middle works in a
  space the head does not read.
- The hops are spread over layers, each hop count leaning on its own:
  removing one layer of global attention kills the 3-hop answers and
  keeps the 1- and 2-hop ones; removing either of the last two layers
  kills the 2-hop answers alone. That layer of global attention puts
  31 % of its weight on the first hop's link. No layer can be removed
  for free.
- Running a layer twice costs most at the first layers and nothing at
  the last two; taken at a quarter or half strength it costs little
  anywhere, and helps nowhere. So in a model trained without
  repetition the layers that bear repeating are the last, not the
  middle as published for large language models ("Transformer Layers
  as Painters", 2024, https://arxiv.org/abs/2407.09298). **hypothesis**
  that this follows from the answer being formed in the last layers:
  running again a layer whose output is already the answer changes
  little.
- Intermediate nodes of a chain are not kept to the end: a linear
  probe of the final state at the answer finds the start (12 %) and
  the third node (25 % of the questions that reach it), not the
  others.
- The deepest hop count such a model reaches is a draw of the seed: 2 or
  3 over 5 runs of one order at 4,000 updates (3, 3, 3, 2, 3), so a
  comparison of depth reached needs several seeds per arm. **measured
  here**, 5 runs. Doubt: one of these runs counts as 3 hops although one
  reading of it gave 4, and the count rests on a summary of the run; its
  results file settles it.
- In a looped model (a block of layers in the middle run several times,
  the same 11 layers, numbered from 0, loop over layers 2 to 4) the
  hops are built across the middle, inside the loop and just after it,
  and the last layers change nothing for the answer once it is formed.
  **measured here**, one run each of three training forms, by setting
  one layer aside at a time:
  - number of passes drawn at random in training: removing layer 8
    sends 1-hop accuracy from 1.00 to 0.01, and each of layers 1 to 4
    costs part of it;
  - always 3 passes: removing layer 3 or 4 keeps 1 hop and loses 2 and
    3, layer 6 loses 3 only, layer 5 lowers 1 hop to 0.44, layers 8 to
    10 cost nothing;
  - the answer scored after every pass, 4 hops reached: the hops are
    spread over layers 1 to 7, layers 8 to 10 cost nearly nothing.
  A loop that never leaves chance has a middle that does nothing:
  removing any of layers 3 to 9, its loop included, changes nothing.
  What the loop forms do to the hops reached is in
  [experts-and-loops.md](experts-and-loops.md).

## Evidence

- The loss by class of token: one forward pass over each hand-written
  text read from its start, every token's loss of the gated model and of
  each of the two reference seeds, the summed losses within 2e-4 of each
  report's bits per byte. Storage tokens are numbers, capitalized names,
  token ids above 4,096 and tokens inside a word; flow tokens are
  frequent word starts and tokens whose three-token context already
  appeared in the text. A class's gain per token is the reference seeds'
  mean loss less the gated model's; the intervals come from resampling
  the texts. The exact rules that class a token as a name or a frequent
  word start are not recorded, so the split cannot be redone exactly.
- Allen-Zhu and Li, "Physics of Language Models: Part 3.3, Knowledge
  Capacity Scaling Laws", 2024, arXiv 2404.05405: about 2 bits of
  knowledge per parameter across architectures, given enough exposures
  per fact.
- Measures of our own, multi-gate residuals over 4 streams (arXiv
  2605.23259), one trial seed each:
  - at the smallest width measured, where the embedding tables hold
    about half the parameters, and 100 tokens per parameter, no
    gain on the written texts (2.5043 against 2.5047 bits per byte);
  - at a width eight times larger and 5 tokens per parameter, a gain of
    0.040 on the written texts and 0.038 on the held-out texts, against
    two reference seeds 0.009 apart. The two differ in tokens per
    parameter as much as in size, so they do not tell the readings
    apart: this is the confound that the two widths at equal tokens per
    parameter, below, remove. A third measure, at a width four times the
    smallest and 5 tokens per parameter, gave 0.43, but its reference
    broke during training at windows of 2,048 tokens, so most of that
    gain is the repair of the reference and it supports neither reading.
- The loss of every token of the hand-written texts, the gated model
  against the two reference seeds, at the larger width and 5 tokens per
  parameter: tokens that need stored knowledge (numbers, names, rare
  tokens, the rest of a word) gain 0.077 nats each, tokens of flow
  (frequent word starts, tokens whose context already appeared) 0.074, a
  ratio of 0.96 (0.86 to 1.06 by resampling the texts). The tokens whose
  context already appeared gain most, 0.095, and frequent word starts
  least, 0.057. Per unit of loss, flow tokens gain slightly more than
  storage tokens (ratio 1.22, 1.09 to 1.37), all of it from the tokens
  whose context already appeared. The split depends on the texts: on
  those in the Latin script alone, a storage token gains 1.7 times what
  a flow token gains (0.104 against 0.060 nats). So in that regime the
  gates do not act on flow alone; their gain spreads over every kind of
  token, as a gain of speed does. Predicted: a flow token gains at least
  1.5 times what a storage token gains; found: about the same, so the
  prediction is refuted. **measured here**, one trial seed, two
  reference seeds. Doubt: the classes are rough proxies of storage and
  flow, and 5 tokens per parameter does not make storage bind, which the
  frame's prediction assumes.
- At 20 tokens per parameter, multi-gate residuals gain 0.32 bits per
  byte on the hand-written texts at the smaller width, against three
  reference seeds (σ about 0.02), and 0.017 at twice the width (0.016 on
  the held-out texts), against three reference seeds (σ 0.006 and
  0.002), so beyond the spread. **measured here**, one trial seed each. So the
  gain shrinks fast with width, as the rival reading predicts and the
  storage reading does not. Doubt: at the smaller width the gain
  appears at the stage where windows grow, so it may repair a weakness
  of that base at long windows rather than show a general law.
- Synthetic flow task (scripts/research/storage_flow.py, flow): a text
  of 32 pairs "node next" over 64 nodes, then questions that follow the
  chain from a start for k hops, k from 1 to 6, answered by one token
  (chance 1/31). Same 11-layer base of about 1.9M parameters, same
  tokens (4,000 updates), plain residual against multi-gate residuals
  over 4 streams, one seed each. Plain: at chance at every k, though the
  same plain model learns k = 1 alone to 1.0 within 1,000 updates.
  Gated: 1.0 at k = 1, 2 and 3, at chance at 4, 5 and 6. **measured
  here**, one seed per arm, about 2,700 questions per k. So the gates
  change what training finds, not how well: a jump from chance to exact,
  which reads as optimization (the gated model finds the circuit for
  chaining lookups; the plain one does not find even one lookup when the
  task mixes depths), not as storage, since the task stores nothing
  beyond its own text. At a second seed, same settings, plain is at
  chance at every k and gated is at 1.0 up to k = 4 and 0.68 at k = 5.
  The plain arm trained twice as long (8,000 updates) stays at chance at
  every k. **measured here**, two seeds per arm. Such jumps from chance
  to exact depend on the seed and on training length, so one seed per
  arm cannot tell a circuit one arm never finds from one it finds a
  little later; the second seed and the longer plain run are what show
  that, at this size, the gates make the chaining circuit findable and
  the plain residual does not find it within twice the tokens. The depth
  reached (3 or 4 hops) moves with the seed, and what limits it is
  unexplained: the depth in layers that see the whole text, the training
  length, or both.
- Storage task far from capacity (same script, 400 updates, 0.1 to 0.36
  bits stored per trained parameter): at width 64 the plain residual
  stored 253k and 435k bits and the gated one 687k and 561k, 1.8 times
  in the mean, both gated seeds above both plain ones; at width 32 the
  seeds overlap. **measured here**, two seeds per arm.
- Storage task at capacity (scripts/research/storage_flow.py, storage):
  width 32, about 606k trained parameters, 3.76 bits of facts present
  per trained parameter, 6,000 updates (about 1,000 exposures per fact).
  Plain residual: 1.83 and 1.77 bits stored per trained parameter at two
  seeds; multi-gate residuals over 4 streams: 2.12 and 2.16, 16 % and 22
  % more for the same parameters (1 parameter apart). Spread between
  seeds about 0.05, gap about 0.35. **measured here**, two seeds per
  arm. Predicted: the two equal within 10 %, the gates adding no room;
  found: the gap above, so the prediction is refuted at this length: an
  input-dependent mix of the residual streams lets the same parameters
  hold more facts, or reach more of them in the same exposures. Doubt:
  neither arm is shown to have stopped learning, so the gap may be one
  of speed that fades with more exposures; a longer run at both arms
  would tell.
- The factorial at the smaller width, 20 tokens per parameter (cobaye
  orders `64-c20-lr008-fABCDE`, a letter per option) (16 points of a
  2^(5-1) design of resolution V, one seed each; error of a main effect
  about 0.011 from the reference's three seeds, σ about 0.021). Main
  effects on the hand-written texts (bits per byte, negative is better):
  the forget gate -0.265, Parallax -0.057, mixed activations +0.006
  (none), Softpick +0.052, narrower rows for rare tokens +0.143. On the
  held-out texts the same signs (-0.270, -0.093, +0.011, +0.036,
  +0.123). The largest two-way interactions are +0.03 to +0.04 (forget
  gate with Parallax, with Softpick; Softpick with mixed activations):
  the gains of the forget gate and of Parallax do not fully add.
  **measured here**, one seed per point. Confounds: the points were
  trained at three commits whose numerics differ like a seed (inside
  0.02), and 7 of the 8 Parallax points at one of them; Parallax also
  costs about 1.8 times the training FLOPs. Doubt that bears on every
  effect: at this width and length the reference trains only 288 updates
  and its validation loss stalls when windows reach 2,048 tokens (6.03
  then 5.97 nats), where the forget gate and multi-gate residuals keep
  falling (to 4.4 to 4.7 at the end against 5.3 to 5.5). So these gains
  are gains of speed in a very short training, at the stage where
  windows grow; whether any of them lowers the ceiling is not measured.
  Predicted from the reading that input-dependent parts gain when
  parameters are few: the forget gate, Parallax and mixed activations
  each gain 0.01 to 0.04, Softpick under 0.01, narrower rows for rare
  tokens (the freed parameters going to the body) gain 0.02 to 0.05, and
  the largest interactions are forget gate with Softpick and with
  Parallax. Found: Parallax about as predicted, the forget gate far
  above, mixed activations gave nothing, and both Softpick and the
  narrower rows lost; the interactions stayed at 0.04 or under. So
  depending on the input does not by itself make a part gain at small
  width, and how any of these effects moves with width is not measured.
- The same design at twice the width, 20 tokens per parameter (cobaye
  orders `128-c20-lr008-fABCDE`, one seed per point, 1,088 updates
  against the smaller width's 288), read against three reference seeds:
  hand-written 2.096, 2.086 and 2.095 bits per byte (σ 0.0057), held-out
  1.374, 1.376 and 1.372 (σ 0.0023), so an error of a main effect about
  0.003 and 0.001. Main effects, hand-written / held-out, negative is
  better: the forget gate +0.041 / +0.058, Parallax +0.011 / +0.012,
  mixed activations -0.003 / -0.005, Softpick +0.029 / +0.042, narrower
  rows for rare tokens +0.035 / +0.031. The largest interaction,
  Softpick with the forget gate, +0.039 / +0.052, is as large as either
  main effect: without Softpick the forget gate costs +0.002 / +0.006,
  with it +0.080 / +0.110, and without the forget gate Softpick gains
  0.010 / 0.010. Next come Parallax with Softpick -0.014 / -0.015, mixed
  activations with the narrower rows +0.013 / +0.015 and Parallax with
  the forget gate +0.011 / +0.015; the others stay under 0.007.
  **measured here**, one seed per point. Predicted: the forget gate's
  gain falls under half of its 0.265, Parallax's gain shrinks, mixed
  activations still give nothing, and Softpick and the narrower rows
  keep their sign. Found: all of these, the first two further than
  predicted, since both gains are gone, and Softpick and the narrower
  rows both smaller. The storage reading's prediction, gains that grow
  with width, is refuted. Confound that bears on all of it: at the same
  tokens per parameter the wider model trains about 4 times the updates,
  and its reference keeps falling when windows grow (validation 3.50 to
  3.24 nats over the last three stages at seed 1) where the smaller
  width's stalled. So the gains that vanish may be repairs of that
  stall, which the wider reference does not need, rather than a law of
  width. Mechanism of the interaction, a **hypothesis**: Softpick lets a
  head's weights sum to less than 1 and the forget gate lowers the
  weight of passed tokens; together a head can end with almost nothing
  to read on long windows.
- Published audit, arXiv 2605.20798: of 20 changes of architecture
  published since 2021, audited at 1.2B and 3B parameters under equal
  compute, only Softpick and QK-norm lower the validation loss at 1.2B,
  each by under 0.5%. **published, one source**; the two losses and the
  baseline's are checked against its table at 1.2B, the rest is
  **unchecked**. So a gain measured on small models says nothing of a
  large one until a relation with size predicts a size kept out of its
  fit.

## Open

- Whether the gains that vanish from width 64 to 128 (forget gate,
  Parallax, multi-gate residuals) fall with width or with the stall of
  the smaller reference: the smaller width trained for as many updates as
  the larger (more tokens per parameter, or smaller updates), with and
  without each part, would tell. If the gains stay at the smaller width
  once its reference no longer stalls, they belong to width.
- Whether Softpick and the forget gate harm each other through heads
  left with nothing to read: the share of attention weight each head
  keeps on long windows, read with both on against each alone.
- Speed or ceiling for the forget gate and Parallax: each at 100 tokens
  per parameter against the reference and its seeds would show whether
  their gain holds once training is long.
- Whether the 16 to 22 % more facts stored with multi-gate residuals is
  room or speed: the storage task longer, until both arms stop learning.
- Whether a cheap O(d) steering part pays more at small width than at
  large: the same part removed and retrained at two or more widths, its
  gain in bits per byte against the spread between seeds.
- A third width kept out of the fit, to test whether the relation
  between gain and width predicts it, before any statement about models
  of a billion parameters.
- Whether the loss of small models is mostly facts they could not store
  or mostly use of what they stored: splitting the loss by kind of token
  (where-small-models-lose.md) against the 2 bits per parameter bound
  would show which binds.
- Whether a layout of window and sparse layers with routed experts
  learns in-context copying more slowly than a plain transformer. On one
  run on a processor, with chains of 1 and 2 hops mixed, a tiny model of
  that layout stayed at chance where a plain two-layer transformer
  learned one hop. A trial trains both on the one-hop task and on the
  mixed one at equal parameters and updates, over several seeds.
- What limits the hops reached (3 or 4): the depth in layers that see the
  whole text, the training length, or both.
- A measure of the information each layer keeps of the input, with and
  without the input-dependent parts.
