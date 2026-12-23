# At an equal number of bytes, few precise weights or many coarse ones?

This file asks one question: whether a model trained with weights of 1 to 4
bits, and more of them, beats a model of the same size in bytes with
weights of 16 bits, and whether passing the text through the same layers
several times gives back the precision the coarse weights lose.

## Answer

The question is open: the sources measure coarse weights without loops,
and none trains the two together.

### At an equal number of parameters

- A model trained with three-valued weights (1.58 bits) loses to a model
  of 16-bit weights at every size measured from 24M to 1B parameters, and
  its gap falls as the model grows: about 0.5 nats of loss at 24M to 48M,
  2 to 4 points of mean test score from 190M to 560M, 0.04 nats at 700M.
  **published, agreed**. The sources differ in data, tokens and tests, so
  this gives a direction and not a rate. Doubt: one source finds 0.20 nats
  at 1B, five times the 0.04 another finds at 700M, and Spectra's gap at
  99M, 0.8 point, is smaller than its gap at 190M, 4.3 points. A mean
  score near chance may hide a gap at small sizes; the losses of the same
  runs would settle it.
- At 3B one source finds the three-valued model ahead, perplexity 9.91
  against 10.04. **published, one source**. Doubt: under the next
  statement a coarse model cannot lead at equal parameters, so this gain
  means the two models were trained with different settings, or that a
  coarse weight is worth more than a precise one there. The paper's
  settings for both models would settle it.
- If a coarse weight is worth a share f of a precise parameter, the same
  at every size, and the loss follows L(N) = E + A·N^(−α) in the number of
  parameters N, the coarse model's gap is A·N^(−α)·(f^(−α) − 1). The gap
  then falls with N at the speed of the loss that training can still
  remove, A·N^(−α), and stays above zero at every size. **proved**, derived
  in the Evidence. Whether f stays the same across sizes is a
  **hypothesis**: the gap measured falls 11 times from 48M to 700M, which a
  fixed f gives only if α is near 0.9, and the two figures come from two
  sources.
- Down to 4 bits a coarse weight loses almost nothing; below 4 bits the
  loss grows as the bits fall, and three values lose more than 2 bits.
  **published, agreed**, two sources, one of them on a model tuned from a
  precise one.
- A model trained at 16 bits that switches to three values partway
  through ends 0.06 nats ahead of one trained with three values from the
  start, 30% of their 0.20-nat gap to 16 bits, at 1B. **published, one
  source**

### At an equal number of bytes

- Per bit of storage, a coarse weight is worth more than a precise one.
  One source finds a coarse weight worth 0.92 of a precise parameter at 4
  bits, 0.70 at 2 bits and 0.47 at 1 bit. **published, one source**,
  **unchecked**. Divided by the bits, that is 0.23, 0.35 and 0.47 of a
  parameter per bit, against 1/16 = 0.0625 per bit at 16 bits, so at an
  equal number of bytes weights of 1 bit are worth 7.5 times the
  parameters of 16-bit weights. **proved**, by division. Doubt: the sizes
  that source measures are not in this file, and outside them the factors
  promise nothing.
- Coarse activations take the saving away. With activations of 1 bit as
  well, a weight of 1 bit is worth 0.067 of a precise parameter, and the
  16 such weights that fit in the bytes of one 16-bit weight are worth
  1.07 of it. **published, one source**, **unchecked**; the product is
  **proved**
- With every weight coarse and a share f that does not depend on size, a
  coarse model wins at an equal number of bytes at every size or at none:
  it holds 16/b times the weights at b bits, worth f·16/b precise
  parameters whatever the size. For three values it wins whenever f is
  above 0.1. **proved**. So a crossing that depends on size, as in the
  next statement, needs f to rise with the size, or parts kept precise
  whose share falls with the size.
- At an equal number of bytes the three-valued model wins only above a few
  hundred million parameters. **published, one source**. Doubt: the pairs
  the source names are not at equal bytes if every weight counts at 1.58
  and 16 bits. The three-valued model of 190M then takes 5.3 times fewer
  bytes than the precise one of 99M, and the one of 560M 3.4 times fewer
  than the precise one of 190M. The source's count of bits, with the
  parts it keeps precise, would say which pairs it compares. Another
  source puts a model of 1.82 bits on average ahead at 131M, with 3.7
  times fewer bytes, on simple stories, so the crossing may depend on the
  data as well.
- Parts kept precise cap the saving. If a share s of the parameters stays
  at 16 bits and the rest has b bits, the model takes s + (1 − s)·b/16 of
  its bytes at full precision, and never less than s. With the
  vocabulary's tables precise, a third to a half of a model of width 256
  to 512 with a vocabulary of 65,536
  ([vocabulary-tables.md](vocabulary-tables.md)), three-valued weights
  divide the bytes by 2 to 2.4, not by the 10 their bits suggest.
  **proved**, by counting. The tables' share falls as the model widens,
  so the saving grows with the size; that this sets the crossing at a few
  hundred million parameters is a **hypothesis**. Doubt: no source in the
  Evidence says which parts each published model keeps precise; each
  paper's text would settle it.
- At an equal number of bytes the coarse model holds 16/b times the
  weights, so each token costs 16/b times the multiply-adds, 10 times for
  three values, in training and in generation. In generation one token
  reads every weight once, so the bytes read stay the same and the
  operations per byte read, the arithmetic intensity, rise 16/b times: 1
  multiply-add per byte at 16 bits, 10 at three values. Generation of one
  sequence at a time keeps its speed as long as 10 operations per byte
  stay under what the device sustains. **proved**, by counting

### Training

- Training with three-valued weights needs a higher learning rate, about 6
  times in one source, and is less stable: the loss spikes, and attention
  with three-valued weights does not converge in another source.
  **published, agreed**
- A mechanism for it: a three-valued weight is the rounding of a precise
  weight kept for training, so an update changes the model only when it
  carries that precise weight across a threshold, about half the step
  between two values. A small learning rate then changes nothing, and a
  large one moves many weights across at once, which jumps the loss.
  **hypothesis**; Open says what would test it.

### Loops

- Nothing measures coarse weights together with loops. The one source on
  loops and coarse weights quantizes after training and finds that the
  error made where the loop is entered comes back at every pass.
  **published, one source**
- A loop reads the same coarse weights at every pass, so their rounding
  error is the same at every pass. k passes do not shrink it as k
  independent errors would shrink their mean, by √k, and the error of one
  pass enters the next as its input. **proved**, by the definition of a
  loop
- Under 500M parameters, full precision is expected to do best, since
  the gap at equal parameters is largest there and precise tables take
  most of the saving in bytes. What a loop adds is depth, with coarse
  weights as with precise ones; whether more depth makes up for coarser
  weights is a measure to make, not a known result. **hypothesis**

## Evidence

All figures from published sources in this section are **unchecked**: they
were read through an automatic reader of the papers' pages. Each source
exists under the id or address given.

- *Spectra* (2024, arXiv 2407.12327). 99M to 3.9B, 300B tokens. Mean of 6
  tests, three-valued against full precision at equal parameters: 43.5
  against 44.3 at 99M, 42.4 against 46.7 at 190M, 46.4 against 48.5 at
  390M, 48.4 against 50.5 at 560M. At equal bits, the three-valued model of
  190M is under the precise one of 99M, and the three-valued one of 560M is
  over the precise one of 190M. About 6 times the learning rate, spikes in
  the loss. Confound: every size reads the same 300B tokens, so the
  smaller models read more tokens per parameter, about 3,000 at 99M
  against 77 at 3.9B, and its gap by size is also a gap by tokens per
  parameter.
- *BitNet b1.58* (2024, arXiv 2402.17764). Perplexity against 16 bits:
  12.87 against 12.33 at 700M, a gap of 0.04 nats, and 9.91 against 10.04
  at 3B.
- *BitNet b1.58 Reloaded* (2024, arXiv 2407.09527). 6M to 48M, 1.35B
  tokens. Perplexity 26.8 against 16.6 at 48M, 36.3 against 21.4 at 24M:
  gaps of 0.48 and 0.53 nats. Doubling the width makes up the loss at 6M
  to 12M and not at 48M. Confound: the doubled model reads the same 1.35B
  tokens with about four times the body's weights, so it reads fewer
  tokens per parameter than the model it is compared with.
- arXiv 2502.16440 (2025). The share of a precise parameter one coarse
  weight is worth: 0.923 at 4 bits, 0.702 at 2, 0.466 at 1. With the
  activations coarse as well, 0.067 at 1 bit.
- *ParetoQ* (2025, arXiv 2502.02631). A model of 125M, tuned and not
  trained from scratch: 48.5 at full precision, 48.7 at 4 bits, 47.1 at 2,
  46.5 at three values.
- arXiv 2406.02528 (2024). At 370M, 40.3 against 41.1; three-valued
  attention does not converge.
- arXiv 2502.11895 (2025). At 1B, a loss of 3.15 for three values from
  scratch, 3.09 when training starts at 16 bits and switches, 2.95 at 16
  bits.
- *TernaryLM* (2026, arXiv 2602.07374). 132M: perplexity 58.4 against
  28.25, a gap of 0.73 nats.
- arXiv 2607.02893 (2026). 131M at 1.82 bits on average against 55M at 16
  bits: perplexity 4.2 against 4.4 on simple stories, for 3.8 times less
  storage.
- arXiv 2609.30820 (2026). A looped model quantized to 4 bits after
  training: the error at the loop's entry is fed back at later passes.

### Derivations

- The gap at equal parameters. With L(N) = E + A·N^(−α), a coarse model of
  N weights each worth f behaves as a precise model of f·N parameters, so
  its loss is E + A·(f·N)^(−α), and the gap is A·N^(−α)·(f^(−α) − 1). For
  f under 1 the bracket is positive, so the gap is positive, and it falls
  with N as A·N^(−α) does. From 48M (0.48 nats) to 700M (0.04 nats) the
  gap falls 11 times over 14.6 times the parameters, which needs
  α = ln 11 / ln 14.6 ≈ 0.9.
- The crossing at equal bytes. A budget of B bits holds B/16 precise
  parameters or B/b coarse weights, worth f·B/b. The coarse model is
  ahead when f·B/b > B/16, that is when f > b/16, a condition with no
  size in it.
- The bytes with precise parts. A share s at 16 bits and 1 − s at b bits
  take 16·s + b·(1 − s) bits per parameter, a fraction s + (1 − s)·b/16 of
  16. With b = 1.58: 0.50 at s = 0.45 and 0.41 at s = 0.35.
- Arithmetic intensity in generation. One token multiplies each weight
  once: one multiply-add per 2 bytes at 16 bits, one per 1.58/8 bytes at
  three values. At equal bytes, 16/b = 10 times the weights give 10 times
  the multiply-adds for the same bytes read.

## Open

- **Coarse weights and loops together.** No source trains them together. A
  measure trains, at an equal number of bytes, a precise model with no
  loop, a three-valued model 4 to 8 times larger with no loop, and the same
  three-valued model with 1 to 3 loops, and gives the loss, the copying
  test of `wpt eval` and the time per token of each.
- Where the crossing at equal bytes falls when the tables are shared or
  coarse too. If precise tables set it, it moves to smaller sizes.
- **Whether a coarse weight's worth f depends on the size.** The share
  measured at three or more sizes, with the same tokens per parameter at
  each, says whether the gap's fast fall comes from f rising with the
  size.
- **The learning rate of coarse weights.** If the rounding thresholds set
  it, the best learning rate follows the step between two values of the
  precise weights kept for training, and the share of weights that change
  value at an update rises just before each spike of the loss.
- Which parts of a model bear coarse weights: in a mixture of experts the
  routed experts are most of the body and only a few are read per token;
  attention is where published work fails.
- **Training aware of the shipped precision.** **hypothesis**: a model
  trained at 16 bits and rounded to 8 or 4 bits after training loses more
  than one trained for that precision. A trial reads both at an equal
  number of bytes.
- **What rounding alone costs a small model.** The bits per byte of one
  model of about 1M parameters and one of about 7M, each rounded to 8 and
  4 bits with one scale per row, against the bytes each saves. It costs
  an evaluation and no training, and it also chooses a precision to ship
  larger models at.
- **Parameters on disk over parameters in memory.** Blocks of weights
  fetched once per text, chosen per text where routed experts are chosen
  per token. It is close to the axis of parameters held against
  parameters active, and not measured.
