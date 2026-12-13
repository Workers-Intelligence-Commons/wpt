# How is a faster training code shown to train the same model?

This file answers one question: what proof a change to the training code
owes when it claims to make a run faster without changing the model the run
trains.

## Answer

A change belongs to one of two kinds, and each kind has its own proof.

- **Work removed.** The change runs fewer operations and leaves every
  remaining operation, its inputs and its order as they were: a result
  computed once instead of twice, a block skipped where nothing reads its
  output. The same operations on the same numbers in the same order give
  the same numbers, so the proof is equality bit for bit: on a device
  whose operations run in a fixed order, the weights after some updates
  are identical with and without the change. One differing bit refutes
  the change. **proved**, under that condition
- **The same mathematics in another order.** The change computes the same
  expression through other operations or in another order: several
  operations fused in one, a sum taken in another grouping. Addition and
  multiplication of floating-point numbers are not associative, so the
  result may differ in its last bits and bit equality cannot be asked for.
  The proof is equality within rounding on one pass: the gradients with and
  without the change agree to the precision of the number format.
  **proved**
- **The tolerance of that proof grows with the length of each sum and the
  coarseness of the format.** A sum of n terms taken one after another
  errs by at most about (n - 1)·u·Σ|xᵢ|, and taken in pairs by about
  log₂(n)·u·Σ|xᵢ|, where u is the format's unit roundoff: 2⁻²⁴ ≈ 6·10⁻⁸ in
  32-bit floats, 2⁻¹¹ ≈ 5·10⁻⁴ in 16-bit floats, 2⁻⁸ ≈ 4·10⁻³ in bfloat16.
  So two correct codes may differ by more where a sum runs over more
  terms, such as a wider layer or a longer batch, and by about 65,000
  times more in bfloat16 than in 32-bit floats. A tolerance is set from u
  and n, not as one fixed number. **proved**
- **A difference is read against the spread of the unchanged code.** Where
  two runs of the same code already differ, as on a GPU whose operations
  do not run in a fixed order, a comparison between two codes says nothing
  below the difference between two runs of one code. That spread is
  measured first. **proved**: a gap smaller than the noise of each side
  cannot be told from that noise. A GPU run can also repeat bit for bit,
  where its operations keep a fixed order, and then the first proof
  applies there too. **measured here**, two runs
  ([run-to-run-spread.md](run-to-run-spread.md))
- Equality within rounding on one pass does not bound the difference after
  many updates: training amplifies a difference down to one bit of one
  weight until it is as large as a change of seed
  ([run-to-run-spread.md](run-to-run-spread.md), **published, agreed**,
  **unchecked**). Over a whole run, the two codes are compared as two runs
  of one code are, by their loss at the same update. **hypothesis**: a
  change that passes the proof of its kind moves the loss of a whole run
  by no more than a second seed of the unchanged code does, and the gap
  between the two codes grows over the updates until it reaches that
  spread, then stops growing.
  One case agrees: a mixture-of-softmaxes head computed by a fused loss
  in place of chunks in 32-bit floats trained to validation losses
  within 0.011 and 0.009 nats of the unfused run after 96 and 192
  updates (5.8202 against 5.8089, 4.9449 against 4.9363); the spread
  of two seeds' validation loss so early is not measured, so the figures
  fit the hypothesis without testing it. **measured here**, one run of
  each (cobaye 96 on 107M tokens, `cobaye-0216` and `0220`, branch
  hill-climb).

## Evidence

- That floating-point addition is not associative, and that the order of a
  sum therefore changes its last bits, is a property of the number format
  (IEEE 754), not a measure.
- The bounds on a sum follow from each addition erring by at most u
  relative to its result: in a sum taken one term after another, the
  first term passes through n - 1 additions and gathers up to (n - 1)·u
  of error; in a sum taken in pairs, each term passes through about
  log₂(n) additions. The unit roundoff is 2⁻ᵖ for a format with p bits of
  significand, counting the hidden bit: 24 for 32-bit floats, 11 for
  16-bit floats, 8 for bfloat16. The derivation is in N. J. Higham,
  *Accuracy and Stability of Numerical Algorithms* (2002), chapter 4.
- That the same operations on the same inputs in the same order give the
  same bits holds on one machine with one build of the libraries, on a CPU
  with a fixed number of threads, or on a GPU whose operations keep a
  fixed order. It is the condition of the first proof, not a general
  property of hardware.
- One order of 2.9M parameters, trained twice with one seed, one code and
  one GPU, saved models whose tensors are all equal bit for bit
  ([run-to-run-spread.md](run-to-run-spread.md)).

## Open

- **The bound over a whole run.** Nothing here bounds how far two codes
  equal within rounding on one pass may drift apart over a run. A measure
  would train the same order several times with each code and compare the
  spread of the final loss within a code with the gap between the codes.
  Measuring the gap at several updates would test whether it grows until
  it reaches the spread between seeds and stops there.
