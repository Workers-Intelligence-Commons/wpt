# What sets a training's speed, and how is faster code shown to train the same model?

This file answers one question about the speed of a training: what makes a
run take more time than its arithmetic asks, and what proof a change owes
when it claims to make a run faster without changing the model the run
trains.

## Answer

### What sets the time an update takes

- **An operation that leaves a fused kernel can cost far more than its
  arithmetic.** A fused kernel reads each input once and keeps what it
  computes from it on the chip. Outside it, every intermediate value, one
  per pair of positions or per position and entry of the vocabulary, is
  written to memory and read back, so the arithmetic done per byte read
  falls and the work waits on memory. **proved** for the mechanism. A
  mixture of 4 softmaxes over 16,384 entries, twice the training FLOPs of
  one softmax, took 15 times the reference's wall time on the unfused
  path; on one batch, the same loss fused ran about 15 times faster with
  about 15 times less memory at its peak. **measured here**, one run.
- **A loop over chunks in Python is bound by its launches while chunks
  are short.** A recurrent layer that walks a long window chunk by chunk
  in Python launches a few kernels per chunk; these cost more than the
  arithmetic until the chunks grow, while the work inside a chunk grows
  with the square of its length. On a Gated DeltaNet at width 256, 26
  layers, a window of 32,768 tokens, forward and backward, one run:
  chunks of 512 were about five times faster than chunks of 64; at 1,024
  tokens chunks of 256 were fastest and 512 slower, and at 128 tokens 64
  and 128 were equal. So the best chunk grows with the pass's length up
  to a bound. **measured here**, one run.
- **Moving a chunk recurrence into one kernel or tying it to the graph
  removes the launch cost that favours large chunks, so the balance moves
  to shorter chunks, where the work within each chunk grows less and its
  memory grows with the chunk's length.** On a Gated DeltaNet at 8 heads
  and a 32,768-token window, once the state recurrence ran in one Triton
  kernel and the pass was compiled, chunks of 64 and 128 were faster than
  chunks of 256 and needed less peak memory; at 2 heads and 65,536 tokens
  chunks of 64 and 128 tied. **measured here**, one run.
- **A change to the attention weights pays or not by where it is
  computed.** A gate, a bias or a probe on each weight, or another
  normalization than softmax, ran about 20 times slower per update at
  about 2M parameters outside its tables, where it left the fused
  attention kernel. **measured here**, one run. Its arithmetic (about 1.8 times the training FLOPs
  for a probe on every weight) is the floor of its cost only once it has a
  fused kernel; written inside one, at most 2 times the reference per
  update is predicted. **hypothesis**
- So a slow variant is judged too costly only once its kernel is written.
  Run on the slow path first, it serves to sort: it says whether the loss
  it reaches is worth a kernel. **proved** from the two points above, for
  the cost; the loss of the two paths is equal within rounding (below).
- **A small model does not fill a large GPU.** A model of under 5M
  parameters trained 1.4 times as fast on a desktop GPU about two classes
  larger than a laptop's. **measured here**, one run. Its matrices hold
  too little parallel work to keep the larger chip busy (**hypothesis**),
  so for trials of small models, several smaller GPUs, one trial each,
  give more than one large one.

### What proof a faster code owes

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
  each (cobaye 96 on 107M tokens, `cobaye-0216` and `0220`).

- **Recomputing can cost more speed than the memory it saves when the
  stage would otherwise keep every activation in shorter passes and record
  CUDA graphs.** At width 1024, 26 layers, 32 routed experts top 4, a
  262,144-token batch per process, a window of 128 tokens: the automatic
  memory rule recomputes with 16 windows per pass (16 passes), taking 8.16 s
  per update; keeping every activation with 8 windows per pass (32 passes)
  took 6.58 s, and letting the GPU order sums (`--no-repeat`) took 5.90 s.
  At 8,192 tokens the automatic rule kept every activation with 16,384-token
  passes (16 passes, CUDA graphs active); `--no-repeat` took 7.10 s against
  7.69 s. **measured here**, one run of each on one H100 80GB. Ratio: keeping
  activations in nicer-sized passes beat recomputing by 19 %, and unordered
  sums added 8–10 %; the stages that recompute lose the recorded CUDA graphs
  and therefore pay launch overhead on every kernel. Regime: window short
  against the width uses recompute only because the whole batch is too big
  for one pass, not because the memory is forced.
- **The pass memory a segment needs grows with the whole window, not only
  with the segment's tokens.** At width 1024, 26 layers, 262,144-token batch
  per process and segment length 32,768 tokens, a window of 65,536 tokens
  reached 66.4 GiB allocated / 70.2 GiB reserved and a window of 262,144
  tokens 73.8 / 77.7 GiB, against the ~50 GiB the probe foresaw for the
  segment. The probe measures a segment as a pass of its own tokens and does
  not include what consecutive segments hand on, which grows with the full
  window. At 262,144 tokens the automatic rule therefore proposed segments
  of ~52,000 tokens that ran out of memory and stepped down by 128 tokens
  per trial. **measured here**, one run of each; force a smaller segment
  when a window is many times the segment.
- **At long windows, exact attention's choice and kernels, copies/fills,
  and kernel-launch overhead dominate.** At window 262,144 tokens with
  segments of 32,768, one update (35 s) spent on the GPU about 57 % on the
  exact-attention choice/forward/backward kernels, 11 % on sparse backward,
  13 % on copies/fills, and the CPU spent 28 s in `Command Buffer Full`
  across 270,636 kernel launches because a recomputing stage does not record
  its CUDA graphs. At 65,536 tokens with the same segment, the split was
  sparse backward 17 %, copies 12 %, exact attention 10 %, fills 8 %, exact
  choice 8 %. **measured here**, one run each, width 1024, 26 layers, 15k
  vocabulary; ratios are what carry, durations belong to that H100.

## Evidence

- The mixture head (cobaye 96, width 96, 16,384 entries, 4 facets, orders
  `cobaye-0216` unfused and `0220` fused): wall time at
  update 384 of 3,296 s against the reference's 220 s unfused, with chunks
  of 4,096 tokens in 32-bit floats; on 16,384 tokens, 42 ms against 625
  and 0.38 GiB at peak against 5.61.
- The attention weights outside the kernel (a factorial of Parallax,
  Softpick and a forget gate, one RTX 5080 Laptop GPU): 160 updates took
  about 76 minutes, about 20 times the time per update of a run with none
  of them. The 1.8 times the FLOPs is a count.
- The larger GPU (row `96-lr3.2e-2`, seed 195936478): on an RTX 5090, 965 s
  of training against 1,360 s on an RTX 5080 Laptop, and 673 s against
  936 s once compilation is left out, 1.39 to 1.41 times as fast. Its
  validation loss ended 0.011 nats from the laptop's, inside the spread.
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

- H100 80GB SXM profile of the width-1024 26-layer `pocket` shape (old
  16,384 vocabulary, old corpus, 262,144 tokens per process = one rank of 4
  DDP, one update, torch profiler): window 128 recompute 16,384-token passes
  8.16 s clean (12.45 s profiled; peak 31.2/35.5 GiB), `--no-recompute`
  6.58 s, `--no-recompute --no-repeat` 5.90 s; window 8,192 all-kept
  16,384-token passes 7.69 s (peak 47.2/70.5 GiB), `--no-repeat` 7.10 s,
  `--recompute --recompute-from 16384 --no-repeat` 7.14 s; window 65,536
  segment 32,768 recompute 20.55 s (peak 66.4/70.2 GiB, 4 learn passes
  ~4.95 s); window 262,144 segment 32,768 recompute 35.03 s (peak
  73.8/77.7 GiB, CPU `Command Buffer Full` 28.4 s, 270,636 launches);
  automatic segment choice at 262,144 proposed ~52k tokens, OOMs and
  descends 128 tokens at a time (11 trials in ~4 min). Files in
  `runs/h100-prof/`; VPU/CPU profile, machine H100 80GB HBM3, torch
  2.14.1+cu130, triton 3.8.0, Triton kernels, compile on. One run each, one
  seed; final 65,536-token vocabulary raises the head and MTP work by about
  21 % relative to the 16,384 test vocabulary.

## Open

- **The cost of the attention changes inside a fused kernel.** With a fused
  kernel for each of Softpick, Parallax's probe and the forget gate, its
  time per update against plain attention on the same model, read on one
  device, tests the prediction of at most 2 times. More than 5 times would
  mean the kernels are slow on their own.
- **The size from which a large GPU is filled.** One order at widths that
  double, timed on two GPUs, gives the width from which their ratio of
  times reaches the ratio of their throughputs.
- **The bound over a whole run.** Nothing here bounds how far two codes
  equal within rounding on one pass may drift apart over a run. A measure
  would train the same order several times with each code and compare the
  spread of the final loss within a code with the gap between the codes.
  Measuring the gap at several updates would test whether it grows until
  it reaches the spread between seeds and stops there.
