# Does a part that sets its weights from the input gain more or less as the model grows?

This file asks one question: whether parts whose weights depend on each
token, such as gates that mix residual streams, token-chosen activations
or input-dependent projections, help a model more when it is small or
when it is large, and why. It splits what a model can do into two
resources, storage and flow, because the answer depends on which of the
two binds.

## Answer

The question is open. What follows is a frame for reading the measures,
not a result.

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
  acting on the flow gains little. Storage binds first in small models,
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

## Evidence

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
    two reference seeds 0.009 apart.
  The two differ in tokens per parameter as much as in size, so they
  do not tell the readings apart: this is the confound the ladder below
  removes. A third measure, at a width four times the smallest and 5
  tokens per parameter, gave 0.43, but its reference broke during training at
  windows of 2,048 tokens, so most of that gain is the repair of the
  reference and it supports neither reading.
- Published audit, arXiv 2605.20798: few changes of architecture
  measured at small sizes still help between 1B and 3B parameters. So
  a gain measured on small models says nothing of a large one until a
  relation with size predicts a size kept out of its fit.

## Open

- How the gain of multi-gate residuals moves with width at a fixed 20
  tokens per parameter: two widths are queued, a factor of 2 apart.
  Storage binding predicts a gain growing with width; the rival reading
  a gain shrinking.
- The same question for the other input-dependent parts under trial
  (Parallax, mixed activations, the forget gate): the factorial at two
  widths gives each main effect at each width.
- A third width kept out of the fit, to test whether the relation
  between gain and width predicts it, before any statement about models
  of a billion parameters.
- Whether the loss of small models is mostly facts they could not store
  or mostly use of what they stored: splitting the loss by kind of token
  (where-small-models-lose.md) against the 2 bits per parameter bound
  would show which binds.
- A measure of the information each layer keeps of the input, with and
  without the input-dependent parts.
