# Does the loss on a held-out text mean the same thing at every size?

This file asks one question: when a model is scored by its loss on a text
kept out of its training, what besides the quality of its training moves
that score, and whether it moves it equally for a small model and a large
one.

## Answer

- A held-out part drawn from the training corpus scores larger models
  better than their training deserves, and the more so the larger the
  model. One source fits a law of loss against training compute on small
  models, then trains a model with 360 times their compute: on text from
  outside its corpus the large model lands on the law, and on held-out
  parts of its own corpus it lands far below, as if it had 3.4 times the
  compute on source code, 10.8 times on web text and 18.2 times on
  encyclopedia text. **published, one source**, **unchecked**
- Removing near-duplicates does not remove the effect. The figures above
  come after the training documents that shared 30% or more of their
  distinct runs of 13 tokens with a held-out document were removed.
  **published, one source**, **unchecked**
- The cause would be what remains of the held-out text in the training
  text after that removal, such as reused code, quoted passages and
  translations, which a model with more parameters memorizes better.
  **hypothesis**, the source's own, which says its measure does not
  isolate it. It predicts that the excess over the law grows with the
  parameters at a fixed corpus, and with how often a kind of text is
  copied elsewhere. The order of the three figures fits the second
  prediction: encyclopedia text is the most copied of the three, and code
  the least. That reading is ours.
- So a comparison of two models of different sizes on a held-out part of
  their corpus mixes two things: what the larger one learned, and what it
  memorized of the test. A law of loss against size fitted on such a
  score bends downward at the large end for a reason that is not the
  model's quality. **hypothesis**, which follows from the two statements
  above if they hold in the regime compared. A comparison of two models
  of one size is touched less, since both memorize alike, unless the
  change compared is itself one that adds memory.
- How a test text is presented changes which model scores best. On the
  same bytes of code, scored alone, a model can lead when the file comes
  with its repository's name and path or with neighbouring files, and
  trail when it comes bare: each model does best in the presentation its
  own corpus used. **published, one source**, **unchecked**. Neighbouring
  files also add context, a confound the source names. The bare text
  favours no model's corpus.
- A text that cannot be in any training corpus is one written after the
  corpus was closed, or one never published. **proved**, from what
  held-out means. A text only removed from the corpus is held out as far
  as the removal reached.
- How much of a text is found elsewhere in a corpus depends on its kind
  far more than on the corpus's size. In one corpus, 15% of encyclopedia
  entries share 30% or more of their distinct runs of 13 tokens with
  other documents, against 0.5% of research papers; the most contained
  documents are short, a sixth of the mean length. **measured here**,
  one count, on a stand-in for a held-out part. So a split by whole
  document, with nothing removed for likeness, leaves a held-out part
  whose exposure differs by an order of magnitude from one kind of text
  to another, and a score on it weighs the kinds unevenly.

## Evidence

- *Pretraining Beam 2* (2026, https://reflection.ai/blog/pretraining-beam2),
  a laboratory's account of one model's pretraining, read through a
  summary and not word for word. A mixture of experts of 839B parameters,
  39B of them active for a token, trained on 30.7T tokens: 37 tokens for
  each parameter, 790 for each active one. Its three test sets are
  private code, papers and web text dated after the corpus was closed,
  scored in bits per byte and averaged with equal weights. A power law
  fitted on three smaller models predicts its loss on them as 0.3784
  against 0.3823 measured. On held-out parts of its own corpus, after the
  removal at 30% of shared runs of 13 tokens, the measured loss is below
  the law by what 3.41, 10.77 and 18.17 times the compute would give. The
  removal took more than five million documents out of the training text
  when applied to the outside test sets. Four presentations of 300 files
  of private code change the ranking of the models compared. The source
  gives no spread between seeds for any figure, and the sizes of the
  three smaller models were not read.
- A count of our own. One part of 6,753 documents and 15.4M tokens of
  a pretraining corpus, taken as a stand-in for a held-out part since
  none was at hand, against 115,969 other documents and 462M tokens of
  the same corpus, with no document in common: tokens of a vocabulary of
  16,384, about 3.3 bytes each, so a run of 13 spans less text than the
  source's and matches more easily. Share of documents at 30% or more of
  their distinct runs found in the others: 14.3% of all, 15.4% of 6,083
  encyclopedia entries, 0.5% of 601 research papers, 36.8% of 68
  government texts; 0.59% of all at 90% or more. The documents at 30% or
  more hold 4.9% of the tokens. The other documents are about two fifths
  of the corpus, so the shares are lower bounds. Counted once, at commit
  9d79fce73d.

## Open

- **How much of a corpus's own held-out part its training part still
  holds.** The count above used a stand-in. The same count on the
  held-out part itself, against the whole training part, says how
  exposed each score that reads it is. Whether the contained documents
  are copies or share only a template would be read from the most
  contained ones.
- **Whether the excess appears in a regime of few parameters for the
  text.** The source's model holds 37 tokens for each parameter. A model
  that reads thousands of tokens for each parameter has little room to
  memorize a passage seen once, so the excess should be small there; the
  hypothesis above predicts it grows as the tokens for each parameter
  fall. A measure trains one model at several sizes on one corpus and
  compares, at each size, the gap between its score on the held-out part
  and its score on a text written outside the corpus. A gap that widens
  with the size shows the excess.
- **Whether a change that adds memory gains more on a held-out part than
  on outside text.** A lookup table or more experts add the kind of
  capacity that memorizes. If the hypothesis holds, such a change gains
  more on the held-out part of the corpus than on a text from outside,
  and only the second gain is the model's.
