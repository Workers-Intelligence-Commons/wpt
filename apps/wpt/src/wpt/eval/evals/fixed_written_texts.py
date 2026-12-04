"""Bits per byte on the written fixed texts: how well the model predicts
texts written by hand for this measure, outside every corpus, the same
for every model, so that two pretrainings on different corpora compare.
Between models of one corpus, bits_per_byte on its held-out part stays
the measure.

The set is the written fixed texts (data/eval-texts/written/<language>.jsonl,
through wpt.eval.fixed_texts): 707 texts, 4.2 MB, in French and English
(a fifth of the bytes each), Spanish, German, Chinese, Korean, Japanese,
Portuguese and Arabic, each of eight kinds (encyclopedic, explanation,
story, letter, essay, practical, dialogue, code), most between 2 and 20
KiB.

Scores, each over the texts it is paired on, every text an item:

- bits_per_byte, its chance (log2 of the vocabulary's size per token)
  and its error from the spread between texts;
- the same for each language (the code its file is named by) and each
  kind, as diagnostics.

Bits per byte is counted as bits_per_byte counts it
(wpt.eval.held_out.counted_in_bits). A text, not a chunk of bytes, is
the item: the chunks of one long text are not independent, so an error
from them would come out too small.

Every text is read: 1.5 million tokens of a vocabulary of 16,384 entries
(measured with pocket-256x11's). The error is not measured yet. A guess
from the held-out text's chunks, whose bits per byte vary by 0.58 for a
32M model, puts it near 0.025: the texts weigh as about 520 texts of
equal size. That is the error of the set as a sample of its kinds of
text; the paired gap between two models on the same texts has a much
smaller one.
"""

from wpt.eval.fixed_texts import Fixed, measured, rows

ACROSS_CORPORA = True  # its texts are the same for every model, whatever its corpus
ACROSS_VOCABULARIES = True  # bits per byte counts bytes, the same whatever the vocabulary


def run(context):
    fixed = [Fixed(one["id"], one["file"].removesuffix(".jsonl"), one["kind"], one["text"]) for one in rows("written")]
    return measured(context, fixed, {"set": "written"}, "kind")
