"""Bits per byte on the depot's fixed texts: how well the model predicts
texts no corpus holds, the same for every model, so that two
pretrainings on different corpora compare. Between models of one corpus,
bits_per_byte on its held-out part stays the measure.

The set is the depot's fixed texts (data/eval-texts/depot/texts.jsonl,
through wpt.eval.fixed_texts): 810 texts, 16.6 MB, taken from the
public depot, PUBLIC_DEPOT, and refused there by its changes 32475 and
32476, so no snapshot of it from change CLEAN_FROM on holds them. They
are books (in 16 languages), encyclopedia articles, government texts,
research papers and code, English for three quarters of their tokens.

A model is not measured when it, or a start model before it, learned
plain text from a corpus that may hold them, as its provenance's data
section shows: a snapshot of the public depot older than change
CLEAN_FROM, or a corpus made before snapshots. A model that learned from
a snapshot of another depot is measured without a check: that depot's
changes say nothing of the public depot's refusals, so nothing tells
whether its corpus holds them.

Scores, each over the texts it is paired on, every text an item:

- bits_per_byte, its chance (log2 of the vocabulary's size per token)
  and its error from the spread between texts;
- the same for each language (the depot's language tag) and each domain,
  as diagnostics.

Bits per byte is counted as bits_per_byte counts it
(wpt.eval.held_out.counted_in_bits). A text, not a chunk of bytes, is
the item: the chunks of one long text are not independent, so an error
from them would come out too small.

Every text is read: 4.9 million tokens of a vocabulary of 16,384 entries
(measured with pocket-256x11's), about twice what bits_per_byte reads.
The error is not measured yet. A guess from the held-out text's chunks,
whose bits per byte vary by 0.58 for a 32M model, puts it near 0.07:
three encyclopedia texts hold 15% of the bytes, so the texts weigh as
about 80 texts of equal size. That is the error of the set as a sample
of its kinds of text; the paired gap between two models on the same
texts has a much smaller one.
"""

from wpt_model.provenance import data_section, lineage
from wpt.eval import NotMeasured
from wpt.eval.corpus import learned_plain
from wpt.eval.fixed_texts import Fixed, measured, rows

ACROSS_CORPORA = True  # its texts are the same for every model, whatever its corpus
ACROSS_VOCABULARIES = True  # bits per byte counts bytes, the same whatever the vocabulary

PUBLIC_DEPOT = "https://depot.workers-intelligence-commons.org"  # the depot the texts come from
CLEAN_FROM = 32476  # the public depot's first change whose snapshots hold none of the texts


def check_unread(provenance):
    """NotMeasured when the model of that provenance, or a start model before it, learned plain text from a
    corpus that may hold the texts: an older snapshot of the public depot, or a corpus made before snapshots (the
    module's docstring)."""
    for start, one in lineage(provenance):
        if not learned_plain(one):
            continue
        whose = "the model" if start is None else f"its start model {start['model']}"
        data = data_section(one)
        if "snapshot" not in data:
            raise NotMeasured(f"{whose} learned plain text from a corpus made before snapshots, which may hold the "
                              "depot's fixed texts")
        if data.get("depot") == PUBLIC_DEPOT and data["change"] < CLEAN_FROM:
            raise NotMeasured(f"{whose} learned plain text from a snapshot at change {data['change']} of "
                              f"{PUBLIC_DEPOT}, which may hold the depot's fixed texts: snapshots hold none of them "
                              f"from change {CLEAN_FROM} on")


def run(context):
    check_unread(context.provenance)
    fixed = [Fixed(one["id"], one["language"], one["domain"], one["text"]) for one in rows("depot", "texts.jsonl")]
    return measured(context, fixed, {"set": "depot"}, "domain")
