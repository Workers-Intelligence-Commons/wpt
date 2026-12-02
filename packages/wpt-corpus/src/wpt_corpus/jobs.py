"""The jobs WPT sends the freight, each one program the freight runs on a
snapshot (docs/api/freight.md): the entry of a request's code is one of
CORPUS, VOCABULARY and MEASURE, a function that takes no argument and
talks to the freight on its standard input and output
(wpt_corpus.exchange).

    corpus       the parts of a corpus, one after the other, each written as texts (wpt_corpus.writing)
    vocabulary   a vocabulary learned from a sample of the plain texts (wpt_corpus.vocabulary)
    measure      the bytes per token of the vocabulary of the input `vocabulary`, on a sample of the plain texts

Each part, and the sample of a vocabulary or a measure, is chosen by WPT's
rule (wpt_corpus.parts.shares) from its settings: kinds, shares [{tag,
share}], alpha and bytes (None: no limit). A part leaves out every text an
earlier part of the same job took (wpt_corpus.parts.part).

The settings of each:

    corpus       {parts: [{name, kinds, shares, alpha, bytes, tokens}], shard_bytes}: tokens is the size in
                 tokens the bytes were reckoned from, which the job does not read; shard_bytes, the bytes of
                 content a text file holds (wpt_corpus.writing.SHARD_BYTES when none)
    vocabulary   {shares, alpha, bytes, vocab_size}
    measure      {shares, alpha, bytes}

What each answers with `done`, which the delivery note keeps as its
result:

    corpus       {parts: [what each part holds, in order (wpt_corpus.writing.PartWriter.finish)],
                 tables {licenses, notices}: the paths of those files}
    vocabulary   {sha256, size, tokenizer_version, bytes_per_token, measure, selection}
    measure      {sha256 (of the vocabulary file), bytes_per_token, texts, bytes, measured, selection}

The jobs keep no state of their own: what a part took stays in the job's
store, and the files they write go to the freight as they are made. So
the same answers make the same calls, which is how the freight resumes a
job.

Each job lives in a module of its own (wpt_corpus.corpus_job,
vocabulary_job, measure_job) that imports only what that job needs, so the
code a request sends for one, and its delivery key, covers that job's code
alone (wpt_corpus.code): a change to the corpus writer changes no
vocabulary's key.
"""

from .corpus_job import corpus_job
from .measure_job import INPUT, measure_job
from .vocabulary_job import vocabulary_job

CORPUS = "wpt_corpus.corpus_job:corpus"
VOCABULARY = "wpt_corpus.vocabulary_job:vocabulary"
MEASURE = "wpt_corpus.measure_job:measure"
__all__ = ["CORPUS", "INPUT", "MEASURE", "VOCABULARY", "corpus_job", "measure_job", "vocabulary_job"]
