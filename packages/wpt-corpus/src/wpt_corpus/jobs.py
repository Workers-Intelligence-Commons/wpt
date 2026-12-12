"""The jobs WPT sends the freight, each one program the freight runs on a
snapshot (docs/api/freight.md): the entry of a request's code is one of
CORPUS, VOCABULARY, MEASURE, PURITY and PURITY_GROUPS, a function that takes no argument and
talks to the freight on its standard input and output
(wpt_corpus.exchange).

    corpus       the parts of a corpus, one after the other, each written as texts (wpt_corpus.writing)
    vocabulary   a vocabulary learned from a sample of the plain texts (wpt_corpus.vocabulary)
    measure      the bytes per token of the vocabulary of the input `vocabulary`, on a sample of the plain texts
    purity       of the plain texts of a slice of the snapshot, the noise every rule finds, what each
                 repository's history says, and each paragraph that stays with its signature (wpt_corpus.purity_job)
    purity groups   what to remove from every text, from purity jobs' deliveries, its inputs: the patches of
                 the commits not kept, the passages the rules cut, and the near-duplicate paragraphs each group does
                 not keep (wpt_corpus.purity_groups_job)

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
    purity       {slice, run_words}: slice, [start, end], the part of the listing's keys read, [0, 1] when none;
                 run_words, about the words of each run a long block is cut into
    purity groups   none

What each answers with `done`, which the delivery note keeps as its
result:

    corpus       {parts: [what each part holds, in order (wpt_corpus.writing.PartWriter.finish)],
                 tables {licenses, notices}: the paths of those files}
    vocabulary   {sha256, size, tokenizer_version, bytes_per_token, measure, selection}
    measure      {sha256 (of the vocabulary file), bytes_per_token, texts, bytes, measured, selection}
    purity       {slice, texts, long_texts, characters, paragraphs, kept, items, rules, parameters}
    purity groups   {inputs, paragraphs, groups, parameters, threshold}

The jobs keep no state of their own: what a part took stays in the job's
store, and the files they write go to the freight as they are made. So
the same answers make the same calls, which is how the freight resumes a
job.

Each job lives in a module of its own (wpt_corpus.corpus_job,
vocabulary_job, measure_job, purity_job,
purity_groups_job) that imports only what that job needs, so the code
a request sends for one, and its delivery key, covers that job's code
alone (wpt_corpus.code): a change to the corpus writer changes no
vocabulary's key, and a change to how duplicates are grouped no slice's.
"""

from .corpus_job import corpus_job
from .measure_job import INPUT, measure_job
from .purity_groups_job import groups_job
from .purity_job import purity_job
from .vocabulary_job import vocabulary_job

CORPUS = "wpt_corpus.corpus_job:corpus"
VOCABULARY = "wpt_corpus.vocabulary_job:vocabulary"
MEASURE = "wpt_corpus.measure_job:measure"
PURITY = "wpt_corpus.purity_job:purity"
PURITY_GROUPS = "wpt_corpus.purity_groups_job:groups"
__all__ = ["CORPUS", "INPUT", "MEASURE", "PURITY", "PURITY_GROUPS", "VOCABULARY", "corpus_job", "groups_job",
           "measure_job", "purity_job", "vocabulary_job"]
