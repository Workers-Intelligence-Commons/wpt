"""WPT's code for the freight: the jobs that make a corpus, its vocabulary
and its measure, and the jobs that find what to remove from the plain
texts, their noise, the patches of a repository's history and their
near-duplicate paragraphs (jobs), each one program the freight runs on a snapshot
(docs/api/freight.md), sent as code in a request (code); the text file
format a corpus is delivered in (texts) and the token file format training
reads (shards).

    corpus_job, vocabulary_job, measure_job, purity_job, purity_groups_job   each job's entry, in a module of its
               own
    slices     a slice of a snapshot's plain texts read, and the work on them spread over worker processes
    sampling   the sample of plain texts the vocabulary and measure jobs read
    exchange   the job's end of its exchange with the freight
    parts      WPT's rule for what a part takes, and what one part sees of the snapshot
    writing    a corpus part's text files, tasks and items table, and the licenses and notices they name
    vocabulary, measure   a vocabulary learned from plain texts, and its bytes per token
    noise      the rules that find noise in a plain text, and what they found added up
    duplicates   the paragraphs of a plain text, their signatures, and the groups of near-duplicates they make

tokens turns a corpus delivery's texts into token files where training
runs, kept in the dock's cache, each item through encoding. roles names
the parts of a corpus (held_out, pretrain, finetune) and the settings of
each job. corpora reads the corpora the depot built before the freight,
which the dock keeps under corpora/.
"""
