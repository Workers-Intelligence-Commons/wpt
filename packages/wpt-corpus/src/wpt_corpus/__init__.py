"""WPT's code for the freight: the jobs that make a corpus, its vocabulary
and its measure (jobs), each one program the freight runs on a snapshot
(docs/api/freight.md), sent as code in a request (code); the text file
format a corpus is delivered in (texts) and the token file format training
reads (shards).

    exchange   the job's end of its exchange with the freight
    parts      WPT's rule for what a part takes, and what one part sees of the snapshot
    writing    a corpus part's text files, tasks and items table, and the licenses and notices they name
    vocabulary, measure   a vocabulary learned from plain texts, and its bytes per token

tokens turns a corpus delivery's texts into token files where training
runs, kept in the dock's cache, each item through encoding. roles names
the parts of a corpus (held_out, pretrain, finetune) and the settings of
each job. corpora reads the corpora the depot built before the freight,
which the dock keeps under corpora/.
"""
