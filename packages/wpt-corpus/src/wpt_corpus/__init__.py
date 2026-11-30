"""WPT's code for the freight: the parts of a corpus (parts: what each
part takes, sent as code in a request, docs/api/freight.md), the programs
that write them (docs/api/preparation.md), the text file format a
corpus is delivered in (texts) and the token file format training reads
(shards).

    wpt-vocabulary  a vocabulary learned from plain texts (vocabulary.wpt_vocabulary)
    wpt-texts       the text files by kind and tasks.jsonl of a corpus (programs.wpt_texts)

tokens turns a corpus delivery's texts into token files where training
runs, kept in the dock's cache, each item through encoding; channel reads
and writes the messages of the exchange. roles
names the parts of a corpus (held_out, pretrain, finetune) and makes the
request of each.
corpora reads the corpora the depot built before the freight, which the
dock keeps under corpora/.
"""
