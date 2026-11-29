"""WPT's code for the freight: the parts of a corpus (parts: what each
part takes, sent as code in a request, docs/api/freight.md), the programs
that write them (docs/api/preparation.md), and the token file format
training reads (shards).

    wpt-vocabulary  a vocabulary learned from plain texts (vocabulary.wpt_vocabulary)
    wpt-tokens      the token files by kind and tasks.jsonl of a corpus (programs.wpt_tokens)
    wpt-count       the tokens a corpus would hold, writing nothing (programs.wpt_count)

encoding turns one item into its tokens, as both programs and an estimate
count them; channel reads and writes the messages of the exchange. roles
names the parts of a corpus (held_out, pretrain, finetune) and makes the
request of each.
corpora reads the corpora the depot built before the freight, which the
dock keeps under corpora/.
"""
