"""Near-duplicate paragraphs of plain texts: each paragraph's place and
signature (paragraphs), and the groups the signatures and the checked
pairs make (groups). The purity jobs (wpt_corpus.purity_job,
purity_groups_job) run them on a snapshot.

The groups say where the copies are; they change nothing, and choose no
copy to keep: the purity groups job chooses it. A paragraph is named by the text's id, the revision the
snapshot reads, the piece (None for a whole text) and its characters from
the start of that piece or text, as the noise job names a passage.
"""
