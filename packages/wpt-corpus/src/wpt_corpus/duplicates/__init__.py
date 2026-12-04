"""Near-duplicate paragraphs of plain texts: each paragraph's place and
signature (paragraphs), and the groups the signatures and the checked
pairs make (groups). The duplicates jobs (wpt_corpus.duplicates_job) run
them on a snapshot.

The delivery says where the copies are; it changes nothing, and chooses
no copy to keep. A paragraph is named by the text's id, the revision the
snapshot reads, the piece (None for a whole text) and its characters from
the start of that piece or text, as the noise job names a passage.
"""
