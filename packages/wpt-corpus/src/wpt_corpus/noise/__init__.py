"""The noise of plain texts: the rules that find it (rules), each text
read by every rule (detect), and what was found added up by rule and tag
(summary). The purity job (wpt_corpus.purity_job) runs them on a slice of
a snapshot.

The delivery says where the noise is; it changes nothing. A passage is
named by the text's id, the revision the snapshot reads, the piece (None
for a whole text) and its characters from the start of that piece or text,
so a later change of content can cut the passages of the rules it chooses
from exactly the content they were found in.
"""
