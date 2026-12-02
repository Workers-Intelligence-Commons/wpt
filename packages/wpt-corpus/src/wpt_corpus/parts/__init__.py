"""What a part of a job takes in a snapshot: WPT's rule, run inside the
job the freight runs (wpt_corpus.jobs).

    part       what one part sees of the snapshot, less what earlier parts of the job took
    shares     WPT's rule for what a part takes: shares, sizes, quotes
    balance    how much of each plain tag set a pool takes, so every tag comes near its target
    fill       how a pool fills its budget a text at a time
"""
