"""The freight: an executor tied to a depot. It reads a request, runs the
code each part of it sends in a sandbox on a snapshot of the depot, leaves
what that code writes on the dock with a delivery note, finds a delivery
again, and marks what an erasure reached (docs/api/freight.md).

It holds no rule on what a part takes or the form it is written in: a
part's selection and its preparation are code the request carries, which
the freight runs and answers (docs/api/preparation.md). It reads the depot
only through the depot's api module. Code outside the freight imports only
freight.api.

    api          what code outside the freight asks of it
    requests     a request in canonical form, and its delivery key
    code         the code a request sends: its canonical form, its digest, its files written
    sandbox      where that code runs: no network, read-only inputs, bounded resources
    exchange     a program of the request, started in the sandbox and talked to
    selecting    the freight's side of a part's selection
    messages     the messages of those exchanges on byte streams
    job          one request run, part after part, to the delivery note
    deliveries   the deliveries on the dock: notes, staleness, the cap
    erasures     what the erasures a depot carried out did to the deliveries
    corpora      the corpora under corpora/ the depot built before the freight
    jobs         the queue, one job at a time
"""
