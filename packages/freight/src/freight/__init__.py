"""The freight: runs a program on a snapshot of a depot and keeps what it
writes on the dock (docs/api/freight.md). It runs the code a request sends
in a sandbox, answers what the code asks, and leaves on the dock the files
the code wrote, a delivery note and a read log that says what the code read
of the depot. It knows nothing of what the code does. It reads the depot
only through the depot's api module and the dock only through the dock's.
Code outside the freight imports only freight.api.

    api          what code outside the freight asks of it
    requests     a request in canonical form, and its delivery key
    code         the code a request sends: its canonical form, its digest, its files written
    sandbox      where that code runs: no network, read-only inputs, bounded resources
    program      the program the code makes, started in the sandbox and talked to
    messages     the messages of that exchange on byte streams
    snapshot     the answers to the code's reads of its snapshot
    reads        the read log
    job          one request run, to the delivery note
    deliveries   the deliveries on the dock: notes, read logs, what an erasure does to one
    erasures     which deliveries the erasures a depot carried out reached
    jobs         the queue, one job at a time
"""
