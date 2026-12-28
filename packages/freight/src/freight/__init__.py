"""The freight: runs a program on a snapshot of a depot and keeps what it
writes on the dock (docs/api/freight.md). It runs the code a request sends
in a sandbox, answers what the code asks, and leaves on the dock the files
the code wrote, a delivery note and a read log that says what the code read
of the depot. It knows nothing of what the code does. It is a service: it
answers the routes openapi.yaml describes, and reads the depot and the dock
over HTTP, by the description each gives of itself. freight_app is its
command and its HTTP server. Code outside the freight imports only
freight.api.

    api          a request's delivery key, worked out with no service at hand
    settings     what the settings name
    service      what the freight answers its callers
    requests     a request in canonical form, and its delivery key
    code         the code a request sends: its canonical form, its digest, its files written
    sandbox      where that code runs: no network, read-only inputs, bounded resources
    packages     the packages that code imports, installed for its program alone
    program      the program the code makes, started in the sandbox and talked to
    messages     the messages of that exchange on byte streams
    snapshot     the answers to the code's reads of its snapshot
    reads        the read log
    job          one request run, to the delivery note
    deliveries   the deliveries on the dock: notes, read logs, what an erasure does to one
    erasures     which deliveries the erasures a depot carried out reached
    jobs         the queue of the jobs asked for
    runner       what runs them, one at a time, each in a process of its own
    readers      the reads asked ahead, made side by side
    depot, dock  what the freight asks of the two services
    remote       a call to a service, made again while it does not answer
    peers        their descriptions and the clients made from them
    lines, lock  the lines printed for people; a lock between processes
"""
