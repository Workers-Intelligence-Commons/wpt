"""The routes other services ask the depot (openapi.yaml of the depot's
package), served at the address of its web app.

A caller far away may ask for a lot at once, so none of this work runs in
the process of the web app: that one reads a request, hands it with its
connection to a worker process, and the worker writes the answer to the
caller itself.

    routes.py    each route: its request checked, and its answer as JSON or as a stream of bytes
    wire.py      an answer written on a connection: compressed when the caller allows it, and cut short on a failure
    workers.py   the worker processes, and which one takes a request
"""
