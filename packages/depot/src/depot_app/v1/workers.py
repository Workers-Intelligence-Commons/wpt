"""The processes that answer other services, so that a long read never
makes the web app wait.

The web app's process gives a worker the request and its connection, and
waits for the worker to say that it answered; the answer's bytes go from the
worker to the caller. Workers run at a lower priority than the web app.

One worker answers the listings, so a snapshot's order, which takes about 10
bytes a text and some time to make, is made and kept once (depot.api.keep).
READERS others answer the rest, each request going to the one that has the
fewest. A worker answers THREADS requests at a time, so callers slow to
read their answers do not hold it, and past WAITING requests in all, a
request is refused as unavailable at once.

A worker that dies closes the connections it was answering, and is started
again at the next request.
"""

import itertools
import multiprocessing
import os
import signal
import socket
import threading
from concurrent.futures import Future, ThreadPoolExecutor

from depot import api
from depot.lines import WARNING, say

from .routes import Asked, Problem
from .wire import refuse, respond

READERS = 4
THREADS = 16  # requests a worker answers at a time
WAITING = 256  # requests being answered or waiting for a worker, at most
PRIORITY = 5  # what the workers add to their niceness, where the system has one
PARTS = 64 << 20  # bytes of long texts' parts a reader keeps
LISTINGS = 1 << 30  # bytes of snapshots' orders the listing worker keeps, past the one asked last
LISTED = ("/listing", "/listing-size")  # what the paths of the requests of the listing worker end with


def _work(depot: str, parts: int, listings: int, requests):
    """A worker: each request the connection requests gives answered, until it closes."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches the web app, which ends its workers
    if hasattr(os, "nice"):
        os.nice(PRIORITY)
    api.keep(parts, listings)
    pool, telling = ThreadPoolExecutor(THREADS), threading.Lock()

    def one(number: int, connection: socket.socket, asked: Asked):
        done = (500, False)
        try:
            with connection:
                done = respond(depot, connection, asked)
        finally:
            with telling:
                requests.send((number, *done))
    while True:
        try:
            pool.submit(one, *requests.recv())
        except (EOFError, OSError):  # the web app ended: so do the answers under way
            os._exit(0)


class _Worker:
    """One worker process, started again when it died, and the requests it has."""

    def __init__(self, context, *settings):
        self._context, self._settings = context, settings
        self._lock = threading.Lock()
        self._numbers = itertools.count()
        self._process = self._requests = None
        self._asked: dict[int, Future] = {}

    def __len__(self) -> int:
        return len(self._asked)

    def start(self):
        with self._lock:
            self._started()

    def _started(self):
        if self._process is not None and self._process.is_alive():
            return
        self._requests, theirs = self._context.Pipe()
        self._process = self._context.Process(target=_work, args=(*self._settings, theirs), daemon=True)
        self._process.start()
        theirs.close()
        self._asked = {}
        threading.Thread(target=self._listen, args=(self._requests, self._asked), daemon=True).start()

    def _listen(self, requests, asked: dict[int, Future]):
        """Hand each answer's end to the thread that waits for it, until the process ends."""
        try:
            while True:
                number, status, keep = requests.recv()
                asked.pop(number).set_result((status, keep))
        except (EOFError, OSError):
            with self._lock:
                left = list(asked.values())
                asked.clear()
            for one in left:
                one.set_result((500, False))

    def answer(self, connection: socket.socket, asked: Asked) -> tuple[int, bool]:
        done = Future()
        with self._lock:
            self._started()
            number = next(self._numbers)
            self._asked[number] = done
            try:
                self._requests.send((number, connection, asked))
            except OSError:  # it died just now
                self._asked.pop(number, None)
                done.set_result((500, False))
        return done.result()

    def stop(self):
        with self._lock:
            if self._process is not None:
                self._process.kill()
                self._process.join()


class Workers:
    """The workers of the depot at that address."""

    def __init__(self, depot: str):
        context = multiprocessing.get_context("spawn")
        self._lister = _Worker(context, depot, PARTS, LISTINGS)
        self._readers = [_Worker(context, depot, PARTS, 0) for _ in range(READERS)]

    def start(self):
        """Start every worker now, rather than at its first request."""
        for one in (self._lister, *self._readers):
            one.start()

    def answer(self, connection: socket.socket, asked: Asked) -> tuple[int, bool]:
        """Have the request answered on its connection: (the answer's status,
        whether the connection can carry another request)."""
        if len(self._lister) + sum(map(len, self._readers)) >= WAITING:
            say(f"{WAITING} requests of other services wait already: {asked.method} {asked.path} is refused", WARNING)
            return refuse(connection, asked, Problem("unavailable", "too many requests at once: ask again later"))
        chosen = self._lister if asked.path.endswith(LISTED) else min(self._readers, key=len)
        return chosen.answer(connection, asked)

    def stop(self):
        for one in (self._lister, *self._readers):
            one.stop()
