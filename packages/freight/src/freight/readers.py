"""The freight's readers: the depot's reads of the content calls
(freight.snapshot.fetch), made ahead of their answers on processes of
their own, so a program that sends several questions before it reads the
answers gets them read in parallel (docs/api/freight.md, "Reading the
snapshot").

A read decodes and encodes UTF-8 under Python's global lock, so threads
of one process read about as fast as one; processes read side by side,
each with its own connection to the depot. One reader reads on the
calling thread, as a freight without readers does.

The count is the setting FREIGHT_READERS, else READERS, never past the
share of the cores a job may use; the program's threads leave room for
them (freight.job.threads).

    Readers(source, count)   the readers of the depot at the address source
        read(call, args)     a Future of fetch(source, call, args)
        close()              stop them, the reads not begun dropped
    count(most)              how many readers the settings name, most at most
"""

import multiprocessing
import os
from concurrent.futures import Future, ProcessPoolExecutor

from .snapshot import fetch

READERS = 4  # the readers when the settings name none


def count(most: int, environ=None) -> int:
    """How many readers the settings name, most at most: FREIGHT_READERS from the environment, else from the
    settings file of the working folder, else READERS. ValueError for one that is no whole number of at least 1."""
    from wic_utils.env import read_env_file

    environ = os.environ if environ is None else environ
    named = environ.get("FREIGHT_READERS") or read_env_file(".env").get("FREIGHT_READERS")
    if named is None:
        return max(1, min(READERS, most))
    if not named.isdigit() or int(named) < 1:
        raise ValueError(f"FREIGHT_READERS is a whole number of at least 1: {named!r}")
    return max(1, min(int(named), most))


class Readers:
    """count readers of the depot at the address source, each a process started as it is first needed (spawned:
    alike on every system); one reads on the calling thread."""

    def __init__(self, source: str, count: int):
        self.source, self.count = source, max(1, count)
        self._pool = None if self.count == 1 else ProcessPoolExecutor(
            self.count, mp_context=multiprocessing.get_context("spawn"))

    def read(self, call: str, asked: list) -> Future:
        """A Future of fetch(source, call, asked): done already with one reader, its error held when it fails."""
        if self._pool is not None:
            return self._pool.submit(fetch, self.source, call, asked)
        found = Future()
        try:
            found.set_result(fetch(self.source, call, asked))
        except Exception as error:  # noqa: BLE001 the error is the read's, given at its turn
            found.set_exception(error)
        return found

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
