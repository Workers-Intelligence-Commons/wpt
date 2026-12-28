"""The freight's readers: the depot's reads of the content calls
(freight.snapshot.fetch), made ahead of their answers side by side, so a
program that sends several questions before it reads the answers waits for
the depot once, not once for each (docs/api/freight.md, "Reading the
snapshot"). Each is a thread: a read is the depot's work and the network's.
One reader reads on the calling thread, as a freight without readers does.

The count is the setting FREIGHT_READERS, else READERS, never past the
share of the cores a job may use; the program's threads leave room for
them (freight.job.threads).

    Readers(depot, count)    the readers of a depot (freight.depot.Depot)
        read(call, args)     a Future of fetch(depot, call, args)
        close()              stop them, the reads not begun dropped
    count(most)              how many readers the settings name, most at most
"""

from concurrent.futures import Future, ThreadPoolExecutor

from .depot import Depot
from .settings import whole
from .snapshot import fetch

READERS = 4  # the readers when the settings name none


def count(most: int, environ=None) -> int:
    """How many readers the settings name, most at most: FREIGHT_READERS from the environment, else from the
    settings file of the working folder, else READERS. SettingWrong for one that is no whole number of at least 1."""
    return max(1, min(whole("FREIGHT_READERS", environ) or READERS, most))


class Readers:
    """count readers of the depot; one reads on the calling thread."""

    def __init__(self, depot: Depot, count: int):
        self.depot, self.count = depot, max(1, count)
        self._pool = None if self.count == 1 else ThreadPoolExecutor(self.count, "reader")

    def read(self, call: str, asked: list) -> Future:
        """A Future of fetch(depot, call, asked): done already with one reader, its error held when it fails."""
        if self._pool is not None:
            return self._pool.submit(fetch, self.depot, call, asked)
        found = Future()
        try:
            found.set_result(fetch(self.depot, call, asked))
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
