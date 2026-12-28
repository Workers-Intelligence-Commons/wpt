"""Operations the tests queue as jobs. A job's process imports its
operation by name, from this folder, which conftest.py puts on the path."""

import time
from pathlib import Path

from depot import Declaration

ME = Declaration("Ada Lovelace", "ada@example.org", True)


def slow_once(depot, marker: str, *, progress, job):
    """A job that runs for a minute the first time and answers at once the next: how many times it started."""
    path = Path(marker)
    starts = int(path.read_text()) + 1 if path.exists() else 1
    path.write_text(str(starts))
    if starts == 1:
        time.sleep(60)
    return {"starts": starts}


def from_a_worker(depot, *, progress, job):
    """A job that starts a worker process of its own: the worker's exit code."""
    import multiprocessing
    worker = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(0,))
    worker.start()
    worker.join()
    return {"exit": worker.exitcode}


def answered(depot, *, progress):
    """A write that ends at once."""
    return {"done": True}


def written_once(depot, text: str, *, progress) -> dict:
    """A write job: the text admitted."""
    decision, texts, _ = depot.decide("admitted", f"id = '{text}'", ME)
    return {"texts": texts}
