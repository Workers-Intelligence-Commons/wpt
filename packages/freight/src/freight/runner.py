"""What runs the queue's jobs (docs/api/freight.md, "The queue"): one at a
time in the order they came, each in a process of its own that has the
whole machine.

One process at a time runs the queue of a home (the lock home/worker.lock);
another one waits for its turn. The runner takes the oldest queued job and
runs it in a spawned process, looking at the queue every POLL seconds: a
cancelled job's process is stopped. A job that runs when the runner stops
is stopped too, and resumes when a runner starts. Before a job runs, its
process applies the erasures carried out since the last check to the
deliveries (freight.erasures).

A job the depot or the dock did not answer goes back to the queue, and no
job runs until both answer again (Queue.give_up). A job that ended without
a delivery leaves nothing: its work folder is removed, and so are the files
it put under its delivery's files/ on the dock when the dock holds no note
of that key, so no file of a delivery stays that no note names and no
erasure could reach. A dock that does not answer then is asked again, before
any other job runs.

    Runner(settings).run(stop)   run the queue until stop, a threading.Event, is set
"""

import multiprocessing
import os
import shutil
import signal
import threading
import traceback
from multiprocessing.connection import wait

from . import deliveries, erasures, lock
from .depot import Depot
from .dock import Dock
from .job import Cancelled, Job
from .jobs import Queue
from .lines import ERROR, say
from .program import ProgramFailed
from .remote import BRISK, Problem, Unavailable
from .requests import Refused
from .sandbox import SandboxUnavailable
from .settings import Settings

POLL = 0.2  # seconds between two looks at the queue and at a running job
AGAIN = 2.0  # seconds between two looks at a depot or a dock that does not answer, or at a queue another runs


class Runner:
    """The runner of the queue in the home the settings name."""

    def __init__(self, settings: Settings):
        self.settings, self.queue = settings, Queue(settings.home)
        self.depot = Depot(settings.depot, timeout=BRISK)
        self.dock = Dock(settings.dock, settings.dock_token, timeout=BRISK)

    def run(self, stop: threading.Event):
        told = False
        while not stop.is_set():
            with lock.held(self.queue.home / "worker.lock") as mine:
                if mine:
                    self._run(stop)
                    return
            if not told:
                say("another process runs the queue of this home: this one waits for its turn")
                told = True
            stop.wait(AGAIN)

    def _run(self, stop: threading.Event):
        self.queue.take_up()
        silent = False  # whether the last job gave up on the depot or the dock
        while not stop.is_set():
            if not self._clean() or (silent and not self._answered()):
                stop.wait(AGAIN)
                continue
            silent = False
            row = self.queue.next()
            if row is None:
                stop.wait(POLL)
                continue
            say(f"job {row['id']}: delivery {row['key']}")
            process = multiprocessing.get_context("spawn").Process(target=_work, args=(self.settings, row["id"]))
            process.start()
            while process.is_alive():
                process.join(POLL)
                if stop.is_set() or self.queue.phase(row["id"]) == "cancelled":
                    process.kill()  # a job's process heeds no gentler signal
                    process.join()
            if stop.is_set():
                return  # the job stays running: the next runner takes it up
            self.queue.end(row["id"], "failed",
                           problem=f"the job's process ended before it answered (exit code {process.exitcode})")
            state = self.queue.state(row["id"])
            silent = state["state"] == "queued"
            say(f"job {row['id']}: {state['state']}" + (f", {state['problem']}" if state["problem"] else ""))

    def _answered(self) -> bool:
        try:
            self.depot.health()
            self.dock.health()
        except (Unavailable, Problem):
            return False
        return True

    def _clean(self) -> bool:
        """Remove what the jobs that ended without a delivery left: False when the dock does not answer, to try
        again. A dock that refuses is told of once, and its files stay."""
        for job, key in self.queue.leftovers():
            shutil.rmtree(self.queue.work_folder(key), ignore_errors=True)
            try:
                if deliveries.of_key(self.dock, key) is None:
                    deliveries.discard(self.dock, key)
            except Unavailable:
                return False
            except Problem as error:
                say(f"the files of the job {job} stay on the dock under {deliveries.folder_of(key)}/files/: {error}",
                    ERROR)
            self.queue.cleaned(job)
        return True


def _end_with_parent():
    """Stop this process when the runner's is gone, however it went, so no job runs beside the one that takes it up."""
    wait([multiprocessing.parent_process().sentinel])
    os._exit(1)


def _work(settings: Settings, job: str):
    """A job's process: the erasures the depot carried out since the last check applied to the dock's deliveries,
    the request run (freight.job.Job), resumed when the job ran before, then its answer or its failure written to
    the queue."""
    # a service manager and a terminal send their signals to every process of the service at once. The runner alone
    # decides what becomes of a job: ended by itself, it would pass for failed. The program inherits this
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    threading.Thread(target=_end_with_parent, daemon=True).start()
    queue = Queue(settings.home)
    state = queue.state(job)
    key, work = state["key"], queue.work_folder(state["key"])
    depot = Depot(settings.depot, settings.retry, folder=queue.home)
    dock = Dock(settings.dock, settings.dock_token, settings.retry)
    try:
        mark = erasures.check(queue, depot, dock)["mark"]
        found = Job(queue.request(job), depot, dock, work, resume=state["restarts"] > 0, since=mark,
                    may_deliver=lambda: queue.delivering(job)).run()
        if found["key"] != key:
            queue.end(job, "failed", problem=f"the request was queued for the delivery {key} and made "
                                             f"{found['key']}: the freight's FORMAT changed meanwhile")
        elif queue.end(job, "done", answer=found):
            shutil.rmtree(work, ignore_errors=True)
    except Cancelled:
        pass  # the queue says so already, and the runner removes what the job left
    except Unavailable as error:
        say(f"job {job} waits, and will resume where it is: {error}", ERROR)
        queue.give_up(job)
    except Refused as error:
        queue.end(job, "refused", problem=f"{type(error).__name__}: {error}")
    except (ProgramFailed, SandboxUnavailable) as error:
        queue.end(job, "failed", problem=f"{type(error).__name__}: {error}")
    except Exception as error:  # noqa: BLE001 every other failure fails the job, with its trace in the log
        say(traceback.format_exc(), ERROR)
        queue.end(job, "failed", problem=f"{type(error).__name__}: {error}")
    finally:
        depot.close()  # the reads asked ahead stop trying, so the process ends
        dock.close()
