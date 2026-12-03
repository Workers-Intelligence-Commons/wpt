"""What code outside the freight asks of it (docs/api/freight.md, "The
calls"): queue a request, wait for its job, find a delivery and its read
log, work out a delivery's key, and apply the erasures a depot carried out.

Every function takes and gives only values JSON and byte streams can
carry: the freight's home as a path, the depot as its address and the dock
as its URL, each read from the settings when not given. None takes a
function, and none hands out a connection, a row object or a path into the
freight's own files, so each can become a route without its callers
changing.

    key(request), canonical(request)        the delivery key of a request, the request in the form the key covers
    resolve(request, ...)                   the request with its snapshot's change and digest, read from the depot
    sandbox()                               run a probe in the sandbox the settings name: what it said
    request(request, ...)                   queue a request: its job (done at once when its delivery is on the dock)
    wait(job, ...), work(...)               the job once it ended; the queue run until stopped
    job(job), jobs(), cancel(job)           a job's state, every job's, cancelling one
    delivery(key), deliveries_on()          a delivery's note, every note on the dock
    reads(key)                              a delivery's read log, entry after entry
    check(...)                              apply the erasures since the last check to the deliveries
    settings_home(home), settings_depot(depot), settings_dock(dock)   the home, the depot and the dock, given or
                                                                       from the settings
    Refused, Busy, Unsafe, NoJob, QueueError, SandboxUnavailable, SettingMissing   what a call refuses
"""

import os
import time
from collections.abc import Iterator

from wic_utils.env import read_env_file

from . import deliveries, erasures
from . import requests as requests_
from . import sandbox as sandboxes
from .job import Job, resolve as resolve_
from .jobs import ENDED, Busy, NoJob, Queue, QueueError, Unsafe
from .requests import Refused, delivery_key

ENV_FILE = ".env"
SandboxUnavailable = sandboxes.SandboxUnavailable
__all__ = ["Busy", "NoJob", "QueueError", "Refused", "SandboxUnavailable", "SettingMissing", "Unsafe", "cancel",
           "canonical", "check", "deliveries_on", "delivery", "job", "jobs", "key", "reads", "request", "resolve",
           "sandbox",
           "settings_depot", "settings_dock", "settings_home", "wait", "work"]


class SettingMissing(Exception):
    """A setting the freight needs is named nowhere."""


def _setting(given: str | None, name: str) -> str:
    """given, else the setting name from the environment, else from the .env file of the working folder.
    SettingMissing when it is named nowhere."""
    found = given or os.environ.get(name) or read_env_file(ENV_FILE).get(name)
    if not found:
        raise SettingMissing(f"{name} is not set: put it in the environment or in .env")
    return found


def settings_home(home: str | None) -> str:
    """The freight's home: home, else FREIGHT_HOME."""
    return _setting(home, "FREIGHT_HOME")


def settings_depot(depot: str | None) -> str:
    """The address of the depot the freight reads: depot, else DEPOT."""
    return _setting(depot, "DEPOT")


def settings_dock(dock: str | None) -> str:
    """The dock's URL: dock, else DOCK."""
    return _setting(dock, "DOCK")


def key(request: dict) -> str:
    """The delivery key of request (freight.requests.delivery_key), worked out from the request alone. Refused for a
    request that cannot run, and for one that does not say its snapshot's change and digest (resolve)."""
    return delivery_key(request)


def resolve(request: dict, *, depot: str | None = None) -> dict:
    """The request as given, its snapshot {name, owner, change, digest} as the depot gives it: the one it names by
    its name, else the depot's latest (docs/api/freight.md, "A request"). Its key can then be worked out, and every
    request sent with that snapshot reads the same one. Refused for a request that cannot run or whose change and
    digest are not the snapshot's; the depot's NotFound for a snapshot it does not hold."""
    return resolve_(request, settings_depot(depot))


def canonical(request: dict) -> dict:
    """The request in the form its delivery key covers, its code checked (freight.requests.canonical). Refused for
    a request that cannot run."""
    return requests_.canonical(request)


def sandbox() -> str:
    """Run a probe in the sandbox the settings name (freight.sandbox.configured): what it said, "confined" when it
    reached no network and saw no file of the machine it was not handed. SandboxUnavailable when it cannot run a
    program or does not confine it."""
    return sandboxes.check(sandboxes.configured())


def request(request: dict, *, home: str | None = None, depot: str | None = None, dock: str | None = None) -> dict:
    """Queue request (docs/api/freight.md, "A request"): its job's state. The erasures carried out since the last
    check are applied first (check). The request is checked, its snapshot against the depot and its inputs against
    the dock; a snapshot named by its name alone, or not at all, is resolved (resolve), and the job keeps the
    request resolved. A request whose delivery the dock holds is a job done at once, its answer that delivery's
    note.
    Refused for a request that cannot be met, which includes one whose delivery or one of whose inputs an erasure
    reached; Busy when its key has a job queued or running; Unsafe for a home or a queue another user owns or may
    write."""
    home, depot, dock = settings_home(home), settings_depot(depot), settings_dock(dock)
    queue = Queue(home)
    erasures.check(queue, depot, dock)
    planned = Job(request, depot, dock, queue.home / "work")  # plan() reads the depot and the dock, and no folder
    found = planned.plan()
    if planned.known is not None:
        return queue.answered(planned.given, found, depot, dock, planned.known)
    return queue.add(planned.given, found, depot, dock)


def wait(job: str, *, home: str | None = None, seconds: float | None = None) -> dict:
    """The state of the job once it ended, or after seconds (None: no limit), which a job this process runs is
    never stopped for: while no other process runs the queue, this one runs it, the jobs queued before first."""
    queue = Queue(settings_home(home))
    deadline = None if seconds is None else time.monotonic() + seconds

    def ended() -> bool:
        return queue.state(job)["state"] in ENDED

    def over() -> bool:
        return ended() or (deadline is not None and time.monotonic() >= deadline)
    while not over():
        if not queue.run(until=over, stop=ended):
            time.sleep(0.2)
    return queue.state(job)


def work(*, home: str | None = None, seconds: float | None = None) -> bool:
    """Run the queue until the process is stopped, or for seconds (None: no limit; a job running then resumes when
    the queue runs again): False when another process runs it."""
    deadline = None if seconds is None else time.monotonic() + seconds
    return Queue(settings_home(home)).run(stop=lambda: deadline is not None and time.monotonic() >= deadline)


def job(job: str, *, home: str | None = None) -> dict:
    """The state of the job: {id, key, request, state, answer, problem, created, started, ended, restarts}. NoJob
    for a job the queue does not hold."""
    return Queue(settings_home(home)).state(job)


def jobs(*, home: str | None = None, limit: int = 100) -> list[dict]:
    """Every job queued or running, in the order they run, then the limit latest that ended."""
    return Queue(settings_home(home)).listed(limit)


def cancel(job: str, *, home: str | None = None) -> dict:
    """Cancel a queued or running job: its state as it was. NoJob for a job the queue does not hold, QueueError for
    one that ended."""
    return Queue(settings_home(home)).cancel(job)


def delivery(key: str, *, dock: str | None = None) -> dict | None:
    """The note of the delivery of that key, None when the dock holds none."""
    return deliveries.of_key(settings_dock(dock), key)


def deliveries_on(*, dock: str | None = None) -> list[dict]:
    """The note of every delivery on the dock, the last made first."""
    return deliveries.notes(settings_dock(dock))


def reads(key: str, *, dock: str | None = None) -> Iterator[dict]:
    """The read log of the delivery of that key, entry after entry: {depot, id, revision, flags (the names of the
    flags set), credited (whether its content was read, which credits it)}. Refused for a delivery the dock does
    not hold, or one without a read log."""
    dock = settings_dock(dock)
    note = deliveries.of_key(dock, key)
    if note is None:
        raise Refused(f"the dock holds no delivery {key}")
    return deliveries.log(dock, note).entries()


def check(*, home: str | None = None, depot: str | None = None, dock: str | None = None) -> dict:
    """Ask the depot which erasures it carried out since the mark the freight saw last there, delete the files of
    every delivery whose read log read the content of a text one reached and write the erasure into its note:
    {mark (the depot's mark now), erasures (their ids), reached (the keys of the deliveries they reached)}."""
    home, depot, dock = settings_home(home), settings_depot(depot), settings_dock(dock)
    return erasures.check(Queue(home), depot, dock)
