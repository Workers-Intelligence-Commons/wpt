"""What the freight answers its callers (openapi.yaml), as functions of
values JSON can carry; freight_app.server gives each its route. It asks the
depot and the dock once, without trying again, so a caller learns at once
that one does not answer.

    Service(settings)
        health()                      {sandbox, depot, dock}: which of what a job needs answers
        resolve(request)              {key, snapshot} of a request
        create(request)               a job for the request
        job(id, wait), jobs(limit), cancel(id)
        deliveries(after, limit), delivery(key), reads(key, after, limit)
        check()                       the erasures since the last check applied
    Invalid, NotFound                 what a call refuses, beside Refused, freight.jobs' Busy, Ended and NoJob,
                                      SandboxUnavailable, and freight.remote's Unavailable and Problem
"""

import threading
import time
from collections import OrderedDict

from . import deliveries, erasures
from . import sandbox as sandboxes
from .depot import Depot
from .dock import Dock
from .job import Job, resolve
from .jobs import ENDED, Queue
from .reads import Log
from .remote import BRISK, Problem, Unavailable
from .requests import Refused, check_sent, delivery_key
from .settings import Settings

LOOK = 0.1  # seconds between two looks at a job a caller waits for
PROBED = 60.0  # seconds the answer of the sandbox's probe stands: each one starts a program
LOGS = 4  # read logs kept in memory for the pages that follow


class Invalid(ValueError):
    """What the caller sent is not what the API takes."""


class NotFound(LookupError):
    """The dock holds no such delivery."""


class Service:
    def __init__(self, settings: Settings):
        self.settings, self.queue = settings, Queue(settings.home)
        self.depot = Depot(settings.depot, timeout=BRISK)
        self.dock = Dock(settings.dock, settings.dock_token, timeout=BRISK)
        self.pages = deliveries.Pages(self.dock)
        self._checking = threading.Lock()  # one check at a time: two would write one note over the other
        self._probing = threading.Lock()
        self._probed: tuple[float, str | None, str] | None = None  # (when, what the probe said, why it failed)
        self._logs: OrderedDict[str, Log] = OrderedDict()  # {a log's sha256: the log}, the last asked last

    # The freight itself

    def _probe(self) -> str:
        """What the sandbox's probe says (freight.sandbox.check), asked again once PROBED seconds passed."""
        with self._probing:
            if self._probed is None or time.monotonic() - self._probed[0] > PROBED:
                try:
                    said, why = sandboxes.check(sandboxes.configured()), ""
                except sandboxes.SandboxUnavailable as error:
                    said, why = None, str(error)
                self._probed = (time.monotonic(), said, why)
            _, said, why = self._probed
        if said is None:
            raise sandboxes.SandboxUnavailable(why)
        return said

    def health(self) -> dict:
        def answers(ask) -> bool:
            try:
                return ask() in (None, "confined")
            except (Unavailable, Problem, sandboxes.SandboxUnavailable):
                return False
        return {"sandbox": answers(self._probe), "depot": answers(self.depot.health), "dock": answers(self.dock.health)}

    # Jobs

    def _asked(self, request) -> dict:
        """The request, once it is one the API takes and names the depot this freight reads."""
        try:
            check_sent(request)
        except (Refused, UnicodeEncodeError) as error:  # a lone surrogate has no UTF-8
            raise Invalid(str(error)) from None
        named = request["depot"].rstrip("/")
        known = {one.rstrip("/") for one in (self.settings.depot, self.settings.public_depot) if one}
        if named not in known and named != (name := self.depot.name()):
            raise Refused(f"this freight reads the depot {self.settings.public_depot or self.settings.depot} ({name}), "
                          f"not {request['depot']}")
        return request

    def resolve(self, request) -> dict:
        found = resolve(self._asked(request), self.depot)
        return {"key": delivery_key(found), "snapshot": found["snapshot"]}

    def create(self, request) -> dict:
        """The job of the request, done at once when the dock holds its delivery. The erasures carried out since the
        last check are applied first, so none is missed that reached the delivery or an input."""
        self._asked(request)
        self.check()
        planned = Job(request, self.depot, self.dock, self.queue.home / "work")  # plan() touches no folder
        key = planned.plan()
        if planned.known is not None:
            return self.queue.answered(planned.given, key, self.depot.address, self.dock.address, planned.known)
        self._probe()
        return self.queue.add(planned.given, key, self.depot.address, self.dock.address)

    def job(self, job: str, wait: float = 0) -> dict:
        until = time.monotonic() + wait
        while self.queue.phase(job) not in ENDED and time.monotonic() < until:
            time.sleep(LOOK)
        return self.queue.state(job)

    def jobs(self, limit: int) -> list[dict]:
        return self.queue.listed(limit)

    def cancel(self, job: str) -> dict:
        return self.queue.cancel(job)

    # Deliveries

    def deliveries(self, after: str | None, limit: int) -> dict:
        try:
            found, after = self.pages.page(after, limit)
        except ValueError as error:
            raise Invalid(f"after: {error}") from None
        return {"deliveries": found, "after": after}

    def delivery(self, key: str) -> dict:
        found = deliveries.of_key(self.dock, key)
        if found is None:
            raise NotFound(f"the dock holds no delivery {key}")
        return found

    def reads(self, key: str, after: str | None, limit: int) -> dict:
        if after is not None and not (after.isascii() and after.isdigit()):
            raise Invalid(f"after: not a place a page gave: {after!r}")
        log, start = self._log(self.delivery(key)), int(after or 0)
        found = log.page(start, limit)
        end = start + len(found)
        return {"reads": found, "after": str(end) if end < log.revisions() else None}

    def _log(self, note: dict) -> Log:
        """The delivery's read log, those asked last kept: the pages of one ask for it again and again."""
        name = (note.get("reads") or {}).get("sha256")
        found = self._logs.pop(name, None) or deliveries.log(self.dock, note)
        self._logs[name] = found
        while len(self._logs) > LOGS:
            self._logs.popitem(last=False)
        return found

    def check(self) -> dict:
        with self._checking:
            return erasures.check(self.queue, self.depot, self.dock)
