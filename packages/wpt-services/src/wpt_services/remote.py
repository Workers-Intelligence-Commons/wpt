"""A call to a service over HTTP, made again while the service does not
answer.

A service does not answer when the connection fails, breaks or stays
silent, when an answer is cut short or cannot be read, and when the answer
says `unavailable` or is a proxy's 502, 503 or 504. The call is then made
again from its start, after a wait that grows from FIRST to LONGEST
seconds, for as long as the caller's patience since its first failure; then
the service's Unavailable is raised. Every call WPT makes can be made twice:
it reads, it puts the same bytes in the same place, or it carries the number
that tells the service it was already done.

Patience is none by default, so a command whose dock is not started says so
at once. A run that must outlive a dock's outage works inside patient(), and
even there a service that never answered this process is asked once.

Any other refusal is raised at once, as the error its code names.

    patient(seconds, say)           the calls of this process wait that long for a service that stopped answering
    patience()                      how long that is now
    Remote(name, client, refusals, unavailable, patience)
        call(request, read, ...)    what read makes of the answer to a request
        json(request)               the JSON of the answer
    whole(answer)                   Cut for an answer that does not say where it ends
"""

import contextlib
import json
import threading
import time
from collections.abc import Callable

import httpx2

from wpt_utils import lines

FIRST, LONGEST = 0.1, 10.0  # seconds before the second try, and at most between two
SILENT = (502, 503, 504)  # what a proxy answers for a service that does not
PIECE = 1 << 20  # bytes read or sent at once
# connecting is quick or fails; an answer to a file of many gigabytes comes once the service has put it in place
PATIENT = httpx2.Timeout(connect=10, read=600, write=120, pool=None)
BRISK = httpx2.Timeout(connect=5, read=30, write=30, pool=None)


class Cut(Exception):
    """An answer that ended early, or that cannot be read."""


class _Patience:
    """How long this process's calls wait now, the event that ends their waits, and what says that they wait."""

    def __init__(self):
        self.seconds, self.over, self.say = 0.0, threading.Event(), lines.say


_now = _Patience()


@contextlib.contextmanager
def patient(seconds: float, say=None):
    """For the with block, every call of this process to a service that answered it once before is made again for
    that many seconds while the service does not answer. say(text, level) prints that it waits, and that the
    service answers again; the block may set it later, on what it is given. When the block ends, the waits of its
    threads end too."""
    global _now
    before, _now = _now, _Patience()
    _now.seconds, _now.say = seconds, say or lines.say
    mine = _now
    try:
        yield mine
    finally:
        _now = before
        mine.over.set()


def patience() -> float:
    """The seconds this process's calls wait now for a service that stopped answering."""
    return _now.seconds


def whole(answer: httpx2.Response):
    """Checked before bytes nothing else tells the length of are read: an answer that ends with its connection
    passes for whole when it was cut short."""
    if "content-length" not in answer.headers and answer.headers.get("transfer-encoding", "").lower() != "chunked":
        raise Cut("nothing says where its answer ends, so one cut short would pass for whole")


def read_bytes(answer: httpx2.Response) -> bytes:
    whole(answer)
    return answer.read()


def read_json(answer: httpx2.Response):
    answer.read()
    try:
        return json.loads(answer.content)
    except ValueError:
        raise Cut("its answer is not the JSON it announced") from None


def nothing(answer: httpx2.Response):
    return None


class Remote:
    """The service called name, reached through a generated client. refusals: {code: the error raised for it}, with
    the error of every other code under None; unavailable: the one of a service that does not answer; patience:
    seconds a call is made again even outside patient()."""

    def __init__(self, name: str, client, refusals: dict, unavailable: type[Exception], patience: float = 0):
        self.name, self.refusals, self.unavailable, self.patience = name, refusals, unavailable, patience
        self._http = client.get_httpx_client()
        self.answered = False  # whether it ever answered this process
        self._silent = False  # whether it was said not to answer, and nothing since says that it does

    def call(self, request: Callable[[], dict], read: Callable[[httpx2.Response], object] = nothing,
             timeout: httpx2.Timeout = PATIENT, once: bool = False):
        """What read makes of the answer, open and not read yet, to the request (the arguments the generated client
        gives its HTTP client, made anew for each try). once: asked one time, whatever the patience is."""
        since, wait = None, FIRST
        while True:
            patience = _now
            try:
                with self._http.stream(**{**request(), "timeout": timeout}) as answer:
                    if not answer.is_success:
                        self._refused(answer)
                    found = read(answer)
                self._answers()
                return found
            except (httpx2.TransportError, httpx2.DecodingError, Cut) as error:
                why = f"{type(error).__name__}: {error}".rstrip(": ")
            now = time.monotonic()
            since = now if since is None else since
            seconds = max(self.patience, patience.seconds) if self.answered and not once else 0
            left = since + seconds - now
            if left > 0 and not self._silent:
                self._silent = True
                self._say(f"the {self.name} does not answer ({why}): asked again for up to {seconds:,.0f} s",
                          lines.WARNING)
            if left <= 0 or patience.over.wait(min(wait, left)):
                raise self.unavailable(f"the {self.name} at {self._http.base_url} does not answer: {why}")
            wait = min(2 * wait, LONGEST)

    def json(self, request: Callable[[], dict]):
        return self.call(request, read_json)

    def _answers(self):
        self.answered = True
        if self._silent:
            self._silent = False
            self._say(f"the {self.name} answers again", lines.INFO)

    def _say(self, text: str, level: str):
        try:
            _now.say(text, level)
        except Exception:  # a run's record that broke or closed meanwhile takes no line: a person still reads it
            lines.say(text, level)

    def _refused(self, answer: httpx2.Response):
        """Cut for an answer that stands for none, else the error its code names."""
        answer.read()
        try:
            said = json.loads(answer.content)
            code, detail = said["code"], said["detail"]
        except (ValueError, KeyError, TypeError):
            said, code, detail = {}, None, f"it answers {answer.status_code}"
        if code == "unavailable" or (code is None and answer.status_code in SILENT):
            raise Cut(detail)
        if code is None and answer.status_code == 404 and answer.request.method == "HEAD":
            code = "not_found"  # an answer to HEAD has no body to name its code
        self._answers()
        kind = self.refusals.get(code, self.refusals[None])
        error = kind(f"the {self.name} says {code}: {detail}" if code else f"the {self.name}: {detail}")
        error.code = code
        if "job" in said:
            error.job = said["job"]
        raise error
