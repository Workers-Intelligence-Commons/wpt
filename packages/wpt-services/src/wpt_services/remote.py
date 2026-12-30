"""A call to a service over HTTP, made again while the service does not
answer.

A service does not answer when the connection fails, breaks or stays
silent, when an answer is cut short or cannot be read, and when the answer
carries a code that says to come back later (Remote's passing) or is a
proxy's 502, 503 or 504. The call is then made again from its start, after a
wait that grows from FIRST to LONGEST seconds, for as long as the caller's
patience since the silence began, whichever call met it first; then the
service's Unavailable is raised. Every call WPT makes can be made twice: it
reads, it puts the same bytes in the same place, or it carries the number
that tells the service it was already done.

Before the first call, and again after every silence, the service's version
is compared with the one of the description this WPT was made from: one that
does not suit is refused, and nothing else is asked of it. An answer that
came over a new connection may come from another process at the same
address, so the version is asked again before that answer is used.

Patience is none by default, so a command whose dock is not started says so
at once. A run that must outlive a dock's outage works inside patient(), and
even there a service that never answered this process is asked once.

Any other refusal is raised at once, as the error its code names.

    patient(seconds, say)           the calls of this process wait that long for a service that stopped answering
    patience()                      how long that is now
    stop_waiting(), stopped()       nothing waits any more, before the block ends; whether that was asked
    Remote(name, client, refusals, unavailable, wrong_version, passing, patience)
        health()                    (its version, checked; what the service says of itself)
        call(request, read, ...)    what read makes of the answer to a request
        json(request)               the JSON of the answer
    whole(answer)                   Cut for an answer that does not say where it ends
"""

import contextlib
import json
import re
import threading
import time
from collections.abc import Callable
from importlib.resources import files

import httpx2

from wpt_utils import lines

FIRST, LONGEST = 0.1, 10.0  # seconds before the second try, and at most between two
SILENT = (502, 503, 504)  # what a proxy answers for a service that does not
PIECE = 1 << 20  # bytes read or sent at once
# connecting is quick or fails; an answer to a file of many gigabytes comes once the service has put it in place
PATIENT = httpx2.Timeout(connect=10, read=600, write=120, pool=None)
BRISK = httpx2.Timeout(connect=5, read=30, write=30, pool=None)
LAST = httpx2.Timeout(5, pool=None)  # the one try a call makes once nothing waits any more (stop_waiting)
HEALTH = {"method": "get", "url": "/v1/health"}  # the same in every service


class Cut(Exception):
    """An answer that ended early, that cannot be read, or that says to come back later: after seconds at least."""

    def __init__(self, said: str, after: float = 0):
        super().__init__(said)
        self.after = after


def made_from(name: str) -> str:
    """The version of the service this WPT was made for: the one its copy of the service's description gives."""
    description = (files(__package__) / "peers" / f"{name}.yaml").read_text("utf-8")
    return re.search(r"^  version: \"?([0-9.]+)\"?$", description, re.MULTILINE)[1]


def suits(version: str | None, made: str) -> bool:
    """Whether a service of that version does what the description of the version made says: below 1.0 their first
    two numbers are the same, from 1.0 on the first."""
    if version is None or not re.fullmatch(r"[0-9]+(\.[0-9]+)+", version):
        return False
    found, wanted = version.split("."), made.split(".")
    count = 2 if wanted[0] == "0" else 1
    return found[:count] == wanted[:count]


class _Patience:
    """How long this process's calls wait now, the event that ends their waits, and what says that they wait."""

    def __init__(self):
        self.seconds, self.over, self.say = 0.0, threading.Event(), lines.say
        self.began, self.stopped = time.monotonic(), False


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


def stop_waiting():
    """No call of the block of patient() that runs now waits any more: those that wait give up, and each later one
    asks once, briefly, until one of them finds the service silent. A signal's handler may call it: the event is set
    by another thread, as the one the signal interrupted may hold its lock."""
    _now.stopped = True
    threading.Thread(target=_now.over.set, daemon=True).start()


def stopped() -> bool:
    """Whether stop_waiting() was called in the block of patient() that runs now."""
    return _now.stopped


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
    the error of every other code under None; unavailable: the one of a service that does not answer; wrong_version:
    the one of a service this WPT was not made for; passing: the codes that say to come back later; patience: seconds
    a call is made again even outside patient()."""

    def __init__(self, name: str, client, refusals: dict, unavailable: type[Exception], wrong_version: type[Exception],
                 passing=("unavailable",), patience: float = 0):
        self.name, self.refusals, self.unavailable, self.patience = name, refusals, unavailable, patience
        self.wrong_version, self.passing, self.made = wrong_version, passing, made_from(name)
        self._http = client.get_httpx_client()
        self.answered = False  # whether it ever answered this process
        self._known = False  # whether its version was checked since it last began to answer
        self._since = None  # when it began not to answer, None while it does
        self._said = False  # whether that was said

    def call(self, request: Callable[[], dict], read: Callable[[httpx2.Response], object] = nothing,
             timeout: httpx2.Timeout = PATIENT, once: bool = False):
        """What read makes of the answer, open and not read yet, to the request (the arguments the generated client
        gives its HTTP client, made anew for each try). once: asked one time, whatever the patience is."""
        def asked(brief):
            if not self._known:
                self._ask(HEALTH, self._version, brief or BRISK)
            opened = []
            found = self._ask(request(), read, brief or timeout, opened)
            if opened:
                self._ask(HEALTH, self._version, brief or BRISK)
            return found
        return self._insist(asked, once)

    def health(self) -> tuple[str, dict | None]:
        """(The service's version, checked; what it says of itself, None when it only says that it answers)."""
        return self._insist(lambda brief: self._ask(HEALTH, self._version, brief or BRISK), False)

    def _insist(self, asked: Callable, once: bool):
        """What asked(the timeout that replaces its own, or None) gives, made again while the service does not
        answer."""
        wait = FIRST
        while True:
            patience = _now
            ended = patience.stopped
            if ended and self._said:
                raise self.unavailable(f"the {self.name} at {self._http.base_url} does not answer, and nothing waits "
                                       "for it any more")
            try:
                found = asked(LAST if ended else None)
                self._answers()
                return found
            except (httpx2.TransportError, httpx2.DecodingError, Cut) as error:
                why = f"{type(error).__name__}: {error}".rstrip(": ")
                wait = max(wait, min(getattr(error, "after", 0), LONGEST))
            now = time.monotonic()
            self._known = False  # what answers next may be another version of it
            self._since = now if self._since is None else self._since
            seconds = max(self.patience, patience.seconds) if self.answered and not once else 0
            left = max(self._since, patience.began) + seconds - now
            if not self._said and (left > 0 or ended):
                self._said = True
                self._say(f"the {self.name} does not answer ({why})"
                          + ("" if ended else f": asked again for up to {left:,.0f} s"), lines.WARNING)
            if left <= 0 or patience.over.wait(min(wait, left)):
                raise self.unavailable(f"the {self.name} at {self._http.base_url} does not answer: {why}")
            wait = min(2 * wait, LONGEST)

    def _ask(self, request: dict, read: Callable, timeout: httpx2.Timeout, opened: list | None = None):
        """What read makes of the answer to request. opened, when given, gets an item when the request opened a new
        connection."""
        def traced(event, info):
            if event.endswith("connect_tcp.complete"):
                opened.append(event)

        extensions = {} if opened is None else {"extensions": {"trace": traced}}
        with self._http.stream(**{**request, "timeout": timeout, **extensions}) as answer:
            if not answer.is_success:
                self._refused(answer)
            return read(answer)

    def _version(self, answer: httpx2.Response):
        found = answer.headers.get("service-version")
        if not suits(found, self.made):
            self._answers()
            says = f"its version is {found}" if found else "no version"
            raise self.wrong_version(
                f"the {self.name} at {self._http.base_url} says {says}, and this WPT was made for {self.made}: start "
                f"the one this WPT installs in its place (`uv run {self.name} serve` in its checkout), or install the "
                "WPT made for that one")
        self._known = True
        return found, None if answer.status_code == 204 else read_json(answer)

    def json(self, request: Callable[[], dict]):
        return self.call(request, read_json)

    def _answers(self):
        self.answered = True
        self._since = None
        if self._said:
            self._said = False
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
        if code in self.passing or (code is None and answer.status_code in SILENT):
            after = answer.headers.get("retry-after", "")
            raise Cut(f"{code}: {detail}" if code else detail, int(after) if after.isdecimal() else 0)
        if code is None and answer.status_code == 404 and answer.request.method == "HEAD":
            code = "not_found"  # an answer to HEAD has no body to name its code
        self._answers()
        kind = self.refusals.get(code, self.refusals[None])
        error = kind(f"the {self.name} says {code}: {detail}" if code else f"the {self.name}: {detail}")
        error.code = code
        if "job" in said:
            error.job = said["job"]
        raise error
