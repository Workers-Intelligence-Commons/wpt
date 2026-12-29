"""What WPT asks of the freight, over HTTP (peers/freight.yaml), and what it
reads of the deliveries the freight left on the dock.

    url(env_file, environ)       the address FREIGHT gives; the token beside it goes with every later call
    ready(freight)               its version when the freight can run jobs, else why not
    resolve(freight, request)    the request with its snapshot's change and digest, read from the depot
    request(freight, request)    ask for the work: its job (done at once when its delivery is on the dock)
    wait(freight, job)           the job once it ended
    jobs(freight)                every job queued or running, then the latest that ended
    check(freight)               apply the depot's erasures to the deliveries now: {mark, erasures, reached}
    key(request)                 the key of the request's delivery, worked out here: no service is asked
    code_digest(code)            the part of that key the code decides
    delivery(key, dock), deliveries_on(dock)
                                 the note of a delivery the dock holds, and every note

A delivery's note, and its files, are read from the dock: training on a
corpus needs no freight.
"""

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from wpt_utils.lines import WARNING, say

from . import dock as docks
from . import settings
from .errors import (Busy, FreightError, FreightSettingError, FreightUnavailable, FreightVersionError,
                     Refused)
from .peers.freight_client import AuthenticatedClient, Client, models
from .peers.freight_client.api.erasures import check_erasures
from .peers.freight_client.api.jobs import create_job, get_job, list_jobs, resolve_request
from .remote import Remote

__all__ = ["Busy", "FreightError", "FreightSettingError", "FreightUnavailable", "FreightVersionError", "Refused",
           "check", "code_digest", "deliveries_on", "delivery", "jobs", "key", "ready", "request", "resolve", "url",
           "wait"]

FORMAT = 2  # the version of what the freight makes of what the code does, in every delivery's key
WAIT = 60  # the most seconds the freight holds its answer until a job ends
PATIENCE = 600  # seconds a freight that stopped answering is asked again: it starts again and resumes its jobs
READERS = 16  # notes read at a time: each is a small read whose time is the dock's latency
ENDED = ("done", "refused", "failed", "cancelled")


class _NoToken(FreightError):
    """What a call that asks for work meets without a token the freight knows."""

    def __init__(self, said: str):
        super().__init__(f"{said}. The freight works only for a token it knows: put it in .env as FREIGHT_TOKEN, its "
                         "sha256 being in the file the freight's FREIGHT_TOKENS names")


def _to_do(kind: type[FreightError], what: str):
    """The error kind, which says what to do after what the freight says."""
    return lambda said: kind(f"{said}. {what}")


REFUSALS = {None: FreightError, "refused": Refused, "invalid": Refused, "busy": Busy, "unauthorized": _NoToken,
            "too_large": _to_do(Refused, "Send less with the request: fewer files of code, or smaller settings"),
            "queue_full": _to_do(FreightError, "Ask again once some of its jobs have ended"),
            "incompatible": _to_do(FreightError, "Whoever runs the freight settles it: it needs a depot and a dock of "
                                                 "the versions it was made for")}
_opened, _tokens = {}, {}
_lock = threading.Lock()


def _forget():
    global _lock
    _lock = threading.Lock()
    _opened.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget)


def url(env_file=settings.ENV_FILE, environ=None) -> str:
    """The freight's address, which FREIGHT gives in environ (default: the process's environment), else in
    env_file. FreightSettingError when neither gives one. Nothing is asked of the freight."""
    address = settings.address("FREIGHT", env_file, environ)
    token = settings.token("FREIGHT", env_file, environ)
    with _lock:
        if _tokens.get(address, token) != token:
            _opened.pop(address, None)
        _tokens[address] = token
    return address


def _remote(address: str) -> Remote:
    with _lock:
        if address not in _opened:
            token = _tokens.get(address)
            client = AuthenticatedClient(base_url=address, token=token) if token else Client(base_url=address)
            _opened[address] = Remote("freight", client, REFUSALS, FreightUnavailable, FreightVersionError,
                                       patience=PATIENCE)
        return _opened[address]


def ready(freight: str) -> str:
    """The version of the freight, when it can run jobs; FreightUnavailable says what is missing: the freight itself, its
    sandbox, its depot or its dock (which may answer with a version that freight does not know). FreightVersionError
    when it is not a freight this WPT was made for."""
    version, state = _remote(freight).health()
    missing = [name for name in ("sandbox", "depot", "dock") if not state[name]]
    if missing:
        said = {"sandbox": "does not work"}
        raise FreightUnavailable(f"the freight at {freight} answers, and cannot run a job: " + ", ".join(
            f"its {name} {said.get(name, 'does not answer, or has a version it does not know')}" for name in missing))
    return version


def _sent(request: dict) -> models.Request:
    """The request as the freight takes it: what it does not say is left out, never null."""
    said = {name: value for name, value in request.items() if value is not None}
    if "snapshot" in said:
        said["snapshot"] = {name: value for name, value in said["snapshot"].items() if value is not None}
    return models.Request.from_dict(said)


def resolve(freight: str, request: dict) -> dict:
    """The request with its snapshot {name, owner, change, digest} as the depot gives it: the one it names, else the
    depot's latest. Requests sent with that snapshot all read the same one."""
    found = _remote(freight).json(lambda: resolve_request._get_kwargs(body=_sent(request)))
    return {**request, "snapshot": found["snapshot"]}


def request(freight: str, request: dict) -> dict:
    """Ask for the work a request describes: its job. Refused for a request that cannot be met, which includes one
    whose delivery or one of whose inputs an erasure reached; Busy, which names the job, when the same work is
    queued or running."""
    return _remote(freight).json(lambda: create_job._get_kwargs(body=_sent(request)))


def wait(freight: str, job: str) -> dict:
    """The job once it ended."""
    while True:
        state = _remote(freight).json(lambda: get_job._get_kwargs(job=job, wait=WAIT))
        if state["state"] in ENDED:
            return state


def jobs(freight: str) -> list[dict]:
    return _remote(freight).json(list_jobs._get_kwargs)


def check(freight: str) -> dict:
    """Ask the freight to apply the erasures the depot carried out since its last check."""
    return _remote(freight).json(check_erasures._get_kwargs)


def _hash(value) -> str:
    """The SHA-256 of value as canonical JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def code_digest(code: dict) -> str:
    """The SHA-256 of a request's code: its files, its entry and the sha256 of its packages, which it counts only
    when it names some."""
    said = {"files": code["files"], "entry": code["entry"]}
    if code.get("packages"):
        said["packages"] = sorted({one["sha256"] for one in code["packages"]})
    return _hash(said)


def key(request: dict, code: str | None = None) -> str:
    """The key of the delivery of a request that says its snapshot's change and digest (docs/api/freight.md, "The
    delivery key"). code: the digest of its code, when it is not the one of the code it holds."""
    snapshot = request["snapshot"]
    return _hash({"code": code or code_digest(request["code"]), "settings": request.get("settings") or {},
                  "snapshot": {"change": snapshot["change"], "digest": snapshot["digest"]},
                  "inputs": request.get("inputs") or {}, "format": FORMAT})


def delivery(key: str, *, dock: str) -> dict | None:
    """The note of the delivery of that key, None when the dock holds none."""
    return docks.get_json(dock, f"deliveries/{key}/delivery.json")


def deliveries_on(*, dock: str) -> list[dict]:
    """The note of every delivery on the dock, the last made first. One the dock cannot give any more (its bytes
    changed, or it is larger than the records the dock takes) is left out, and said: the others stay usable."""
    def note(key: str) -> dict | None:
        try:
            return delivery(key, dock=dock)
        except docks.DockError as error:
            if error.code not in ("corrupt", "record_too_large"):
                raise
            say(f"delivery {key} is left out, its note cannot be read: {error}", WARNING)
            return None

    with ThreadPoolExecutor(READERS) as pool:
        notes = [one for one in pool.map(note, docks.folders(dock, "deliveries/")) if one is not None]
    return sorted(notes, key=lambda one: (one.get("made_at") or "", one["key"]), reverse=True)
