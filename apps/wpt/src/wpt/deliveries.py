"""A request WPT sends the freight, and the delivery it made or makes.

A request's delivery key covers everything it sends, the wheels it names
included. So the same job on the same snapshot has another key once uv.lock
takes a newer numpy, once the tokenizer is built again or once the freight
runs on another kind of machine, and a delivery made before requests named
wheels at all has another key too. None of that changes what the job writes.
A delivery is therefore found in two ways, in order:

1. by the key of the request as this checkout sends it;
2. among the dock's deliveries, by what decides what the job writes: the
   same snapshot (its change and digest), settings and inputs, and the same
   job (wpt_corpus.code.same_job, on the code the delivery keeps beside its
   files).

Only a request neither finds is sent. Every request here is {depot,
snapshot, code: {files, entry}, settings, inputs}; its wheels are added when
its key is worked out or when it is sent (wpt.wheels).

    key(request, dock)                 the key this checkout sends the request under, None when that is not known yet
    find(request, dock, notes)         the note of its delivery, None when the dock holds none
    ask(request, what, dock, freight)  its delivery's note, the job run to its end when there was none
    before_contract(note)              whether a delivery was made before the freight's current contract
    reached(note)                      the ids of the erasures that reached a delivery, whose files are deleted
"""

import functools
import json

from wpt_corpus.code import imported, same_job
from wpt_services import dock as dock_api
from wpt_services import freight as api
from wpt_utils.lines import say
from wpt_utils.programs import repository

from . import wheels


class Unanswered(Exception):
    """The freight did not deliver what was asked: the reason."""


def before_contract(note: dict) -> bool:
    """Whether a delivery was made before the freight's current contract: its note has no read log, and its
    `erasures` and `parts` mean what the freight of then wrote there (docs/api/freight.md, "A delivery on the
    dock")."""
    return not isinstance(note.get("reads"), dict)


def reached(note: dict) -> list[str]:
    """The ids of the erasures that reached a delivery, whose files the freight deleted ([]: none). A delivery made
    before the contract (before_contract) was reached when its note is marked `stale` or `deleted`: the ids of the
    erasures that mark names, else the mark's name; its `erasures` were those carried out before it was made."""
    if before_contract(note):
        return [str(one) for mark in ("stale", "deleted") if mark in note
                for one in ((note[mark] or {}).get("erasures") if isinstance(note[mark], dict) else None) or [mark]]
    return [one["id"] for one in note.get("erasures") or []]


def _with(request: dict, packages: list[dict]) -> dict:
    return {**request, "code": {**request["code"], "packages": packages}}


def key(request: dict, dock: str) -> str | None:
    packages = wheels.named(imported(request["code"]), dock)
    return None if packages is None else api.key(_with(request, packages))


@functools.lru_cache(maxsize=256)
def _code_of(dock: str, key: str, sha256: str) -> dict:
    return json.loads(dock_api.fetch(dock, key, sha256))


def _same(request: dict, note: dict, dock: str) -> bool:
    """Whether a delivery is the request's, whatever wheels its own named."""
    theirs, code = note.get("request") or {}, note.get("code")
    if before_contract(note) or note.get("format") != api.FORMAT or not code \
            or (theirs.get("code") or {}).get("entry") != request["code"]["entry"]:
        return False
    snapshot = theirs.get("snapshot") or {}
    return (all(snapshot.get(one) == request["snapshot"][one] for one in ("change", "digest"))
            and (theirs.get("settings") or {}) == json.loads(json.dumps(request.get("settings") or {}))
            and (theirs.get("inputs") or {}) == (request.get("inputs") or {})
            and same_job(_code_of(dock, code["key"], code["sha256"]), request["code"]))


def find(request: dict, dock: str, notes: list[dict] | None = None) -> dict | None:
    """The note of the request's delivery: the one of its key, else the last made of the same job, one no erasure
    reached first. notes: the dock's deliveries, the last made first, when the caller has listed them."""
    try:
        exact = key(request, dock)
    except wheels.NoWheel:  # a system uv.lock has no wheel for: only its name on the dock is lost
        exact = None
    note = None if exact is None else api.delivery(exact, dock=dock)
    if note is not None:
        return note
    notes = api.deliveries_on(dock=dock) if notes is None else notes
    return min((one for one in notes if _same(request, one, dock)), key=lambda one: bool(reached(one)), default=None)


def ask(request: dict, what: str, dock: str, freight: str, notes: list[dict] | None = None) -> dict:
    """The delivery note of the request. A delivery the dock holds is the answer, once the freight applied the
    erasures the depot carried out since; else its job is run to its end, a job already queued or running, such as
    one a stopped run of this command left, being the one waited for. The request goes with its origin, the commit
    of this checkout and whether it has uncommitted changes, which the note of a delivery it makes records and the
    key leaves out. Unanswered when an erasure reached the delivery, or when the job did not end done."""
    if notes is None:
        api.check(freight)
    held = find(request, dock, notes)
    if held is not None:
        if reached(held):
            raise Unanswered(f"the {what} is delivery {held['key']}, which the erasures {', '.join(reached(held))} "
                             "reached: its files are deleted. Name a newer snapshot, on which it is made again")
        say(f"{what}: delivery {held['key']}, already on the dock")
        return held
    sent = {**_with(request, wheels.made(imported(request["code"]), dock)), "origin": repository()}
    try:
        state = api.request(freight, sent)
    except api.Busy as busy:
        state = {"id": busy.job, "state": "running"}
    say(f"{what}: job {state['id']} {state['state']}")
    if state["state"] in ("queued", "running"):
        state = api.wait(freight, state["id"])
    if state["state"] != "done":
        raise Unanswered(f"the {what}'s job {state['id']} ended {state['state']}: {state.get('problem')}")
    if api.delivery(state["answer"]["key"], dock=dock) is None:
        raise Unanswered(f"the {what} is delivery {state['answer']['key']}, which {dock} does not hold: the freight "
                         "at FREIGHT delivers on another dock than the one DOCK names")
    return state["answer"]
