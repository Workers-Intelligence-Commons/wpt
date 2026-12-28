"""A request to the freight in the form its delivery key covers, and that
key (docs/api/freight.md, "A request", "The delivery key").

A request names the depot, a snapshot of it, the code to run, its
settings and earlier deliveries as inputs. The freight never reads the
settings: they are the code's. A request may name its snapshot by its name
alone, or not at all for the depot's latest: it has a key once the freight
resolved it against the depot (freight.job.resolve).

    canonical(request)      the request checked, its code in canonical form (freight.code)
    check_sent(request)     the same check, as strict as the API's description
    resolved_snapshot(request)  whether the request says its snapshot's change and digest, which its key covers
    origin(request)         the checkout the request was sent from, which the key leaves out
    shown(request)          the request with its code named by its SHA-256, as a note and a job keep it
    delivery_key(request)   the key of its delivery
    fingerprint(value)      the SHA-256 of value as canonical JSON
"""

import hashlib
import json

from . import code as codes
from .code import Refused

# the version of what the freight makes of what the code does (the messages, the read log, the layout of a
# delivery), in the delivery key: raised whenever the same code on the same snapshot would give another delivery
FORMAT = 2
ORIGIN = ("repository_commit", "repository_dirty")  # what a request's origin says
FIELDS = {"depot", "snapshot", "code", "settings", "inputs", "origin"}
__all__ = ["FORMAT", "ORIGIN", "Refused", "canonical", "check_sent", "delivery_key", "fingerprint", "origin",
           "resolved_snapshot", "shown"]


def canonical(request: dict) -> dict:
    """The request checked, {depot, snapshot: {name, owner, change, digest}, code, settings, inputs: {name: key}}:
    its code canonical (freight.code.canonical), settings an object ({} when absent), inputs {} when absent, owner
    None when absent. A snapshot named by its name alone has change and digest None, and an absent one (the depot's
    latest) has every field None. Refused for a request that is not an object of those fields and origin, a depot
    that is not text, a snapshot that gives change without digest or the other way round, or either or an owner
    without a name, code that cannot run, settings that are not an object, an input that names no key, or an origin
    that is not one (origin). The origin is checked but left out: the key never covers it."""
    if not isinstance(request, dict):
        raise Refused(f"a request is an object: {_short(request)}")
    if unknown := sorted(set(request) - FIELDS):
        raise Refused(f"a request holds {', '.join(sorted(FIELDS))}, not {', '.join(unknown)}")
    origin(request)
    if not isinstance(request.get("depot"), str):
        raise Refused(f"a request names its depot by its public address: {_short(request.get('depot'))}")
    snapshot = request.get("snapshot")
    snapshot = {} if snapshot is None else snapshot
    if not isinstance(snapshot, dict) or set(snapshot) - {"name", "owner", "change", "digest"} \
            or not isinstance(snapshot.get("name"), (str, type(None))) \
            or not isinstance(snapshot.get("owner"), (str, type(None))) \
            or not isinstance(snapshot.get("change"), (int, type(None))) \
            or not isinstance(snapshot.get("digest"), (str, type(None))) \
            or (snapshot.get("change") is None) != (snapshot.get("digest") is None) \
            or (snapshot.get("name") is None and any(snapshot.get(one) is not None
                                                     for one in ("owner", "change", "digest"))):
        raise Refused(f"a request names its snapshot as {{name, owner, change, digest}}, {{name, owner}}, or not at "
                      f"all for the depot's latest: {_short(snapshot)}")
    settings = request.get("settings")
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise Refused(f"a request's settings are an object: {_short(settings)}")
    inputs = request.get("inputs")
    inputs = {} if inputs is None else inputs
    if not isinstance(inputs, dict) or not all(isinstance(name, str) and name and isinstance(key, str)
                                               for name, key in inputs.items()):
        raise Refused(f"a request's inputs are {{name: a delivery's key}}: {_short(inputs)}")
    return {"depot": request["depot"],
            "snapshot": {"name": snapshot.get("name"), "owner": snapshot.get("owner"),
                         "change": snapshot.get("change"), "digest": snapshot.get("digest")},
            "code": codes.canonical(request.get("code")), "settings": settings, "inputs": dict(sorted(inputs.items()))}


def check_sent(request):
    """Refused for a request the API does not take (openapi.yaml, Request): one canonical refuses, and one that says
    null where the API has the field left out, gives a snapshot no name, or names a digest or an input by anything
    but a sha256, which no snapshot and no delivery answers to. UnicodeEncodeError for text no UTF-8 can say."""
    canonical(request)
    json.dumps(request, ensure_ascii=False).encode("utf-8")  # its settings are else first encoded for the key
    snapshot = request.get("snapshot")
    nulls = [name for name in ("settings", "inputs", "origin") if name in request and request[name] is None] \
        + [f"snapshot.{name}" for name, value in (snapshot or {}).items() if value is None] \
        + ["code.packages"] * ("packages" in request["code"] and request["code"]["packages"] is None)
    if nulls:
        raise Refused(f"{', '.join(nulls)}: left out when there is none, never null")
    if snapshot == {}:
        raise Refused("a snapshot is named by its name at least; without one, the depot's latest is read")
    digests = {"snapshot.digest": (snapshot or {}).get("digest"),
               **{f"inputs.{name}": key for name, key in request.get("inputs", {}).items()}}
    wrong = [name for name, value in digests.items() if value is not None and not codes.SHA256.fullmatch(value)]
    if wrong:
        raise Refused(f"{', '.join(wrong)}: 64 lowercase hexadecimal digits")


def resolved_snapshot(request: dict) -> bool:
    """Whether the request (canonical) says its snapshot's change and digest, which its key covers."""
    return request["snapshot"]["change"] is not None


def origin(request: dict) -> dict:
    """{repository_commit, repository_dirty}: the commit of the checkout the request was sent from and whether it
    had uncommitted changes, as the request's `origin` says, each None when it says none. The delivery note records
    it, and the key never covers it. Refused for an origin that is not an object of a commit (a string or null) and
    a flag (true, false or null), or that says anything else."""
    given = request.get("origin") if isinstance(request, dict) else None
    if given is None:
        return dict.fromkeys(ORIGIN)
    if not isinstance(given, dict) or set(given) - set(ORIGIN) \
            or not isinstance(given.get("repository_commit"), (str, type(None))) \
            or not isinstance(given.get("repository_dirty"), (bool, type(None))):
        raise Refused(f"a request's origin is {{repository_commit: a commit or null, repository_dirty: true, false "
                      f"or null}}: {_short(given)}")
    return {name: given.get(name) for name in ORIGIN}


def shown(request: dict) -> dict:
    """The request (canonical) with its code named by its SHA-256 and entry, {sha256, entry}: what a delivery note
    and a job keep of it, the code itself kept apart."""
    return {**request, "code": {"sha256": codes.digest(request["code"]), "entry": request["code"]["entry"]}}


def delivery_key(request: dict) -> str:
    """The key of the delivery of a request: the SHA-256 of the canonical JSON of the code's SHA-256, the settings,
    the snapshot's change and digest, the inputs' keys by name and FORMAT. Never the depot's address, the
    snapshot's name, the request's origin or the machine, so the same request lands under the same key wherever it
    runs, and a caller works it out with no depot and no freight at hand. Refused for a request that does not say
    its snapshot's change and digest: the freight resolves it first (freight.job.resolve)."""
    request = canonical(request)
    if not resolved_snapshot(request):
        raise Refused("a request that names its snapshot by its name alone, or not at all, has a key once the "
                      "freight resolved its change and digest against the depot (resolve)")
    return fingerprint({"code": codes.digest(request["code"]), "settings": request["settings"],
                        "snapshot": {"change": request["snapshot"]["change"],
                                     "digest": request["snapshot"]["digest"]},
                        "inputs": request["inputs"], "format": FORMAT})


def fingerprint(value) -> str:
    """The SHA-256 of value as canonical JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _short(value) -> str:
    said = repr(value)
    return said if len(said) <= 200 else f"{said[:200]}..."
