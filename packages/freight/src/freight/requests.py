"""A request to the freight in the form its delivery key covers, and that
key (docs/api/freight.md, "A request", "The delivery key").

A request names a snapshot and the parts of its delivery, in order, each a
name, its selection (code and settings: which texts the part takes, in
which order) and its preparation (code, settings and inputs: the form
they are written in). The freight holds no rule of its own on what a part
takes: the code says it all.

    canonical(request)      the request checked, each code in its canonical form (freight.code)
    origin(request)         the checkout the request was sent from, which the key leaves out
    shown(request)          the request with each code named by its digest, as a note and a job keep it
    delivery_key(request)   the key of its delivery
    fingerprint(value)      the sha256 of value as canonical JSON
    excerpts(conversation)  the excerpts of a conversation, in order: the texts its row credits
"""

import hashlib
import json
import re
from collections.abc import Iterator

from . import code as codes
from .code import Refused

PART_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")  # what a part's name is made of: the folder of its files
# the version of what the freight makes of what the code chooses and writes (the messages, the items rows, the
# layout of a delivery), in the delivery key: raised whenever the same code on the same snapshot would give
# another delivery
FORMAT = 1
ORIGIN = ("repository_commit", "repository_dirty")  # what a request's origin says, as a model's provenance does
__all__ = ["FORMAT", "ORIGIN", "PART_NAME", "Refused", "canonical", "delivery_key", "excerpts", "fingerprint",
           "origin", "shown"]


def canonical(request: dict) -> dict:
    """The request checked, {depot, snapshot, parts}: each part {name, selection: {code, settings}, preparation:
    {code, settings, inputs: {name: {delivery, part}}}}, each code canonical (freight.code.canonical), settings an
    object ({} when absent), an input's part None for the whole delivery. Refused for a request without a snapshot
    {name, change, digest} or without parts, a part's name that is not 1 to 64 letters, digits, `_` or `-` or is
    given twice, code that cannot run, settings that are not an object, an input that names no delivery, or an
    origin that is not one (origin). The origin is checked but left out: the key never covers it."""
    if not isinstance(request, dict):
        raise Refused(f"a request is an object: {request!r}")
    origin(request)
    snapshot = request.get("snapshot")
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("name"), str) \
            or not isinstance(snapshot.get("change"), int) or not isinstance(snapshot.get("digest"), str):
        raise Refused(f"a request names its snapshot as {{name, change, digest}}: {snapshot!r}")
    parts = request.get("parts")
    if not isinstance(parts, list) or not parts or not all(isinstance(one, dict) for one in parts):
        raise Refused("a request names the parts of its delivery, in order, at least one: [{name, selection, "
                      "preparation}]")
    names = [one.get("name") for one in parts]
    for name in names:
        if not isinstance(name, str) or not PART_NAME.fullmatch(name):
            raise Refused(f"a part's name is 1 to 64 letters, digits, _ or -: {name!r}")
    if len(set(names)) != len(names):
        raise Refused(f"the request names a part twice: {', '.join(names)}")
    return {"depot": request.get("depot"), "snapshot": snapshot,
            "parts": [{"name": one["name"], "selection": _program(one, "selection", False),
                       "preparation": _program(one, "preparation", True)} for one in parts]}


def origin(request: dict) -> dict:
    """{repository_commit, repository_dirty}: the commit of the checkout the request was sent from and whether it
    had uncommitted changes, as the request's `origin` says, each None when it says none. Metadata of the
    request, which its delivery note records and its key never covers: the same request sent from two commits
    of the same code is the same delivery. Refused for an origin that is not an object of a commit (a string or
    null) and a flag (true, false or null), or that says anything else."""
    given = request.get("origin") if isinstance(request, dict) else None
    if given is None:
        return dict.fromkeys(ORIGIN)
    if not isinstance(given, dict) or set(given) - set(ORIGIN) \
            or not isinstance(given.get("repository_commit"), (str, type(None))) \
            or not isinstance(given.get("repository_dirty"), (bool, type(None))):
        raise Refused(f"a request's origin is {{repository_commit: a commit or null, repository_dirty: true, false "
                      f"or null}}: {given!r}")
    return {name: given.get(name) for name in ORIGIN}


def _program(part: dict, which: str, inputs: bool) -> dict:
    given = part.get(which)
    if not isinstance(given, dict):
        raise Refused(f"the part {part['name']} gives its {which} as {{code, settings"
                      f"{', inputs' if inputs else ''}}}: {given!r}")
    settings = given.get("settings") or {}
    if not isinstance(settings, dict):
        raise Refused(f"the settings of the {which} of the part {part['name']} are an object: {settings!r}")
    try:
        found = {"code": codes.canonical(given.get("code")), "settings": settings}
    except Refused as error:
        raise Refused(f"the {which} of the part {part['name']}: {error}") from None
    if inputs:
        named = given.get("inputs") or {}
        if not isinstance(named, dict):
            raise Refused(f"the inputs of the part {part['name']} are {{name: {{delivery, part}}}}: {named!r}")
        found["inputs"] = {}
        for name, one in sorted(named.items()):
            if not isinstance(one, dict) or not isinstance(one.get("delivery"), str) \
                    or not isinstance(one.get("part"), (str, type(None))):
                raise Refused(f"the input {name} of the part {part['name']} is {{delivery: its key, part: a part's "
                              f"name or null for the whole delivery}}: {one!r}")
            found["inputs"][name] = {"delivery": one["delivery"], "part": one.get("part")}
    return found


def shown(request: dict) -> dict:
    """The request (canonical) with each code named by its digest, {sha256, entry}: what a delivery note and a job
    keep of it, the code itself kept apart."""
    return {**request, "parts": [
        {**part, **{which: {**part[which], "code": {"sha256": codes.digest(part[which]["code"]),
                                                     "entry": part[which]["code"]["entry"]}}
                    for which in ("selection", "preparation")}} for part in request["parts"]]}


def delivery_key(request: dict) -> str:
    """The key of the delivery of a request: the SHA-256 of the canonical
    JSON of the snapshot's change and digest, each part in order (its name,
    the digest and settings of its selection, the digest, settings and
    inputs of its preparation) and FORMAT. Never the depot's address, the
    snapshot's name, the commit of the freight's code, the request's origin
    or the machine, so the same request lands in the same folder wherever it
    runs, and a caller works it out with no depot and no freight at hand."""
    request = canonical(request)
    return fingerprint({"snapshot": {"change": request["snapshot"]["change"],
                                     "digest": request["snapshot"]["digest"]},
                        "parts": [{"name": part["name"],
                                   "selection": {"code": codes.digest(part["selection"]["code"]),
                                                 "settings": part["selection"]["settings"]},
                                   "preparation": {"code": codes.digest(part["preparation"]["code"]),
                                                   "settings": part["preparation"]["settings"],
                                                   "inputs": part["preparation"]["inputs"]}}
                                  for part in request["parts"]],
                        "format": FORMAT})


def fingerprint(value) -> str:
    """The sha256 of value as canonical JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                     default=str).encode("utf-8")).hexdigest()


def excerpts(conversation: dict) -> Iterator[dict]:
    """Every excerpt block of a conversation (docs/chat-format.md,
    "Excerpts"), in order: in the content of its messages and in the
    content of their tool results. What a conversation's row credits
    (`quotes`), whatever its part's code made of them."""
    for message in conversation.get("messages", []):
        for block in message.get("content", []):
            if block.get("type") == "excerpt":
                yield block
            elif block.get("type") == "tool_result":
                yield from (inner for inner in block.get("content", []) if inner.get("type") == "excerpt")
