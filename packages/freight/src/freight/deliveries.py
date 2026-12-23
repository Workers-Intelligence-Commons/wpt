"""The deliveries the freight leaves on the dock (docs/api/freight.md, "A
delivery on the dock"): their notes, a delivery's read log, whether one may
be an input, and what an erasure that reached one does to it.

Each delivery is a folder deliveries/<delivery key>/ of the dock
(freight.requests.delivery_key), its note written last:

    deliveries/<delivery key>/
        delivery.json      the delivery note
        code.json          the code the request sent
        reads              the read log (freight.reads)
        files/...          what the code wrote

A delivery an erasure reached keeps its note, its code and its read log;
the files under files/ are deleted, and the note's `erasures` says which
erasure reached it and when. A delivery made before the read log has none:
it stays as it is, and is never an input. A job that ends without a note
leaves no file under files/, and a delivery keeps there only the files its
note names (discard): no erasure could reach a file no note names.

The dock is named by its URL, and read and written through dock.api.

    folder_of(key)                  the dock's folder of a delivery
    notes(dock)                     every delivery note on the dock, the last made first
    of_key(dock, key)               the note of a delivery key, None without one
    log(dock, note)                 a delivery's read log
    usable(dock, key, name)         the note of a delivery that may be an input; Refused otherwise
    reached(dock, note, erasures)   the files of a delivery deleted, the erasures written into its note
    discard(dock, key, kept)        the files under a delivery's files/ deleted, but those named kept
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from dock import api

from .code import Refused
from .reads import Log

FOLDER = "deliveries"
NOTE = "delivery.json"
READERS = 16


def folder_of(key: str) -> str:
    """The dock's folder of the delivery of that key."""
    return f"{FOLDER}/{key}"


def notes(dock: str) -> list[dict]:
    """The note of every delivery on the dock, each checked by the dock, the last made first. The notes are read
    READERS at a time: each is a small read whose time is the dock's latency, so one after the other a dock of a few
    hundred deliveries took minutes."""
    names = api.folders(dock, f"{FOLDER}/")
    with ThreadPoolExecutor(READERS) as pool:
        found = [note for note in pool.map(lambda name: api.get_json(dock, f"{FOLDER}/{name}/{NOTE}"), names)
                 if note is not None]
    return sorted(found, key=lambda note: note.get("made_at") or "", reverse=True)


def of_key(dock: str, key: str) -> dict | None:
    """The note of the delivery of that key, None when the dock holds none."""
    return api.get_json(dock, f"{folder_of(key)}/{NOTE}")


def log(dock: str, note: dict) -> Log:
    """The read log of the delivery, checked by the dock. Refused for a delivery that has none."""
    if not isinstance(note.get("reads"), dict):
        raise Refused(f"the delivery {note.get('key')} has no read log: it was made before the freight kept one")
    return Log.from_bytes(api.fetch(dock, note["reads"]["key"], note["reads"]["sha256"]))


def usable(dock: str, key: str, name: str) -> dict:
    """The note of the delivery of that key, which the input called name names. Refused when the dock holds no such
    delivery, when it has no read log (nothing says what its code read), or when an erasure reached it."""
    note = of_key(dock, key)
    if note is None:
        raise Refused(f"the input {name} names the delivery {key}, which the dock does not hold")
    if not isinstance(note.get("reads"), dict):
        raise Refused(f"the input {name} names the delivery {key}, which has no read log: nothing says what its "
                      "code read")
    if note.get("erasures"):
        raise Refused(f"the input {name} names the delivery {key}, which an erasure reached "
                      f"({', '.join(one['id'] for one in note['erasures'])}): its files are deleted")
    return note


def reached(dock: str, note: dict, erasures: list[str]) -> dict:
    """The delivery once the erasures (ids) reached it: each written into its note's `erasures` with when the
    freight found it, in UTC, those already there kept, and the files under files/ deleted. The note as stored.
    The files go first: a stop in between leaves a note that says nothing yet, and the erasures are asked for again
    (freight.erasures keeps its mark last)."""
    discard(dock, note["key"])
    known = {one["id"] for one in note.get("erasures") or []}
    new = [one for one in erasures if one not in known]
    if not new:
        return note
    at = datetime.now(UTC).isoformat()
    return api.put_json(dock, f"{folder_of(note['key'])}/{NOTE}",
                        {**note, "erasures": [*(note.get("erasures") or []),
                                              *({"id": one, "found_at": at} for one in new)]})


def discard(dock: str, key: str, kept: set[str] = frozenset()):
    """Delete every file under files/ of the delivery of that key whose dock key is not in kept: the files of a job
    that ended without a note, or those a former run wrote that the note does not name."""
    for one in api.find(dock, f"{folder_of(key)}/files/"):
        if one["key"] not in kept:
            api.delete(dock, one["key"])
