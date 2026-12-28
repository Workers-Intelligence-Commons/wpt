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

Every function takes the dock as a freight.dock.Dock.

    folder_of(key)                  the dock's folder of a delivery
    notes(dock)                     every delivery note on the dock, the last made first
    Pages(dock).page(after, limit)  the same, a page at a time
    of_key(dock, key)               the note of a delivery key, None without one
    log(dock, note)                 a delivery's read log
    usable(dock, key, name)         the note of a delivery that may be an input; Refused otherwise
    reached(dock, note, erasures)   the files of a delivery deleted, the erasures written into its note
    discard(dock, key, kept)        the files under a delivery's files/ deleted, but those named kept
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from .code import Refused
from .dock import Dock
from .reads import Log

FOLDER = "deliveries"
NOTE = "delivery.json"
READERS = 16


def folder_of(key: str) -> str:
    """The dock's folder of the delivery of that key."""
    return f"{FOLDER}/{key}"


def _read(dock: Dock, keys: list[str]) -> list[dict]:
    """The notes of those deliveries, without those that have none (a job still makes them). They are read READERS at
    a time: each is a small read whose time is the dock's latency, so one after the other a dock of a few hundred
    deliveries took minutes."""
    with ThreadPoolExecutor(READERS) as pool:
        return [note for note in pool.map(lambda key: of_key(dock, key), keys) if note is not None]


def notes(dock: Dock) -> list[dict]:
    """The note of every delivery on the dock, each checked by the dock, the last made first."""
    return sorted(_read(dock, dock.folders(f"{FOLDER}/")), key=_when, reverse=True)


def _when(note: dict) -> tuple[str, str]:
    return note.get("made_at") or "", note["key"]


class Pages:
    """The notes of the dock's deliveries by pages. It remembers when each delivery was made, which its note never
    changes, so a page reads the notes it gives and those made since, not every note of the dock."""

    def __init__(self, dock: Dock):
        self.dock, self._made = dock, {}  # {key: _when}

    def page(self, after: str | None, limit: int) -> tuple[list[dict], str | None]:
        """At most limit notes, the last made first, from the one after the place after (None: the first), and the
        place the next page goes on from, None on the last one. ValueError for a text that is no place."""
        if after is not None:
            made_at, space, key = after.rpartition(" ")
            if not space:
                raise ValueError(f"not a place a page gave: {after!r}")
        held = self.dock.folders(f"{FOLDER}/")
        new = {note["key"]: _when(note) for note in _read(self.dock, [one for one in held if one not in self._made])}
        self._made = {key: when for key, when in {**self._made, **new}.items() if key in set(held)}
        places = sorted(self._made.values(), reverse=True)
        if after is not None:
            places = [one for one in places if one < (made_at, key)]
        page = places[:limit]
        found = _read(self.dock, [key for _, key in page])
        return found, " ".join(page[-1]) if len(places) > limit else None


def of_key(dock: Dock, key: str) -> dict | None:
    """The note of the delivery of that key, None when the dock holds none."""
    return dock.record(f"{folder_of(key)}/{NOTE}")


def log(dock: Dock, note: dict) -> Log:
    """The read log of the delivery, checked by the dock. Refused for a delivery that has none."""
    if not isinstance(note.get("reads"), dict):
        raise Refused(f"the delivery {note.get('key')} has no read log: it was made before the freight kept one")
    return Log.from_bytes(dock.fetch(note["reads"]["key"], note["reads"]["sha256"]))


def usable(dock: Dock, key: str, name: str) -> dict:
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


def reached(dock: Dock, note: dict, erasures: list[str]) -> dict:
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
    return dock.put_record(f"{folder_of(note['key'])}/{NOTE}",
                           {**note, "erasures": [*(note.get("erasures") or []),
                                                 *({"id": one, "found_at": at} for one in new)]})


def discard(dock: Dock, key: str, kept: set[str] = frozenset()):
    """Delete every file under files/ of the delivery of that key whose dock key is not in kept: the files of a job
    that ended without a note, or those a former run wrote that the note does not name."""
    for one in dock.keys(f"{folder_of(key)}/files/"):
        if one not in kept:
            dock.delete(one)
