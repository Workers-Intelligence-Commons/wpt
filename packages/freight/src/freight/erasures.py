"""Which deliveries on a dock the erasures a depot carried out reached
(docs/api/freight.md, "Erasures"). The freight asks the depot, through its
api module, which erasures it carried out since the mark it saw last
there, which the queue keeps. An erasure reaches a delivery when the
delivery's read log holds the content read of a text the erasure removed
or cut (freight.reads.CREDITED); a text only listed, or whose metadata
alone was read, reaches nothing. The files of
each delivery reached are deleted and the erasure written into its note
(freight.deliveries.reached). A delivery without a read log cannot be
told, and stays as it is. The mark is kept last, so a check cut short is
done again.

    check(queue, depot, dock)            {mark, erasures, reached}
    since(depot, mark)                   the erasures after a mark, and the mark now
    reach(dock, notes, erasures)         the keys of the deliveries of those notes the erasures reached
"""

from depot import api as depot_api

from . import deliveries


def since(depot: str, mark: int) -> dict:
    """{mark, erasures: [{id, texts}]}: what depot.api.erasures gives after the mark."""
    return depot_api.erasures(depot, mark)


def reach(dock: str, notes: list[dict], erasures: list[dict]) -> list[str]:
    """Of the deliveries whose notes are given, those whose read log read the content of a text one of the erasures
    ({id, texts}) removed or cut: their files deleted and the erasures written into their notes. Their keys, in
    order."""
    found = []
    if not erasures:
        return found
    for note in notes:
        if not isinstance(note.get("reads"), dict):
            continue
        log = deliveries.log(dock, note)
        hit = [one["id"] for one in erasures if log.reaches(one["texts"])]
        if hit:
            deliveries.reached(dock, note, hit)
            found.append(note["key"])
    return found


def check(queue, depot: str, dock: str) -> dict:
    """Ask the depot at the address depot which erasures it carried out since the queue's mark for it, apply them to
    the deliveries of dock (reach), and keep the depot's mark now: {mark, erasures (their ids), reached (the keys of
    the deliveries they reached)}. The dock's notes are read only when there are erasures to apply: each is a
    request to the dock, and a check runs before every job."""
    answer = since(depot, queue.mark(depot))
    reached = reach(dock, deliveries.notes(dock), answer["erasures"]) if answer["erasures"] else []
    queue.keep_mark(depot, answer["mark"])
    return {"mark": answer["mark"], "erasures": [one["id"] for one in answer["erasures"]], "reached": reached}
