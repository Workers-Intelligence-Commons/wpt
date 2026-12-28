"""What code outside the depot asks of it: a snapshot, its listing, the
content and credits of its texts, and the erasures carried out
(docs/api.md in the depot's package).

The document holds the contract: the rules of every call and the fields
of every answer. This module holds what is about its code.

The depot is opened read-only (depot.depot.Depot.view), once in each
process, and kept while VIEWS others are not asked for after it. The
listing of a snapshot is made once from its sets (depot.order) and
kept until an erasure reaches the depot (depot.snapshots.last_erasure)
or another snapshot is listed, so successive walks read the same
listing and make it once; a process that serves several callers keeps
more of them (keep). The UTF-8 bytes of the parts that pieces,
spans and quote matching read are kept in one cache of the process
(depot.parts.Cache), at most PARTS bytes, so a span read after a piece of
the same long text decompresses no part again. Content is given as the
bytes its parts hold, never decoded and encoded again: a piece or a span
is cut from them (depot.pieces.encoded, depot.parts.Parted.encoded), and
a whole content, seldom read twice, is not kept.

    about(depot)                                      the depot's about row: its name, upstream and format
    snapshot(depot, snapshot_id, name, owner)         a snapshot's row and summary, by id or by name
    snapshots_made(depot, owner, name, limit)         the snapshots of a depot, the last made first
    listing(depot, snapshot, after, spread)           its texts and pieces in the depot's order, without content
    listing_page(depot, snapshot, after, limit)       the next entries of its listing, and where to go on from
    listing_size(depot, snapshot)                     how many entries its listing holds, and its long texts
    sampled(depot, snapshot, points)                  some of its texts spread over its numbers, in order
    texts(depot, snapshot, texts)                     some of its texts, as its listing reads them
    holds(depot, snapshot, texts)                     which texts its sets hold
    content(depot, text, revision, piece, span)       a text's content, a piece or a span, as UTF-8 bytes
    contents(depot, asked)                            the content of each entry asked, in the order asked
    sized_contents(depot, asked)                      each entry's length and content, all checked before the first
    matched(depot, text, revision, selectors, pieced) where quotes match a text, and the pieces they lie in
    quoted(depot, text, revision)                     the texts a conversation quotes
    credits(depot, texts)                             the credits of texts at given revisions
    licenses(depot, ids), notices(depot, ids)         the licenses and notices those credits name
    erasures(depot, since)                            the erasures carried out after a mark, and the mark now
"""

import itertools
import json
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import NamedTuple

from . import ids, order, pieces, quotes, snapshots
from .depot import Depot, location
from .errors import NotFound
from .kinds import PLAIN
from .order import AT_BOUND
from .parts import FETCHED, Cache, NoPart, Parted, unpacked
from .schema import CONTENT_JOIN

VIEWS = 8  # depots this process keeps open, read-only, the last asked
PARTS = 256 << 20  # bytes: the most of parts' bytes this process keeps (depot.parts.Cache)
CREDITS = ("kind", "title", "authors", "address", "licenses", "tags", "notice", "scores")  # what credits gives

_views: OrderedDict = OrderedDict()  # (file, device, inode): Depot, the VIEWS asked last
SPAN = 1 << 20  # characters of a span read at a time
ENTRY = 10  # bytes an entry of a kept listing takes, at most (depot.order)
NUMBERS = 1 << 32  # a text's number is under it (a snapshot's sets hold 32-bit numbers)
# each content version read by the [id, revision] pairs asked, as JSON: (the place of its pair, its kind, length,
# bytes and list of parts)
HELD = ("WITH a AS MATERIALIZED (SELECT key, value ->> 0 AS text, value ->> 1 AS revision FROM json_each(?)) "
        "SELECT a.key, c.kind, c.length, c.bytes, c.parts FROM a CROSS JOIN texts_revisions t ON t.id = a.text "
        f"AND t.revision = a.revision {CONTENT_JOIN}")
# the stored value of each part asked ([id, hash in hexadecimal] pairs as JSON), with the place of its pair
PARTS_ASKED = ("WITH a AS MATERIALIZED (SELECT key, value ->> 0 AS text, unhex(value ->> 1) AS hash FROM json_each(?)) "
               "SELECT a.key, p.value FROM a CROSS JOIN parts p ON p.id = a.text AND p.hash = a.hash")

_listed: OrderedDict = OrderedDict()  # (address, snapshot id): (last erasure, Order), the last asked at the end
_listed_bytes = 0  # what the listings kept may take together, past the one asked last (keep)
_lock = threading.Lock()
_making = threading.Lock()  # held while a listing is made, so two callers never make the same one
_parts = Cache(PARTS)


def keep(parts: int, listings: int):
    """Set what this process keeps: at most parts bytes of parts' bytes, and
    listings of several snapshots while they take at most listings bytes
    together (0: the one asked last alone, as by default)."""
    global _parts, _listed_bytes
    _parts, _listed_bytes = Cache(parts), listings


def _view(depot: str) -> Depot:
    """The depot at that address, opened read-only once in this process. A
    file replaced at the same path opens again."""
    path = location(depot)
    try:
        found = path.stat()
        key = (str(path), found.st_dev, found.st_ino)
    except OSError:
        return Depot.view(depot)  # no such file: NotADepot
    with _lock:
        held = _views.get(key)
        if held is not None:
            _views.move_to_end(key)
            return held
    held = Depot.view(depot)
    with _lock:
        _views[key] = held
        while len(_views) > VIEWS:
            _views.popitem(last=False)
    return held


def _order(view: Depot, snapshot: str) -> order.Order:
    """The order of the snapshot's texts (depot.order.of), made again
    only once an erasure reached the depot since it was made."""
    mark, key = snapshots.last_erasure(view), (view.address, snapshot)

    def kept() -> order.Order | None:
        with _lock:
            found = _listed.get(key)
            if found is None or found[0] != mark or found[1].depot is not view:
                return None
            _listed.move_to_end(key)
            return found[1]
    if (found := kept()) is not None:
        return found
    with _making:
        if (found := kept()) is not None:
            return found
        coming = snapshots.snapshot_by_id(view, snapshot)["texts"] * ENTRY
        with _lock:  # the memory of those that go is freed before the next is made
            _listed.pop(key, None)
            while _listed and coming + sum(len(one) * ENTRY for _, one in _listed.values()) > _listed_bytes:
                _listed.popitem(last=False)
        made = order.of(view, snapshot)
        with _lock:
            _listed[key] = (mark, made)
        return made


def _placed(text: str) -> tuple[str, int] | None:
    """(the depot that numbers the text, its number) of a text's id, None for what is no text's id."""
    owner, number = ids.owner(text), ids.number(text)
    return None if number is None or number >= NUMBERS or ids.make(owner, number) != text else (owner, number)


def _entry(one: order.Entry) -> dict:
    return {"key": str(one.key), "owner": one.owner, "number": one.number, "id": one.id, "piece": one.piece,
            "name": one.id if one.piece is None else pieces.name(one.id, one.piece), "revision": one.revision,
            "kind": one.kind, "tags": json.loads(one.tags), "bytes": one.bytes}


def about(depot: str) -> dict:
    """The depot's about row: {name (which begins its ids), maintainer,
    takedown_contact, upstream (the web address of the depot it follows,
    None for none), format, revision, change}."""
    return _view(depot).about()


def snapshot(depot: str, snapshot_id: str | None = None, *, name: str | None = None,
             owner: str | None = None) -> dict:
    """The snapshot whose id is snapshot_id, or the one called name of the
    depot owner (this depot by default), or with neither the one this depot
    made last: {id, owner, name, change, at_change (the change number it
    reads), made_at, origin, note, texts, characters, bytes, digest,
    summary (depot.snapshots)}. NotFound without one."""
    view = _view(depot)
    if snapshot_id is not None:
        return snapshots.snapshot_by_id(view, snapshot_id)
    if name is None:
        return snapshots.latest(view)
    return snapshots.snapshot(view, name, owner)


def snapshots_made(depot: str, owner: str | None = None, name: str | None = None, limit: int = 100) -> list[dict]:
    """The snapshots of the depot owner (this depot by default), the last
    made first, at most limit of them, each as snapshot gives it; with
    name, only the one called so. [] when none matches."""
    view = _view(depot)
    return snapshots.made(view, view.name() if owner is None else owner, name, limit)


def listing_page(depot: str, snapshot: str, after: Sequence | None = None, limit: int = 4096) -> dict:
    """{entries: the next limit entries of the listing after the place
    after (listing), after: the place of the last one, None once the
    listing ended}."""
    walked = listing(depot, snapshot, after)
    entries = list(itertools.islice(walked, limit))
    if not entries or next(walked, None) is None:
        return {"entries": entries, "after": None}
    last = entries[-1]
    return {"entries": entries, "after": [last["key"], last["owner"], last["number"],
                                          order.WHOLE if last["piece"] is None else last["piece"]]}


def listing(depot: str, snapshot: str, after: Sequence | None = None, spread: int | None = None
            ) -> Iterator[dict]:
    """The texts of the snapshot whose id is snapshot, in the depot's order
    (depot.order), a long plain text as its pieces, without content:
    for each, {key (its export key, a signed 64-bit integer written in
    decimal as a string, which a JSON reader of doubles would round),
    owner, number, id, piece (its number, None for a whole text), name (the
    text's id, or the piece's name), revision (as of its bound), kind, tags
    (as of its bound), bytes (a piece's: its share of its text's)}. after:
    the place [key, owner, number, piece] of an entry (piece -1 for a whole
    text) the listing goes on after, its key as listing gives it. spread:
    at most that many places spread evenly over the listing instead of
    every one, as an estimate reads it. A text an erasure removed whole is
    passed by. NotFound without such a snapshot."""
    made = _order(_view(depot), snapshot)
    if spread is not None:
        made = made.subset(made.spread(spread))
    if after is not None:
        after = [int(after[0]), *after[1:]]
    for one in order.walk(made, after):
        yield _entry(one)


def listing_size(depot: str, snapshot: str) -> dict:
    """What the listing of the snapshot holds: {entries (its places, a text
    an erasure removed whole since counting), long_texts (the plain texts
    that come as pieces), pieces (theirs, in all), piece_characters (the
    length past which a plain text comes as pieces, about each piece's)}."""
    made = _order(_view(depot), snapshot)
    return {"entries": len(made), "long_texts": len(made.long),
            "pieces": sum(one.count for one in made.long.values()), "piece_characters": pieces.LENGTH}


def sampled(depot: str, snapshot: str, points: int) -> Iterator[dict]:
    """At most points texts of the snapshot, each whole, spread over its
    numbers and given in the depot's order as listing gives them, the same
    for the same snapshot, without the export key of every text: what an
    estimate reads of a big snapshot (depot.order.sampled)."""
    for one in order.walk(order.sampled(_view(depot), snapshot, points)):
        yield _entry(one)


def texts(depot: str, snapshot: str, texts: Sequence[str]) -> dict[str, dict]:
    """{id: {revision, kind, tags, bytes}} of the texts named that the
    snapshot holds, each as its listing reads it whole: at its revision as
    of the bound of the lowest part of the snapshot that holds it. A text
    the snapshot does not hold, or that an erasure removed, is left out."""
    view = _view(depot)
    parts = snapshots.sets(view, snapshot)
    reader = view.db.reader()
    found = {}
    for text in texts:
        if (placed := _placed(text)) is None:
            continue
        owner, number = placed
        for _, named, bound, bitmap in parts:
            if named == owner and number in bitmap:
                rows = reader.execute(AT_BOUND, (json.dumps([[text, bound]]),)).fetchall()
                if rows:
                    _, revision, kind, _, size, tags = rows[0]
                    found[text] = {"revision": revision, "kind": kind, "tags": json.loads(tags or "[]"),
                                   "bytes": size}
                break
    return found


def holds(depot: str, snapshot: str, texts: Sequence[str]) -> list[str]:
    """Those of the texts named that a set of the snapshot holds, any part
    of it, in the order given, whether or not an erasure removed them since."""
    held = {}
    for _, owner, _, bitmap in snapshots.sets(_view(depot), snapshot):
        held[owner] = held[owner] | bitmap if owner in held else bitmap
    placed = ((text, _placed(text)) for text in texts)
    return [text for text, place in placed if place is not None and place[0] in held and place[1] in held[place[0]]]


def content(depot: str, text: str, revision: int, piece: int | None = None,
            span: Sequence[int] | None = None) -> Iterator[bytes]:
    """The content of the text at that revision as UTF-8 bytes: the whole
    content version it reads, one part at a time, never whole in memory
    (a plain text's characters, an item's JSON); with piece, that piece of
    a long plain text (depot.pieces); with span, [start, end], its
    characters from start to end, excluded, SPAN of them at a time.
    NotFound when the depot no longer holds that revision, or when the
    text has no such piece."""
    view = _view(depot)
    [one] = _held(view, [(text, revision, piece)])
    if piece is not None:
        yield pieces.encoded(Parted(view.reader(_parts), text, one.parts), piece)
    elif span is not None:
        content = Parted(view.reader(_parts), text, one.parts)
        end = min(span[1], len(content))
        for start in range(span[0], end, SPAN):
            yield content.encoded(start, min(start + SPAN, end))
    else:
        yield from view.reader().encoded(text, one.parts)


class _Content(NamedTuple):
    """The content version a revision reads: its length in characters, its bytes, and its parts, [(hash, length)]."""
    kind: str
    length: int
    bytes: int
    parts: list[tuple[bytes, int]]


def _held(view: Depot, asked: Sequence[tuple[str, int, int | None]]) -> list[_Content]:
    """The content version each (id, revision, piece) of asked reads, in
    order, found in one query. NotFound when the depot does not hold one,
    or when its text has no such piece."""
    pairs = list(dict.fromkeys((text, revision) for text, revision, _ in asked))
    found = {pairs[at]: _Content(kind, length, size, Parted.listed(json.loads(parts)))
             for at, kind, length, size, parts in view.db.reader().execute(HELD, (json.dumps(pairs),)).fetchall()}
    for text, revision, piece in asked:
        one = found.get((text, revision))
        if one is None:
            raise NotFound(f"the depot holds no revision {revision} of the text {text}")
        if piece is not None and (one.kind != PLAIN or piece >= pieces.count(one.length)):
            raise NotFound(f"the text {text} has no piece {piece} at its revision {revision}")
    return [found[text, revision] for text, revision, _ in asked]


def sized_contents(depot: str, asked: Sequence[tuple[str, int, int | None]]) -> Iterator[tuple[int, Iterator[bytes]]]:
    """For each (id, revision, piece) of asked, in order (piece None for a
    whole text): the bytes its content holds, then the content as a stream
    of UTF-8 bytes, to read before the next. Every one is found before the
    first is given: NotFound when the depot does not hold one. Whole texts
    are read many in one query, FETCHED bytes or so of them, and a longer
    one a part at a time. NoPart when an erasure cuts one meanwhile."""
    view = _view(depot)
    held = _held(view, asked)
    return _sized(view, asked, held)


def _sized(view: Depot, asked, held: list[_Content]) -> Iterator[tuple[int, Iterator[bytes]]]:
    together, size = [], 0  # the whole texts to read in one query: [(id, _Content)]
    for (text, _, piece), one in zip(asked, held):
        alone = piece is not None or one.bytes > FETCHED
        if together and (alone or size + one.bytes > FETCHED):
            yield from _together(view, together)
            together, size = [], 0
        if piece is not None:
            data = pieces.encoded(Parted(view.reader(_parts), text, one.parts), piece)
            yield len(data), iter([data])
        elif alone:
            yield one.bytes, view.reader().encoded(text, one.parts)
        else:
            together.append((text, one))
            size += one.bytes
    yield from _together(view, together)


def _together(view: Depot, texts: list[tuple[str, _Content]]) -> Iterator[tuple[int, Iterator[bytes]]]:
    """The bytes and the content of each whole text, their parts read in one query."""
    asked = [(text, hash_.hex()) for text, one in texts for hash_, _ in one.parts]
    values = dict(view.db.reader().execute(PARTS_ASKED, (json.dumps(asked),)).fetchall()) if asked else {}
    at = 0
    for text, one in texts:
        places = range(at, at + len(one.parts))
        at = places.stop
        if missing := [place for place in places if place not in values]:
            raise NoPart(f"the depot holds no part {asked[missing[0]][1]} of the text {text}")
        yield one.bytes, (unpacked(values[place]) for place in places)


def contents(depot: str, asked: Sequence[Sequence]) -> Iterator[bytes]:
    """For each [id, revision, piece] of asked, in order (piece None for a
    whole text, as an entry of the listing names it): its content as UTF-8
    bytes, one value an entry, given as content gives it joined. An entry of
    the listing is never a whole long plain text, which comes as pieces, so
    no value holds more than a piece of one. Each is read once the one
    before it was taken. NotFound when the depot no longer holds one."""
    for text, revision, piece in asked:
        yield b"".join(content(depot, text, revision, piece))


def matched(depot: str, text: str, revision: int, selectors: list[dict], pieced: bool = False
            ) -> list[list[int] | None]:
    """For each quote selector, in order (depot.quotes): None when it
    matches no place or several of the content version the text's revision
    reads, else the pieces its passage lies in when pieced (the text is
    taken as pieces, depot.pieces.holding), [] when not. The text is
    read once for all the selectors, as its parts."""
    view = _view(depot)
    document = Parted(view.reader(_parts), text, view.listed_text(text, revision)["parts"])
    return [None if len(places) != 1 else
            pieces.holding(document, places[0], places[0] + len(selector["exact"])) if pieced else []
            for selector, places in zip(selectors, quotes.find_each(document, selectors))]


def quoted(depot: str, text: str, revision: int) -> list[str]:
    """The ids of the texts the conversation text quotes at that revision,
    from the depot's table quotes."""
    return [one for (one,) in _view(depot).db.reader().execute(
        "SELECT q.text FROM texts_revisions t JOIN quotes q ON q.conversation = t.id AND q.version = t.content_version "
        "WHERE t.id = ? AND t.revision = ?", (text, revision)).fetchall()]


def credits(depot: str, texts: Sequence[Sequence]) -> list[dict]:
    """For each [id, revision] of texts, in order: its credits at that
    revision, {kind, title, authors, address, licenses, tags (the text's
    now: a revision holds none), notice (its id), scores}. NotFound when
    the depot no longer holds one."""
    view = _view(depot)
    found = []
    for text, revision in texts:
        row = view.listed_text(text, revision)
        found.append({key: row[key] for key in CREDITS})
    return found


def licenses(depot: str, named: Sequence[str]) -> list[dict]:
    """{id, name, text} of each license named that the depot holds, in the order given."""
    found = {row["id"]: row for row in _view(depot).rows(
        "SELECT id, name, text FROM licenses WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(list(named)),))}
    return [found[one] for one in named if one in found]


def notices(depot: str, named: Sequence[str]) -> list[dict]:
    """{id, text} of each notice named that the depot holds, in the order given."""
    found = {row["id"]: {"id": row["id"], "text": row["text"]} for row in _view(depot).rows(
        "SELECT id, text FROM notices WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(list(named)),))}
    return [found[one] for one in named if one in found]


def erasures(depot: str, since: int = 0) -> dict:
    """The erasures the depot has carried out after the mark since (0:
    every one), and the mark to ask from next: {mark, erasures: in the
    order of their ids, each {id, change (the change number of the revision
    that carried it out, in the numbering of the depot that owns it),
    texts (the ids of the texts it removed or cut, each once, in the order
    its request names them)}}. The mark rises with every erasure revision
    the depot gains, written here or brought by a pull
    (depot.snapshots.last_erasure); an erasure counts after since when
    the first of its revisions that holds what it erased came after it. A
    change number cannot be the mark: a pull brings revisions that keep
    their upstream's change numbers, which can be lower than the ones this
    depot has given already."""
    view = _view(depot)
    mark = snapshots.last_erasure(view)
    rows = view.rows(
        "SELECT e.id, c.change, e.needles FROM erasures e JOIN erasures_revisions c ON c.rowid = (SELECT min(r.rowid) "
        "FROM erasures_revisions r WHERE r.id = e.id AND r.erased IS NOT NULL) "
        "WHERE e.erased IS NOT NULL AND c.rowid > ? AND c.rowid <= ? ORDER BY e.id", (since, mark))
    return {"mark": mark, "erasures": [
        {"id": row["id"], "change": row["change"],
         "texts": list(dict.fromkeys(needle["text"] for needle in row["needles"]))} for row in rows]}

