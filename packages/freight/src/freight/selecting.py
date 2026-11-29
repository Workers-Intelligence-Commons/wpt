"""The freight's side of a part's selection: the program its code makes,
run in the sandbox, asks for the snapshot's rows and what it needs of them,
and says the items the part takes, in order (docs/api/freight.md, "A
part's selection").

The freight answers every question and decides nothing: which rows the
code reads, which it takes, in which order and how many are the code's.
What the freight gives is the snapshot (its summary in `start`), its rows
in the depot's order (each marked with the earlier part that took its
text, if one did), what earlier parts took in all, the contents of rows,
their weights in the part's preparation's unit (asked of the preparation)
and where a quote matches. It checks only that what the code names is a
row it was given, so no text outside the snapshot, and no revision other
than the snapshot's, can reach a delivery.

The rows given are kept in a local table of the part's work folder
(rows.sqlite), which the checks and the chosen items read. The chosen items
go, as they come, into a file of JSON lines (the chosen file): each
{id, piece, name, revision, kind, bytes, tags, pool, weight}, weight the one
the preparation gave when the code asked for it, else null.

    Selector(...).run(code_folder, entry, settings, box)   the selection's result; the chosen file written
"""

import json
import sqlite3
from pathlib import Path

from depot import api
from wic_utils.lines import say

from .exchange import Program, ProgramFailed

PAGE = 4096  # rows a page holds when the code names no limit
MOST_PAGE = 65536  # and at most
MOST_ASKED = 4096  # items one question for contents or weights names at most


def place(row: dict) -> list:
    """A row's place in the depot's order, [key, owner, number, piece (-1 for a whole text)]: what `after` names."""
    return [str(row["key"]), row["owner"], row["number"], -1 if row["piece"] is None else row["piece"]]


def tagset(tags) -> str:
    """The key of a plain text's tags in a snapshot's summary: sorted and joined by NUL."""
    return "\0".join(sorted(tags))


class Selector:
    """The selection of the part name, the parts before it named earlier: source, the depot's address; snapshot,
    its row (depot.api.snapshot); took, the connection whose table took holds {id, part} of every text an earlier
    part took; preparation, the part's preparation (freight.exchange.Preparation), which weighs; refs, called with
    a count, the first of that many new refs; work, the part's work folder; chosen, the path of the chosen file."""

    def __init__(self, name: str, parts: list[str], source: str, snapshot: dict, took: sqlite3.Connection,
                 preparation, refs, work: Path, chosen: Path, log=say):
        self.name, self.parts, self.source, self.snapshot = name, parts, source, snapshot
        self.earlier = parts[:parts.index(name)]
        self.took, self.preparation, self.refs, self.log = took, preparation, refs, log
        self.work, self.chosen_path = work, chosen
        self._live = None  # (the place the last page ended at, the listing that goes on from it)

    def run(self, code_folder: Path, entry: str, settings: dict, box) -> dict:
        """Run the selection's code to its end: its result. The chosen file holds the items it chose, in order.
        ProgramFailed when the code fails or names what it was not given."""
        self.work.mkdir(parents=True, exist_ok=True)
        rows_path = self.work / "rows.sqlite"
        rows_path.unlink(missing_ok=True)
        self.rows = sqlite3.connect(rows_path, isolation_level=None)
        self.rows.execute("PRAGMA journal_mode = OFF")
        self.rows.execute("PRAGMA synchronous = OFF")
        self.rows.execute("CREATE TABLE rows (id TEXT NOT NULL, piece INTEGER NOT NULL, name TEXT NOT NULL, "
                          "revision INTEGER NOT NULL, kind TEXT NOT NULL, bytes INTEGER NOT NULL, tags TEXT NOT NULL, "
                          "weight INTEGER, chosen INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (id, piece)) WITHOUT ROWID")
        self.count = 0
        ready = self.preparation.ready
        start = {"type": "start", "part": self.name, "parts": self.parts, "earlier": self.earlier,
                 "settings": settings,
                 "snapshot": {key: self.snapshot[key] for key in ("name", "owner", "at_change", "digest", "summary")},
                 "preparation": {"unit": ready.get("unit"), "weighs": bool(ready.get("weighs")),
                                 "kinds": list(ready.get("kinds") or [])}}
        name = f"{self.name}'s selection"
        try:
            with Program(name, code_folder, entry, box, log=self.log) as program, \
                    open(self.chosen_path, "w", encoding="utf-8", newline="\n") as chosen:
                self.program, self.chosen = program, chosen
                program.send(start)
                while True:
                    message, _ = program.next()
                    kind = message["type"]
                    if kind == "done":
                        program.finish()
                        result = message.get("result")
                        return {} if result is None else result
                    answer = {"rows": self._rows, "earlier": self._earlier, "contents": self._contents,
                              "weigh": self._weigh, "match": self._match, "choose": self._choose}.get(kind)
                    if answer is None:
                        raise ProgramFailed(f"{name} sent {kind}, which the freight does not answer")
                    try:
                        answer(message)
                    except (KeyError, TypeError, ValueError) as error:
                        raise ProgramFailed(f"{name} sent a {kind} the freight cannot answer: {error}") from None
        finally:
            self.rows.close()

    # The answers

    def _rows(self, message: dict):
        """A page of the snapshot's rows after the place `after` (None: from the first), of the kinds named (none:
        every kind), at most `limit`: {rows, next (the place of the last row passed, which the next page goes on
        after), more (whether rows follow)}."""
        after, kinds = message.get("after"), message.get("kinds") or None
        limit = min(int(message.get("limit") or PAGE), MOST_PAGE)
        if after is not None and (not isinstance(after, list) or len(after) != 4):
            raise ValueError(f"after is the place of a row, [key, owner, number, piece]: {after!r}")
        if self._live is not None and self._live[0] == after:
            listing = self._live[1]
        else:
            listing = iter(api.listing(self.source, self.snapshot["id"], after))
        found, passed, more = [], after, True
        while len(found) < limit:
            row = next(listing, None)
            if row is None:
                more = False
                break
            passed = place(row)
            if kinds is None or row["kind"] in kinds:
                found.append(row)
        self._live = (passed, listing) if more else None
        marks = self._marks([row["id"] for row in found])
        self.rows.executemany("INSERT OR IGNORE INTO rows (id, piece, name, revision, kind, bytes, tags) VALUES "
                              "(?, ?, ?, ?, ?, ?, ?)",
                              [(row["id"], -1 if row["piece"] is None else row["piece"], row["name"], row["revision"],
                                row["kind"], row["bytes"], json.dumps(row["tags"], ensure_ascii=False))
                               for row in found])
        self.program.send({"type": "rows", "rows": [{**row, "earlier": marks.get(row["id"])} for row in found],
                           "next": passed, "more": more})

    def _marks(self, ids: list[str]) -> dict[str, str]:
        """{id: the earlier part that took it} of those ids an earlier part took."""
        if not ids or not self.earlier:
            return {}
        return dict(self.took.execute("SELECT t.id, t.part FROM took t JOIN json_each(?) j ON t.id = j.value",
                                      (json.dumps(ids),)).fetchall())

    def _earlier(self, message: dict):
        """What the earlier parts took, in the shape of the summary's: {kinds: {kind: {texts, bytes}},
        plain_tagsets: {tags sorted and joined by NUL: {texts, bytes}}}, every row of a text one took counted (all
        its pieces, a text once)."""
        kinds, tagsets = {}, {}
        if self.earlier and self.took.execute("SELECT 1 FROM took LIMIT 1").fetchone():
            batch = []

            def count(rows):
                marks = self._marks([row["id"] for row in rows])
                for row in rows:
                    if row["id"] not in marks:
                        continue
                    first = int(row["piece"] in (None, 0))
                    into = [kinds.setdefault(row["kind"], {"texts": 0, "bytes": 0})]
                    if row["kind"] == "plain":
                        into.append(tagsets.setdefault(tagset(row["tags"]), {"texts": 0, "bytes": 0}))
                    for one in into:
                        one["texts"] += first
                        one["bytes"] += row["bytes"]
            for row in api.listing(self.source, self.snapshot["id"]):
                batch.append(row)
                if len(batch) >= PAGE:
                    count(batch)
                    batch = []
            count(batch)
        self.program.send({"type": "earlier", "kinds": kinds, "plain_tagsets": tagsets})

    def _given(self, items: list) -> list[tuple]:
        """The rows of items ([{id, piece}]) as the table keeps them, (id, piece, name, revision, kind, bytes, tags,
        weight). ValueError for an item that is no row the code was given."""
        if len(items) > MOST_ASKED:
            raise ValueError(f"{len(items)} items in one question, more than {MOST_ASKED}")
        found = []
        for item in items:
            piece = -1 if item.get("piece") is None else item["piece"]
            row = self.rows.execute("SELECT id, piece, name, revision, kind, bytes, tags, weight FROM rows "
                                    "WHERE id = ? AND piece = ?", (item["id"], piece)).fetchone()
            if row is None:
                raise ValueError(f"{item['id']}{'' if piece < 0 else f'#{piece}'} is no row the freight gave")
            found.append(row)
        return found

    def _contents(self, message: dict):
        """The content of each item, as one message: {sizes} and every content after it, in order."""
        rows = self._given(message["items"])
        found = list(api.contents(self.source, [(row[0], row[3], None if row[1] < 0 else row[1]) for row in rows]))
        self.program.send({"type": "contents", "sizes": [len(one) for one in found]}, b"".join(found))

    def _weigh(self, message: dict):
        """The weight of each item in the preparation's unit: {weights}, in order. An item weighed before keeps its
        weight."""
        if not self.preparation.ready.get("weighs"):
            raise ValueError("the part's preparation weighs nothing")
        rows = self._given(message["items"])
        missing = [row for row in rows if row[7] is None]
        if missing:
            contents = api.contents(self.source, [(row[0], row[3], None if row[1] < 0 else row[1])
                                                  for row in missing])
            weights = self.preparation.weigh([(row[4], content) for row, content in zip(missing, contents)],
                                             self.refs(len(missing)))
            self.rows.executemany("UPDATE rows SET weight = ? WHERE id = ? AND piece = ?",
                                  [(weight, row[0], row[1]) for row, weight in zip(missing, weights)])
            known = {(row[0], row[1]): weight for row, weight in zip(missing, weights)}
        else:
            known = {}
        self.program.send({"type": "weights", "weights": [row[7] if row[7] is not None else known[(row[0], row[1])]
                                                           for row in rows]})

    def _match(self, message: dict):
        """Where each quote selector of the text `id` matches, as depot.api.matched says it of the revision the
        snapshot reads: {places}, each None (no place or several), [] or, with `pieced`, the pieces its passage
        lies in."""
        row = self.rows.execute("SELECT revision FROM rows WHERE id = ? LIMIT 1", (message["id"],)).fetchone()
        if row is None:
            raise ValueError(f"{message['id']} is no row the freight gave")
        places = api.matched(self.source, message["id"], row[0], list(message["selectors"]),
                             bool(message.get("pieced")))
        self.program.send({"type": "matched", "places": places})

    def _choose(self, message: dict):
        """Add the items to the part, in order, each once: written to the chosen file."""
        for item, row in zip(message["items"], self._given(message["items"])):
            pool = item.get("pool") or ""
            if not isinstance(pool, str):
                raise ValueError(f"an item's pool is text: {pool!r}")
            done = self.rows.execute("UPDATE rows SET chosen = 1 WHERE id = ? AND piece = ? AND chosen = 0",
                                     (row[0], row[1]))
            if not done.rowcount:
                raise ValueError(f"{row[2]} is chosen twice")
            self.chosen.write(json.dumps({"id": row[0], "piece": None if row[1] < 0 else row[1], "name": row[2],
                                          "revision": row[3], "kind": row[4], "bytes": row[5],
                                          "tags": json.loads(row[6]), "pool": pool, "weight": row[7]},
                                         ensure_ascii=False, separators=(",", ":")) + "\n")
            self.count += 1
