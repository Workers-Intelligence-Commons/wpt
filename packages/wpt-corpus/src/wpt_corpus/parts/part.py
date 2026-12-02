"""What one part of a job sees of the snapshot: what the rule of
wpt_corpus.parts.shares reads and where its choices go.

A job fills its parts one after the other, and a part leaves out every
text an earlier part of the same job took. What each part took is kept in
the job's store (docs/api/freight.md, "The store") once the part is
filled: the ids of its texts (TOOK), and its census (CENSUS), the texts and
bytes it took by kind and by plain tag set, which a later part's budget
is reckoned from.

    Part(freight, name, earlier, kinds, choose)   a part named name, after the earlier parts named, taking those kinds
    part.rows(kinds)                  every entry of the listing of those kinds, `earlier` the part that took its text
    part.earlier()                    what the earlier parts took: {kinds, plain_tagsets}
    part.contents(items)              the content of each item, in order
    part.matched(id, revision, selectors, pieced)   where quote selectors match in a text
    part.choose(items)                the items go to the part's choose, in order
    part.keep(freight)                keep in the store what the part took, for the parts after it

An item is a row of the listing, with `pool`, the label of the share it
was taken for.
"""

import json

from ..exchange import ASKED

PLAIN = "plain"
TOOK, CENSUS = "took/", "census/"  # the store's names of a part's texts and census


class Part:
    """One part of a job, its earlier parts named, its choices going to choose(items)."""

    def __init__(self, freight, name: str, earlier: list[str], kinds, choose):
        self.freight, self.name, self.kinds, self._choose = freight, name, list(kinds), choose
        self.earlier_parts = list(earlier)
        self.summary = freight.summary
        self.snapshot = freight.snapshot
        self._took = {}  # id: the earlier part that took it
        for part in self.earlier_parts:
            for text in (freight.get(TOOK + part) or b"").decode("utf-8").split("\n"):
                if text:
                    self._took.setdefault(text, part)
        self.taken = set()  # the ids of the texts this part took
        self.pieced = set()  # the ids of the long texts it took pieces of
        self.census = {"kinds": {}, "plain_tagsets": {}}

    def rows(self, kinds=None):
        """Every entry of the listing of those kinds (None: every kind), in the depot's order, each with
        `earlier`, the earlier part that took its text, or None."""
        for entry in self.freight.listing(kinds):
            yield {**entry, "earlier": self._took.get(entry["id"])}

    def earlier(self) -> dict:
        """What the earlier parts took: {kinds: {kind: {texts, bytes}}, plain_tagsets: {tags sorted and joined by
        NUL: {texts, bytes}}}, every entry of a text one took counted."""
        found = {"kinds": {}, "plain_tagsets": {}}
        for part in self.earlier_parts:
            census = self.freight.get(CENSUS + part) or {}
            for field in ("kinds", "plain_tagsets"):
                for key, held in (census.get(field) or {}).items():
                    into = found[field].setdefault(key, {"texts": 0, "bytes": 0})
                    into["texts"] += held["texts"]
                    into["bytes"] += held["bytes"]
        return found

    def contents(self, items: list[dict]) -> list[bytes]:
        return self.freight.contents([[one["id"], one["revision"], one.get("piece")] for one in items])

    def matched(self, text: str, revision: int, selectors: list[dict], pieced: bool = False) -> list:
        """Where each quote selector matches in the text at that revision: None (no place or several), [] or, with
        pieced, the pieces its passage lies in."""
        return self.freight.depot("matched", text=text, revision=revision, selectors=selectors, pieced=pieced)

    def choose(self, items: list[dict]):
        """The items join the part, in order. A whole text is counted into its census here, a long text taken as
        pieces once the part is filled (keep)."""
        for one in items:
            self.taken.add(one["id"])
            if one.get("piece") is not None:
                self.pieced.add(one["id"])
            else:
                self._count(one["kind"], one["tags"], one["bytes"])
        if items:
            self._choose(items)

    def _count(self, kind: str, tags, size: int):
        """Count one text of that kind, tags and bytes into the census."""
        keys = [("kinds", kind)] + ([("plain_tagsets", "\0".join(sorted(set(tags or ()))))] if kind == PLAIN else [])
        for field, key in keys:
            held = self.census[field].setdefault(key, {"texts": 0, "bytes": 0})
            held["texts"] += 1
            held["bytes"] += size

    def keep(self):
        """Keep in the store what the part took, for the parts after it: every long text it took pieces of counted
        whole, since a later part leaves out every piece of a text an earlier part took."""
        pieced = sorted(self.pieced)
        for start in range(0, len(pieced), ASKED):
            for found in self.freight.depot("texts", texts=pieced[start:start + ASKED]).values():
                self._count(found["kind"], found["tags"], found["bytes"])
        self.freight.put(TOOK + self.name, data="\n".join(sorted(self.taken)).encode("utf-8"))
        self.freight.put(CENSUS + self.name, value=json.loads(json.dumps(self.census)))
