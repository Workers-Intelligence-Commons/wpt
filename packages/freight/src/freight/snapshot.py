"""The answers to the code's reads of its snapshot (docs/api/freight.md,
"Reading the snapshot"): each a read call of depot.api, its depot and
snapshot filled in by the freight, each text it names checked against the
snapshot, and each text revision an answer gives marked in the read log
(freight.reads) with the flag of what it gave.

The freight decides nothing here: it refuses a text the snapshot does not
hold and a revision other than the one the snapshot reads, so no other
state of the depot reaches a delivery, and answers the rest as the depot
does.

The calls that read content (AHEAD) are answered in three steps, so the
depot's reads can be made ahead on other processes (freight.readers) while
the checks and the marks keep the order of the calls: prepared checks the
call and gives what fetch reads, fetch reads it from the depot alone, and
the finish prepared gave marks the log and makes the answer.

    Snapshot(source, row, section).answer(call, args)   (the answer, its bytes or None)
        prepared(call, args)                             (what fetch takes, finish) of a call of AHEAD
    fetch(source, call, args)                            the depot's reads of a call of AHEAD
    CALLS, AHEAD                                         the calls answered, those whose reads may run ahead
"""

from depot import api

PAGE = 4096  # listing entries an answer holds when the code names no limit
MOST_PAGE = 65536  # and at most
MOST_ASKED = 4096  # entries one contents call names at most


class Refusal(ValueError):
    """A call the freight does not answer: the job fails with this reason."""


def place(entry: dict) -> list:
    """An entry's place in the listing, [key, owner, number, piece (-1 for a whole text)]: what `after` names."""
    return [entry["key"], entry["owner"], entry["number"], -1 if entry["piece"] is None else entry["piece"]]


class Snapshot:
    """The snapshot of the depot at the address source, as its row (depot.api.snapshot) says, the revisions read
    marked in section (freight.reads.Section)."""

    def __init__(self, source: str, row: dict, section):
        self.source, self.row, self.id, self.section = source, row, row["id"], section
        self._live = None  # (the place the last page ended at, the listing that goes on from it)

    def answer(self, call: str, args: dict) -> tuple[object, bytes | None]:
        """The answer to a read call of depot.api with those arguments, and its bytes for a call that gives content.
        Refusal for a call not in CALLS, arguments it does not take, or a text the snapshot does not read."""
        if call not in CALLS:
            raise Refusal(f"the freight answers the depot calls {', '.join(CALLS)}, not {call!r}")
        if not isinstance(args, dict):
            raise Refusal(f"a depot call's args are an object: {args!r}")
        if call in AHEAD:
            asked, finish = self.prepared(call, args)
            return finish(fetch(self.source, call, asked))
        return getattr(self, f"_{call}")(**args)

    def prepared(self, call: str, args: dict) -> tuple[list, object]:
        """(what fetch takes for the call, finish(what fetch gave): the answer and its bytes, the log marked) of a
        call of AHEAD, its texts checked against the snapshot. Refusal as answer says."""
        if not isinstance(args, dict):
            raise Refusal(f"a depot call's args are an object: {args!r}")
        return getattr(self, f"_{call}")(**args)

    # What a text named must be

    def _revisions(self, texts: list[str]) -> dict[str, int]:
        """{id: the revision the snapshot reads} of the texts. Refusal for one the snapshot does not hold."""
        found = {text: self.section.revision(text) for text in texts}
        missing = [text for text, revision in found.items() if revision is None]
        if missing:
            known = api.texts(self.source, self.id, missing)
            for text in missing:
                if text not in known:
                    raise Refusal(f"{text!r} is no text of the snapshot {self.row['name']}")
                found[text] = known[text]["revision"]
        return found

    def _checked(self, pairs: list) -> list[tuple[str, int]]:
        """[(id, revision)] of the pairs. Refusal for a revision other than the one the snapshot reads."""
        pairs = [(text, revision) for text, revision in pairs]
        known = self._revisions([text for text, _ in pairs])
        for text, revision in pairs:
            if known[text] != revision:
                raise Refusal(f"the snapshot {self.row['name']} reads {text} at revision {known[text]}, not "
                              f"{revision!r}")
        return pairs

    def _marked(self, entries, flag: str) -> list[dict]:
        entries = list(entries)
        for entry in entries:
            self.section.mark(entry["id"], entry["revision"], flag)
        return entries

    # The calls

    def _listing(self, after=None, limit=None):
        limit = PAGE if limit is None else limit
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MOST_PAGE:
            raise Refusal(f"a listing's limit is a whole number from 1 to {MOST_PAGE}: {limit!r}")
        if after is not None and (not isinstance(after, list) or len(after) != 4):
            raise Refusal(f"after is the place of an entry, [key, owner, number, piece]: {after!r}")
        if self._live is not None and self._live[0] == after:
            listing = self._live[1]
        else:
            listing = iter(api.listing(self.source, self.id, after))
        found = []
        while len(found) < limit and (entry := next(listing, None)) is not None:
            found.append(entry)
        ended = len(found) < limit
        self._live = None if ended else (place(found[-1]), listing)
        return {"entries": self._marked(found, "listed"), "after": None if ended else place(found[-1])}, None

    def _listing_size(self):
        return api.listing_size(self.source, self.id), None

    def _sampled(self, points):
        return self._marked(api.sampled(self.source, self.id, points), "listed"), None

    def _texts(self, texts):
        found = api.texts(self.source, self.id, list(texts))
        for text, one in found.items():
            self.section.mark(text, one["revision"], "listed")
        return found, None

    def _holds(self, texts):
        held = api.holds(self.source, self.id, list(texts))
        # a text an erasure removed since has no revision to read: nothing of it reaches the code but its id
        for text, one in api.texts(self.source, self.id, held).items():
            self.section.mark(text, one["revision"], "held")
        return held, None

    def _content(self, text, revision, piece=None, span=None):
        [(text, revision)] = self._checked([(text, revision)])

        def finish(content):
            self.section.mark(text, revision, "content")
            return None, content
        return [text, revision, piece, span], finish

    def _contents(self, asked):
        if not isinstance(asked, list) or len(asked) > MOST_ASKED:
            raise Refusal(f"contents names at most {MOST_ASKED} entries, [id, revision, piece] each")
        asked = [(text, revision, piece) for text, revision, piece in asked]
        self._checked([(text, revision) for text, revision, _ in asked])

        def finish(found):
            for text, revision, _ in asked:
                self.section.mark(text, revision, "content")
            return [len(one) for one in found], b"".join(found)
        return [list(one) for one in asked], finish

    def _matched(self, text, revision, selectors, pieced=False):
        [(text, revision)] = self._checked([(text, revision)])

        def finish(places):
            self.section.mark(text, revision, "places")
            return places, None
        return [text, revision, list(selectors), bool(pieced)], finish

    def _quoted(self, text, revision):
        [(text, revision)] = self._checked([(text, revision)])

        def finish(found):
            self.section.mark(text, revision, "quotes")
            return found, None
        return [text, revision], finish

    def _credits(self, texts):
        pairs = self._checked(texts)
        found = api.credits(self.source, pairs)
        for text, revision in pairs:
            self.section.mark(text, revision, "credits")
        return found, None

    def _licenses(self, named):
        return api.licenses(self.source, list(named)), None

    def _notices(self, named):
        return api.notices(self.source, list(named)), None


def fetch(source: str, call: str, asked: list):
    """What the depot at the address source gives for a call of AHEAD, its arguments as prepared gives them: the
    content's bytes (content), each entry's (contents), the places (matched) or the texts quoted (quoted). It reads
    the depot alone, so it runs on any thread or process."""
    if call == "content":
        return b"".join(api.content(source, *asked))
    if call == "contents":
        return list(api.contents(source, asked))
    if call == "matched":
        return api.matched(source, *asked)
    return api.quoted(source, *asked)


AHEAD = ("content", "contents", "matched", "quoted")
CALLS = ("listing", "listing_size", "sampled", "texts", "holds", "content", "contents", "matched", "quoted",
         "credits", "licenses", "notices")
