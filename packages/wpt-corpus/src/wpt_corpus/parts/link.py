"""A part's selection's end of its exchange with the freight
(docs/api/freight.md, "A part's selection"): the questions it asks on its
standard output, the answers it reads on its standard input, each message
one line of JSON, the freight's `contents` followed by its bytes.

    Link.open()               read the freight's start: the part, its settings, the snapshot, the preparation
    link.rows(kinds)          every row of the snapshot of those kinds, in the depot's order, page after page
    link.earlier()            what the earlier parts took, by kind and by plain tag set
    link.contents(items)      the content of each item, in order
    link.weigh(items)         the weight of each item in the preparation's unit, in order
    link.matched(id, selectors, pieced)   where each quote selector matches in that text
    link.choose(items)        add items to the part, in order
    link.log(text, level)     a line for the job's log
    link.done(result)         the selection's end, with what it says of itself
    run(choose)               open the link, call choose(link), say done with its result, or failed with
                              the reason of the error it raised

An item is {"id", "piece"} (piece None for a whole text), as a row names it,
and to choose, {"id", "piece", "pool"}, pool a label the preparation gets
with the item.
"""

import json
import sys

PAGE = 4096  # rows asked for at a time
ASKED = 4096  # items one question names at most, as the freight accepts


class Link:
    """The exchange with the freight, on the byte streams given."""

    def __init__(self, stdin, stdout):
        self.stdin, self.stdout = stdin, stdout
        start = self._read("start")
        self.part, self.parts, self.earlier_parts = start["part"], start["parts"], start["earlier"]
        self.settings, self.snapshot, self.preparation = start["settings"], start["snapshot"], start["preparation"]
        self.summary = self.snapshot["summary"]

    @classmethod
    def open(cls) -> "Link":
        return cls(sys.stdin.buffer, sys.stdout.buffer)

    def _send(self, message: dict):
        self.stdout.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
        self.stdout.flush()

    def _read(self, wanted: str) -> dict:
        line = self.stdin.readline()
        if not line:
            raise EOFError(f"the freight closed the exchange where {wanted} was due")
        message = json.loads(line)
        if message.get("type") != wanted:
            raise ValueError(f"the freight answered {message.get('type')} where {wanted} was due")
        return message

    def rows(self, kinds=None):
        """Every row of the snapshot of those kinds (None: every kind), in the depot's order: {key, owner, number,
        id, piece, name, revision, kind, tags, bytes, earlier (the earlier part that took its text, or None)}."""
        after = None
        while True:
            self._send({"type": "rows", "after": after, "limit": PAGE, "kinds": list(kinds) if kinds else None})
            page = self._read("rows")
            yield from page["rows"]
            if not page["more"]:
                return
            after = page["next"]

    def earlier(self) -> dict:
        """What the earlier parts took: {kinds: {kind: {texts, bytes}}, plain_tagsets: {tags sorted and joined by
        NUL: {texts, bytes}}}, every row of a text one took counted."""
        self._send({"type": "earlier"})
        found = self._read("earlier")
        return {"kinds": found["kinds"], "plain_tagsets": found["plain_tagsets"]}

    def contents(self, items: list[dict]) -> list[bytes]:
        """The content of each item, in order: a plain text's UTF-8 text, a piece's, an item's JSON."""
        found = []
        for start in range(0, len(items), ASKED):
            self._send({"type": "contents", "items": [_named(one) for one in items[start:start + ASKED]]})
            message = self._read("contents")
            data = self.stdin.read(message["bytes"])
            at = 0
            for size in message["sizes"]:
                found.append(data[at:at + size])
                at += size
        return found

    def weigh(self, items: list[dict]) -> list[int]:
        """The weight of each item in the preparation's unit, in order."""
        found = []
        for start in range(0, len(items), ASKED):
            self._send({"type": "weigh", "items": [_named(one) for one in items[start:start + ASKED]]})
            found += self._read("weights")["weights"]
        return found

    def matched(self, text: str, selectors: list[dict], pieced: bool = False) -> list:
        """Where each quote selector matches in the text, at the revision the snapshot reads: None (no place or
        several), [] or, with pieced, the pieces its passage lies in."""
        self._send({"type": "match", "id": text, "selectors": selectors, "pieced": pieced})
        return self._read("matched")["places"]

    def choose(self, items: list[dict]):
        """Add the items to the part, after those chosen before, in order."""
        for start in range(0, len(items), ASKED):
            self._send({"type": "choose", "items": [{**_named(one), "pool": one.get("pool") or ""}
                                                    for one in items[start:start + ASKED]]})

    def log(self, text: str, level: str = "INFO"):
        self._send({"type": "log", "level": level, "text": text})

    def done(self, result: dict):
        self._send({"type": "done", "result": result})

    def failed(self, reason: str):
        self._send({"type": "failed", "reason": reason})


def _named(item: dict) -> dict:
    return {"id": item["id"], "piece": item.get("piece")}


def run(choose):
    """The program of a part's selection: open the link, call choose(link), and say done with what it returns,
    or failed with the reason of the error it raises."""
    link = Link.open()
    try:
        result = choose(link)
    except Exception as error:  # noqa: BLE001 every failure is told to the freight
        link.failed(f"{type(error).__name__}: {error}")
        sys.exit(1)
    link.done(result or {})
