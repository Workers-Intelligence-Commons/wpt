"""WPT's rule for what a part of a job takes in a snapshot, read through
what the part sees of it (wpt_corpus.parts.part.Part). The parts of a
corpus, a vocabulary's sample and a measure's call it with their own
kinds, shares, size and alpha.

    take(part, kinds, shares, size, alpha)   choose the part's items, in order: what it says of itself

The rule:

- the part takes only the kinds its job prepares, of those named, and
  leaves out every text an earlier part of the job took;
- a plain text counts for the first share whose tag it has ([{tag, share}]
  in order), and one with none of their tags is left out; with no shares,
  every plain text is one pool;
- with a size, in bytes, the items (every kind but plain) first take their
  natural part of it, the part of the bytes the part could take without a
  size that the items hold, filled in the order as one pool (Fill); each
  share then has its proportion of what the items left;
- without a size, every item is taken; with shares, the scarcest share
  (the fewest bytes for its proportion) takes every text, each other its
  proportion of the scarcest's bytes; with neither, every plain text;
- a pool whose budget is limited splits it over its plain tag sets, the
  tags of its texts but the share's own (wpt_corpus.parts.balance, at
  alpha), each tag set's part of the budget the bytes its fraction gives,
  in whole bytes; each tag set then fills its part as
  wpt_corpus.parts.fill.Fill says, in the snapshot's order;
- the bytes are those the rows give, and the bytes of each tag set the
  part may take come from the snapshot's summary, less what earlier parts
  took (part.earlier);
- a conversation is taken once every plain text is chosen, and only when
  each passage its excerpts quote lies in a plain text this part took (in
  pieces it took, for a text taken as pieces) and its selector matches
  exactly one place; else it is left out, counted in left_out.
"""

import json
import math
from typing import NamedTuple

from .balance import ALPHA, balance
from .fill import Fill

PLAIN, CONVERSATION = "plain", "conversation"
BATCH = 1024  # rows decided at a time
HELD = 256  # conversations read at a time
LEFT_OUT, UNMATCHED = "quoted text left out", "quote unmatched"
KEPT_SETS = 10_000  # the tags of rows kept with their tag set, at most


class Entry(NamedTuple):
    """A row of the snapshot as the rule reads it: tags a tuple, pool the index of its share (None: an item),
    tagset the tag set it counts for in its share (tagset_of; None: an item), revision and name as the listing
    gives them."""
    id: str
    piece: int | None
    kind: str
    tags: tuple
    bytes: int
    pool: int | None
    tagset: tuple | None
    revision: int
    name: str

    def item(self, pool: str) -> dict:
        """The item a part chooses: the entry, its pool the label of its share."""
        return {"id": self.id, "piece": self.piece, "kind": self.kind, "tags": list(self.tags), "bytes": self.bytes,
                "revision": self.revision, "name": self.name, "pool": pool}


def tagset_of(tags, share: str | None) -> tuple:
    """The tag set a plain text of those tags counts for in the share of that tag (None: no shares): its tags
    but the share's own, each once, sorted."""
    return tuple(sorted(set(tags) - {share}))


def take(link, kinds=None, shares=None, size=None, alpha=ALPHA) -> dict:
    """Choose the part's items through link, the part (wpt_corpus.parts.part.Part), as the module says: kinds the
    kinds it takes (None: every kind its job prepares), shares [{tag, share}] (None or empty: none), size the most
    bytes it takes (None: no limit), alpha the exponent of the balancing by tag. What it says of itself: {texts,
    left_out}."""
    shares = shares or None
    prepared = set(link.kinds)
    taken = sorted(kind for kind in prepared if not kinds or kind in kinds)
    tags = [one["tag"] for one in shares] if shares else None
    census = _census(link, shares, taken)
    keep_quoted = CONVERSATION in taken
    known = {}  # (pool, a row's tags): its tag set, a few kept

    def entries():
        for row in link.rows(taken):
            if row["earlier"] is not None:
                continue
            tagged = tuple(row["tags"] or ())
            if row["kind"] != PLAIN:
                yield Entry(row["id"], row["piece"], row["kind"], tagged, row["bytes"], None, None, row["revision"],
                            row["name"])
                continue
            pool = 0 if tags is None else next((at for at, tag in enumerate(tags) if tag in tagged), None)
            if pool is None:
                continue
            tagset = known.get((pool, tagged))
            if tagset is None:
                if len(known) >= KEPT_SETS:
                    known.clear()
                tagset = known[pool, tagged] = tagset_of(tagged, None if tags is None else tags[pool])
            yield Entry(row["id"], row["piece"], row["kind"], tagged, row["bytes"], pool, tagset, row["revision"],
                        row["name"])

    items = None  # every item, or the (id, piece) of those taken
    if size is not None:
        items, weight = _limit_items(entries, census, shares, size)
        budget = _proportions(shares, size - weight)
    elif shares is not None:
        budget = _byte_budget(census, shares, link.snapshot["name"])
    else:
        budget = None
    fill = None if budget is None else Fill(_balanced(census["tagsets"], budget, alpha))
    took = {}  # id: the pieces taken (None: whole), for the conversations' quotes
    revisions = {}  # id: the revision of a plain text taken, for the conversations' quotes
    held = []  # the conversations taken (their entries), checked once every plain text is chosen
    found = {"texts": 0}

    def decide(batch):
        out = []
        for one in batch:
            if one.kind != PLAIN:
                if items is not None and (one.id, one.piece) not in items:
                    continue
                if one.kind == CONVERSATION:
                    held.append(one)
                    continue
            elif fill is not None and not fill.take((one.pool, one.tagset), one.bytes):
                continue
            if one.kind == PLAIN and keep_quoted:
                took.setdefault(one.id, set()).add(one.piece)
                revisions[one.id] = one.revision
            out.append(one.item(tags[one.pool] if tags and one.kind == PLAIN else ""))
        found["texts"] += len(out)
        link.choose(out)

    last_item = max(items.values(), default=-1) if items is not None else None
    batch = []
    for at, one in enumerate(entries()):
        if size is not None and fill.done() and (last_item is None or at > last_item):
            break
        batch.append(one)
        if len(batch) >= BATCH:
            decide(batch)
            batch = []
    if batch:
        decide(batch)
    found["left_out"] = _conversations(link, held, took, revisions, found)
    return found


def _census(link, shares, taken) -> dict:
    """{pool_bytes, tagsets, item_bytes, items} of what the part may take without a size: the snapshot's
    summary, less what earlier parts took; tagsets {pool: {tag set (tagset_of): its bytes}}."""
    summary = link.summary
    earlier = link.earlier() if link.earlier_parts else {"kinds": {}, "plain_tagsets": {}}
    tags = [one["tag"] for one in shares] if shares else None
    pools = range(len(tags) if tags else 1)
    pool_bytes, tagsets = dict.fromkeys(pools, 0), {pool: {} for pool in pools}
    if PLAIN in taken:
        for joined, (texts, _, size) in summary["plain_tagsets"].items():
            size = max(0, size - (earlier["plain_tagsets"].get(joined) or {"bytes": 0})["bytes"])
            held = joined.split("\0") if joined else []
            pool = 0 if tags is None else next((at for at, tag in enumerate(tags) if tag in held), None)
            if pool is not None:
                pool_bytes[pool] += size
                tagset = tagset_of(held, None if tags is None else tags[pool])
                tagsets[pool][tagset] = tagsets[pool].get(tagset, 0) + size
    items = [kind for kind in taken if kind != PLAIN]

    def left(kind, at, name):
        return max(0, summary["kinds"].get(kind, [0, 0, 0])[at] - (earlier["kinds"].get(kind) or {name: 0})[name])
    return {"pool_bytes": pool_bytes, "tagsets": tagsets,
            "item_bytes": sum(left(kind, 2, "bytes") for kind in items),
            "items": sum(left(kind, 0, "texts") for kind in items)}


def _balanced(tagsets: dict, budget: dict, alpha: float) -> dict:
    """{(pool, tag set): the bytes it may take, None for no limit} of the pools of budget ({pool: its bytes, None
    for no limit}): a limited pool's budget split over its tag sets (tagsets, {pool: {tag set: bytes}}) by
    wpt_corpus.parts.balance, in whole bytes adding up to the budget (or to every byte of the pool, when fewer):
    each tag set the bytes its fraction gives rounded down, then the bytes that rounding left one each to the
    tag sets it cut the most."""
    found = {}
    for pool, limit in budget.items():
        sets = tagsets.get(pool, {})
        if limit is None:
            found.update({(pool, tagset): None for tagset in sets})
            continue
        fractions = balance(sets, limit, alpha)
        wanted = {tagset: fractions[tagset] * sets[tagset] for tagset in sets}
        given = {tagset: min(sets[tagset], math.floor(value)) for tagset, value in wanted.items()}
        left = min(limit, sum(sets.values())) - sum(given.values())
        for tagset in sorted(sets, key=lambda one: (given[one] - wanted[one], one)):
            if left <= 0:
                break
            if given[tagset] < sets[tagset]:
                given[tagset] += 1
                left -= 1
        found.update({(pool, tagset): value for tagset, value in given.items()})
    return found


def _proportions(shares, total) -> dict:
    if not shares:
        return {0: total}
    whole = sum(one["share"] for one in shares)
    return {at: int(total * one["share"] / whole) for at, one in enumerate(shares)}


def _scarcest_trim(available: dict, shares) -> dict:
    """{pool: what it may take} without a size: the scarcest share all it holds, each other its proportion of
    the scarcest's, at most all it holds; a share that holds nothing takes nothing."""
    held = [pool for pool in available if available[pool]]
    if not held:
        return dict.fromkeys(available, 0)
    whole = sum(one["share"] for one in shares)
    proportion = {pool: shares[pool]["share"] / whole for pool in available}
    scarcest = min(held, key=lambda pool: available[pool] / proportion[pool])
    total = available[scarcest] / proportion[scarcest]
    return {pool: available[pool] if pool == scarcest else min(available[pool], proportion[pool] * total)
            for pool in available}


def _byte_budget(census, shares, snapshot: str, refuse: bool = True) -> dict:
    """{pool: the bytes it may take} without a size (_scarcest_trim). With refuse, a share with no text fails
    the selection, and a share that may take all it holds has no limit (None)."""
    available = census["pool_bytes"]
    empty = [shares[at]["tag"] for at, size in available.items() if not size]
    if empty and refuse:
        raise ValueError(f"the shares cannot be met: no plain text of the snapshot {snapshot} the part takes has "
                         f"the tag {', '.join(empty)}")
    trimmed = {at: int(size) for at, size in _scarcest_trim(available, shares).items()}
    return trimmed if not refuse else {at: None if size >= available[at] else size for at, size in trimmed.items()}


def _limit_items(entries, census, shares, size) -> tuple[dict, int]:
    """({(id, piece): the item's place in the order} of the items a part with a size takes, their bytes): their
    part of size, filled in the order as one pool."""
    if not census["items"]:
        return {}, 0
    item_bytes = census["item_bytes"]
    plain = sum((census["pool_bytes"] if not shares else _byte_budget(census, shares, "", False)).values())
    fill = Fill({0: size * item_bytes // (item_bytes + plain) if item_bytes else 0})
    found, weight = {}, 0
    for at, one in enumerate(entries()):
        if one.kind == PLAIN:
            continue
        if fill.done():
            break
        if fill.take(0, one.bytes):
            found[(one.id, one.piece)] = at
            weight += one.bytes
    return found, weight


def excerpts(conversation: dict):
    """Every excerpt block of a conversation (docs/chat-format.md, "Excerpts"), in order: in the content of its
    messages and in the content of their tool results."""
    for message in conversation.get("messages", []):
        for block in message.get("content", []):
            if block.get("type") == "excerpt":
                yield block
            elif block.get("type") == "tool_result":
                yield from (inner for inner in block.get("content", []) if inner.get("type") == "excerpt")


def _conversations(link, held: list[Entry], took: dict, revisions: dict, found: dict) -> dict:
    """Choose the conversations held, in order, each only when every passage its excerpts quote lies in a plain
    text this part took and its selector matches exactly one place: {LEFT_OUT, UNMATCHED: how many were left
    out for each}."""
    left = {LEFT_OUT: 0, UNMATCHED: 0}
    for start in range(0, len(held), HELD):
        page = held[start:start + HELD]
        raw = link.contents([one.item("") for one in page])
        quoted = [[(block["source"], block["selector"]) for block in excerpts(json.loads(one))] for one in raw]
        asked = {}
        for found_quotes in quoted:
            for source, selector in found_quotes:
                if source in took:
                    on = asked.setdefault(source, {})
                    on.setdefault(json.dumps(selector, sort_keys=True), len(on))
        lying = {}
        for source, selectors in asked.items():
            pieced = None not in took[source]
            places = link.matched(source, revisions[source], [json.loads(one) for one in selectors], pieced)
            for selector, at in selectors.items():
                lying[source, selector] = places[at]
        out = []
        for text, found_quotes in zip(page, quoted):
            why = None
            for source, selector in found_quotes:
                if source not in took:
                    why = LEFT_OUT
                    break
                place = lying[source, json.dumps(selector, sort_keys=True)]
                if place is None:
                    why = UNMATCHED
                    break
                if None not in took[source] and not set(place) <= took[source]:
                    why = LEFT_OUT
                    break
            if why is None:
                out.append(text.item(""))
            else:
                left[why] += 1
        found["texts"] += len(out)
        link.choose(out)
    return left
