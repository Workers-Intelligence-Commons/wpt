"""WPT's rule for what a part of a corpus takes in a snapshot
(docs/data-selection.md, "Shares", "Filling a part", "Conversations that
quote texts"), run by a part's selection through its link to the freight
(wpt_corpus.parts.link). The parts held_out, pretrain and finetune call it
with their own kinds, shares and size.

    take(link, kinds, shares, size, by_bytes)   choose the part's items, in order: what it says of itself

The rule:

- the part takes only the kinds its preparation prepares, of those named,
  and leaves out every text an earlier part took (the freight says which);
- a plain text counts for the first share whose tag it has ([{tag, share}]
  in order), and one with none of their tags is left out; with no shares,
  every plain text is one pool;
- with a size, the items (every kind but plain) first take their natural
  part of it, the part of the bytes the part could take without a size
  that the items hold, filled by weight in the order as one pool (Fill);
  each share then fills its proportion of what the items left, by weight;
- without a size, every item is taken; with shares, the scarcest share
  (the fewest bytes for its proportion) takes every text, each other its
  proportion of the scarcest's bytes; with neither, every plain text;
- a share whose budget is limited and whose texts carry two other tags or
  more splits it over those tags (wpt_corpus.parts.groups); every other
  pool fills as wpt_corpus.parts.fill.Fill says;
- a size in bytes (by_bytes) counts the bytes the rows give, else the
  weights the preparation gives (link.weigh);
- a conversation is taken once every plain text is chosen, and only when
  each passage its excerpts quote lies in a plain text this part took (in
  pieces it took, for a text taken as pieces) and its selector matches
  exactly one place; else it is left out, counted in left_out.
"""

import json
from typing import NamedTuple

from .fill import Fill
from .groups import plan

PLAIN, CONVERSATION = "plain", "conversation"
BATCH = 1024  # rows decided at a time
HELD = 256  # conversations read at a time
LEFT_OUT, UNMATCHED = "quoted text left out", "quote unmatched"


class Entry(NamedTuple):
    """A row of the snapshot as the rule reads it: tags a tuple, pool the index of its share (None: an item)."""
    id: str
    piece: int | None
    kind: str
    tags: tuple
    bytes: int
    pool: int | None


def take(link, kinds=None, shares=None, size=None, by_bytes=False) -> dict:
    """Choose the part's items through link, as the module says: kinds the kinds it takes (None: every kind its
    preparation prepares), shares [{tag, share}] (None or empty: none), size the most it takes (None: no limit),
    in bytes with by_bytes, else in the preparation's unit. What it says of itself: {texts, left_out}."""
    shares = shares or None
    prepared = set(link.preparation["kinds"])
    taken = sorted(kind for kind in prepared if not kinds or kind in kinds)
    tags = [one["tag"] for one in shares] if shares else None
    census = _census(link, shares, taken)
    keep_quoted = CONVERSATION in taken

    def entries():
        for row in link.rows(taken):
            if row["earlier"] is not None:
                continue
            tagged = tuple(row["tags"] or ())
            if row["kind"] != PLAIN:
                yield Entry(row["id"], row["piece"], row["kind"], tagged, row["bytes"], None)
                continue
            pool = 0 if tags is None else next((at for at, tag in enumerate(tags) if tag in tagged), None)
            if pool is not None:
                yield Entry(row["id"], row["piece"], row["kind"], tagged, row["bytes"], pool)

    def weigh(found):
        return [one.bytes for one in found] if by_bytes else link.weigh(
            [{"id": one.id, "piece": one.piece} for one in found])

    items = None  # every item, or the (id, piece) of those taken
    weight = 0
    if size is not None:
        items, weight = _limit_items(entries, census, shares, size, weigh)
        budget = _proportions(shares, size - weight)
    elif shares is not None:
        budget = _byte_budget(census, shares, link.snapshot["name"])
        by_bytes = True
    else:
        budget = None
    counted = None if budget is None else ("bytes" if by_bytes else "weights")
    chosen = plan(entries(), tags or [""], budget, None if counted == "bytes" else link.weigh,
                  lambda state: None) if shares is not None and budget is not None else None
    picker = chosen.picker() if chosen is not None else None
    fill = None if budget is None else Fill({pool: most for pool, most in budget.items()
                                             if chosen is None or pool not in chosen.last})
    took = {}  # id: the pieces taken (None: whole), for the conversations' quotes
    held = []  # the conversations taken, checked once every plain text is chosen
    found = {"texts": 0}

    def decide(batch):
        open_plain = [one for one in batch if one.kind == PLAIN and counted == "weights"
                      and not (picker and picker.covers(one.pool)) and one.pool not in fill.closed]
        weights = dict(zip(((one.id, one.piece) for one in open_plain), weigh(open_plain))) if open_plain else {}
        out = []
        for one in batch:
            if one.kind != PLAIN:
                if items is not None and (one.id, one.piece) not in items:
                    continue
                if one.kind == CONVERSATION:
                    held.append(one.id)
                    continue
            elif budget is None:
                pass
            elif picker is not None and picker.covers(one.pool):
                if not picker.pick(one.pool)[1]:
                    continue
            elif not fill.take(one.pool, one.bytes if counted == "bytes" else weights.get((one.id, one.piece), 0)
                               if one.pool not in fill.closed else 0):
                continue
            if one.kind == PLAIN and keep_quoted:
                took.setdefault(one.id, set()).add(one.piece)
            out.append({"id": one.id, "piece": one.piece, "pool": tags[one.pool] if tags and one.kind == PLAIN
                        else ""})
        found["texts"] += len(out)
        link.choose(out)

    last_item = max(items.values(), default=-1) if items is not None else None
    batch = []
    for at, one in enumerate(entries()):
        if (size is not None and fill.done() and (picker is None or picker.done())
                and (last_item is None or at > last_item)):
            break
        batch.append(one)
        if len(batch) >= BATCH:
            decide(batch)
            batch = []
    if batch:
        decide(batch)
    found["left_out"] = _conversations(link, held, took, found)
    return found


def _census(link, shares, taken) -> dict:
    """{pool_bytes, item_bytes, items} of what the part may take without a size: the snapshot's summary, less
    what earlier parts took."""
    summary = link.summary
    earlier = link.earlier() if link.earlier_parts else {"kinds": {}, "plain_tagsets": {}}
    tags = [one["tag"] for one in shares] if shares else None
    pool_bytes = {at: 0 for at in range(len(tags) if tags else 1)}
    if PLAIN in taken:
        for joined, (texts, _, size) in summary["plain_tagsets"].items():
            size -= (earlier["plain_tagsets"].get(joined) or {"bytes": 0})["bytes"]
            held = set(joined.split("\0")) if joined else set()
            pool = 0 if tags is None else next((at for at, tag in enumerate(tags) if tag in held), None)
            if pool is not None:
                pool_bytes[pool] += max(0, size)
    items = [kind for kind in taken if kind != PLAIN]

    def left(kind, at, name):
        return max(0, summary["kinds"].get(kind, [0, 0, 0])[at] - (earlier["kinds"].get(kind) or {name: 0})[name])
    return {"pool_bytes": pool_bytes, "item_bytes": sum(left(kind, 2, "bytes") for kind in items),
            "items": sum(left(kind, 0, "texts") for kind in items)}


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


def _limit_items(entries, census, shares, size, weigh) -> tuple[dict, int]:
    """({(id, piece): the item's place in the order} of the items a part with a size takes, their weight): their
    part of size, filled by weight in the order as one pool."""
    if not census["items"]:
        return {}, 0
    item_bytes = census["item_bytes"]
    plain = sum((census["pool_bytes"] if not shares else _byte_budget(census, shares, "", False)).values())
    fill = Fill({0: size * item_bytes // (item_bytes + plain) if item_bytes else 0})
    found, weight, batch = {}, 0, []

    def flush():
        nonlocal weight
        for (at, one), counted in zip(batch, weigh([one for _, one in batch])):
            if fill.done():
                break
            if fill.take(0, counted):
                found[(one.id, one.piece)] = at
                weight += counted
        batch.clear()
    for at, one in enumerate(entries()):
        if one.kind == PLAIN:
            continue
        if fill.done():
            break
        batch.append((at, one))
        if len(batch) >= BATCH:
            flush()
    flush()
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


def _conversations(link, held: list[str], took: dict, found: dict) -> dict:
    """Choose the conversations held, in order, each only when every passage its excerpts quote lies in a plain
    text this part took and its selector matches exactly one place: {LEFT_OUT, UNMATCHED: how many were left
    out for each}."""
    left = {LEFT_OUT: 0, UNMATCHED: 0}
    for start in range(0, len(held), HELD):
        page = held[start:start + HELD]
        raw = link.contents([{"id": one, "piece": None} for one in page])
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
            places = link.matched(source, [json.loads(one) for one in selectors], pieced)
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
                out.append({"id": text, "piece": None, "pool": ""})
            else:
                left[why] += 1
        found["texts"] += len(out)
        link.choose(out)
    return left
