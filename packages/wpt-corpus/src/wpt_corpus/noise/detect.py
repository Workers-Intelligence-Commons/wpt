"""Every rule run on one text, and what the purity job writes of it (wpt_corpus.purity.slice).

A text is an entry of a snapshot's listing: a whole plain text, or a piece
of a long one, read as the depot gives it. Its places are counted in
characters (Python's str), from the start of the entry: a piece's from the
piece's own start, as the depot's listing cuts it. A piece that begins
inside a repository's file comes with its opening (regions.Text).

    found(text, opening)      ({rule name: its passages}, {measure name: [passages, characters]}), for the rules
                              that found any
    counts(entry, text, spans, tallies)   the counts line of the entry
    passages(entry, found)        the passages line of the entry: the passages of the rules that cut, None without
"""

from .regions import Text, size
from .rules import RULES, BY_NAME


def found(text: str, opening: list | None = None) -> tuple[dict, dict]:
    return found_in(Text(text, opening))


def found_in(held: Text) -> tuple[dict, dict]:
    """found of a text already held as a regions.Text, whose regions its caller reads too."""
    spans, tallies = {}, {}
    for rule in RULES:
        if rule.tally is not None:
            passages, characters = rule.tally(held)
            if passages:
                tallies[rule.name] = [passages, characters]
            continue
        one = rule.find(held)
        if one:
            spans[rule.name] = one
    return spans, tallies


def _union(spans: dict, chosen) -> int:
    return size(one for name, held in spans.items() if chosen(BY_NAME[name]) for one in held)


def counts(entry: dict, text: str, spans: dict, tallies: dict | None = None) -> dict:
    """{id, revision, piece, tags, characters, rules {name: [passages, characters]}, noise, cut, noise_share,
    cut_share}: noise, the characters at least one noise rule covers; cut, those a rule that cuts covers. tallies:
    the measures' passages and characters, after the rules' (a measure is neither noise nor cut)."""
    noise = _union(spans, lambda rule: rule.noise)
    cut = _union(spans, lambda rule: rule.cut)
    length = len(text)
    return {"id": entry["id"], "revision": entry["revision"], "piece": entry["piece"], "tags": entry["tags"],
            "characters": length,
            "rules": {**{name: [len(held), sum(end - start for start, end in held)] for name, held in spans.items()},
                      **(tallies or {})},
            "noise": noise, "cut": cut,
            "noise_share": round(noise / length, 4) if length else 0.0,
            "cut_share": round(cut / length, 4) if length else 0.0}


def passages(entry: dict, spans: dict) -> dict | None:
    """{id, revision, piece, passages [[rule, start, end], ...] in order of start}, the rules that cut alone."""
    held = sorted([start, end, name] for name, one in spans.items() if BY_NAME[name].cut for start, end in one)
    if not held:
        return None
    return {"id": entry["id"], "revision": entry["revision"], "piece": entry["piece"],
            "passages": [[name, start, end] for start, end, name in held]}
