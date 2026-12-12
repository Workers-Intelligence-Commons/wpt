"""What a worker process of the purity job (wpt_corpus.purity_job) finds in
the entries of one item: the noise every rule finds (wpt_corpus.noise),
what a repository's history says of its commits (purity.history), and the
paragraphs that stay once the rules that cut have cut, with their
signatures (wpt_corpus.duplicates.paragraphs).

The paragraphs are cut from the entry with every passage of a rule that
cuts turned into line ends, the patches of a repository's history among
them, so no paragraph holds or crosses a passage a rule removes (but a
passage of one character, a line end alone being no blank line), and the
places stay those of the entry. A patch's paragraphs are never signed: the
groups job removes a patch whole, or keeps its commit whole.

    genre(tags)            the genre a text's tags say: repository, research-paper, encyclopedia or other
    purified(item, run_words)   the lines, rows and state of a worker's item: what a worker process gives back
"""

import json
from bisect import bisect_right

from ..duplicates.paragraphs import empty_counts, signed_one
from ..noise.detect import counts, passages
from ..noise.regions import Text, merged, size
from ..noise.rules import BY_NAME, RULES
from ..noise.summary import Summary
from .history import facts

GENRES = ("repository", "research-paper", "encyclopedia", "other")
PATCH = "git-patch"
WHOLE = (PATCH, "git-header")  # the rules read on the whole text: every other reads it without its patches
OUTSIDE = tuple(rule for rule in RULES if rule.cut and rule.name not in WHOLE)


def _without(text: str, patches: list) -> tuple[str, list[int], list[int]]:
    """(text without the patches (sorted, not overlapping), where each part kept begins in it, and in text)."""
    parts, here, there, at, length = [], [], [], 0, 0
    for start, end in [*patches, (len(text), len(text))]:
        if start > at:
            parts.append(text[at:start])
            here.append(length)
            there.append(at)
            length += start - at
        at = max(at, end)
    return "".join(parts), here, there


def _placed(spans: list, here: list[int], there: list[int], length: int) -> list:
    """spans of the text without its patches, as places of the whole text: a span over a patch's place cut in two."""
    found, ends = [], [*here[1:], length]
    for start, end in spans:
        at = bisect_right(here, start) - 1
        while at < len(here) and here[at] < end:
            low, high = max(start, here[at]), min(end, ends[at])
            if low < high:
                found.append((there[at] + low - here[at], there[at] + high - here[at]))
            at += 1
    return found


def found(held: Text) -> dict:
    """{rule name: its passages} of the rules that cut and found any. A patch is kept whole or removed whole, so no
    rule but the patch's and the header's reads inside one: each other rule reads the text without its patches,
    where the lines around a patch stay as they were, since a patch begins at a line's start and ends at its file's
    end. The measures, which cut nothing, are not read."""
    spans = {}
    for name in WHOLE:
        one = BY_NAME[name].find(held)
        if one:
            spans[name] = one
    patches = merged(spans.get(PATCH, []))
    if patches:
        text, here, there = _without(held.text, patches)
        rest = Text(text, held.opening)
    else:
        rest, here = held, None
    for rule in OUTSIDE:
        one = rule.find(rest)
        if one and here is not None:
            one = _placed(one, here, there, len(rest.text))
        if one:
            spans[rule.name] = one
    return spans


def genre(tags) -> str:
    """The genre of a text by its tags: code is a repository's, as every code text of the depot is."""
    held = set(tags)
    if "code" in held:
        return "repository"
    if "research-paper" in held:
        return "research-paper"
    if "encyclopedia" in held:
        return "encyclopedia"
    return "other"


def blanked(text: str, spans: list[tuple[int, int]]) -> str:
    """text with every character of spans (merged) turned into a line end: its places unchanged."""
    if not spans:
        return text
    parts, at = [], 0
    for start, end in spans:
        parts.append(text[at:start])
        parts.append("\n" * (end - start))
        at = end
    parts.append(text[at:])
    return "".join(parts)


def _filed(held: Text, starts) -> list[list[int]]:
    """[[first, last], ...]: the runs of paragraphs (by their place among the entry's kept ones) that begin in a
    file of a repository outside .git/, the files of its last state."""
    sections = [(start, end) for start, end, path in held.sections if not path.startswith(".git/")]
    if not sections:
        return []
    begins = [start for start, _ in sections]
    runs = []
    for at, start in enumerate(starts):
        place = bisect_right(begins, int(start)) - 1
        if place >= 0 and start < sections[place][1]:
            if runs and runs[-1][1] == at - 1:
                runs[-1][1] = at
            else:
                runs.append([at, at])
    return runs


def _lines(rows: list[dict]) -> bytes:
    return "".join(json.dumps(one, ensure_ascii=False, separators=(",", ":")) + "\n" for one in rows).encode("utf-8")


def purified(item: list[tuple[dict, bytes, list | None]], run_words: int) -> tuple:
    """(counts lines, passages lines, history lines, locations lines, signature rows, state) of the entries of an
    item, each with its content and opening. state: {noise: the noise summary's state, paragraphs: the paragraphs'
    counts (paragraphs.empty_counts), genres: {genre: [characters, cut outside the patches, patches]}}."""
    counted, cut, histories, located, rows = [], [], [], [], []
    summary, made = Summary(), empty_counts()
    genres = {name: [0, 0, 0] for name in GENRES}
    for entry, content, opening in item:
        text = content.decode("utf-8")
        held = Text(text, opening)
        spans = found(held)
        line = counts(entry, text, spans)
        counted.append(line)
        summary.add(line, pieced=entry["piece"] is not None)
        one = passages(entry, spans)
        if one is not None:
            cut.append(one)
        patches = merged(spans.get(PATCH, []))
        removed = merged(span for name, held_spans in spans.items() if BY_NAME[name].cut for span in held_spans)
        tally = genres[genre(entry["tags"])]
        tally[0] += len(text)
        tally[2] += size(patches)
        tally[1] += size(removed) - tally_patch_overlap(removed, patches)
        known = facts(held, patches)
        if known is not None:
            histories.append({"id": entry["id"], "revision": entry["revision"], "piece": entry["piece"], **known})
        starts, ends, signed = signed_one(blanked(text, removed).encode("utf-8"), run_words, made)
        if not len(starts):
            continue
        rows.append(signed)
        located.append({"id": entry["id"], "revision": entry["revision"], "piece": entry["piece"],
                        "genre": genre(entry["tags"]),
                        "spans": [[int(start), int(end)] for start, end in zip(starts, ends)],
                        "files": _filed(held, starts)})
    return (_lines(counted), _lines(cut), _lines(histories), _lines(located), b"".join(rows),
            {"noise": summary.state(), "paragraphs": made, "genres": genres})


def tally_patch_overlap(removed: list[tuple[int, int]], patches: list[tuple[int, int]]) -> int:
    """The characters of removed (merged) that lie in patches (merged)."""
    total, at = 0, 0
    for start, end in removed:
        while at < len(patches) and patches[at][1] <= start:
            at += 1
        look = at
        while look < len(patches) and patches[look][0] < end:
            total += min(end, patches[look][1]) - max(start, patches[look][0])
            look += 1
    return total
