"""Passages drawn at random from what each rule that cuts found, by
genre, so that a person can read what a run removes before trusting it.

Each passage gets a key, a 64-bit hash of its text, revision, piece, rule
and place; of each rule and genre, the PER passages of the least keys are
kept. So the draw is the same in every run of the same code on the same
snapshot, a resumed job's included, whatever the order the passages come
in, and the draws of several slices merge into the draw of the whole:
the least keys of the least keys.

A slice writes its draw as lines (Samples.lines), one per rule and genre:
{rule, genre, passages, samples}, passages the count of every passage the
rule found in that genre, samples the ones drawn, each {key, id, revision,
piece, file, start, end, before, passage, after}: file, the file of the
repository the passage lies in; before and after, BEFORE and AFTER
characters around it; a passage longer than LONG cut in its middle.
The groups job merges every slice's lines and writes them for people
(Samples.markdown).
"""

import bisect
import hashlib
import heapq
import json

from ..noise.rules import BY_NAME, RULES
from .slice import GENRES, PATCH

PER = 8  # the passages drawn of each rule and genre
BEFORE, AFTER = 90, 70  # the characters shown around a passage
LONG = 160  # past this many characters, a passage is shown as its start, ` […] ` and its end
_MASK = (1 << 64) - 1


def _mixed(value: int) -> int:
    """A 64-bit value whose bits each depend on all of value's (the finisher of SplitMix64)."""
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & _MASK
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & _MASK
    return value ^ (value >> 31)


def _shown(text: str, start: int, end: int) -> str:
    if end - start <= LONG:
        return text[start:end]
    return text[start:start + LONG - 50] + " […] " + text[end - 40:end]


class Samples:
    """The draw of a slice or of several: {(rule, genre): [passages, a heap of (-key, sample)]}."""

    def __init__(self):
        self.drawn = {}

    def add(self, entry: dict, genre: str, text: str, spans: dict, sections: list):
        """Draw among the passages spans holds ({rule: [(start, end), ...]}) of one text or piece, of genre;
        sections, its files ([(start, end, path), ...], as regions.Text.sections)."""
        name = f"{entry['id']}\0{entry['revision']}\0{entry['piece']}\0"
        starts = [one[0] for one in sections]
        for rule, found in spans.items():
            if rule == PATCH or not BY_NAME[rule].cut or not found:
                continue  # a patch goes as history, which the groups job decides
            held = self.drawn.setdefault((rule, genre), [0, []])
            held[0] += len(found)
            heap = held[1]
            base = int.from_bytes(hashlib.blake2b((name + rule).encode("utf-8"), digest_size=8).digest(), "big")
            for start, end in found:
                key = _mixed(base ^ start)
                if len(heap) == PER and -heap[0][0] <= key:
                    continue
                at = bisect.bisect_right(starts, start) - 1
                one = {"key": key, "id": entry["id"], "revision": entry["revision"], "piece": entry["piece"],
                       "file": sections[at][2] if at >= 0 and start < sections[at][1] else None,
                       "start": start, "end": end, "before": text[max(0, start - BEFORE):start],
                       "passage": _shown(text, start, end), "after": text[end:end + AFTER]}
                self._put(heap, one)

    @staticmethod
    def _put(heap: list, one: dict):
        item = (-one["key"], one["id"], one["piece"] if one["piece"] is not None else -1, one["start"], one)
        if len(heap) < PER:
            heapq.heappush(heap, item)
        elif item[:4] > heap[0][:4]:
            heapq.heapreplace(heap, item)

    def merge(self, lines):
        """Add the draws of lines (dicts, as state or lines give them)."""
        for line in lines:
            held = self.drawn.setdefault((line["rule"], line["genre"]), [0, []])
            held[0] += line["passages"]
            for one in line["samples"]:
                self._put(held[1], one)

    def state(self) -> list[dict]:
        """The draw as lines, by rule in the order of RULES, then genre in the order of GENRES; each line's samples
        in order of key."""
        order = {rule.name: at for at, rule in enumerate(RULES)}
        found = []
        for (rule, genre), (passages, heap) in sorted(self.drawn.items(),
                                                      key=lambda one: (order[one[0][0]], GENRES.index(one[0][1]))):
            found.append({"rule": rule, "genre": genre, "passages": passages,
                          "samples": [item[4] for item in sorted(heap, key=lambda item: item[:4], reverse=True)]})
        return found

    def lines(self) -> bytes:
        return "".join(json.dumps(one, ensure_ascii=False, sort_keys=True) + "\n"
                       for one in self.state()).encode("utf-8")

    def markdown(self) -> str:
        """The draw for people: a section per rule and genre, each passage drawn as `id piece file`, then the text
        before it, the passage between `[[ ]]` and the text after it, each written as Python writes a string, so
        that invisible characters and line ends show."""
        out = ["# Samples", "",
               f"Of each rule that cuts and each genre, {PER} of its passages drawn at random, with the text around "
               "them, to read before trusting the run.", ""]
        for line in self.state():
            out += [f"## {line['rule']} / {line['genre']}: {line['passages']:,} passages", ""]
            for one in line["samples"]:
                piece = "" if one["piece"] is None else f" piece {one['piece']}"
                where = f" {one['file']}" if one["file"] else ""
                out += [f"    {one['id']}{piece}{where}",
                        f"    {one['before']!r} [[{one['passage']!r}]] {one['after']!r}", ""]
        return "\n".join(out)
