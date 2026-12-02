"""Places in a text that rules share: spans of characters, as (start, end)
pairs with end excluded, and the regions some rules leave alone.

    merged(spans)               the spans sorted, those that touch or overlap made one
    outside(spans, regions)     the parts of spans outside every region
    size(spans)                 how many characters spans cover, each once
    Text(text)                  a text with its regions, each worked out once when a rule first asks
    Text.code                   fenced code blocks, and the files of a repository that are not prose
    Text.math                   TeX between dollars, and \\[ ... \\] holding a TeX command
    Text.sections               a repository's files: (start, end, path), its `=== path` line first
"""

import re

FILE = re.compile(r"^=== (\S+)[ \t]*$", re.M)  # the line that begins each file of a repository held as one text
FENCE = re.compile(r"^[ \t]*(?:```|~~~)", re.M)
MATH = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$|\\\[[^\n]*?\\[A-Za-z]{2,}[^\n]*?\\\]", re.S)
PROSE = (".md", ".markdown", ".txt", ".rst", ".adoc", ".org", ".textile")  # a repository's files that are writing


def merged(spans) -> list[tuple[int, int]]:
    found = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if found and start <= found[-1][1]:
            if end > found[-1][1]:
                found[-1] = (found[-1][0], end)
        else:
            found.append((start, end))
    return found


def outside(spans, regions) -> list[tuple[int, int]]:
    """The parts of spans (sorted, not overlapping) outside every region (sorted, not overlapping)."""
    if not regions:
        return list(spans)
    found, at = [], 0
    for start, end in spans:
        while at < len(regions) and regions[at][1] <= start:
            at += 1
        look = at
        while start < end:
            if look >= len(regions) or regions[look][0] >= end:
                found.append((start, end))
                break
            low, high = regions[look]
            if low > start:
                found.append((start, low))
            start = max(start, high)
            look += 1
    return found


def size(spans) -> int:
    return sum(end - start for start, end in merged(spans))


class Text:
    """A text and its regions (the module says which), each worked out once, when a rule first asks."""

    def __init__(self, text: str):
        self.text = text
        self._code = self._math = self._sections = None

    @property
    def sections(self) -> list[tuple[int, int, str]]:
        if self._sections is None:
            heads = list(FILE.finditer(self.text)) if "=== " in self.text else []
            self._sections = [(one.start(), heads[at + 1].start() if at + 1 < len(heads) else len(self.text),
                               one.group(1)) for at, one in enumerate(heads)]
        return self._sections

    @property
    def code(self) -> list[tuple[int, int]]:
        if self._code is None:
            spans = []
            if "```" in self.text or "~~~" in self.text:
                fences = [one.start() for one in FENCE.finditer(self.text)]
                for at in range(0, len(fences) - 1, 2):
                    close = self.text.find("\n", fences[at + 1])
                    spans.append((fences[at], len(self.text) if close < 0 else close))
            sections = self.sections
            if sections:
                if sections[0][0] > 0:  # a piece that begins inside a repository's file: read as code
                    spans.append((0, sections[0][0]))
                spans += [(start, end) for start, end, path in sections if not path.lower().endswith(PROSE)]
            self._code = merged(spans)
        return self._code

    @property
    def math(self) -> list[tuple[int, int]]:
        if self._math is None:
            self._math = merged(one.span() for one in MATH.finditer(self.text)) \
                if "$" in self.text or "\\[" in self.text else []
        return self._math
