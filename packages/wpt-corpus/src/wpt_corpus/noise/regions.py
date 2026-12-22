"""Places in a text that rules share: spans of characters, as (start, end)
pairs with end excluded, and the regions some rules leave alone.

    merged(spans)               the spans sorted, those that touch or overlap made one
    outside(spans, regions)     the parts of spans outside every region
    size(spans)                 how many characters spans cover, each once
    last_file(text, start, end) (start, path) of the last `=== path` line of a text, None without
    Text(text, opening)         a text with its regions, each worked out once when a rule first asks
    Text.code                   fenced code blocks, and the files of a repository that are not prose
    Text.math                   TeX between dollars (a whole `\\documentclass ... \\end{document}` among them), \\[ ... \\]
                                holding a TeX command, and `{\\displaystyle ...}`
    Text.sections               a repository's files: (start, end, path), its `=== path` line first
    Text.gapped_tables          the tables drawn with spaces whose columns a row leaves empty (_gapped_tables)
    Text.part                   the part (GIT_PARTS) of the history file a piece begins in, None for any other

A piece of a long repository text that begins inside a file has no `===
path` line at its start. Its opening, [path, part, block], says which file
it begins in and, for a `.git/history/<sha>` file, in which part of it and,
in its patch, the file of the `diff --git` block it begins in (None
without): the purity job (wpt_corpus.purity_job) reads them in the pieces before it. That
file is the piece's first section. A path None says the piece is a
repository's but its file was not found: it is read as code up to its
first `=== ` line.
"""

import re

# the line that begins each file of a repository held as one text: a path with no space; or one with single spaces,
# after spaces that begin it (a folder's name may begin with spaces), that holds a `/` or ends with an extension, as a
# heading (`=== Usage`), a Go test's line (`=== RUN   TestX`) or an IRC nick's change (`=== a is now known as b`) does not
FILE = re.compile(r"^=== (\S+| *+(?!.* is now known as )(?=[^\n]*/|[^\n]*\.\w+[ \t]*$)(?:\S| (?=\S))+)[ \t]*$", re.M)
FENCE = re.compile(r"^[ \t]*(?:```|~~~)", re.M)
# \[ ... \] reaches the first \] after the first TeX command of its line; its parts never give back what they took,
# so a line that holds a \[ and many commands but no \] after them is read once, not once per command
# a whole `$\documentclass ... \end{document}$` (as PubMed Central writes its formulas) stops at the next
# \documentclass: one never closed is read once
MATH = re.compile(r"\$\$?\\documentclass(?:[^\\]|\\(?!documentclass))*?\\end\{document\}\$\$?|\$\$.+?\$\$|\$[^$\n]+\$"
                  r"|\\\[(?:(?!\\[A-Za-z]{2})[^\n])*+\\[A-Za-z]{2,}+(?:(?!\\\])[^\n])*+\\\]", re.S)
_MATH_START = re.compile(r"\$|\\\[")  # where a match of MATH can begin


def _math(text: str) -> list[tuple[int, int]]:
    """The spans of MATH.finditer(text), each line read once. A \\[ that does not match finds no TeX command before
    the line's end, or no \\] after the command it finds, so no later \\[ of its line matches either: they are not
    tried, where MATH alone reads the rest of the line again from each of them."""
    spans, at, dead = [], 0, -1  # a \[ that begins before dead does not match
    while (start := _MATH_START.search(text, at)) is not None:
        begin = start.start()
        bracket = text.startswith("\\[", begin)
        one = None if bracket and begin < dead else MATH.match(text, begin)
        if one is not None:
            spans.append(one.span())
            at = one.end()
            continue
        if bracket and begin >= dead:
            dead = text.find("\n", begin)
            dead = len(text) if dead < 0 else dead
        at = begin + 1
    return spans


def _displayed(text: str) -> list[tuple[int, int]]:
    """The spans of an encyclopedia's TeX left as an image's text, `{\\displaystyle ...}`, to its closing brace: the
    line's end when it does not close there."""
    spans, at = [], 0
    while (start := text.find("{\\displaystyle", at)) >= 0:
        depth, end = 0, start
        line_end = text.find("\n", start)
        line_end = len(text) if line_end < 0 else line_end
        while end < line_end:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
            if depth == 0:
                break
        spans.append((start, end))
        at = end
    return spans


GIT_PARTS = ("header", "message", "patch")  # a history file's parts in order: before `Subject:`, its message, its patch
# a repository's files written in markdown, which the rules know; every other file, plain text (.txt, which holds
# data as often as writing) and the other markups (.rst, .adoc) among them, is read as code: left alone
PROSE = (".md", ".markdown")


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


def last_file(text: str | bytes, start: int = 0, end: int | None = None) -> tuple[int, str] | None:
    """(where it begins, path) of the last `=== path` line of text (str, or UTF-8 bytes: places in bytes) that
    begins from start to end (the text's end by default), read back from end."""
    mark, newline = ("=== ", "\n") if isinstance(text, str) else (b"=== ", b"\n")
    stop = len(text) if end is None else end
    while (at := text.rfind(mark, start, stop)) >= 0:
        if at == 0 or text[at - 1:at] == newline:
            line_end = text.find(newline, at)
            line = text[at:len(text) if line_end < 0 else line_end]
            found = FILE.match(line if isinstance(line, str) else line.decode("utf-8", "replace"))
            if found is not None:
                return at, found.group(1)
        stop = at + len(mark) - 1  # a mark that begins before this one may overlap it
    return None


# a table's dash line (pandoc's simple and multiline tables): a run of dashes for each column, spaces between them
_DASHES = re.compile(r"^[ \t]*+-++(?:[ \t]++-++)++[ \t]*+$", re.M)
_RUN = re.compile(r"-+")


def _gapped_tables(text: str) -> list[tuple[int, int]]:
    """The spans of the tables drawn with spaces in which a line leaves a column empty: a dash line, with the lines
    that begin with a space or a tab right above and right below it (a blank line between rows too, and a closing
    line of dashes), each column the place of one run of dashes. Only the alignment says where such a table's
    values belong: the rules that close up its spaces leave it whole."""
    spans, reached = [], 0  # reached: the end of the last table read, whose later dash lines are its own
    for dashes in _DASHES.finditer(text):
        if dashes.start() < reached:
            continue
        columns = [one.span() for one in _RUN.finditer(dashes.group())]
        start = dashes.start()
        while start > reached:  # the header: the lines right above that begin with a space or a tab
            above = text.rfind("\n", 0, start - 1) + 1
            if above < reached or text[above:above + 1] not in (" ", "\t") or not text[above:start - 1].strip():
                break
            start = above
        end = dashes.end()
        while end < len(text):  # the rows, through one blank line between them
            after = end + 1
            if text[after:after + 1] == "\n":
                after += 1
            line_end = text.find("\n", after)
            line_end = len(text) if line_end < 0 else line_end
            if text[after:after + 1] not in (" ", "\t") or not text[after:line_end].strip():
                break
            end = line_end
        reached = end
        lines = [line for line in text[start:end].split("\n") if line.strip() and not set(line.strip()) <= {"-", " "}]
        if any(not line[begin:stop].strip() for line in lines for begin, stop in columns):
            spans.append((start, end))
    return merged(spans)


def size(spans) -> int:
    return sum(end - start for start, end in merged(spans))


class Text:
    """A text and its regions (the module says which), each worked out once, when a rule first asks; opening, for a
    piece that begins inside a repository's file, [path, part, block], as the module says."""

    def __init__(self, text: str, opening: list | None = None):
        self.text = text
        self.opening = opening
        self.part = opening[1] if opening and opening[0] is not None else None
        self._code = self._math = self._sections = self._gapped = None

    @property
    def sections(self) -> list[tuple[int, int, str]]:
        if self._sections is None:
            heads = list(FILE.finditer(self.text)) if "=== " in self.text else []
            self._sections = [(one.start(), heads[at + 1].start() if at + 1 < len(heads) else len(self.text),
                               one.group(1)) for at, one in enumerate(heads)]
            if self.opening and self.opening[0] is not None:
                self._sections.insert(0, (0, heads[0].start() if heads else len(self.text), self.opening[0]))
        return self._sections

    @property
    def code(self) -> list[tuple[int, int]]:
        if self._code is None:
            spans = []
            sections = self.sections
            if "```" in self.text or "~~~" in self.text:
                # fences pair inside each file of a repository: one left open does not turn the next files inside out
                bounds = sorted({0, len(self.text)} | {start for start, _, _ in sections})
                for low, high in zip(bounds, bounds[1:]):
                    fences = [one.start() for one in FENCE.finditer(self.text, low, high)]
                    for at in range(0, len(fences) - 1, 2):
                        close = self.text.find("\n", fences[at + 1], high)
                        spans.append((fences[at], high if close < 0 else close))
            if self.opening and self.opening[0] is None:  # a file of a repository, not found: read as code
                spans.append((0, sections[0][0] if sections else len(self.text)))
            if sections:
                if sections[0][0] > 0:  # a piece that begins inside a repository's file: read as code
                    spans.append((0, sections[0][0]))
                spans += [(start, end) for start, end, path in sections if not path.lower().endswith(PROSE)]
            self._code = merged(spans)
        return self._code

    @property
    def gapped_tables(self) -> list[tuple[int, int]]:
        if self._gapped is None:
            self._gapped = _gapped_tables(self.text) if "--" in self.text else []
        return self._gapped

    @property
    def math(self) -> list[tuple[int, int]]:
        if self._math is None:
            spans = _math(self.text) if "$" in self.text or "\\[" in self.text else []
            if "{\\displaystyle" in self.text:
                spans += _displayed(self.text)
            self._math = merged(spans)
        return self._math
