"""The noise rules: each finds, in one text, the passages of one kind of
noise as spans of characters (start, end), and says whether they may be
cut (`cut`) or are counted only. A measure (`noise` False) is counted only
and stays out of what a text is said to have of noise.

A rule gives its passages in order, none overlapping another. It reads
the text alone, never its tags, its source or its language, so it reads
every text alike, and a piece of a long text as it reads a whole one,
told only which repository file the piece begins in (Text.opening).
Each rule leaves alone the near misses its docstring names: most leave
the code (Text.code) and the TeX (Text.math). A rule's name
never changes once a delivery used it; a rule that changes what it finds
keeps its name, since the delivery key covers the code.

A measure also counts its passages and their characters without making
them (`tally`), which is what the job writes of it: its passages are many
and small, one per run of symbols or per line.

    RULES        every rule, in the order the delivery lists them
    BY_NAME      each rule by its name
    git_part     the part of a history file a stretch of it ends in
"""

import bisect
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .regions import Text, merged, outside


@dataclass(frozen=True)
class Rule:
    name: str
    cut: bool  # whether its passages may be cut; else counted only
    find: Callable[[Text], list[tuple[int, int]]]
    noise: bool = True  # False for a measure
    tally: Callable[[Text], tuple[int, int]] | None = None  # (passages, characters) as find gives them, made faster
    # the genres whose texts it reads (wpt_corpus.purity.slice.GENRES), None for every genre: a mark that is noise in
    # one genre may be meaning in another, as an arrow that says "increases" in a paper or a key that names an account
    genres: tuple[str, ...] | None = None


def _line_end(text: str, end: int) -> int:
    """end moved past the line feed that ends its line, when one does."""
    return end + 1 if text.startswith("\n", end) else end


def _found(pattern: re.Pattern, text: Text, skip=(), group: int = 0, whole_line: bool = False, keep=None) -> list:
    spans = []
    for one in pattern.finditer(text.text):
        if keep is not None:
            span = keep(text.text, one)
            if span is not None:
                spans.append(span)
            continue
        start, end = one.span(group)
        if whole_line:
            end = _line_end(text.text, end)
        spans.append((start, end))
    spans = merged(spans)
    for region in skip:
        spans = outside(spans, getattr(text, region))
    return spans


def _has(text: str, hint) -> bool:
    """Whether text may hold what a rule finds, from a cheap look: hint is None (it may), a string it holds, a tuple
    of strings it holds one of, or a function of the text."""
    if hint is None:
        return True
    if isinstance(hint, str):
        return hint in text
    if isinstance(hint, tuple):
        return any(one in text for one in hint)
    return hint(text)


def _lines(pattern: str, hint=None, skip=("code",), flags=0):
    """A rule's finder: every whole line pattern matches, its line feed with it, outside the regions skip names;
    none when the text does not have hint (_has)."""
    compiled = re.compile(pattern, re.M | flags)

    def find(text: Text):
        if not _has(text.text, hint):
            return []
        return _found(compiled, text, skip, whole_line=True)
    return find


def _phrase_lines(pattern: str, hint=None, skip=("code",), flags=0):
    """A rule's finder: every whole line that holds a match of pattern, its line feed with it, outside the regions
    skip names; none when the text does not have hint (_has)."""
    compiled = re.compile(pattern, flags)

    def find(text: Text):
        if not _has(text.text, hint):
            return []
        spans = []
        for one in compiled.finditer(text.text):
            end = text.text.find("\n", one.end())
            spans.append((text.text.rfind("\n", 0, one.start()) + 1, len(text.text) if end < 0 else end + 1))
        spans = merged(spans)
        for region in skip:
            spans = outside(spans, getattr(text, region))
        return spans
    return find


def _matches(pattern: str, hint=None, skip=("code",), flags=0, group: int = 0, keep=None):
    """A rule's finder: every match of pattern (its group), outside the regions skip names; none when the text does
    not have hint (_has). keep, when given, gives the span of a match (text, match), None to leave it: a pattern
    that begins with a plain character, the rest looked at by keep, is much faster than one that begins with a
    look behind."""
    compiled = re.compile(pattern, flags)

    def find(text: Text):
        if not _has(text.text, hint):
            return []
        return _found(compiled, text, skip, group, keep=keep)
    return find


def _word_before(text: str, at: int, extra: str = "") -> bool:
    return at > 0 and (text[at - 1].isalnum() or text[at - 1] == "_" or text[at - 1] in extra)


def _with_space_before(text: str, spans) -> list:
    """Each span widened by the space before it when one stands there and the span is followed by a space, a
    punctuation mark or a line's end, so cutting it leaves one space, not two."""
    found = []
    for start, end in spans:
        after = text[end:end + 1]
        if start and text[start - 1] == " " and (not after or after in " \n.,;:)!?"):
            start -= 1
        found.append((start, end))
    return found


# Repositories and their git history

def _history(text: Text):
    """(start, end, the part it begins in) of each history file: a piece's first one may begin past its header."""
    return [(start, end, text.part if start == 0 and text.part else "header")
            for start, end, path in text.sections if path.startswith(".git/history/")]


# the `---` line that ends a commit's message, the one its diffstat or first diff follows (a message may hold `---`
# lines of its own), or the first `diff --git` line
_PATCH_START = re.compile(r"^(?:---[ \t]*\n(?:[ \t]*\n)*(?=diff --git | [^\n]* \| | \d+ files? changed)|diff --git )",
                          re.M)
_SUBJECT = re.compile(r"^Subject:", re.M)
_GIT_HEADER = re.compile(r"^(?:From [0-9a-f]{7,64} Mon Sep 17 00:00:00 2001|From: .*|Date: .*)$", re.M)


def git_part(text: str, part: str = "header") -> str:
    """The part of a history file (GIT_PARTS) reached at the end of text, a stretch of that file that begins in
    part: what the noise job reads in the pieces before a piece."""
    if part != "patch" and _PATCH_START.search(text):
        return "patch"
    if part == "header" and _SUBJECT.search(text):
        return "message"
    return part


def git_patch(text: Text):
    """In each `=== .git/history/<sha>` file of a repository, the patch: from the `---` line that ends the commit's
    message (or its first `diff --git` line) to the file's end, the whole of a piece that begins in the patch. Keeps
    the message, its subject and the `=== ` line, and every file of the repository outside .git/history, a .patch
    file among them."""
    spans = []
    for start, end, part in _history(text):
        if part == "patch":
            spans.append((start, end))
            continue
        found = _PATCH_START.search(text.text, start, end)
        if found:
            spans.append((found.start(), end))
    return spans


def git_header(text: Text):
    """In each `=== .git/history/<sha>` file, the lines of the patch's header before its subject: `From <sha> Mon
    Sep 17 00:00:00 2001`, `From: <author>` and `Date: <date>`. Keeps the `Subject:` line and the message."""
    spans = []
    for start, end, part in _history(text):
        if part != "header":
            continue
        subject = text.text.find("\nSubject:", start, end)
        stop = end if subject < 0 else subject
        spans += [(one.start(), _line_end(text.text, one.end()))
                  for one in _GIT_HEADER.finditer(text.text, start, stop)]
    return spans


_LOCKS = {"package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "composer.lock", "gemfile.lock",
          "cargo.lock", "poetry.lock", "pipfile.lock", "go.sum", "mix.lock", "flake.lock", "packages.lock.json",
          "podfile.lock", "pubspec.lock", "uv.lock", "bun.lockb"}
_GENERATED = (".min.js", ".min.css", ".js.map", ".css.map", ".map", ".lock")


def generated_file(text: Text):
    """A repository's file that a program writes: lockfiles (package-lock.json, yarn.lock, go.sum, Cargo.lock and
    the like), minified scripts and styles, source maps, its `=== ` line with it. Keeps every other file, the data
    files a repository is made of (JSON, CSV) among them."""
    spans = []
    for start, end, path in text.sections:
        name = path.rsplit("/", 1)[-1].lower()
        if name in _LOCKS or name.endswith(_GENERATED):
            spans.append((start, end))
    return spans


_LONG_LINE = re.compile(r"\n[^\n]{1000}")


def _long_line(text: str) -> bool:
    first = text.find("\n")
    return (first < 0 and len(text) >= 1000) or first >= 1000 or _LONG_LINE.search(text) is not None


# A run that what follows it can never begin is taken whole (*+, ++, {n,}+): given back a piece at a time, a line of
# blanks, dots or digits is read again from each place in it, its length squared.
machine_line = _lines(r"^(?:[ \t]*+[\[{(]?[ \t]*+(?:(?:0[xX])?[0-9a-fA-F]++[ \t]*+[,;][ \t]*+){100,}+.*"
                      r"|[ \t\"']*+[A-Za-z0-9+/]{1000,}+={0,2}[ \t\"',;]*+)$", _long_line, skip=())
machine_line.__doc__ = """A line of 100 numbers or more (decimal or hexadecimal) joined by commas, or a line that is
one run of base64 of 1,000 characters or more: byte arrays and blobs, inside code too. Keeps the lines of a data file
that hold words, and every line of numbers shorter than that, a table's rows among them."""


def license_file(text: Text):
    """A repository's license file (LICENSE, LICENCE, COPYING), its `=== ` line with it. Counted only: the same
    license text in many repositories is a matter for the whole depot, not for one text."""
    return [(start, end) for start, end, path in text.sections
            if path.rsplit("/", 1)[-1].upper().startswith(("LICENSE", "LICENCE", "COPYING"))]


# Encyclopedia articles

def _bracketed(pattern: str, hint: str):
    """A finder of links `[text](target)`: the `[` and the `](target)`, the link's text kept."""
    compiled = re.compile(pattern)

    def find(text: Text):
        if hint not in text.text:
            return []
        spans = []
        for one in compiled.finditer(text.text):
            spans += [(one.start(), one.start() + 1), (one.end(1), one.end())]
        return outside(merged(spans), text.code)
    return find


link_target = _bracketed(r"\[((?:[^\[\]\n]|\[[^\[\]\n]*\])*)\]\((?:<[^>\n]*>|https?://[^\s)]*)\)", "](")
link_target.__doc__ = """A link's target, `](<https://...>)` or `](https://...)`, and the `[` that opens it: the link's
text stays. Keeps links in code."""

internal_link = _bracketed(r"\[((?:[^\[\]\n]|\[[^\[\]\n]*\])*)\]\(#[^)\s]*\)", "](#")
internal_link.__doc__ = """A link to a place of the same document, `[Table 1](#T1)`: its `[` and its `](#T1)`, the
link's text kept. Keeps links in code."""

reference_arrow = _matches(r"^ {0,3}+(?:(?:\d+\.|[-*])[ \t]++(↑[ \t]*+)(?![↑↓←→/])|(↑)[ \t]*+$)", "↑", flags=re.M,
                           keep=lambda text, one: one.span(1) if one.group(1) is not None else one.span(2))
reference_arrow.__doc__ = """The `↑` that opens a reference of an encyclopedia article (`7. ↑ ...`, `- ↑ ...`), the
spaces after it with it, and a `↑` alone in its line: the link back to where the text cites it. Keeps the reference,
an arrow inside a line or opening one with no list's mark (`↑ current` in a table, meaning a rise, or `*↑ and ↓
mean ...*` in emphasis), and an arrow
followed by another or a `/` (`- ↑ / ↓: previous / next`)."""

url = _matches(r"\b(?:https?://|www\.)[^\s<>()\]]+", ("http", "www."), skip=())
url.__doc__ = """A web address, bare or inside a link. Counted only: an address can be what a text is about, in
code above all."""

navbox_line = _lines(r"^[ \t]*\|(?=(?:.*? [·•] ){5}).*$", (" · ", " • "))
navbox_line.__doc__ = """A navigation box: a table's row with five ` · ` or ` • ` separators or more. Keeps lists
written as one item per line, lines with fewer separators, and lines out of a table, such as a species' records
(`**COLOMBIA •** 1♀; ...`) or a project's links (`[English](./README.md) · **Português** · ...`)."""

navbox_links = _matches(r"^\|[ \t]*+(-[ \t]++[^\W\d_][ \t]++-[ \t]++[^\W\d_][ \t]++-[ \t]++[^\W\d_][ \t]++)",
                        "| - ", flags=re.M, group=1)
navbox_links.__doc__ = """The links that open a navigation box's title, three single letters listed at a table row's
start (`| - v - t - e Songs |`, `| - п - о - р ...`): view, talk, edit, in the article's language. Keeps the title,
and rows that list numbers or words (`| - 1 - 2 - 3`, `| - Jan - Feb - Mar`)."""

def _residue(text: str, one) -> tuple[int, int] | None:
    """The span of a template's residue: `v • d • r` unless a word goes on before it; `SHORTDESC:` to its line's end,
    and from the template's name space on (`شابلون:`) when the line is the short description, that name space, then
    `SHORTDESC:` and the description again."""
    if one.group()[0] == "v":
        return None if _word_before(text, one.start()) else one.span()
    line_start = text.rfind("\n", 0, one.start()) + 1
    line_end = text.find("\n", one.end())
    line_end = len(text) if line_end < 0 else line_end
    told = text[one.start() + len("SHORTDESC:"):line_end]
    if told and text.startswith(told, line_start) and line_start + len(told) <= one.start():
        return line_start + len(told), line_end
    return one.start(), line_end


template_residue = _matches(r"v[ \t]*[•·][ \t]*[dt][ \t]*[•·][ \t]*[re]\b|SHORTDESC:", ("•", "·", "SHORTDESC"),
                            keep=_residue)
template_residue.__doc__ = """What a template leaves in an article: the `v • d • r` and `v · t · e` links of a
navigation box, and a `SHORTDESC:` short description repeated after the template's name (_residue). Keeps the text
around them, the short description once."""

wikidata_pencil = _matches(r"\[\[image:[^\]\n]*\]\]\(<[^>\n]*wikidata\.org[^>\n]*>\)|\[image: Edit this (?:at|on) "
                           r"Wikidata\]", "ikidata")
wikidata_pencil.__doc__ = """A Wikidata edit pencil, `[[image: ...]](<https://www.wikidata.org/...>)`, whole. Keeps
other images and links."""

image_placeholder = _matches(r"\[image\]", "[image]",
                             keep=lambda text, one: None if text[one.start() - 1:one.start()] == "!"
                             or text.startswith("(", one.end()) else one.span())
image_placeholder.__doc__ = """An image's bare placeholder, `[image]`. Keeps `[image: caption]`, whose caption, or TeX,
is text, and a markdown image whose text is `image`, `![image](https://...)`."""

_SPACED_BY_ZWSP = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u19e0-\u19ff\uaa60-\uaa7f]")


def _invisible(text: str, one) -> tuple[int, int] | None:
    start = one.start()
    if one.group() == "\u200b" and start and _SPACED_BY_ZWSP.match(text, start - 1) \
            and _SPACED_BY_ZWSP.match(text, start + 1):
        return None
    return one.span()


invisible_char = _matches("[\ufeff\u200b]", ("\ufeff", "\u200b"), skip=(), keep=_invisible)
invisible_char.__doc__ = """A zero-width no-break space (U+FEFF) or zero-width space (U+200B). Keeps the zero-width
joiner and non-joiner, which scripts such as Persian and Devanagari need, and a zero-width space between two letters
of Thai, Lao, Myanmar or Khmer, whose words it separates."""

_TABLE_ROW = re.compile(r"^ {0,3}\|.*$", re.M)  # indented by four spaces or more, it is code or a drawing
_SEPARATOR = re.compile(r"^[ \t]*\|(?:[ \t]*:?-+:?[ \t]*\|)+[ \t]*$")


def _cells(line: str) -> list[str]:
    return [one.strip() for one in line.strip().strip("|").split("|")]


def empty_table_row(text: Text):
    """A table's row whose cells are all empty (`|  |  |`), and a whole table, its rules included, whose cells
    hold nothing but `[image]`. Keeps every row of a table with a cell of data, its `|---|` rule too, and an empty
    row right over that rule with no row of data above it: the table's header, without which the rule would no
    longer make a table. Keeps a rule with no row (`Name|Type\n|---|---|\nmodel|string`, rows without a `|` at
    their start), and rows indented by four spaces or more, code or a drawing."""
    if "|" not in text.text:
        return []
    spans, table = [], []
    for one in _TABLE_ROW.finditer(text.text):
        if table and one.start() != _line_end(text.text, table[-1].end()):
            spans += _empty_in(text.text, table)
            table = []
        table.append(one)
    if table:
        spans += _empty_in(text.text, table)
    return outside(merged(spans), text.code)


def _empty_in(text: str, rows: list) -> list:
    data = [one for one in rows if not _SEPARATOR.match(one.group())]
    if not data:  # a rule alone, its rows written without `|` at their start: nothing to tell
        return []
    if all(cell in ("", "[image]") for one in data for cell in _cells(one.group())):
        return [(rows[0].start(), _line_end(text, rows[-1].end()))]
    empty = [not _SEPARATOR.match(one.group()) and all(cell == "" for cell in _cells(one.group())) for one in rows]
    header = {at for at in range(len(rows) - 1) if _SEPARATOR.match(rows[at + 1].group()) and all(empty[:at + 1])}
    return [(one.start(), _line_end(text, one.end())) for at, one in enumerate(rows)
            if empty[at] and at not in header]


_BANNERS = ("needs additional citations for verification", "Please help improve this article",
            "This article is an orphan", "This article is a stub", "This article does not cite any sources",
            "Questa è una pagina di disambiguazione", "Если вы попали сюда из другой статьи Википедии",
            "書きかけの項目", "یتیم مقاله", "Cette page d’homonymie", "Cette page d'homonymie",
            "Diese Seite ist eine Begriffsklärung", "Esta página de desambiguación")
maintenance_banner = _phrase_lines("|".join(re.escape(one) for one in _BANNERS))
maintenance_banner.__doc__ = """A line that holds a maintenance banner or a disambiguation notice of an encyclopedia, in
the wordings known (a few languages). Keeps the article's own lines, the line that opens a disambiguation page's list
among them (`**CTD** may refer to:`)."""

_PARSOID = re.compile(r"<\w+[^>\n]*\b(?:typeof=\"mw:|data-mw=|about=\"#mwt)[^>\n]*>")
_TEX_COMMAND = re.compile(r"\\[A-Za-z]+$")  # a TeX command, `\frac`, right before a place


def _left_over(text: str, one) -> tuple[int, int] | None:
    """The span of what the rendering left of MediaWiki: a Parsoid tag; a template (a template's parameter,
    `{{{Name}}}`, with its three braces) or a category link alone in its line or its table cell, glued to what goes before it (`1990.{{Citation needed}}`), or in a line that holds a
    Parsoid tag. None for one inside inline code (an odd count of backticks before it in its line), for one the
    text names in a sentence (`insert [[Kategori:...]] instead`), for a template whose name has no small letter (a
    placeholder, `{{VERSION}}`), for one that follows a TeX command (`\\mathrm{{Cu}}`) and for one that follows a
    sign of code, such as `=`, `/`, `"` or `$` (`--format={{Name}}`, `${{ x }}`)."""
    if one.group().startswith("<"):
        return one.span()
    line_start = text.rfind("\n", 0, one.start()) + 1
    line_end = text.find("\n", one.end())
    line_end = len(text) if line_end < 0 else line_end
    before, after = text[line_start:one.start()], text[one.end():line_end]
    if before.count("`") % 2:
        return None
    if one.group().startswith("{{") and not any(letter.islower() for letter in one.group().split("|")[0]):
        return None  # `{{VERSION}}`, `{{YOUR_TOKEN}}`: a placeholder of a template file, no MediaWiki template
    if _TEX_COMMAND.search(before):
        return None  # `\mathrm{{Cu}}`: TeX's braces, in a formula the text does not mark as one
    left, right = before.rstrip(" \t{"), after.lstrip(" \t}")
    alone = (left == "" or left.endswith("|")) and (right == "" or right.startswith("|"))
    glued = bool(before) and (before[-1].isalnum() or before[-1] in ".,;:!?)")
    raw = _PARSOID.search(text, line_start, line_end) is not None
    if not (alone or glued or raw):
        return None
    if before.endswith("{") and after.startswith("}"):
        return one.start() - 1, one.end() + 1  # a template's parameter, `{{{Name}}}`: its third braces go with it
    return one.span()


mediawiki_markup = _matches(_PARSOID.pattern + r"|\{\{[A-Z][^{}\n]*\}\}"
                            r"|\[\[(?:Category|Kategorie|Catégorie|Categoría|Categoria|Kategori|Категория):[^\]\n]*\]\]",
                            ("mw", "{{", "[["), skip=("code", "math"), keep=_left_over)
mediawiki_markup.__doc__ = """Raw MediaWiki: an HTML tag Parsoid marks (`typeof="mw:..."`, `data-mw`), and a template
`{{Name|...}}` whose name begins with a capital letter and a category link `[[Category:...]]` that the rendering
left (_left_over). Keeps `{{ }}` in code (Jinja, Go and Vue templates) and in TeX (`{{Y}}_{{i}}`), a template the
text names, in inline code or in a sentence (`le modèle {{Référence nécessaire}} sur les passages`), and the
placeholders of template files and commands (`{{VERSION}}`, `--format={{Name}}`)."""


# Scientific articles converted by pandoc

# a key holds a digit (`B5`, `CR32`, `ref51`): `[@karolg]` is a person's account. Not followed by `(`, ` (` or `:`:
# `[@user](https://...)` is a link to a person, `[@user1] (8 May 2022)` a tweet's author, `[@user]: https://...` a
# link's reference
_CITE = r"\[@(?=[\w.:\-]*\d)[\w.:\-]+\](?![(:]| \()"
_CITES = rf"{_CITE}(?:[ \t]*(?:[,;]|--|–|-)[ \t]*{_CITE})*"
_PMC_CITATION = re.compile(rf"\^?(?:\\\[{_CITES}\\\]|\({_CITES}\)|\[{_CITES}\]|{_CITES})\^?")


def pmc_citation(text: Text):
    """A citation key and its brackets, `\\[[@B5-jcm-09-01995],[@B6]\\]`, `([@B7])`, `^[@R8]^`, with the space
    before it. Keeps `[^1]` footnotes, an `@` that is no key's (an address, a decorator, an XPath `[@id='x']`), a key
    without a digit, a person's account (`Comey [@rachel_comey] (10 March 2017)`, `by [@duailibe]`, a crash's
    function `[@NP_Shutdown]`), a link to a person, `[@user](https://...)`, and code. A comma right before it goes
    with it when `)`, `;` or `,` follows it: `(Smith, [@B9]);` leaves `(Smith);`, not `(Smith,);`."""
    if "[@" not in text.text:
        return []
    spans = _with_space_before(text.text, (one.span() for one in _PMC_CITATION.finditer(text.text)))
    held = text.text
    return outside(merged([(start - 1, end) if start and held[start - 1] == "," and held[end:end + 1] in (")", ";", ",")
                           else (start, end) for start, end in spans]), text.code)


_ATTRIBUTE = r"(?:#[A-Za-z][\w:.\-]*|\.[A-Za-z][\w\-]*|[\w-]+=\"[^\"\n]*\")"
_ANCHOR = re.compile(rf"\{{{_ATTRIBUTE}(?:[ \t]+{_ATTRIBUTE})*\}}")


def pandoc_anchor(text: Text):
    """A pandoc attribute: `{#sec1-jcm-09-01995}`, `{#F1 .fig}`, `{ref-type="fig"}`, `{.underline}`, with the space
    before it; for a span `[words]{.smallcaps}`, its brackets too, its words kept. Keeps `{#1}` and other braces of
    TeX, code and TeX between dollars, and braces that follow a character other than a space, `]`, `)` or a backtick
    (`${#TEST}`, `{{.Name}}`, `name{label="x"}`): code's, not pandoc's."""
    if "{" not in text.text:
        return []
    spans = []
    for one in _ANCHOR.finditer(text.text):
        start = one.start()
        if start and not text.text[start - 1].isspace() and text.text[start - 1] not in "])`":
            continue  # `${#TEST}`, `{{.Name}}`, `log{.old}`: braces of code, not pandoc's
        if text.text[start - 1:start] == "]":
            opening = text.text.rfind("[", text.text.rfind("\n", 0, start) + 1, start)
            if opening >= 0 and "]" not in text.text[opening:start - 1]:
                spans += [(opening, opening + 1), (start - 1, one.end())]
                continue
        spans.append((start, one.end()))
    spans = merged(_with_space_before(text.text, spans))
    return outside(outside(spans, text.code), text.math)


_DIV_FENCE = re.compile(r"^:::+[ \t]*(.*?)[ \t]*$", re.M)
_PANDOC_DIV = re.compile(r"\{[#.][^}\n]*\}|\{[^}\n]*=[^}\n]*\}")  # an identifier, a class or a key=value


def pandoc_div(text: Text):
    """A pandoc div's fence: `::: {#F1 .fig}`, and the lone `:::` that closes it, or that closes nothing opened
    in the text. Keeps `::: note`, `:::tip`, `:::{note}` and `:::{option} -X`, which name what they hold, the `:::` that closes
    them, and the div's content."""
    if ":::" not in text.text:
        return []
    spans, opened = [], []  # opened: for each fence open, whether it is cut
    for one in _DIV_FENCE.finditer(text.text):
        told = one.group(1)
        if told:
            cut = _PANDOC_DIV.fullmatch(told) is not None
            opened.append(cut)
        else:
            cut = opened.pop() if opened else True
        if cut:
            spans.append((one.start(), _line_end(text.text, one.end())))
    return outside(spans, text.code)

pandoc_subscript = _matches(r"~[^~\s]{1,20}~|\^(?!\[@)[^^\s]{1,20}\^", ("~", "^"), skip=("code", "math"),
                            keep=lambda text, one: one.span() if _word_before(text, one.start(),
                                                                              "" if one.group()[0] == "~" else ")]")
                            else None)
pandoc_subscript.__doc__ = """Pandoc's subscript and superscript, `CO~2~`, `CD4^+^`. Counted only: the number or sign
inside is information, written in a notation."""

editorial_footnote = _lines(r"^[ \t]*(?:\[\^\w+\]:[ \t]*(?:Edited by:|Reviewed by:|This article was submitted to|"
                            r"Academic Editor:|Handling Editor:)|Click here for additional data file\.?[ \t]*$).*$",
                            ("[^", "Click here"))
editorial_footnote.__doc__ = """A journal's editorial note: a footnote that begins `Edited by:`, `Reviewed by:`, `This
article was submitted to` or `Academic Editor:`, and the line `Click here for additional data file.` Keeps every
other footnote, which is the work's, a book's `Edited by C. S. Burne.` among them."""

end_matter_statement = _phrase_lines(r"declares? (?:that )?(?:they have )?no (?:competing|conflicts? of) interests?|"
                                     r"have no (?:competing|conflicts? of) interests? to declare|"
                                     r"All relevant data are within the (?:paper|manuscript)|"
                                     r"The funders? had no role in",
                                     lambda text: ("nterest" in text or "elevant data" in text or "funder" in text
                                                   or "Funder" in text), flags=re.I)
end_matter_statement.__doc__ = """A statement that ends a scientific article in the same words in thousands of them:
no competing interests, data availability, the funder's role. Counted only: it is a real statement, and whether to
keep it is a person's decision."""

_HEADING = re.compile(r"^(#{1,6})[ \t]+\S.*$", re.M)
_TITLE = 3  # this many headings in a row with nothing between them, none with a pandoc anchor, are a title: kept
_SAYS = re.compile(r"[.!?。！？](?:\s|$)")  # a sentence's end: a heading that holds one says something itself
_DIV = re.compile(r"^:::[^\n]*\n\Z")  # a pandoc div's opening line, `::: {#f1 .fig}`: the heading after it is a caption


def _in(spans: list, at: int) -> bool:
    """Whether the place at lies in one of spans (sorted, not overlapping)."""
    found = bisect.bisect_right(spans, (at, float("inf"))) - 1
    return found >= 0 and spans[found][0] <= at < spans[found][1]


def empty_heading(text: Text):
    """A heading with nothing under it: the next heading follows after blank lines alone, of the same level or
    higher, or the text (or piece) ends. Keeps a heading over deeper headings, a run of three headings or more with
    nothing between them and no pandoc anchor `{#...}`, which is a title set as headings, and a heading that is text
    itself: one that holds a sentence's end (`###### Figure S1. (A) The mRNA level...`), one in capitals or a number,
    a book's chapter (`### CHAPTER XVII` over `### GERMINATING OF SEED`), or one that opens a pandoc figure or table
    (`::: {#f1 .fig}` on the line before), a caption."""
    if "#" not in text.text:
        return []
    heads = [one for one in _HEADING.finditer(text.text) if not _in(text.code, one.start())]
    bare = [not text.text[one.end():heads[at + 1].start() if at + 1 < len(heads) else len(text.text)].strip()
            for at, one in enumerate(heads)]
    spans, at = [], 0
    while at < len(heads):
        end = at
        while end < len(heads) - 1 and bare[end]:
            end += 1  # heads[at:end + 1] follow one another with nothing between
        chain = heads[at:end + 1]
        title = len(chain) >= _TITLE and not any("{#" in one.group() for one in chain)
        for place in range(at, end + 1):
            nxt = heads[place + 1] if place + 1 < len(heads) else None
            if (not title and bare[place] and (nxt is None or len(nxt.group(1)) <= len(heads[place].group(1)))
                    and not _is_text(text.text, heads[place])):
                spans.append((heads[place].start(), _line_end(text.text, heads[place].end())))
        at = end + 1
    return spans


def _is_text(text: str, head) -> bool:
    """Whether a heading is text itself: it holds a sentence's end, its pandoc anchor left out; it is written in
    capitals, marks of pages and notes aside, or is a number (`### CHAPTER XVII`, `##### XXI`, `## 12`), a book's chapter or title that the next
    heading goes on; or a pandoc div opens on the line before it (a figure's or a table's caption)."""
    words = re.sub(r"\s*\{#[^}]*\}\s*$", "", head.group()[len(head.group(1)):])
    if _SAYS.search(words):
        return True
    bare = re.sub(r"\\?\[[^\]\n]*\]", "", words)  # a page's or a note's mark, `\\[p.135\\]`, `[^3]`, aside
    if any(one.isupper() for one in bare) and not any(one.islower() for one in bare):
        return True
    if words.strip().strip(".").isdigit():
        return True
    before = text.rfind("\n", 0, max(head.start() - 1, 0)) + 1
    return _DIV.match(text[before:head.start()]) is not None


def _padding(text: str, one) -> tuple[int, int] | None:
    start, end = one.span()
    if start and text[start - 1] not in " \t\n" and end < len(text) and text[end] not in "\t\n\r":
        line_start = text.rfind("\n", 0, start) + 1
        if text[line_start:start].strip(" \t>") == "":
            return None  # a quote's indent, `>      - item`: the depth of its list
        return start + 2, end
    return None


table_padding = _matches(r" {3,}", "   ", skip=("code", "math", "gapped_tables"), keep=_padding)
table_padding.__doc__ = """Padding inside a line: of a run of three spaces or more between two words, all but two
spaces, so that cells stay apart. Keeps the indent at a line's start, a quote's among them (`>      - item`), a table
with an empty cell (Text.gapped_tables), and code."""


# Logs

_STAMP = r"(?:\[\d\d:\d\d(?::\d\d)?\][ \t]*)?"
irc_nick_change = _lines(rf"^{_STAMP}=== \S+ is now known as \S+[ \t]*$", " is now known as ", skip=())
irc_nick_change.__doc__ = """An IRC log's line that says a nick changed, `=== a is now known as b`. Keeps the
timestamps and nicks of the lines people wrote."""

irc_status = _lines(rf"^{_STAMP}\* \S+ is (?:away|back)\b.*$", " is ")
irc_status.__doc__ = """An IRC log's line that says someone is away or back, `* nick is away (Gone)`. Keeps the other
actions, `* nick waves`, and code, a commit's message among it (`* parser is back to strict mode`)."""


# Government documents

_FR = (r"\[Federal Register(?: Volume|:| :).*\]|\[(?:Rules and Regulations|Proposed Rules|Notices|Presidential "
       r"Documents|Rules|Corrections)\]|\[Pages? [\d\-– ]+\]|\[FR Doc(?: No:|\.|:).*\]|\[DOCID:.*\]|BILLING CODE "
       r"[\w\-]+|This section of the FEDERAL REGISTER contains .*")
_FR_LINE = re.compile(rf"^[ \t]*(?:{_FR})[ \t]*$", re.M)
_ZERO = re.compile(r"^0[ \t]*$", re.M)


def federal_register_header(text: Text):
    """The Federal Register's print furniture: its bracketed header lines (`[Federal Register Volume ...]`,
    `[Rules and Regulations]`, `[Pages ...]`, `[FR Doc No: ...]`, `[DOCID:...]`), `[FR Doc. ... Filed ...]`,
    `BILLING CODE ...`, the preamble every issue repeats, and in a text that holds such a header, the lone `0` before
    each amendment. Keeps `[Docket No. ...]` and the document's text, its tables of data among them."""
    if "Federal Register" not in text.text and "FEDERAL REGISTER" not in text.text and "BILLING CODE" not in text.text:
        return []
    spans = [(one.start(), _line_end(text.text, one.end())) for one in _FR_LINE.finditer(text.text)]
    if spans:
        spans += [(one.start(), _line_end(text.text, one.end())) for one in _ZERO.finditer(text.text)]
    return outside(merged(spans), text.code)


dot_leader = _matches(r"(?<!\.)\.{5,}+(?=[ \t]*+(?:\d++|[ivxlcdm]++|[IVXLCDM]++)[ \t]*+$)", ".....", flags=re.M,
                      keep=lambda text, one: one.span() if text[one.start() - 1:one.start()].isspace()
                      or text[one.end():one.end() + 1].isspace() else None)
dot_leader.__doc__ = """The leader dots of a table of contents, five or more between an entry and its page number at
the line's end (`Variations............. 139`, `Preface ...... vii`), when a space stands on one side of them, so the
entry and its number stay apart. Keeps the number, dots glued to both (`Seibal.......889`), an ellipsis, dots at a
line's end or before a word (a blank to fill in, a cut in a poem, a pause in a chat), and code."""


_RULE = re.compile(r"^[ \t]*+(?=(?:[ \t]*+[-=_]){10})[-=_](?:[ \t]*+[-=_])*+[ \t]*+$", re.M)


def rule_line(text: Text):
    """A line drawn with `-`, `=` or `_`, ten characters or more, spaces allowed (`----- ---- --`). Keeps the
    underline of a heading (a line of one character right under a line of text), `* * *` breaks, the dash line of a
    table with an empty cell (Text.gapped_tables), and code."""
    if not _has(text.text, ("-----", "=====", "_____")):
        return []
    spans = []
    for one in _RULE.finditer(text.text):
        line = one.group().strip()
        above = text.text.rfind("\n", 0, max(one.start() - 1, 0))
        previous = text.text[above + 1:max(one.start() - 1, 0)] if one.start() else ""
        if " " not in line and "\t" not in line and len(set(line)) == 1 and previous.strip():
            continue
        spans.append((one.start(), _line_end(text.text, one.end())))
    return outside(outside(merged(spans), text.code), text.gapped_tables)



trailing_space = _matches(r"(?<![ \t])[ \t]++$", lambda text: " \n" in text or "\t\n" in text or text.endswith((" ", "\t")),
                          flags=re.M)
trailing_space.__doc__ = """Spaces and tabs at a line's end. Keeps the line break, and code."""


# Books

_FENCED = re.compile(r"^[ \t]*(```|~~~)[^\n]*\n(.*?)^[ \t]*\1[ \t]*$", re.M | re.S)
_CREDIT = re.compile(r"Produced by|This file was produced from images|E-?text prepared by")
# what names a digitisation: its team, its site, the scans it was made from
_DIGITISED = re.compile(r"Proofreading|pgdp\.net|Gutenberg|images|[Ss]can|Internet Archive|HathiTrust|Google")
_PRODUCED_PARAGRAPH = re.compile(rf"^(?:{_CREDIT.pattern}).*?(?=\n[ \t]*\n|\Z)", re.M | re.S)
_FIRST_HEADING = re.compile(r"^#{1,6}[ \t]", re.M)


def producer_credit(text: Text):
    """A digitisation's credits: a fenced block whose text begins `Produced by`, `This file was produced from images`
    or `E-text prepared by`, or names a proofreading team or pgdp.net; and, before the text's first heading and
    outside code, a paragraph that begins so and either names a digitisation (a team, a site, scans, images) or
    ends without a full stop (`Produced by A and B`). Keeps `produced by` inside a sentence, a paragraph that begins
    so under a heading (`## Production\n\nProduced by Rick Rubin, ...`) or that is a sentence of the work, and a
    block of code that says it."""
    if not _has(text.text, ("roduced", "pgdp", "roofreading", "repared by")):
        return []
    fenced = list(_FENCED.finditer(text.text))
    spans = [(one.start(), _line_end(text.text, one.end())) for one in fenced
             if _CREDIT.match(one.group(2).strip()) or "Proofreading Team" in one.group(2) or "pgdp" in one.group(2)]
    heading = _FIRST_HEADING.search(text.text)
    stop = heading.start() if heading else len(text.text)
    found = []
    for one in _PRODUCED_PARAGRAPH.finditer(text.text, 0, stop):
        if one.start() and not text.text[:one.start()].rstrip(" \t").endswith("\n\n"):
            continue  # not a paragraph's first line
        if any(block.start() <= one.start() < block.end() for block in fenced):
            continue
        if _DIGITISED.search(one.group()) or not one.group().rstrip().endswith("."):
            found.append((one.start(), _line_end(text.text, one.end())))
    return merged(spans + outside(found, text.code))


def _says_nothing(block) -> bool:
    """Whether a fenced block says nothing: only white space inside, and after its opening fence at most one word,
    the language of the code it would hold."""
    told = block.group().split("\n", 1)[0].strip().lstrip("`~").strip()
    return not block.group(2).strip() and (not told or (" " not in told and not told.startswith("{")))


def empty_fence(text: Text):
    """A fenced block that holds only white space, its fences with it. Keeps every block that holds a character, and
    one whose opening line tells something (a MyST directive `{image} ../x.png`, `release-note NONE`)."""
    if "```" not in text.text and "~~~" not in text.text:
        return []
    return [(one.start(), _line_end(text.text, one.end())) for one in _FENCED.finditer(text.text)
            if _says_nothing(one)]


_TRANSCRIBER = re.compile(r"^(?:#{1,6}[ \t]*)?\**(?:Transcriber[’']?s?[’']? Notes?|Note du transcripteur|"
                          r"Notes? de transcription|Anmerkungen zur Transkription|Nota de transcripción|"
                          r"Nota del transcriptor)\b.*$", re.M | re.I)
_SECTION_END = re.compile(r"^(?:#{1,6}[ \t]|[ \t]*(?:[-=*_][ \t]*){3,}$|\[\^[^\]\n]+\]:)", re.M)


def transcriber_note(text: Text):
    """A transcriber's note: from its heading or first line to the next heading, rule line or footnote (the
    book's own, which pandoc sets at the end), the text's end without one. Keeps the work's own notes and prefaces; a note that warns the reader is caught too, and whether
    to cut it is a person's decision."""
    if "ranscri" not in text.text:
        return []
    spans = []
    for one in _TRANSCRIBER.finditer(text.text):
        found = _SECTION_END.search(text.text, _line_end(text.text, one.end()))
        spans.append((one.start(), found.start() if found else len(text.text)))
    return outside(merged(spans), text.code)


_PAGE = re.compile(r"\\?\[Pg\.? ?(?:[0-9]+|[ivxlcdm]+|[IVXLCDM]{2,})\\?\]")


def page_marker(text: Text):
    """A printed book's page number left in the text, `\\[Pg 63\\]`, with the space before it. Keeps every other
    number: `p. 14D` in a reference, `p.2514fs` naming a mutation, `{111}A` naming a crystal's face, `{4}` an item of
    a protocol, `\\[Pg C\\]` petagrams of carbon; and code."""
    if "Pg" not in text.text:
        return []
    spans = [one.span() for one in _PAGE.finditer(text.text)]
    return outside(outside(merged(_with_space_before(text.text, spans)), text.code), text.math)


orphan_footnote_anchor = _lines(r"^\\?\[\d+\\?\][ \t]*$", "]")
orphan_footnote_anchor.__doc__ = """A line that holds only a footnote's number, `\\[335\\]`, at its start. Keeps a
footnote's text, `\\[722\\] But three ways...`, `[^1]: ...` footnotes, and an indented one, a list's or a program's
output (`    [1]`)."""


# Conversion to markdown

line_end_backslash = _matches(r"(?<![\\ \t])\\(?=\n)", "\\\n", skip=("code", "math"))
line_end_backslash.__doc__ = """The backslash of a hard line break, `\\` at a line's end right after a word. Keeps the
line break itself, which verse and addresses need, a backslash after a space (a command that goes on, `--name x \\`)
or after another (TeX's `\\\\`), and code."""

_ESCAPE = re.compile(r"(?<!\\)\\(?=[.\[\]*\-_#'\"()!+|<>~`])")
_INLINE_CODE = re.compile(r"`[^`\n]+`")


def markdown_escape(text: Text):
    """The backslash of a markdown escape, `1886\\.`, `\\*`, `Publisher\\'s`: the character escaped stays. Keeps
    code, inline code (`` `\\` `` names the backslash), TeX between dollars, `\\[...\\]` that holds a TeX
    command, and `\\|` in a table's row, which the row needs to hold a `|`."""
    if "\\" not in text.text:
        return []
    spans = _found(_ESCAPE, text, ("code", "math"))
    if spans and "`" in text.text:
        spans = outside(spans, [one.span() for one in _INLINE_CODE.finditer(text.text)])
    return [one for one in spans if text.text[one[1]] != "|" or not _in_a_table(text.text, one[0])]


def _in_a_table(text: str, at: int) -> bool:
    """Whether the line of at is a table's row: one that begins with `|`, where `\\|` is a cell's `|`."""
    return text[text.rfind("\n", 0, at) + 1:at].lstrip(" \t").startswith("|")

carriage_return = _matches(r"\r", "\r", skip=())
carriage_return.__doc__ = """A carriage return, `\\r` of a `\\r\\n` line end. Keeps the line feed."""

blank_line_run = _matches(r"\n((?:[ \t]*\n)+)[ \t]*\n", "\n\n\n", group=1)
blank_line_run.__doc__ = """Blank lines past the first one: of three line ends or more in a row, all but two. Keeps a
paragraph's one blank line, and code."""

tokenised_punctuation = _matches(r" (?=[,.](?:[ \t]|$))", (" .", " ,"), flags=re.M,
                                 keep=lambda text, one: one.span() if one.start() and text[one.start() - 1].isascii()
                                 and text[one.start() - 1].isalpha() else None)
tokenised_punctuation.__doc__ = """A space before a comma or a full stop of tokenised text, `hey . how`. Keeps the
space before `?`, `!`, `;` and `:`, which French typography sets, and code."""


# Damage and controls

anonymiser_placeholder = _matches(r"<(?:EMAIL_ADDRESS|IP_ADDRESS|PHONE_NUMBER)>", "_", skip=())
anonymiser_placeholder.__doc__ = """An anonymiser's placeholder, `<EMAIL_ADDRESS>`, `<IP_ADDRESS>`, `<PHONE_NUMBER>`.
Counted only: it stands where content was, and its damage is a problem apart."""

nul_char = _matches("\x00", "\x00", skip=())
nul_char.__doc__ = """A NUL character (U+0000)."""


# The measures

_NOT_WRITING = re.compile(r"(?:[^\w\s]|_)+")  # \w: str.isalnum() and `_`; \s: str.isspace()
_SYMBOL = None  # a symbol, for each character: neither \w nor \s nor a mark, or `_` (made at first need)
_SYMBOLS = None  # a run of them


def _symbol_table():
    global _SYMBOL, _SYMBOLS
    if _SYMBOL is None:
        marks, start = [], None
        table = np.zeros(0x110000, np.bool_)
        for at in range(0x110000):
            one = chr(at)
            mark = unicodedata.category(one)[0] == "M"
            table[at] = one == "_" or not (one.isalnum() or one.isspace() or mark)
            if mark and start is None:
                start = at
            elif not mark and start is not None:
                marks.append(f"\\U{start:08x}-\\U{at - 1:08x}")
                start = None
        _SYMBOL = table
        _SYMBOLS = re.compile(rf"(?:[^\w\s{''.join(marks)}]|_)+")
    return _SYMBOL, _SYMBOLS


def symbols(text: Text):
    """Measure: the characters that are neither a letter, a mark, a digit nor white space, in any script (an
    underscore is one)."""
    pattern = _NOT_WRITING if text.text.isascii() else _symbol_table()[1]
    return [one.span() for one in pattern.finditer(text.text)]


def _tally_symbols(text: Text) -> tuple[int, int]:
    if not text.text:
        return 0, 0
    marked = _symbol_table()[0][np.frombuffer(text.text.encode("utf-32-le"), np.uint32)]
    runs = int(np.count_nonzero(marked[1:] & ~marked[:-1])) + int(marked[0])
    return runs, int(np.count_nonzero(marked))


_PLACED = re.compile(r"\[image(?::[^\]\n]*)?\]|\]\(<[^>\n]*>\)|\]\([^)\s]*\)")
_LETTER = re.compile(r"[^\W\d_]")


def _running(text: str):
    """The spans of running text, in order, none touching another: the ordinary lines, as outside_running_text
    says."""
    at = 0
    for line in text.split("\n"):
        end = at + len(line)
        if line and line.lstrip()[:1] not in ("|", "#"):
            placed = [found.span() for found in _PLACED.finditer(line)] if "[" in line or "]" in line else None
            if placed:
                kept = outside([(0, len(line))], placed)
                if any(_LETTER.search(line, low, high) for low, high in kept):
                    yield from ((at + low, at + high) for low, high in kept)
            elif _LETTER.search(line):
                yield at, end
        at = end + 1


def outside_running_text(text: Text):
    """Measure: what stands outside ordinary lines. A line is ordinary unless it is a table row (its first character
    other than a space is `|`) or a heading (`#`); in an ordinary line, image placeholders and link targets stand
    outside, and a line left without a letter stands outside whole. Line feeds stand outside."""
    return outside([(0, len(text.text))], list(_running(text.text))) if text.text else []


def _tally_outside(text: Text) -> tuple[int, int]:
    count, running, first, last = 0, 0, None, None
    for start, end in _running(text.text):
        count += 1
        running += end - start
        first = start if first is None else first
        last = end
    length = len(text.text)
    if not count:
        return int(length > 0), length
    return count - 1 + (first > 0) + (last < length), length - running


RULES = (
    Rule("git-patch", True, git_patch),
    Rule("git-header", True, git_header),
    Rule("generated-file", True, generated_file),
    Rule("machine-line", True, machine_line),
    Rule("license-file", False, license_file),
    Rule("link-target", True, link_target),
    Rule("internal-link", True, internal_link, genres=("repository", "research-paper")),
    Rule("reference-arrow", True, reference_arrow, genres=("repository", "encyclopedia", "other")),
    Rule("url", False, url),
    Rule("navbox-line", True, navbox_line, genres=("encyclopedia",)),
    Rule("navbox-links", True, navbox_links),
    Rule("template-residue", True, template_residue),
    Rule("wikidata-pencil", True, wikidata_pencil),
    Rule("image-placeholder", True, image_placeholder),
    Rule("invisible-char", True, invisible_char),
    Rule("empty-table-row", True, empty_table_row),
    Rule("maintenance-banner", True, maintenance_banner),
    Rule("mediawiki-markup", True, mediawiki_markup, genres=("encyclopedia",)),
    Rule("pmc-citation", True, pmc_citation, genres=("research-paper",)),
    Rule("pandoc-anchor", True, pandoc_anchor, genres=("repository", "research-paper")),
    Rule("pandoc-div", True, pandoc_div),
    Rule("pandoc-subscript", False, pandoc_subscript),
    Rule("editorial-footnote", True, editorial_footnote),
    Rule("end-matter-statement", False, end_matter_statement),
    Rule("empty-heading", True, empty_heading),
    Rule("table-padding", True, table_padding),
    Rule("irc-nick-change", True, irc_nick_change),
    Rule("irc-status", True, irc_status),
    Rule("federal-register-header", True, federal_register_header),
    Rule("dot-leader", True, dot_leader),
    Rule("rule-line", True, rule_line),
    Rule("trailing-space", True, trailing_space),
    Rule("producer-credit", True, producer_credit),
    Rule("empty-fence", True, empty_fence),
    Rule("transcriber-note", True, transcriber_note),
    Rule("page-marker", True, page_marker),
    Rule("orphan-footnote-anchor", True, orphan_footnote_anchor, genres=("research-paper", "encyclopedia", "other")),
    Rule("line-end-backslash", True, line_end_backslash),
    Rule("markdown-escape", True, markdown_escape),
    Rule("carriage-return", True, carriage_return),
    Rule("blank-line-run", True, blank_line_run),
    Rule("tokenised-punctuation", True, tokenised_punctuation),
    Rule("anonymiser-placeholder", False, anonymiser_placeholder),
    Rule("nul-char", True, nul_char),
    Rule("symbols", False, symbols, noise=False, tally=_tally_symbols),
    Rule("outside-running-text", False, outside_running_text, noise=False, tally=_tally_outside),
)
BY_NAME = {one.name: one for one in RULES}
