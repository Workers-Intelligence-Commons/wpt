"""What a repository's history says of its commits, for the choice of the
diffs a purity keeps (wpt_corpus.purity_groups_job): of each file of the
repository's last state, the whole commit that changed it last.

A repository is one text: each file follows a `=== path` line, and each
commit is a file `.git/history/<sha>`, as `git format-patch` writes it: a
header (`From <sha> ...`, `From:`, `Date:`), the message from `Subject:`,
then the patch (wpt_corpus.noise.rules.git_patch says where it begins). A
long repository is cut into pieces that lie in different slices, so a
piece says only what it holds, and the groups job puts the pieces of a
repository together:

    facts(text, patches)    {files, commits} of one entry, None for an entry with no file of a repository
    joins(text, patches)    {ends, lost} of a piece, None for a piece of no repository

files lists the paths of the repository's files outside `.git/` that begin
or go on in the entry. commits lists, for each history file the entry
holds part of, [sha, date, touched, start, end, blocks]: date the commit's
time in seconds since 1970 when its `Date:` line is in the entry (None
otherwise); touched the paths its patch changes (the new path of a rename),
as its `diff --git a/X b/Y` lines in the entry say; start and end the
patch's place in the entry, None when the entry holds none of it; blocks
the patch's part for each file, [path, start, end], from its `diff --git`
line to the next one or the patch's end, and the part a piece begins in
when its opening names the file (regions.Text).

ends is the file the piece ends in, [path, whether in a commit's patch,
the file of the patch's block it ends in (None without)], None when no
file begins in it and the one it begins in was not found. lost is for a
piece that begins in a file not found (regions.Text), None for any other:
[end, patch, touched, blocks], end where that file ends in the piece; were
it a commit whose patch has not begun, patch is where it begins (None
without), touched the paths its `diff --git` lines say and blocks their
parts. The groups job finds the file (purity.openings).

    diffs(text, start, end)   [(path, where its line begins)] of the `diff --git` lines from start to end
"""

import re
from email.utils import parsedate_to_datetime

from ..noise.regions import Text
from ..noise.rules import git_patch

HISTORY = ".git/history/"
_DATE = re.compile(r"^Date: (.+)$", re.M)
_DIFF = re.compile(r"^diff --git (.*)$", re.M)
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


def _quoted(told: str) -> tuple[str, str] | None:
    """(the path git quoted at told's start, `"a/caf\\303\\251"`, the rest of told), None when it is not one."""
    if not told.startswith('"'):
        return None
    held, at = bytearray(), 1
    while at < len(told) and told[at] != '"':
        if told[at] == "\\" and at + 1 < len(told):
            if told[at + 1:at + 4].isdigit() and len(told[at + 1:at + 4]) == 3:
                held.append(int(told[at + 1:at + 4], 8) & 255)
                at += 4
                continue
            held.append(_ESCAPES.get(told[at + 1], ord(told[at + 1])))
            at += 2
            continue
        held += told[at].encode("utf-8")
        at += 1
    return held.decode("utf-8", "replace"), told[at + 1:]


def _new_path(told: str) -> str | None:
    """The path after `b/` of what follows `diff --git `: `a/X b/Y`, either quoted when git quotes it, X and Y with
    spaces in them; None when it is none of these."""
    first = _quoted(told)
    if first is not None:
        second = _quoted(first[1].lstrip(" "))
        if second is not None:
            return second[0][2:] if second[0].startswith("b/") else None
        rest = first[1].lstrip(" ")
        return rest[2:] if rest.startswith("b/") else None
    if told.endswith('"'):
        place = told.rfind(' "')
        second = _quoted(told[place + 1:]) if place >= 0 else None
        return second[0][2:] if second is not None and second[0].startswith("b/") else None
    length = (len(told) - 5) // 2  # `a/P b/P`, the same path twice: the paths with spaces are read this way
    if len(told) % 2 and told.startswith("a/") and told[2 + length:5 + length] == " b/" \
            and told[2:2 + length] == told[5 + length:]:
        return told[5 + length:]
    place = told.rfind(" b/")  # a rename: its new path, when no space is in the old one
    return told[place + 3:] if told.startswith("a/") and place >= 0 else None


def diffs(text: str, start: int, end: int) -> list[tuple[str, int]]:
    found = []
    for one in _DIFF.finditer(text, start, end):
        path = _new_path(one.group(1).rstrip("\r"))
        if path:
            found.append((path, one.start()))
    return found


def _lead(text: Text) -> str | None:
    """The file of the patch's block a piece begins in, as its opening says (None without)."""
    opening = text.opening
    return opening[2] if opening and len(opening) > 2 and opening[0] is not None and text.part == "patch" else None


def _blocks(found: list, start: int, end: int, lead: str | None = None) -> list[list]:
    """[[path, start, end], ...] of a patch's part from start to end, found its `diff --git` lines (diffs): the part
    before the first is lead's block when lead names a file (the piece begins inside its block), no block's
    otherwise."""
    places = [place for _, place in found]
    blocks = [[path, place, places[at + 1] if at + 1 < len(places) else end] for at, (path, place) in enumerate(found)]
    first = places[0] if places else end
    if lead is not None and first > start:
        blocks.insert(0, [lead, start, first])
    return blocks


def _date(line: str) -> int | None:
    try:
        return int(parsedate_to_datetime(line).timestamp())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def facts(text: Text, patches: list[tuple[int, int]]) -> dict | None:
    """{files, commits} of the entry text (regions.Text), as the module says; patches: the spans git_patch found in
    it, in order. None when the entry holds no file of a repository."""
    sections = text.sections
    if not sections:
        return None
    files, commits = [], []
    at = 0
    for start, end, path in sections:
        if not path.startswith(HISTORY):
            if not path.startswith(".git/"):
                files.append(path)
            continue
        while at < len(patches) and patches[at][1] <= start:
            at += 1
        patch = patches[at] if at < len(patches) and patches[at][0] < end else None
        head_end = patch[0] if patch else end
        # a piece that begins past the header of its first commit holds no Date: line of it
        headed = not (start == 0 and text.part in ("message", "patch"))
        dated = _DATE.search(text.text, start, head_end) if headed else None
        lead = _lead(text) if start == 0 and patch and patch[0] == 0 else None
        found = diffs(text.text, *patch) if patch else []
        blocks = _blocks(found, *patch, lead) if patch else []
        touched = [path for path, _ in found]
        commits.append([path[len(HISTORY):], _date(dated.group(1)) if dated else None, touched,
                        patch[0] if patch else None, patch[1] if patch else None, blocks])
    return {"files": files, "commits": commits}


def joins(text: Text, patches: list[tuple[int, int]]) -> dict | None:
    """{ends, lost} of a piece (regions.Text), as the module says; patches: the spans git_patch found in it, in
    order."""
    sections = text.sections
    lost = None
    if text.opening and text.opening[0] is None:
        end = sections[0][0] if sections else len(text.text)
        patch = git_patch(Text(text.text[:end], [HISTORY, "message"]))
        found = diffs(text.text, 0, end)
        lost = [end, patch[0][0] if patch else None, [path for path, _ in found], _blocks(found, 0, end)]
    if not sections:
        return None if lost is None else {"ends": None, "lost": lost}
    start, end, path = sections[-1]
    inside = path.startswith(HISTORY) and bool(patches) and patches[-1][0] >= start and patches[-1][1] == end
    block = None
    if inside:
        found = diffs(text.text, patches[-1][0], end)
        block = found[-1][0] if found else (_lead(text) if start == 0 and patches[-1][0] == 0 else None)
    return {"ends": [path, inside, block], "lost": lost}
