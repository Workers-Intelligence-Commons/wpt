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
holds part of, [sha, date, touched, start, end]: date the commit's time in
seconds since 1970 when its `Date:` line is in the entry (None otherwise);
touched the paths its patch changes (the new path of a rename), as its
`diff --git a/X b/Y` lines in the entry say; start and end the patch's
place in the entry, None when the entry holds none of it.

ends is the file the piece ends in, [path, whether in a commit's patch],
None when no file begins in it and the one it begins in was not found. lost
is for a piece that begins in a file not found (regions.Text), None for any
other: [end, patch, touched], end where that file ends in the piece; were it
a commit whose patch has not begun, patch is where it begins (None without),
and touched the paths its `diff --git` lines say. The groups job finds the
file (purity.openings).
"""

import re
from email.utils import parsedate_to_datetime

from ..noise.regions import Text
from ..noise.rules import git_patch

HISTORY = ".git/history/"
_DATE = re.compile(r"^Date: (.+)$", re.M)
_DIFF = re.compile(r"^diff --git a/\S+ b/(\S+)", re.M)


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
        touched = _DIFF.findall(text.text, patch[0], patch[1]) if patch else []
        commits.append([path[len(HISTORY):], _date(dated.group(1)) if dated else None, touched,
                        patch[0] if patch else None, patch[1] if patch else None])
    return {"files": files, "commits": commits}


def joins(text: Text, patches: list[tuple[int, int]]) -> dict | None:
    """{ends, lost} of a piece (regions.Text), as the module says; patches: the spans git_patch found in it, in
    order."""
    sections = text.sections
    lost = None
    if text.opening and text.opening[0] is None:
        end = sections[0][0] if sections else len(text.text)
        patch = git_patch(Text(text.text[:end], [HISTORY, "message"]))
        lost = [end, patch[0][0] if patch else None, _DIFF.findall(text.text, 0, end)]
    if not sections:
        return None if lost is None else {"ends": None, "lost": lost}
    start, end, path = sections[-1]
    inside = path.startswith(HISTORY) and bool(patches) and patches[-1][0] >= start and patches[-1][1] == end
    return {"ends": [path, inside], "lost": lost}
