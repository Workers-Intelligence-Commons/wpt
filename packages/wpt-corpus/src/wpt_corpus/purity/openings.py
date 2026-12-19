"""The file that each piece of a repository begins in, when its slice did not
find it. A slice reads a few pieces back (wpt_corpus.purity_job.BACK); a
commit's patch can hold thousands. The pieces of a repository lie in
different slices, in no order, so the groups job puts them together: each
piece says the file it ends in (purity.history.joins), and a piece takes the
one the nearest piece before it says.

    Openings.add(line)         what a history line of a slice says
    Openings.settle()          find every opening, once each line is added
    Openings.history(line)     the lines of a slice as they would be had it
    Openings.passages(line)    found the opening: in a commit's patch, the
    Openings.locations(line)   patch is one `git-patch` passage, a file of
                               code has its path, and a file of the last
                               state is said as one
    Openings.patch(line)       (start, end) of the patch a piece begins in,
                               found here, None for any other

The lines themselves are not changed.
"""

from ..noise.regions import PROSE
from .history import HISTORY


def _key(line: dict) -> tuple:
    return line["id"], line["revision"], line["piece"]


class Openings:
    def __init__(self):
        self._said = {}  # {(id, revision): {piece: (ends, lost)}}
        self._found = {}  # {(id, revision, piece): (path, patch, end, touched)}, patch (start, end) or None
        self.unknown = 0  # the pieces whose file no piece before says

    def __len__(self) -> int:
        return len(self._found)

    def add(self, line: dict):
        if line["piece"] is not None:
            self._said.setdefault((line["id"], line["revision"]), {})[line["piece"]] = (line["ends"], line["lost"])

    def settle(self):
        for text, pieces in self._said.items():
            before, reached = None, None  # the file the piece before ends in, [path, in its patch]; that piece
            for piece in sorted(pieces):
                ends, lost = pieces[piece]
                if reached != piece - 1:
                    before = None
                if lost is not None and before is None:
                    self.unknown += 1
                elif lost is not None:
                    path, inside = before
                    end, begins, touched = lost
                    start = 0 if inside else begins
                    patch = (start, end) if path.startswith(HISTORY) and start is not None else None
                    self._found[(*text, piece)] = path, patch, end, touched
                    before = [path, patch is not None]
                if ends is not None:
                    before = ends
                reached = piece
        self._said = {}

    def patch(self, line: dict) -> tuple[int, int] | None:
        found = self._found.get(_key(line))
        return None if found is None else found[1]

    def history(self, line: dict) -> dict:
        found = self._found.get(_key(line))
        if found is None:
            return line
        path, patch, _, touched = found
        if patch is not None:
            return {**line, "commits": [[path[len(HISTORY):], None, touched, *patch], *line["commits"]]}
        return line if path.startswith(".git/") else {**line, "files": [path, *line["files"]]}

    def passages(self, line: dict) -> dict:
        patch = self.patch(line)
        if patch is None:
            return line
        begin, stop = patch
        kept = []
        for rule, start, end in line["passages"]:
            kept += [[rule, low, high] for low, high in ((start, min(end, begin)), (max(start, stop), end))
                     if low < high]
        return {**line, "passages": sorted([["git-patch", begin, stop], *kept], key=lambda one: (one[1], one[2]))}

    def locations(self, line: dict) -> dict:
        found = self._found.get(_key(line))
        if found is None:
            return line
        path, _, end, _ = found
        rest = [part for part in line["code"] if part[4] is not None]
        if path.startswith(".git/"):
            return {**line, "code": rest}
        inside = sum(start < end for start, _ in line["spans"])
        files = [[0, inside - 1], *line["files"]] if inside else line["files"]
        if path.lower().endswith(PROSE):
            return {**line, "code": rest, "files": files}
        return {**line, "files": files,
                "code": [[*part[:4], path, *part[5:]] if part[4] is None else part for part in line["code"]]}
