"""The code a request sends the freight to run (docs/api/freight.md, "A
request").

Code is {"files": {path: text}, "entry": "module:function"}: Python files
by their path under the folder they are written into, and the function
the program starts with, in a module of those files. The freight writes the
files into a folder of their own, puts it first on the program's import
path, imports the module and calls the function, with no argument, inside
its sandbox (freight.sandbox); the function speaks to the freight on its
standard input and output.

    canonical(code)       the code in the form its digest covers; Refused for code that cannot run
    plain_path(path)      whether a path is relative and made of plain names, as a file of code or of a delivery is
    digest(code)          the sha256 of the canonical code, which the delivery key covers
    write(code, folder)   the files written under folder
    BOOT                  the Python the program starts with: the folder on the path, then the entry called
"""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

MOST_BYTES = 8 << 20  # the bytes the files of one piece of code hold at most
ENTRY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*")
PART = re.compile(r"[A-Za-z0-9_.-]+")  # what a part of a file's path is made of
# argv: [python, -I, -B, -c, BOOT, folder, entry]; isolated, so no environment variable and no user folder adds
# to the path
BOOT = ("import importlib, sys; sys.argv = sys.argv[1:]; sys.path.insert(0, sys.argv[0]); "
        "module, _, function = sys.argv[1].partition(':'); getattr(importlib.import_module(module), function)()")


class Refused(ValueError):
    """Code the freight cannot run as it is: nothing ran."""


def canonical(code) -> dict:
    """The code in the form its digest covers, {files (sorted by path), entry}. Refused for code that is not
    {files, entry}, a path that is not relative or climbs out of its folder, a file that is not text, an entry
    that is not module:function, or files of more than MOST_BYTES bytes in all."""
    if not isinstance(code, dict) or set(code) != {"files", "entry"}:
        raise Refused(f"code is {{files: {{path: text}}, entry: \"module:function\"}}: {_short(code)}")
    files, entry = code["files"], code["entry"]
    if not isinstance(files, dict) or not files:
        raise Refused("code's files are {path: text}, at least one")
    total = 0
    for path, text in files.items():
        if not plain_path(path):
            raise Refused(f"a file of code is named by a relative path of letters, digits, _, . and -: {path!r}")
        if not isinstance(text, str):
            raise Refused(f"the file {path} of code is not text")
        total += len(text.encode("utf-8"))
    if total > MOST_BYTES:
        raise Refused(f"code's files hold {total:,} bytes, more than {MOST_BYTES:,}")
    if not isinstance(entry, str) or not ENTRY.fullmatch(entry):
        raise Refused(f"code's entry is module:function: {entry!r}")
    return {"files": dict(sorted(files.items())), "entry": entry}


def plain_path(path) -> bool:
    """Whether path is relative, made of names of letters, digits, _, . and -, none of them . or .., written as
    POSIX writes it."""
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    return bool(parts) and not path.startswith("/") and str(PurePosixPath(*parts)) == path \
        and all(part not in (".", "..") and PART.fullmatch(part) for part in parts)


def digest(code: dict) -> str:
    """The sha256 of the canonical JSON of the code (canonical)."""
    return hashlib.sha256(json.dumps(canonical(code), sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def write(code: dict, folder: Path) -> Path:
    """The files of code written under folder, which must not hold others: the folder."""
    code = canonical(code)
    folder.mkdir(parents=True, exist_ok=True)
    for path, text in code["files"].items():
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="")
    return folder


def _short(value) -> str:
    said = repr(value)
    return said if len(said) <= 200 else f"{said[:200]}..."
