"""The code a request sends the freight to run (docs/api/freight.md, "A
request").

Code is {"files": {path: text}, "entry": "module:function", "packages":
[{key, sha256}]}: Python files by their path under the folder they are
written into, the function the program starts with, in a module of those
files, and the wheels of the packages it imports, none when absent. The
freight writes the files into a folder of their own, installs the wheels
into another (freight.packages), puts the first at the start of the
program's import path and the second at its end, imports the module and
calls the function, with no argument, inside its sandbox (freight.sandbox);
the function speaks to the freight on its standard input and output.

    canonical(code)       the code in the form its digest covers; Refused for code that cannot run
    plain_path(path)      whether a path is relative and made of plain names, as a file of code or of a delivery is
    digest(code)          the sha256 of the canonical code, which the delivery key covers
    write(code, folder)   the files written under folder
    BOOT                  the Python the program starts with: the folders on the path, then the entry called
"""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

MOST_BYTES = 8 << 20  # the bytes the files of one piece of code hold at most
ENTRY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*")
PART = re.compile(r"[A-Za-z0-9_.-]+")  # what a part of a file's path is made of
SHA256 = re.compile(r"[0-9a-f]{64}")
KEY = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*")  # a file's key on the dock
# argv: [python, -I, -S, -B, -c, BOOT, folder, entry, the packages' folder when there are some]; isolated and without
# site, so no environment variable, no user folder and no installed package adds to the path
BOOT = ("import importlib, sys; sys.path += sys.argv[3:]; sys.argv = sys.argv[1:3]; sys.path.insert(0, sys.argv[0]); "
        "module, _, function = sys.argv[1].partition(':'); getattr(importlib.import_module(module), function)()")


class Refused(ValueError):
    """Code the freight cannot run as it is: nothing ran."""


def canonical(code) -> dict:
    """The code checked, {files (sorted by path), entry}, and packages ({key, sha256} each, sorted by sha256, each
    wheel once) when it names some. Refused for code of any other field, a path that is not relative or climbs out
    of its folder, a file that is not text, an entry that is not module:function, files of more than MOST_BYTES
    bytes in all, or a package without the key and the sha256 of its wheel."""
    if not isinstance(code, dict) or set(code) - {"packages"} != {"files", "entry"}:
        raise Refused(f"code is {{files: {{path: text}}, entry: \"module:function\", packages: [{{key, sha256}}]}}: "
                      f"{_short(code)}")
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
    found = {"files": dict(sorted(files.items())), "entry": entry}
    packages = _packages(code.get("packages"))
    return {**found, "packages": packages} if packages else found


def _packages(given) -> list[dict]:
    given = [] if given is None else given
    if not isinstance(given, list):
        raise Refused(f"code's packages are wheels of the dock, [{{key, sha256}}]: {_short(given)}")
    found = {}
    for one in given:
        if not isinstance(one, dict) or not isinstance(one.get("key"), str) or not KEY.fullmatch(one["key"]) \
                or not isinstance(one.get("sha256"), str) or not SHA256.fullmatch(one["sha256"]):
            raise Refused(f"a package is the key and the sha256 of its wheel on the dock: {_short(one)}")
        found.setdefault(one["sha256"], {"key": one["key"], "sha256": one["sha256"]})
    return [found[sha256] for sha256 in sorted(found)]


def plain_path(path) -> bool:
    """Whether path is relative, made of names of letters, digits, _, . and -, none of them . or .., written as
    POSIX writes it."""
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    return bool(parts) and not path.startswith("/") and str(PurePosixPath(*parts)) == path \
        and all(part not in (".", "..") and PART.fullmatch(part) for part in parts)


def digest(code: dict) -> str:
    """The sha256 of the canonical JSON of the code (canonical), its packages named by their sha256 alone: where a
    wheel lies on the dock changes nothing. Code without packages has the digest it had before there were any."""
    code = canonical(code)
    if "packages" in code:
        code["packages"] = [one["sha256"] for one in code["packages"]]
    return hashlib.sha256(json.dumps(code, sort_keys=True, ensure_ascii=False,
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
