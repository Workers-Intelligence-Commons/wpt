"""The code a request sends the freight (docs/api/freight.md, "A
request"): the module of a job's entry and every module of WPT it imports,
found by reading their import statements. The freight gives a job Python's
own library and the wheels its request names, and nothing else, so what is
left is what those wheels must hold.

A module of wpt_corpus goes with the __init__.py of each package above it.
Another package of WPT goes with the modules a job names in it
(wpt_formats.plain, wpt_utils.parallel) and an empty __init__.py: that
package's own gathers much that no job uses, and would change the code of
every job with it.

    code(entry)        {files, entry}: the files of WPT the module of entry imports, itself included
    imported(code)     the packages those files import that are neither theirs nor Python's own, by name
    same_job(one, other)   whether two codes are the same job (their files of wpt_corpus and their entry)
"""

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

PACKAGE = "wpt_corpus"
SENT = (PACKAGE, "wpt_formats", "wpt_utils")  # the packages of WPT whose modules go as files
# {file: (the sha256 of its text now, those of earlier texts that do exactly the same)}: a delivery made with an
# earlier text is the delivery of the text now. A pair says nothing any more once the file changes.
SAME_TEXT = {"wpt_corpus/slices.py": ("17762cfaf6ce2b61815ac168d7bcbfd7897bc4459f184a6225d0cbb6c0ded15a",
                                      ("45a287e0afab26ef835fb65488d0533ba9e9a0712bff9b4658ee8bc627d7af85",))}


def _read(name: str) -> tuple[str, str, bool] | None:
    """(its path in the code, its text, whether it is a package) of the module name, None for one that is not WPT's
    to send."""
    package, *rest = name.split(".")
    if package not in SENT:
        return None
    root = Path(importlib.util.find_spec(package).origin).parent
    base = root.joinpath(*rest)
    for path in (base / "__init__.py", base.with_suffix(".py")) if rest else (root / "__init__.py",):
        if path.is_file():
            text = "" if package != PACKAGE and not rest else path.read_text(encoding="utf-8")
            return path.relative_to(root.parent).as_posix(), text, path.name == "__init__.py"
    return None


def _names(module: str, text: str, package: bool) -> tuple[list[str], list[str]]:
    """(the modules its import statements name, those of them that may be a name inside the module before)."""
    named, inside = [], []
    above = module.split(".") if package else module.split(".")[:-1]
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            named += [one.name for one in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join(above[:len(above) - node.level + 1] + ([base] if base else []))
            named.append(base)
            inside += [f"{base}.{one.name}" for one in node.names]
    return named, inside


def code(entry: str) -> dict:
    """{files: {path: text}, entry}: the module of entry ("module:function") and every module of WPT it imports, at
    any depth. ImportError for a job that takes a name from a package whose __init__.py is not sent."""
    files, seen, pending = {}, set(), [entry.partition(":")[0]]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        found = _read(name)
        if found is None:
            continue
        path, files[path], package = found
        parts = name.split(".")
        pending += [".".join(parts[:at]) for at in range(1, len(parts))]
        named, inside = _names(name, files[path], package)
        pending += named + inside
        for one in inside:
            base = one.rpartition(".")[0]
            if base in SENT and base != PACKAGE and _read(one) is None:
                raise ImportError(f"{name} takes {one}, and the code of a job goes without what the __init__.py of "
                                  f"{base} holds: import it from the module that defines it")
    return {"files": files, "entry": entry}


def imported(code: dict) -> list[str]:
    """The packages the files of code import beside Python's own library and themselves, sorted: numpy, pyarrow,
    wpt_tokenizer. The request names a wheel of each."""
    found = set()
    for path, text in code["files"].items():
        package = path.endswith("/__init__.py")
        module = path.removesuffix("/__init__.py").removesuffix(".py").replace("/", ".")
        found |= {name.partition(".")[0] for name in _names(module, text, package)[0]}
    return sorted(found - set(SENT) - set(sys.stdlib_module_names))


def same_job(one: dict, other: dict) -> bool:
    """Whether two codes are the same job: the same entry, and the same text of every module of wpt_corpus, which is
    all that decides what a job of WPT writes. What came beside them may differ: the versions of numpy and pyarrow,
    a tokenizer built elsewhere, WPT's general helpers, or no wheel at all in a request made before they were
    named."""
    return one["entry"] == other["entry"] and _own(one) == _own(other)


def _own(code: dict) -> dict:
    return {path: _text_hash(path, text) for path, text in code["files"].items() if path.startswith(f"{PACKAGE}/")}


def _text_hash(path: str, text: str) -> str:
    found = hashlib.sha256(text.encode("utf-8")).hexdigest()
    now, earlier = SAME_TEXT.get(path, (None, ()))
    return now if found in earlier else found
