"""The code a request sends the freight (docs/api/freight.md, "A
request"): the module of a job's entry and every module of wpt_corpus it
imports, found by reading their import statements. Any other module (the
standard library, numpy, pyarrow, wpt_tokenizer, wpt_formats) is the
freight's own: the freight that runs WPT's jobs has them in its Python
environment, and the delivery key does not cover their versions.

    code(entry)   {files, entry}: the files of wpt_corpus the module of entry imports, itself included
"""

import ast
from pathlib import Path

PACKAGE = "wpt_corpus"
ROOT = Path(__file__).resolve().parent  # the folder of wpt_corpus


def code(entry: str) -> dict:
    """{files: {path: text}, entry}: the module of entry ("module:function") and every module of wpt_corpus it
    imports, at any depth, each package's __init__.py included."""
    module = entry.partition(":")[0]
    files, pending = {}, [module]
    while pending:
        name = pending.pop()
        path = _path(name)
        if path is None:
            continue
        relative = path.relative_to(ROOT.parent).as_posix()
        if relative in files:
            continue
        text = path.read_text(encoding="utf-8")
        files[relative] = text
        parts = name.split(".")
        for at in range(1, len(parts)):
            pending.append(".".join(parts[:at]))
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                pending += [one.name for one in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    above = package.split(".")[:len(package.split(".")) - node.level + 1]
                    base = ".".join(above + ([base] if base else []))
                pending.append(base)
                pending += [f"{base}.{one.name}" for one in node.names]
    return {"files": dict(sorted(files.items())), "entry": entry}


def _path(name: str) -> Path | None:
    """The file of the module name when it is one of wpt_corpus, else None."""
    if name != PACKAGE and not name.startswith(PACKAGE + "."):
        return None
    base = ROOT.joinpath(*name.split(".")[1:]) if name != PACKAGE else ROOT
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None
