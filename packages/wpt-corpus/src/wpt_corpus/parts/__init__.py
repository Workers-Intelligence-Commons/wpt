"""The parts of a WPT corpus as code a request sends the freight
(docs/api/freight.md, "Code"): each part's selection and preparation is
code of this package, sent as its files, which the freight runs sandboxed.

    code(entry)        {files, entry}: the files of wpt_corpus the module of entry imports, itself included
    selection(name)    the code of the selection of WPT's part name (entries), with its settings left to the caller
    preparation(name)  the code of the preparation program name (wpt-texts, wpt-vocabulary, wpt-measure)
    part(name, selection, settings, program, program_settings, inputs)   a part of a request of that code

    link       a selection's end of its exchange with the freight
    shares     WPT's rule for what a part takes: shares, sizes, quotes
    balance    how much of each plain tag set a pool takes, so every tag comes near its target
    fill       how a pool fills its budget a text at a time
    entries    the selections of held_out, pretrain, finetune and sample

The code sent holds the modules of wpt_corpus a selection or preparation
imports, found by reading their import statements; any other module (the
standard library, numpy, wpt_tokenizer, pyarrow) is the freight's own.
"""

import ast
from pathlib import Path

PACKAGE = "wpt_corpus"
ROOT = Path(__file__).resolve().parent.parent  # the folder of wpt_corpus
PREPARATIONS = {"wpt-texts": "wpt_corpus.programs:wpt_texts",
                "wpt-vocabulary": "wpt_corpus.vocabulary:wpt_vocabulary",
                "wpt-measure": "wpt_corpus.measure:wpt_measure"}
SELECTIONS = ("held_out", "pretrain", "finetune", "sample", "select")


def code(entry: str) -> dict:
    """{files: {path: text}, entry}: the module of entry ("module:function") and every module of wpt_corpus it
    imports, at any depth, each package's __init__.py included."""
    module = entry.partition(":")[0]
    files, pending = {}, [module]
    while pending:
        name = pending.pop()
        path = _path(name)
        if path is None or str(path) in files:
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
                    base = ".".join(package.split(".")[:len(package.split(".")) - node.level + 1] + ([base] if base else []))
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


def selection(name: str) -> dict:
    if name not in SELECTIONS:
        raise ValueError(f"no selection {name}: WPT's are {', '.join(SELECTIONS)}")
    return code(f"wpt_corpus.parts.entries:{name}")


def preparation(name: str) -> dict:
    return code(PREPARATIONS[name])


def part(name: str, selection: str, settings: dict, program: str, program_settings: dict | None = None,
         inputs: dict | None = None) -> dict:
    """A part of a request: the selection of that name with its settings, and the preparation program with its
    settings and inputs ({name: {delivery, part}})."""
    return {"name": name, "selection": {"code": globals()["selection"](selection), "settings": settings},
            "preparation": {"code": preparation(program), "settings": program_settings or {}, "inputs": inputs or {}}}
