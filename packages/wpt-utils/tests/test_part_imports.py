"""WPT and the services it asks share no code:

- nothing of WPT imports the depot, the dock or the freight, its tests
  included, and no package of WPT depends on theirs: WPT asks the services
  over HTTP (wpt_services), and its tests start them by their commands;
- nothing of a service imports WPT;
- WPT reaches texts only through the freight's deliveries on the dock, so no
  module of WPT imports a library that opens an SQLite file, a depot's.

The test reads the source of every module: a module that imports what it may
not fails even where no other test runs it.
"""

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SERVICES = {"depot", "dock", "freight"}  # each one's folder under packages/, and its library
MODULES = SERVICES | {f"{one}_app" for one in SERVICES}
DEPOT_FILES = {"sqlite3", "apsw"}
OURS = [path for folder in ("packages", "apps") for path in (ROOT / folder).iterdir()
        if path.name not in SERVICES and (path / "pyproject.toml").is_file()]


def files(*folders: Path) -> list[Path]:
    return [path for folder in folders for path in folder.rglob("*.py") if "node_modules" not in path.parts]


def imported(source: str) -> list[tuple[int, str]]:
    """(line, first name) of each module the source imports from outside its own package."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name.partition(".")[0]) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            found.append((node.lineno, node.module.partition(".")[0]))
    return found


def importing(paths: list[Path], refused) -> list[str]:
    return sorted(f"{path.relative_to(ROOT).as_posix()}:{line}: imports {name}" for path in paths
                  for line, name in imported(path.read_text(encoding="utf-8")) if refused(name))


def test_nothing_of_wpt_imports_a_service():
    ours = files(*OURS, ROOT / "scripts", ROOT / "ci") + [ROOT / "conftest.py"]
    assert len(ours) > 100
    assert importing(ours, MODULES.__contains__) == []


def test_nothing_of_a_service_imports_wpt():
    theirs = files(*(ROOT / "packages" / one for one in SERVICES))
    assert len(theirs) > 50
    assert importing(theirs, lambda name: name == "wpt" or name.startswith("wpt_")) == []


def test_no_package_of_wpt_depends_on_a_service():
    found = {path.name: [one for one in tomllib.loads((path / "pyproject.toml").read_text(encoding="utf-8"))
                         ["project"].get("dependencies", []) if one.startswith("wic-")] for path in OURS}
    assert {name: named for name, named in found.items() if named} == {}


def test_no_module_of_wpt_opens_an_sqlite_file():
    assert importing(files(*(path / "src" for path in OURS), ROOT / "scripts"), DEPOT_FILES.__contains__) == []


def test_the_check_sees_every_form_of_import():
    source = "import os, dock.api\ndef f():\n    from freight import key\nfrom . import dock\nfrom .depot import x\n"
    assert [name for _, name in imported(source)] == ["os", "dock", "freight"]
