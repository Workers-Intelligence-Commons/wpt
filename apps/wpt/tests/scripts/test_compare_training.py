"""scripts/compare_training.py: the code of another revision is imported from that revision's own packages, whatever
they were called then."""

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def script():
    spec = importlib.util.spec_from_file_location("compare_training", ROOT / "scripts" / "compare_training.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_revision_from_before_the_services_left_finds_every_package_it_imports(tmp_path):
    # before the split, the code of wpt imported wic_utils, from a package no revision after it holds
    for part, package, text in (("packages/wic-utils", "wic_utils", "NAME = 'shared'\n"),
                                ("apps/wpt", "wpt_then", "from wic_utils import NAME\n")):
        folder = tmp_path / part / "src" / package
        folder.mkdir(parents=True)
        (folder / "__init__.py").write_text(text, encoding="utf-8")

    paths = script().sources(tmp_path)

    done = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path[:0] = sys.argv[1:]; import wpt_then",
                           *paths], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
