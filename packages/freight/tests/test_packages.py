"""The packages a request names: the program imports them, beside Python's
own library and nothing of the freight's environment; no code of a wheel
runs but the program's; and what the freight refuses to install."""

import hashlib
import io
import json
import sys
import zipfile

import pytest

from running import Refusal

# tries each import of `imports`, and says what each gives: the module's `said`, or the error's name
IMPORTS = r'''
import importlib, json, os, sys


def main():
    settings = json.loads(sys.stdin.readline())["settings"]
    found = {}
    for name in settings["imports"]:
        try:
            found[name] = getattr(importlib.import_module(name), "said", None)
        except ImportError as error:
            found[name] = type(error).__name__
    seen = [one for one in settings.get("paths", []) if os.path.exists(one) and os.listdir(one)]
    try:
        folder = importlib.import_module(settings["imports"][0]).__file__
        open(os.path.join(os.path.dirname(folder), "written"), "w")
        seen.append("wrote beside the package")
    except (OSError, ImportError):
        pass
    print(json.dumps({"type": "done", "result": {"found": found, "seen": seen}}), flush=True)
'''


def wheel(name: str, files: dict[str, str]) -> bytes:
    """A wheel of those files, by their paths, which says it needs a package nobody sends."""
    made = io.BytesIO()
    with zipfile.ZipFile(made, "w", zipfile.ZIP_DEFLATED) as held:
        for path, text in files.items():
            held.writestr(path, text)
        held.writestr(f"{name}-1.dist-info/METADATA", f"Name: {name}\nVersion: 1\nRequires-Dist: never-sent\n")
        held.writestr(f"{name}-1.dist-info/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
    return made.getvalue()


def sent(freight, **wheels: bytes) -> list[dict]:
    """The wheels put on the dock by their caller: what a request names them by."""
    return [freight.dock.put(f"wheels/{name}.whl", data) for name, data in wheels.items()]


def test_a_program_imports_the_packages_its_request_names_and_nothing_of_the_freights_environment(freight):
    packages = sent(freight, a=wheel("a", {"a/__init__.py": "from b import said", "json.py": "raise SystemExit"}),
                    b=wheel("b", {"b.py": "said = 'b'", "b-1.data/purelib/c.py": "said = 'c'"}))
    names = ["a", "b", "c", "json", "numpy", "httpx2", "attrs", "freight", "never_sent"]
    note = freight.deliver(freight.request(walk=IMPORTS, packages=packages, imports=names, paths=[
        one for one in sys.path if one.endswith("site-packages")]))
    missing = dict.fromkeys(["numpy", "httpx2", "attrs", "freight", "never_sent"], "ModuleNotFoundError")
    assert note["result"]["found"] == {"a": "b", "b": "b", "c": "c", "json": None, **missing}
    if freight.bwrap:
        assert note["result"]["seen"] == []  # neither the freight's packages nor a way to write among its own
    kept = json.loads(freight.dock.files[note["code"]["key"]])
    assert kept["packages"] == sorted(packages, key=lambda one: one["sha256"])
    bare = freight.deliver(freight.request(walk=IMPORTS, imports=names))
    assert bare["key"] != note["key"] and set(bare["result"]["found"].values()) == {"ModuleNotFoundError", None}


def test_installing_a_wheel_runs_nothing_of_it(freight):
    boom = "import pathlib; pathlib.Path({!r}).write_text('ran')"
    marks = [str(freight.folder / f"ran-{name}") for name in ("pth", "setup", "init", "script")]
    pth, setup, init, script = (boom.format(one) for one in marks)
    data = wheel("a", {"a/__init__.py": init, "setup.py": setup, "a.pth": pth, "a-1.data/scripts/run.py": script})
    note = freight.deliver(freight.request(walk=IMPORTS, packages=sent(freight, a=data), imports=["json", "run"]))
    assert note["result"]["found"] == {"json": None, "run": "ModuleNotFoundError"}
    assert list(freight.folder.glob("ran-*")) == []


def test_two_wheels_may_hold_the_same_file_and_never_different_ones(freight):
    alike = sent(freight, a=wheel("a", {"shared/__init__.py": "", "a.py": "said = 1"}),
                 b=wheel("b", {"shared/__init__.py": "", "b.py": "said = 2"}))
    note = freight.deliver(freight.request(walk=IMPORTS, packages=alike, imports=["a", "b", "shared"]))
    assert note["result"]["found"] == {"a": 1, "b": 2, "shared": None}
    apart = sent(freight, c=wheel("c", {"same.py": "said = 1"}), d=wheel("d", {"same.py": "said = 2"}))
    done = freight.run(freight.request(walk=IMPORTS, packages=apart, imports=["same"]))
    assert done["state"] == "refused" and "holds a different same.py" in done["problem"]


def _outside() -> bytes:
    made = io.BytesIO(wheel("a", {"a.py": ""}))
    with zipfile.ZipFile(made, "a") as held:
        held.writestr("../out.py", "")
    return made.getvalue()


@pytest.mark.parametrize("data, said", [(b"no wheel", "cannot be installed"), (_outside(), "outside of itself")])
def test_a_file_that_is_no_wheel_or_leaves_its_folder_is_refused(freight, data, said):
    done = freight.run(freight.request(walk=IMPORTS, packages=sent(freight, a=data), imports=["a"]))
    assert done["state"] == "refused" and said in done["problem"] and "wheels/a.whl" in done["problem"]


def test_a_wheel_the_dock_lacks_or_holds_otherwise_is_refused(freight):
    (named,) = sent(freight, a=wheel("a", {"a.py": ""}))
    with pytest.raises(Refusal, match="does not hold the packages wheels/none.whl") as refused:
        freight.ask("POST", "/v1/jobs", freight.request(walk=IMPORTS, packages=[{**named, "key": "wheels/none.whl"}],
                                                        imports=["a"]))
    assert refused.value.code == "refused"
    other = {**named, "sha256": hashlib.sha256(b"another").hexdigest()}
    done = freight.run(freight.request(walk=IMPORTS, packages=[other], imports=["a"]))
    assert done["state"] == "refused" and "wheels/a.whl" in done["problem"]
