"""The wheels of the packages a job's code imports, which its request names
(docs/api/freight.md, "The packages"): the freight installs those and
nothing else beside the files the request sends.

Each wheel is a content of the dock, named by its sha256:

- a package from elsewhere (numpy, pyarrow) is the wheel uv.lock records for
  the freight's system, with the packages it needs in turn. The lock gives
  its sha256, so nothing is asked to know it; it is downloaded once, when a
  dock does not hold it yet;
- WPT's tokenizer is built here from this checkout, for this machine's
  system. Two builds of the same sources give two files, so the dock keeps
  which one it holds for these sources (the result WHEELS/<fingerprint>),
  and every request names that one. It is built from a copy of its sources
  in a folder of its own, so that no path of this machine is left in it:
  anyone may read what a dock holds.

The freight's system is FREIGHT_SYSTEM, <linux, macos or windows>-<x86_64
or aarch64>, for a freight on another kind of machine than this one: by
default, Linux on this machine's processor.

    named(names, dock)   the packages of a request, [{key, sha256}]; None while the dock does not know this
                         checkout's tokenizer
    made(names, dock)    the same, each on the dock: built, downloaded and sent when it was missing
"""

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

from wpt_services import dock as dock_api
from wpt_services.settings import setting
from wpt_utils import web
from wpt_utils.lines import say
from wpt_utils.programs import MissingTool, fingerprint, program

ROOT = Path(__file__).resolve().parents[4]  # the checkout: uv.lock and the tokenizer's sources
TOKENIZER = "wpt-tokenizer"
SOURCES = ("pyproject.toml", "rust-toolchain.toml", "rust/Cargo.toml", "rust/Cargo.lock", "rust/build.rs",
           "rust/src/**/*.rs", "src/**/*.py")  # of the tokenizer, what its wheel is built from
WHEELS = "wheels"  # the stage of the dock's results that say which wheel was built from which sources
PYTHON = "cp314"  # the Python the freight runs a job with, as a wheel's name says it
SYSTEM = "FREIGHT_SYSTEM"
PLATFORMS = {"linux": r"manylinux\w*_{}", "macos": r"macosx_\w+_{}", "windows": r"win_{}"}
PROCESSORS = {"x86_64": {"windows": "amd64"}, "aarch64": {"macos": "arm64", "windows": "arm64"}}
SAME_PROCESSOR = {"amd64": "x86_64", "arm64": "aarch64"}
SYSTEMS = {"linux": "linux", "darwin": "macos", "win32": "windows"}  # sys.platform


class NoWheel(Exception):
    """A package a job imports has no wheel for the freight's system: why."""


def _processor() -> str:
    found = platform.machine().lower()
    return SAME_PROCESSOR.get(found, found)


def system() -> str:
    """The freight's system. NoWheel for a FREIGHT_SYSTEM that names none."""
    found = setting(SYSTEM) or f"linux-{_processor()}"
    kind, _, processor = found.partition("-")
    if kind not in PLATFORMS or processor not in PROCESSORS:
        raise NoWheel(f"{SYSTEM} is {'|'.join(PLATFORMS)}-{'|'.join(PROCESSORS)}, such as linux-x86_64: {found!r}")
    return found


def _locked(names: list[str], system: str) -> list[dict]:
    """The wheels {url, sha256} of those packages from elsewhere and of what they need in turn, as uv.lock records
    them."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {one["name"]: one for one in lock["package"]}
    found, pending = {}, [name.replace("_", "-") for name in names]
    while pending:
        name = pending.pop()
        if name in found:
            continue
        if name not in packages:
            raise NoWheel(f"uv.lock records no package {name}, which a job imports")
        found[name] = _wheel(packages[name], system)
        pending += [one["name"] for one in packages[name].get("dependencies", []) if "marker" not in one]
    return list(found.values())


def _wheel(package: dict, system: str) -> dict:
    kind, _, processor = system.partition("-")
    here = PLATFORMS[kind].format(PROCESSORS[processor].get(kind, processor))
    fits = re.compile(rf"-(?:{PYTHON}-{PYTHON}-(?:\w+\.)*{here}(?:\.\w+)*|(?:py2\.)?py3-none-any)\.whl$")
    wheels = sorted((one for one in package.get("wheels", []) if fits.search(one["url"])), key=lambda one: one["url"]
                    .rpartition("/")[2])
    if not wheels:
        raise NoWheel(f"uv.lock records no wheel of {package['name']} for {PYTHON} on {system}")
    return {"url": wheels[0]["url"], "sha256": wheels[0]["hash"].removeprefix("sha256:")}


def _sources() -> dict[str, bytes]:
    folder = ROOT / "packages" / TOKENIZER
    return {path.relative_to(folder).as_posix(): path.read_bytes()
            for pattern in SOURCES for path in sorted(folder.glob(pattern))}


def _built_from(sources: dict[str, bytes], system: str) -> str:
    return fingerprint({"package": TOKENIZER, "python": PYTHON, "system": system,
                        "sources": {path: hashlib.sha256(data).hexdigest() for path, data in sources.items()}})


def _reference(sha256: str) -> dict:
    return {"key": dock_api.content_key(sha256), "sha256": sha256}


def _tokenizer(dock: str, system: str) -> dict | None:
    """The wheel the dock knows for this checkout's tokenizer."""
    found = dock_api.get_result(dock, WHEELS, _built_from(_sources(), system))
    return None if found is None else _reference(json.loads(found[0])["sha256"])


def named(names: list[str], dock: str) -> list[dict] | None:
    system_ = system()
    packages = [_reference(one["sha256"])
                for one in _locked([name for name in names if name.replace("_", "-") != TOKENIZER], system_)]
    if TOKENIZER in [name.replace("_", "-") for name in names]:
        tokenizer = _tokenizer(dock, system_)
        if tokenizer is None:
            return None
        packages.append(tokenizer)
    return sorted(packages, key=lambda one: one["sha256"])


def made(names: list[str], dock: str) -> list[dict]:
    system_ = system()
    for one in _locked([name for name in names if name.replace("_", "-") != TOKENIZER], system_):
        if not dock_api.has(dock, dock_api.content_key(one["sha256"])):
            _download(one, dock)
    if TOKENIZER in [name.replace("_", "-") for name in names]:
        known = _tokenizer(dock, system_)
        if known is None or not dock_api.has(dock, known["key"]):
            _build(dock, system_)
    return named(names, dock)


def _download(wheel: dict, dock: str):
    name = wheel["url"].rpartition("/")[2]
    say(f"{name}: downloaded once for the jobs on the dock")
    with web.urlopen(wheel["url"], timeout=60) as answer:
        data = answer.read()
    if hashlib.sha256(data).hexdigest() != wheel["sha256"]:
        raise NoWheel(f"{wheel['url']} gave another file than the one uv.lock records")
    dock_api.put_content(dock, data)


def _build(dock: str, system: str):
    """The tokenizer's wheel built and kept on the dock, with the sources it was built from."""
    here = f"{SYSTEMS.get(sys.platform, sys.platform)}-{_processor()}"
    if system != here:
        raise NoWheel(f"the dock holds no wheel of this checkout's {TOKENIZER} for {system}, and this machine builds "
                      f"it for {here}: run the same command once from this checkout on a machine of that kind, or "
                      f"set {SYSTEM} to the freight's system")
    say(f"{TOKENIZER}: its wheel is built once for the jobs on the dock")
    sources = _sources()
    with tempfile.TemporaryDirectory(prefix="wpt-wheel-") as folder:
        source, out = Path(folder) / TOKENIZER, Path(folder) / "out"
        for path, data in sources.items():
            (source / path).parent.mkdir(parents=True, exist_ok=True)
            (source / path).write_bytes(data)
        cargo = os.environ.get("CARGO_HOME") or str(Path.home() / ".cargo")
        flags = [os.environ.get("RUSTFLAGS", ""), f"--remap-path-prefix={cargo}=cargo",
                 f"--remap-path-prefix={source}={TOKENIZER}"]
        try:
            built = subprocess.run([program("uv"), "build", "--wheel", "--python", sys.executable, "--out-dir",
                                    str(out), str(source)], cwd=folder, capture_output=True, text=True,
                                   env={**os.environ, "RUSTFLAGS": " ".join(flags).strip(),
                                        "CARGO_TARGET_DIR": str(Path(folder) / "target")})
        except MissingTool as error:
            raise NoWheel(f"{TOKENIZER} could not be built: {error}") from None
        if built.returncode:
            raise NoWheel(f"{TOKENIZER} could not be built:\n{built.stderr.strip()}")
        (wheel,) = out.glob("*.whl")
        _private(wheel)
        kept = dock_api.put_content_from(dock, wheel)
        dock_api.put_result(dock, WHEELS, _built_from(sources, system),
                            json.dumps({"sha256": kept["sha256"], "bytes": kept["bytes"], "name": wheel.name},
                                       sort_keys=True).encode("utf-8"))


def _private(wheel: Path):
    """NoWheel when a file of the wheel names this user's folder."""
    home = str(Path.home())
    with zipfile.ZipFile(wheel) as held:
        inside = [name for name in held.namelist() if len(home) > 1 and home.encode() in held.read(name)]
    if inside:
        raise NoWheel(f"the wheel of {TOKENIZER} built here names the folder {home} in {', '.join(inside)}, and "
                      "anyone may read what a dock holds: it was not sent")
