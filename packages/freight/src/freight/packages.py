"""The packages a request's code imports, installed for its program
(docs/api/freight.md, "The packages"): the wheels the request names, fetched
from the dock, checked against their sha256, and laid out as an installer
lays out a wheel's modules, side by side in one folder, which the program
reads. Nothing else is installed: a wheel's dependencies are other wheels
the request names, and nothing is asked of a package index. A wheel is only
unpacked: no code of it runs here, neither a script nor a .pth file.

A wheel's modules are its files but those of <name>.data/, of which purelib
and platlib are modules too; its scripts, headers and data are no modules,
and are left out.

    missing(dock, packages)           the packages the dock does not hold
    install(dock, packages, work)     the folder the wheels are installed in, under work
"""

import shutil
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from .code import Refused
from .dock import Dock, WrongFile
from .remote import Problem


# what a file that is no wheel, or one kept in a way zipfile does not read, raises, and two paths one of which is a
# folder of the other
UNREADABLE = (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, FileExistsError,
              NotADirectoryError, IsADirectoryError)


def missing(dock: Dock, packages: list[dict]) -> list[dict]:
    return [one for one in packages if not dock.holds(one["key"])]


def install(dock: Dock, packages: list[dict], work: Path) -> Path:
    """Refused for a wheel the dock does not hold under its sha256, a file that is no wheel, or two wheels that hold
    different files at one path."""
    folder, fetched = work / "packages", work / "wheel"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for one in packages:
        try:
            dock.fetch_into(one["key"], one["sha256"], fetched)
        except WrongFile as error:
            raise Refused(f"the package {one['key']}: {error}") from None
        except Problem as error:
            if error.code != "not_found":
                raise
            raise Refused(f"the dock does not hold the package {one['key']}") from None
        try:
            _unpack(fetched, folder)
        except (*UNREADABLE, Refused) as error:
            raise Refused(f"the package {one['key']} cannot be installed: {error}") from None
        finally:
            fetched.unlink()
    return folder


def _unpack(wheel: Path, folder: Path):
    with zipfile.ZipFile(wheel) as held:
        if not any(name.endswith(".dist-info/WHEEL") and name.count("/") == 1 for name in held.namelist()):
            raise Refused("it is no wheel: it has no .dist-info/WHEEL")
        for entry in held.infolist():
            path = _place(entry.filename)
            if entry.is_dir() or path is None:
                continue
            target = folder / path
            if target.exists():
                if target.read_bytes() != held.read(entry):
                    raise Refused(f"another package holds a different {path}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with held.open(entry) as source, open(target, "xb") as out:
                shutil.copyfileobj(source, out)
            if (entry.external_attr >> 16) & 0o111:  # a program a module starts
                target.chmod(0o755)


def _place(name: str) -> str | None:
    """Where a file of a wheel goes under the packages' folder; None for one that is no module. Refused for a path
    that leaves the folder."""
    parts = PurePosixPath(name).parts
    if not parts or parts[0] == "/" or ".." in parts or "\\" in name or ":" in name:
        raise Refused(f"it holds a file outside of itself: {name!r}")
    if parts[0].endswith(".data"):
        if len(parts) < 3 or parts[1] not in ("purelib", "platlib"):
            return None
        parts = parts[2:]
    return "/".join(parts)
