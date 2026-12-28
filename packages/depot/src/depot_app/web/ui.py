"""Build the interface's files with Bun, only when they are stale.

The interface's sources live in ui/ beside src/, and its build in the
package's own folder interface/, so an installed package carries the build
its maker had. The sources are a member of the Bun workspace
of the repository's root package.json, with the organization's design
system, the git submodule vendor/wic-design-system, whose packages the
install builds first. The install writes node_modules folders and the
design system's dist folders. All are ignored by git, the build too.
"""

import shutil
import subprocess
from pathlib import Path

from depot.lines import say

UI = Path(__file__).resolve().parents[3] / "ui"
BUILT = Path(__file__).resolve().parent / "interface"
STAMP = ".built"  # in BUILT: written last, so a failed build stays stale
DESIGN_SYSTEM = Path("vendor") / "wic-design-system"  # from the repository's root
SKIPPED = {"node_modules", "dist", ".git"}  # dist: the design system's own builds


class UiBuildFailed(Exception):
    """The package was installed without a build of the interface, Bun is
    not installed, the design system's submodule is not checked out, or
    `bun install` or `bun run build` failed; its output was shown. BUILT may
    hold a partial build, which stays stale and is rebuilt next time."""


def _newest_source(folders: list[Path], files: list[Path]) -> float:
    found = [p.stat().st_mtime for p in files if p.is_file()]
    for folder in folders:
        found += [p.stat().st_mtime for p in folder.rglob("*")
                  if p.is_file() and not SKIPPED & set(p.relative_to(folder).parts)]
    return max(found)


def built(ui: Path = UI, dist: Path = BUILT, log=say) -> Path:
    """The folder of built files, building it first when any source (the
    interface's, the workspace's manifest and lock, the design system's
    packages) is newer than the last build; an installed package has no
    source, and gives the build it carries. UiBuildFailed when there is
    none and it cannot be made."""
    stamp = dist / STAMP
    if not ui.is_dir():
        if not stamp.is_file():
            raise UiBuildFailed("this package was installed without its interface: build it in a checkout first "
                                "(`depot serve` there does), then install it from there")
        return dist
    root = ui.parents[2]
    packages = root / DESIGN_SYSTEM / "packages"
    if not packages.is_dir() or not any(packages.iterdir()):
        raise UiBuildFailed(f"{root / DESIGN_SYSTEM} is empty: run `git submodule update --init` in {root}")
    if stamp.is_file() and stamp.stat().st_mtime >= _newest_source(
            [ui, packages], [root / "package.json", root / "bun.lock"]):
        return dist
    bun = shutil.which("bun")
    if bun is None:
        raise UiBuildFailed("bun is not installed, or not on the search path")
    log("building the interface (bun install, bun run build)")
    for command, where in (([bun, "install", "--frozen-lockfile"], root), ([bun, "run", "build"], ui)):
        if subprocess.run(command, cwd=where).returncode != 0:
            raise UiBuildFailed(f"`{' '.join(command[1:])}` failed in {where}")
    stamp.write_text("", encoding="utf-8")
    return dist
