"""The C++ compiler torch.compile builds its host code with, on Windows: cl,
from the Visual Studio build tools. A shell that did not run their
vcvars64.bat has no cl on its search path, and torch.compile then finds
no compiler. load() finds the build tools with vswhere, which the Visual
Studio installer always puts at the same place, runs their vcvars64.bat
in cmd and takes the environment it leaves into this process (os.environ),
so torch.compile, and the compiler processes it starts, find cl. Nothing
outside the process changes: no setting of the machine, no profile, no
other shell. On another system, or with cl already on the search path, it
does nothing.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRES = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"  # the build tools' x64 C++ compiler
VCVARS = Path("VC") / "Auxiliary" / "Build" / "vcvars64.bat"  # within an installation of the build tools


def vswhere(environ) -> Path:
    """Where the Visual Studio installer puts vswhere.exe."""
    return Path(environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / \
        "Installer" / "vswhere.exe"


def load(environ=None, run=subprocess.run, windows=None) -> Path | None:
    """On Windows, with no cl on environ's search path (default: this
    process's environment): the environment the latest build tools'
    vcvars64.bat leaves, loaded into environ, and the vcvars64.bat it came
    from. None when there is nothing to load: another system, cl found
    already, or no build tools with their C++ compiler found."""
    environ = os.environ if environ is None else environ
    windows = sys.platform == "win32" if windows is None else windows
    if not windows or shutil.which("cl", path=environ.get("PATH")):
        return None
    script = _vcvars(environ, run)
    if script is None:
        return None
    # /u: the output of set, a command of cmd's own, as UTF-16, whatever the console's code page
    found = run(f'"{environ.get("ComSpec", "cmd.exe")}" /d /u /s /c ""{script}" >nul 2>&1 && set"',
                capture_output=True)
    if found.returncode != 0:
        return None
    loaded = {}
    for line in found.stdout.decode("utf-16-le", errors="replace").splitlines():
        name, equal, value = line.partition("=")
        if equal and name:  # cmd's own variables of each drive's folder start with "="
            loaded[name] = value
    if not shutil.which("cl", path=loaded.get("PATH", loaded.get("Path"))):
        return None
    for name, value in loaded.items():
        if environ.get(name) != value:
            environ[name] = value
    return script


def _vcvars(environ, run) -> Path | None:
    """The vcvars64.bat of the latest build tools with their C++ compiler, None when vswhere finds none."""
    finder = vswhere(environ)
    if not finder.is_file():
        return None
    found = run([str(finder), "-latest", "-products", "*", "-requires", REQUIRES, "-property", "installationPath",
                 "-utf8"], capture_output=True)
    if found.returncode != 0:
        return None
    places = found.stdout.decode("utf-8", errors="replace").strip().splitlines()
    script = Path(places[0].strip()) / VCVARS if places else None
    return script if script is not None and script.is_file() else None
